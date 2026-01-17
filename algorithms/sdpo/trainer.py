"""SDPO (Stepwise Diffusion Preference Optimisation) trainer.

Matches the open-sourced SDPO implementation by collecting paired rollouts,
ranking them with a reward model, and minimising the squared discrepancy between
advantage differences and weighted log-ratio differences at every diffusion
timestep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from algorithms.base import BaseTrainer
from algorithms.sdpo.config import SDPOConfig
from registry import register_algo


@register_algo("sdpo")
class SDPOTrainer(BaseTrainer):
    """Trainer for Stepwise Diffusion Preference Optimisation."""

    ConfigClass = SDPOConfig

    def __init__(
        self,
        config: SDPOConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        callbacks=None,
    ):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        if reward_fn is None:
            raise RuntimeError("SDPO requires an explicit reward function for ranking paired trajectories.")
        self.config: SDPOConfig = config

    # --------------------------------------------------------------------- #
    # Helpers
    # --------------------------------------------------------------------- #
    def _to_tensor(self, values: Any) -> torch.Tensor:
        """Convert reward outputs to a device tensor."""
        if isinstance(values, tuple):
            values = values[0]
        if isinstance(values, torch.Tensor):
            return values.to(self.device, dtype=torch.float32)
        return torch.tensor(list(values), device=self.device, dtype=torch.float32)

    def _stack_traces(self, traces: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Convert traces lists into stacked tensors on the trainer device."""
        device = self.device
        latents = torch.stack(traces["latents"], dim=0).to(device)
        next_latents = torch.stack(traces["prev_samples"], dim=0).to(device)
        log_probs = torch.stack(traces["log_probs"], dim=0).to(device)
        timesteps_list: List[Any] = traces.get("timesteps", [])
        if timesteps_list:
            timesteps = torch.tensor(
                [int(t.item() if torch.is_tensor(t) else int(t)) for t in timesteps_list],
                device=device,
                dtype=torch.long,
            )
        else:
            # Fallback: assume equally spaced timesteps
            timesteps = torch.arange(latents.shape[0] - 1, -1, -1, device=device, dtype=torch.long)
        return {
            "latents": latents,
            "next_latents": next_latents,
            "log_probs": log_probs,
            "timesteps": timesteps,
        }

    def _encode_prompts(self, prompts: Sequence[str]) -> Dict[str, torch.Tensor]:
        """Encode prompts once for reuse across trajectories."""
        embeds = self.policy._encode_prompts(list(prompts))
        weight_dtype = next(self.policy.get_trainable_params()).dtype
        return {
            "prompt": embeds["prompt_embeds"].to(self.device, dtype=weight_dtype),
            "cfg": embeds["cfg_embeds"].to(self.device, dtype=weight_dtype),
        }

    def _compute_advantages(
        self,
        rewards_a: torch.Tensor,
        rewards_b: torch.Tensor,
        num_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Broadcast per-trajectory rewards to per-step advantages and normalise."""
        batch = rewards_a.shape[0]
        adv_a = rewards_a.unsqueeze(1).repeat(1, num_steps)
        adv_b = rewards_b.unsqueeze(1).repeat(1, num_steps)
        all_adv = torch.cat([adv_a, adv_b], dim=0)
        norm_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
        adv_a = norm_adv[:batch]
        adv_b = norm_adv[batch:]
        return adv_a, adv_b

    def _lambda_weights(self, timesteps: torch.Tensor) -> torch.Tensor:
        lam = torch.tensor(self.config.lam, device=self.device, dtype=torch.float32)
        if lam <= 0:
            return torch.ones_like(timesteps, dtype=torch.float32)
        powers = timesteps.to(torch.float32)
        return torch.pow(lam, powers) / max(self.config.log_scale, 1e-8)

    # --------------------------------------------------------------------- #
    # Core training
    # --------------------------------------------------------------------- #
    def train_step(self, step: int) -> Dict[str, float]:
        batch_size = self.config.batch_size
        prompts = self.prompt_fn(batch_size)

        guidance_scale = self.config.guidance_scale
        num_steps = self.config.num_inference_steps

        with torch.no_grad():
            images_a, traces_a = self.policy.generate(
                prompts=prompts,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
            )
            initial_latents = traces_a["latents"][0]
            images_b, traces_b = self.policy.generate(
                prompts=prompts,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
                initial_latents=initial_latents,
            )

        rewards_a = self._to_tensor(self.reward_fn(images_a, prompts))
        rewards_b = self._to_tensor(self.reward_fn(images_b, prompts))

        traj_a = self._stack_traces(traces_a)
        traj_b = self._stack_traces(traces_b)
        num_steps_available = traj_a["latents"].shape[0]

        # Determine training timesteps
        max_train_steps = max(1, int(num_steps_available * float(self.config.timestep_fraction)))
        all_indices = torch.arange(num_steps_available, device=self.device)
        if max_train_steps < num_steps_available:
            perm = torch.randperm(num_steps_available, device=self.device)[:max_train_steps]
            step_indices = perm.sort()[0]
        else:
            step_indices = all_indices

        # Prepare embeddings
        embeds = self._encode_prompts(prompts)

        # Prepare advantages and per-step weights
        adv_a, adv_b = self._compute_advantages(rewards_a, rewards_b, num_steps_available)
        lambda_weights = self._lambda_weights(step_indices.to(self.device))

        # Training pass
        params = self.policy.get_trainable_params()
        if not params:
            raise RuntimeError("SDPO requires trainable parameters on the policy UNet.")
        weight_dtype = params[0].dtype
        total_loss = torch.zeros(1, device=self.device, dtype=weight_dtype)
        clipfracs: List[torch.Tensor] = []

        for idx_pos, step_idx in enumerate(step_indices):
            latents_a = traj_a["latents"][step_idx].to(weight_dtype)
            latents_b = traj_b["latents"][step_idx].to(weight_dtype)
            next_latents_a = traj_a["next_latents"][step_idx].to(weight_dtype)
            next_latents_b = traj_b["next_latents"][step_idx].to(weight_dtype)
            old_log_a = traj_a["log_probs"][step_idx].to(weight_dtype)
            old_log_b = traj_b["log_probs"][step_idx].to(weight_dtype)
            timestep_val = int(traj_a["timesteps"][step_idx].item())

            t_tensor = torch.full(
                (batch_size,),
                float(timestep_val),
                device=self.device,
                dtype=weight_dtype,
            )

            if guidance_scale > 1.0:
                latent_input_a = torch.cat([latents_a, latents_a], dim=0)
                latent_input_b = torch.cat([latents_b, latents_b], dim=0)
                t_input = torch.cat([t_tensor, t_tensor], dim=0)

                noise_pred_a = self.policy.unet(
                    latent_input_a,
                    t_input,
                    encoder_hidden_states=embeds["cfg"],
                ).sample
                noise_pred_b = self.policy.unet(
                    latent_input_b,
                    t_input,
                    encoder_hidden_states=embeds["cfg"],
                ).sample

                noise_uncond_a, noise_text_a = noise_pred_a.chunk(2)
                noise_uncond_b, noise_text_b = noise_pred_b.chunk(2)
                noise_pred_a = noise_uncond_a + guidance_scale * (noise_text_a - noise_uncond_a)
                noise_pred_b = noise_uncond_b + guidance_scale * (noise_text_b - noise_uncond_b)
                noise_pred_a = noise_pred_a[:batch_size]
                noise_pred_b = noise_pred_b[:batch_size]
            else:
                noise_pred_a = self.policy.unet(
                    latents_a,
                    t_tensor,
                    encoder_hidden_states=embeds["prompt"],
                ).sample
                noise_pred_b = self.policy.unet(
                    latents_b,
                    t_tensor,
                    encoder_hidden_states=embeds["prompt"],
                ).sample

            new_log_a = self.policy._compute_log_prob(
                latents_a, noise_pred_a, timestep_val, x_t_prev=next_latents_a
            )
            new_log_b = self.policy._compute_log_prob(
                latents_b, noise_pred_b, timestep_val, x_t_prev=next_latents_b
            )

            log_ratio_a = new_log_a - old_log_a
            log_ratio_b = new_log_b - old_log_b
            log_diff = log_ratio_a - log_ratio_b

            adv1 = torch.clamp(adv_a[:, step_idx], -self.config.adv_clip_max, self.config.adv_clip_max)
            adv2 = torch.clamp(adv_b[:, step_idx], -self.config.adv_clip_max, self.config.adv_clip_max)
            advantage_diff = adv1 - adv2

            weight = lambda_weights[idx_pos]
            loss_unclipped = torch.square(weight * log_diff - advantage_diff)

            if self.config.clip_range > 0:
                clip = self.config.clip_range
                log_prob_a_clipped = torch.clamp(new_log_a, old_log_a - clip, old_log_a + clip)
                log_prob_b_clipped = torch.clamp(new_log_b, old_log_b - clip, old_log_b + clip)
                log_diff_clipped = (log_prob_a_clipped - old_log_a) - (log_prob_b_clipped - old_log_b)
                loss_clipped = torch.square(weight * log_diff_clipped - advantage_diff)
                loss_vec = torch.maximum(loss_unclipped, loss_clipped)
                clipfracs.append((loss_clipped > loss_unclipped).float().mean())
            else:
                loss_vec = loss_unclipped

            total_loss = total_loss + loss_vec.mean()

        total_loss = total_loss / len(step_indices)

        self.optimizer.zero_grad()
        total_loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )
        self.optimizer.step()

        metrics: Dict[str, float] = {
            "sdpo_loss": float(total_loss.detach().item()),
            "sdpo_reward_a_mean": float(rewards_a.mean().detach().item()),
            "sdpo_reward_b_mean": float(rewards_b.mean().detach().item()),
            "sdpo_reward_gap": float((rewards_a - rewards_b).mean().detach().item()),
            "sdpo_steps_trained": float(len(step_indices)),
        }
        if clipfracs:
            clipfrac_stack = torch.stack(clipfracs)
            metrics["sdpo_clipfrac"] = float(clipfrac_stack.mean().detach().item())

        return metrics
