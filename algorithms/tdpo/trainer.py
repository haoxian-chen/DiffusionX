"""Truncated DPO (TDPO) trainer."""

from __future__ import annotations

from typing import Dict, List, Any, Optional

import torch
import torch.nn.functional as F

from algorithms.base import BaseTrainer
from algorithms.tdpo.config import TDPOConfig
from registry import register_algo


@register_algo("tdpo")
class TDPOTrainer(BaseTrainer):
    """Implements the TDPO policy update with Gaussian smoothing and reference correction."""

    ConfigClass = TDPOConfig

    def __init__(self, config: TDPOConfig, policy, reference_policy=None, prompt_fn=None, reward_fn=None, callbacks=None):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: TDPOConfig = config

        scheduler = self.policy.pipeline.scheduler
        if not hasattr(scheduler.config, "num_train_timesteps"):
            raise RuntimeError("TDPO requires a scheduler with `num_train_timesteps` (e.g. DDIMScheduler).")
        self.total_train_timesteps = int(scheduler.config.num_train_timesteps)
        self.alphas_cumprod = scheduler.alphas_cumprod.to(self.device)

    def _sample_prompts(self, batch_size: int) -> List[str]:
        prompts = self.prompt_fn(batch_size)
        if isinstance(prompts, list):
            return prompts
        if isinstance(prompts, dict) and "prompts" in prompts:
            return prompts["prompts"]
        raise RuntimeError("Prompt function for TDPO must return a list of strings or dict with 'prompts'.")

    def _to_tensor(self, values: Any) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values.to(self.device, dtype=torch.float32)
        if isinstance(values, (list, tuple)):
            return torch.tensor(values, device=self.device, dtype=torch.float32)
        return torch.tensor([values], device=self.device, dtype=torch.float32)

    def _encode_conditioning(self, prompts: List[str], repeat: int):
        dtype = self.policy.dtype
        device = self.device
        model_id = getattr(self.policy, "model_id", "") or ""
        is_sdxl = ("sdxl" in model_id.lower()) or ("xl" in model_id.lower())

        if is_sdxl:
            cond = self.policy.sdxl_conditioning(prompts, self.config.height, self.config.width)
            prompt_embeds = cond["prompt_embeds"].to(device=device, dtype=dtype)
            pooled = cond["pooled_prompt_embeds"].to(device=device, dtype=dtype)
            time_ids = cond["time_ids"].to(device=device, dtype=dtype)
            prompt_repeated = torch.repeat_interleave(prompt_embeds, repeats=repeat, dim=0)
            pooled_repeated = torch.repeat_interleave(pooled, repeats=repeat, dim=0)
            time_repeated = torch.repeat_interleave(time_ids, repeats=repeat, dim=0)
            added = {"time_ids": time_repeated, "text_embeds": pooled_repeated}
            return prompt_repeated, added

        embeds = self.policy._encode_prompts(prompts).to(device=device, dtype=dtype)
        batch = len(prompts)
        cond = embeds[batch:]
        cond_repeated = torch.repeat_interleave(cond, repeats=repeat, dim=0)
        return cond_repeated, None

    def _compute_pref_probs(self, rewards_a: torch.Tensor, rewards_b: torch.Tensor) -> torch.Tensor:
        delta = rewards_a - rewards_b
        scale = float(self.config.pref_temperature)
        return torch.sigmoid(scale * delta)

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        prompts = self._sample_prompts(self.config.batch_size)
        batch_size = len(prompts)

        with torch.no_grad():
            images_a, traces_a = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
            )
            initial_latents = traces_a["latents"][0].to(self.device)
            images_b, traces_b = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
                initial_latents=initial_latents,
            )

        rewards_a = self._to_tensor(self.reward_fn(images_a, prompts))
        rewards_b = self._to_tensor(self.reward_fn(images_b, prompts))
        probs = self._compute_pref_probs(rewards_a, rewards_b)

        winners = []
        losers = []
        for i in range(batch_size):
            if rewards_a[i] >= rewards_b[i]:
                winners.append(images_a[i:i+1])
                losers.append(images_b[i:i+1])
            else:
                winners.append(images_b[i:i+1])
                losers.append(images_a[i:i+1])
                probs[i] = 1.0 - probs[i]
        winners = torch.cat(winners, dim=0)
        losers = torch.cat(losers, dim=0)
        feed_pixel_values = torch.cat([winners, losers], dim=0).to(self.device, dtype=self.policy.dtype)

        latents = self.policy._encode_images(feed_pixel_values, sample=True)
        latent_dim = latents.shape[1:]
        latents_pairs = latents.view(2, batch_size, *latent_dim)

        noise_pair = torch.randn((batch_size,) + latent_dim, device=self.device, dtype=latents.dtype)
        noise_full = torch.cat([noise_pair, noise_pair], dim=0)

        timesteps = torch.randint(0, self.total_train_timesteps, (batch_size,), device=self.device).long()
        timesteps_pairs = torch.repeat_interleave(timesteps, repeats=2)

        alphas = self.alphas_cumprod[timesteps].to(latents.dtype)
        sqrt_alpha = alphas.sqrt().view(batch_size, 1, 1, 1)
        sqrt_one_minus = (1 - alphas).sqrt().view(batch_size, 1, 1, 1)

        noisy_w = sqrt_alpha * latents_pairs[0] + sqrt_one_minus * noise_pair
        noisy_l = sqrt_alpha * latents_pairs[1] + sqrt_one_minus * noise_pair
        noisy_latents = torch.cat([noisy_w, noisy_l], dim=0)
        target = noise_full

        cond_embeds, added_kwargs = self._encode_conditioning(prompts, repeat=2)

        weight_dtype = next(self.policy.unet.parameters()).dtype
        noisy_latents = noisy_latents.to(dtype=weight_dtype)
        target = target.to(dtype=weight_dtype)
        cond_embeds = cond_embeds.to(dtype=weight_dtype)

        if added_kwargs is not None:
            added_kwargs = {k: v.to(dtype=weight_dtype) for k, v in added_kwargs.items()}
            model_pred = self.policy.unet(
                noisy_latents,
                timesteps_pairs,
                encoder_hidden_states=cond_embeds,
                added_cond_kwargs=added_kwargs,
            ).sample
        else:
            model_pred = self.policy.unet(
                noisy_latents,
                timesteps_pairs,
                encoder_hidden_states=cond_embeds,
            ).sample

        model_losses = (model_pred - target).pow(2).mean(dim=[1, 2, 3])
        model_losses_w = model_losses[:batch_size]
        model_losses_l = model_losses[batch_size:]
        model_diff = model_losses_w - model_losses_l
        raw_model_loss = torch.stack([model_losses_w.mean(), model_losses_l.mean()]).mean()

        if self.reference_policy is not None:
            with torch.no_grad():
                if added_kwargs is not None:
                    ref_pred = self.reference_policy.policy.unet(
                        noisy_latents,
                        timesteps_pairs,
                        encoder_hidden_states=cond_embeds,
                        added_cond_kwargs=added_kwargs,
                    ).sample
                else:
                    ref_pred = self.reference_policy.policy.unet(
                        noisy_latents,
                        timesteps_pairs,
                        encoder_hidden_states=cond_embeds,
                    ).sample
                ref_losses = (ref_pred - target).pow(2).mean(dim=[1, 2, 3])
                ref_diff = ref_losses[:batch_size] - ref_losses[batch_size:]
                raw_ref = ref_losses.mean()
        else:
            ref_diff = torch.zeros_like(model_diff)
            raw_ref = torch.zeros(1, device=self.device, dtype=model_diff.dtype)

        beta = float(self.config.beta_dpo)
        scale_factor = float(self.config.scale_factor)
        scale = -0.5 * beta * (2.0 * probs - 1.0) * scale_factor
        inside_term = scale * (model_diff - ref_diff)
        loss_vec = -F.logsigmoid(inside_term)
        loss = loss_vec.mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm and self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.get_trainable_params(), self.config.max_grad_norm)
        self.optimizer.step()

        implicit_acc = (inside_term > 0).float().mean()

        metrics["tdpo_loss"] = float(loss.detach().item())
        metrics["tdpo_model_mse"] = float(raw_model_loss.detach().item())
        metrics["tdpo_ref_mse"] = float(raw_ref.detach().item())
        metrics["tdpo_clipfrac"] = float(implicit_acc.detach().item())
        metrics["tdpo_reward_gap"] = float((rewards_a - rewards_b).mean().detach().item())
        return metrics
