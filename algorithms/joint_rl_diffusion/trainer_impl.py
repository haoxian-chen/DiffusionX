"""Implementation of the joint RL diffusion trainer."""

import random
import warnings
from typing import Any, Dict, List, Optional, Callable

import torch
import torch.nn as nn

from algorithms.ddpo.trainer import DDPOTrainer
from algorithms.joint_rl_diffusion.config import JointRLDiffusionConfig
from core.engine import DistributedEngine, EngineConfig
from core.reward import SimpleStatisticalReward
from data.diffusiondb import DiffusionDBPromptSource
from registry import register_algo, get_reward_model, register_config


@register_algo("joint_rl_diffusion")
class JointRLDiffusionTrainer(DDPOTrainer):
    """Implements the joint RL diffusion (Large-scale RL) training recipe."""

    ConfigClass = JointRLDiffusionConfig

    def __init__(
        self,
        config: JointRLDiffusionConfig,
        policy: nn.Module,
        reference_policy: Optional[nn.Module] = None,
        prompt_fn: Optional[Callable[[int], List[str]]] = None,
        reward_fn: Optional[Callable[[torch.Tensor, List[str]], List[float]]] = None,
        callbacks: Optional[List] = None,
        eval_runner: Optional[Callable[[Any, int], dict]] = None,
    ):
        super().__init__(
            config=config,
            policy=policy,
            reference_policy=reference_policy,
            prompt_fn=prompt_fn,
            reward_fn=reward_fn,
            callbacks=callbacks,
            eval_runner=eval_runner,
        )

        self.config: JointRLDiffusionConfig = config

        engine_conf = EngineConfig(
            backend=self.config.backend,
            distributed=self.config.distributed,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            mixed_precision=self.config.mixed_precision,
        )
        self.engine = DistributedEngine(engine_conf)
        self.policy = self.engine.prepare_model(self.policy)
        self.optimizer = self.engine.prepare_optimizer(self.optimizer, model=self.policy)

        self.policy_device = getattr(self.policy, "device", self.device)
        if isinstance(self.policy_device, str):
            self.policy_device = torch.device(self.policy_device)
        elif self.policy_device is None:
            self.policy_device = self.device

        self._init_prompt_source(prompt_fn)
        self._init_reward_model(reward_fn)

        self.text_encoder = getattr(self.policy, "text_encoder", None)
        self.tokenizer = getattr(self.policy, "tokenizer", None)
        if self.text_encoder is None or self.tokenizer is None:
            raise RuntimeError(
                "Joint RL diffusion trainer requires policy with text encoder/tokenizer."
            )

    # ------------------------------------------------------------------ #
    def _init_prompt_source(self, prompt_fn: Optional[Callable[[int], List[str]]]):
        if prompt_fn is not None:
            self.prompt_fn = prompt_fn
            self.prompt_source = None
            return

        self.prompt_source: Optional[DiffusionDBPromptSource] = None
        if self.config.prompt_source.lower() == "diffusiondb":
            try:
                self.prompt_source = DiffusionDBPromptSource(
                    metadata_path=self.config.diffusiondb_metadata_path,
                    metadata_url=self.config.diffusiondb_metadata_url,
                    split="train",
                    val_size=self.config.diffusiondb_val_prompts,
                    seed=self.config.prompt_shuffle_seed,
                )
                self.prompt_fn = self.prompt_source.sample
                return
            except Exception as exc:  # pragma: no cover
                warnings.warn(
                    f"Failed to initialise DiffusionDB prompts ({exc}); "
                    "falling back to default prompt dataset."
                )

        from data.prompts import PromptDataset, create_prompt_function

        dataset = PromptDataset()
        self.prompt_fn = create_prompt_function(dataset)

    def _resolve_reward_device(self) -> str:
        if self.config.reward_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.config.reward_device

    def _init_reward_model(
        self,
        reward_fn: Optional[Callable[[torch.Tensor, List[str]], List[float]]],
    ):
        if reward_fn is not None:
            self.reward_fn = reward_fn
            self.reward_model = None
            return

        device = self._resolve_reward_device()
        try:
            self.reward_model = get_reward_model(
                self.config.reward_model,
                device=device,
                dtype=self.config.reward_dtype,
            )
            self.reward_fn = lambda images, prompts: self.reward_model(images, prompts)
        except Exception as exc:  # pragma: no cover
            warnings.warn(
                f"Unable to load reward model '{self.config.reward_model}' ({exc}). "
                "Falling back to SimpleStatisticalReward proxy."
            )
            self.reward_model = SimpleStatisticalReward()
            self.reward_fn = lambda images, prompts: self.reward_model(images, prompts)

    # ------------------------------------------------------------------ #
    def _encode_prompts(self, prompts: List[str]) -> Dict[str, torch.Tensor]:
        batch_size = len(prompts)
        device = self.policy_device
        dtype = next(self.policy.unet.parameters()).dtype

        with torch.no_grad():
            cond_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
                return_tensors="pt",
            ).to(device)
            cond_embeds = self.text_encoder(**cond_inputs)[0].to(dtype=dtype)

            uncond_inputs = self.tokenizer(
                [""] * batch_size,
                padding="max_length",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
                return_tensors="pt",
            ).to(device)
            uncond_embeds = self.text_encoder(**uncond_inputs)[0].to(dtype=dtype)

        embeds = torch.cat([uncond_embeds, cond_embeds], dim=0)
        return {
            "prompt_embeds": cond_embeds,
            "uncond_embeds": uncond_embeds,
            "cfg_embeds": embeds,
        }

    def _prepare_prompts(self, batch_size: int) -> List[str]:
        prompts = self.prompt_fn(batch_size)
        if len(prompts) < batch_size:
            prompts = (prompts * ((batch_size // max(1, len(prompts))) + 1))[:batch_size]
        return prompts

    def _compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(rewards)
        if not torch.any(valid):
            return torch.zeros_like(rewards)

        valid_rewards = rewards[valid]
        mean = valid_rewards.mean()
        std = valid_rewards.std()
        std = std if torch.isfinite(std) and std > 0 else torch.tensor(1.0, device=rewards.device)

        advantages = (rewards - mean) / (std + self.config.reward_eps)
        if self.config.adv_clip_max and self.config.adv_clip_max > 0:
            advantages = advantages.clamp(-self.config.adv_clip_max, self.config.adv_clip_max)
        return advantages

    def _backward_step(self, loss: torch.Tensor):
        self.optimizer.zero_grad()
        self.engine.backward(loss, model=self.policy)
        if self.config.max_grad_norm and self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
        self.engine.step(self.optimizer, model=self.policy)

    def train_step(self, step: int) -> Dict[str, float]:
        batch_size = self.config.batch_size
        prompts = self._prepare_prompts(batch_size)
        embeds = self._encode_prompts(prompts)

        with torch.no_grad():
            images, traces = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
            )

        rewards = self.reward_fn(images, prompts)
        if isinstance(rewards, list):
            rewards_tensor = torch.tensor(rewards, device=self.policy_device, dtype=torch.float32)
        elif torch.is_tensor(rewards):
            rewards_tensor = rewards.to(device=self.policy_device, dtype=torch.float32)
        else:
            rewards_tensor = torch.tensor([float(rewards)], device=self.policy_device, dtype=torch.float32)

        advantages = self._compute_advantages(rewards_tensor)
        reward_none = not torch.isfinite(rewards_tensor).any()

        timesteps = traces.get("timesteps", [])
        num_traces = len(timesteps)
        if num_traces == 0:
            return {"mean_reward": rewards_tensor.mean().item()}

        loop_steps = min(self.config.n_train_steps, num_traces)
        step_indices = random.sample(range(num_traces), k=loop_steps)

        ratio_vals, pg_losses = [], []

        for idx in step_indices:
            latents = traces["latents"][idx].to(self.policy_device)
            prev_latents = traces["prev_samples"][idx].to(self.policy_device)
            log_prob_old = traces["log_probs"][idx].to(self.policy_device)
            timestep = timesteps[idx]

            if torch.is_tensor(timestep):
                timestep_tensor = timestep.to(self.policy_device)
            else:
                timestep_tensor = torch.tensor(timestep, device=self.policy_device, dtype=torch.long)
            if timestep_tensor.ndim == 0:
                timestep_tensor = timestep_tensor.repeat(latents.shape[0])

            with self.engine.autocast():
                if self.config.train_cfg:
                    latent_model_input = torch.cat([latents, latents], dim=0)
                    timestep_input = torch.cat([timestep_tensor, timestep_tensor], dim=0)
                    noise_pred = self.policy.unet(
                        latent_model_input,
                        timestep_input,
                        encoder_hidden_states=embeds["cfg_embeds"],
                    ).sample
                    noise_uncond, noise_text = noise_pred.chunk(2)
                    noise_pred_ddpo = noise_uncond + self.config.guidance_scale * (noise_text - noise_uncond)
                else:
                    noise_pred_ddpo = self.policy.unet(
                        latents,
                        timestep_tensor,
                        encoder_hidden_states=embeds["prompt_embeds"],
                    ).sample

                log_prob_new = self.policy._compute_log_prob(
                    latents, noise_pred_ddpo, int(timestep_tensor[0].item()), x_t_prev=prev_latents
                )

                ratio = torch.exp(log_prob_new - log_prob_old)
                ratio_vals.append(ratio.detach().mean())

                if not reward_none:
                    unclipped = -advantages * ratio
                    clipped = -advantages * torch.clamp(
                        ratio,
                        1.0 - self.config.clip_range,
                        1.0 + self.config.clip_range,
                    )
                    loss_ddpo = torch.maximum(unclipped, clipped).mean()
                else:
                    loss_ddpo = torch.tensor(0.0, device=self.policy_device)

                total_loss = self.config.ddpo_loss_scale * loss_ddpo

            pg_losses.append(loss_ddpo.detach())

            if total_loss.requires_grad and (not reward_none):
                self._backward_step(total_loss)

        metrics: Dict[str, float] = {
            "mean_reward": float(rewards_tensor.mean().item()),
            "std_reward": float(rewards_tensor.std().item()),
            "mean_ratio": float(torch.stack(ratio_vals).mean().item()) if ratio_vals else 0.0,
            "pg_loss": float(torch.stack(pg_losses).mean().item()) if pg_losses else 0.0,
        }

        self._run_callbacks("on_sample", step=step, images=images, prompts=prompts)
        self._run_callbacks("on_reward", step=step, rewards=rewards)

        return metrics


register_algo("largescale")(JointRLDiffusionTrainer)
register_config("largescale")(JointRLDiffusionTrainer.ConfigClass)
