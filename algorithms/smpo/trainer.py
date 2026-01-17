"""SmPO trainer adapted from the official Smoothed Preference Optimization pipeline."""

from __future__ import annotations

from typing import Dict, List, Any, Optional

import torch
import torch.nn.functional as F

from algorithms.base import BaseTrainer
from algorithms.smpo.config import SmPOConfig
from registry import register_algo


@register_algo("smpo")
class SmPOTrainer(BaseTrainer):
    """Smoothed Preference Optimisation with dataset-provided preference probabilities."""

    ConfigClass = SmPOConfig

    def __init__(
        self,
        config: SmPOConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        callbacks=None,
    ):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: SmPOConfig = config

        scheduler = self.policy.pipeline.scheduler
        if not hasattr(scheduler.config, "num_train_timesteps"):
            raise RuntimeError("SmPO requires a scheduler with num_train_timesteps (e.g., DDIMScheduler).")
        self.total_train_timesteps = int(scheduler.config.num_train_timesteps)
        self.alphas_cumprod = scheduler.alphas_cumprod.to(self.device)

    # ------------------------------------------------------------------ #
    def _is_sdxl(self) -> bool:
        model_id = getattr(self.policy, "model_id", "") or ""
        mid = model_id.lower()
        return ("sdxl" in mid) or ("xl" in mid)

    def _encode_conditioning(self, prompts: List[str], repeat: int) -> (torch.Tensor, Optional[Dict[str, torch.Tensor]]):
        """Return encoder hidden states (+ extra kwargs for SDXL) repeated per sample."""
        dtype = self.policy.dtype
        device = self.device

        if self._is_sdxl():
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

    def _to_tensor(self, values: Any) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values.to(self.device, dtype=torch.float32)
        if isinstance(values, (list, tuple)):
            if len(values) == 0:
                return torch.tensor([], device=self.device, dtype=torch.float32)
            elem = values[0]
            if isinstance(elem, torch.Tensor):
                stacked = torch.stack([v.to(dtype=torch.float32, device=self.device) for v in values])
                return stacked
            return torch.tensor(values, device=self.device, dtype=torch.float32)
        return torch.tensor(values, device=self.device, dtype=torch.float32)

    # ------------------------------------------------------------------ #
    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        batch = self.prompt_fn(self.config.batch_size)
        if not isinstance(batch, dict):
            raise RuntimeError("SmPO requires prompt_fn to return a dictionary with pixel_values/probs/prompts.")

        pixel_values = batch.get("pixel_values")
        if pixel_values is None:
            raise RuntimeError("SmPO batches must include 'pixel_values' tensor of shape [B, 2*C, H, W].")
        pixel_values = pixel_values.to(self.device, dtype=self.policy.dtype)
        if pixel_values.dim() != 4 or pixel_values.shape[1] % 2 != 0:
            raise ValueError("pixel_values must have shape [B, 2*C, H, W] with even channel count.")

        prompts = batch.get("prompts") or batch.get("caption") or batch.get("prompt")
        if prompts is None:
            raise RuntimeError("SmPO batches must include 'prompts' (list of strings).")

        probs = self._to_tensor(batch.get("probs"))
        if probs.numel() == 0:
            raise RuntimeError("SmPO batches must include 'probs' values representing preference probabilities.")
        probs = probs.view(-1)

        B = pixel_values.shape[0]
        channel_half = pixel_values.shape[1] // 2
        winners = pixel_values[:, :channel_half]
        losers = pixel_values[:, channel_half:]
        feed_pixel_values = torch.cat([winners, losers], dim=0)  # [2B, C, H, W]

        latents = self.policy._encode_images(feed_pixel_values, sample=True)
        latent_dim = latents.shape[1:]
        latents_pairs = latents.view(2, B, *latent_dim)

        noise_pair = torch.randn((B,) + latent_dim, device=self.device, dtype=latents.dtype)
        noise_full = torch.cat([noise_pair, noise_pair], dim=0)

        timesteps = torch.randint(0, self.total_train_timesteps, (B,), device=self.device).long()
        timesteps_pairs = torch.repeat_interleave(timesteps, repeats=2)

        alphas = self.alphas_cumprod[timesteps].to(latents.dtype)
        sqrt_alpha = alphas.sqrt().view(B, 1, 1, 1)
        sqrt_one_minus = (1 - alphas).sqrt().view(B, 1, 1, 1)

        noisy_w = sqrt_alpha * latents_pairs[0] + sqrt_one_minus * noise_pair
        noisy_l = sqrt_alpha * latents_pairs[1] + sqrt_one_minus * noise_pair
        noisy_latents = torch.cat([noisy_w, noisy_l], dim=0)
        target = noise_full

        cond_embeds, added_kwargs = self._encode_conditioning(prompts, repeat=2)

        if added_kwargs is not None:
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
        model_losses_w = model_losses[:B]
        model_losses_l = model_losses[B:]
        model_diff = model_losses_w - model_losses_l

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
                ref_diff = ref_losses[:B] - ref_losses[B:]
                raw_ref = ref_losses.mean()
        else:
            ref_diff = torch.zeros_like(model_diff)
            raw_ref = torch.zeros(1, device=self.device, dtype=model_diff.dtype)

        beta = float(self.config.beta_dpo)
        scale = -0.5 * beta * (2.0 * probs - 1.0) * float(self.config.scale_factor)
        inside_term = scale * (model_diff - ref_diff)
        loss_vec = -F.logsigmoid(inside_term)
        loss = loss_vec.mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm and self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.get_trainable_params(), self.config.max_grad_norm)
        self.optimizer.step()

        implicit_acc = (inside_term > 0).float().mean()

        metrics["smpo_loss"] = float(loss.detach().item())
        metrics["smpo_model_mse"] = float((model_losses.mean()).detach().item())
        metrics["smpo_ref_mse"] = float(raw_ref.detach().item())
        metrics["smpo_clipfrac"] = float(implicit_acc.detach().item())
        return metrics
