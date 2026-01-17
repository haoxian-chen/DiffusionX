from typing import Dict
import torch

from algorithms.base import BaseTrainer
from algorithms.dspo.config import DSPOConfig
from registry import register_algo


@register_algo("dspo")
class DSPOTrainer(BaseTrainer):
    """Direct Score Preference Optimization (DSPO).

    This implements the score-based preference optimization from the
    reference code at existing_codes/DSPO, adapted to this codebase.

    High-level:
    - Generate two images per prompt, judge preferences to order (winner, loser)
    - Encode images to latents via VAE, add identical noise/timestep per pair
    - Predict noise with current UNet and (optionally) reference UNet
    - Compute DSPO loss using preference-weighted score matching differences
    """

    ConfigClass = DSPOConfig

    def __init__(
        self,
        config: DSPOConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        judge_fn=None,
        callbacks=None,
    ):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: DSPOConfig = config
        # Pairwise judge for preferences; fallback to reward-based comparison
        self.judge_fn = judge_fn or self._default_judge

    def _default_judge(self, images_a, images_b, prompts):
        if self.reward_fn is None:
            # Random fallback
            batch_size = len(prompts)
            return torch.randint(0, 2, (batch_size,)).tolist()
        rewards_a = self.reward_fn(images_a, prompts)
        rewards_b = self.reward_fn(images_b, prompts)
        return [1 if ra > rb else 0 for ra, rb in zip(rewards_a, rewards_b)]

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}

        # Sample prompts
        prompts = self.prompt_fn(self.config.batch_size)

        # Generate two images per prompt and decide preferences
        with torch.no_grad():
            images_a, _ = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                height=self.config.height,
                width=self.config.width,
                return_traces=False,
                requires_grad=False,
            )
            images_b, _ = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                height=self.config.height,
                width=self.config.width,
                return_traces=False,
                requires_grad=False,
            )

        preferences = self.judge_fn(images_a, images_b, prompts)
        batch_size = len(prompts)

        # Arrange batch as [winners..., losers...] along the batch dimension
        winners = []
        losers = []
        for i in range(batch_size):
            if preferences[i] == 1:
                winners.append(images_a[i:i+1])
                losers.append(images_b[i:i+1])
            else:
                winners.append(images_b[i:i+1])
                losers.append(images_a[i:i+1])
        winners = torch.cat(winners, dim=0)
        losers = torch.cat(losers, dim=0)
        pixel_values = torch.cat([winners, losers], dim=0)  # [2B, 3, H, W]

        # Encode images to latents; DSPO uses posterior sampling
        with torch.no_grad():
            latents = self.policy._encode_images(pixel_values, sample=True)

        # Prepare noise and matched timesteps per pair
        # Share identical noise within each (winner, loser) pair
        B2, C, H, W = latents.shape
        assert B2 % 2 == 0
        B = B2 // 2
        noise_pair = torch.randn(B, C, H, W, device=latents.device, dtype=latents.dtype)
        noise = torch.cat([noise_pair, noise_pair], dim=0)
        scheduler = self.policy.pipeline.scheduler
        total_train_steps = getattr(scheduler.config, 'num_train_timesteps', 1000)
        pair_timesteps = torch.randint(0, total_train_steps, (batch_size,), device=latents.device).long()
        timesteps = pair_timesteps.repeat(2)  # [2B], aligned per pair

        # Add noise to latents (forward diffusion) with fallback
        if hasattr(scheduler, 'add_noise'):
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)
        else:
            # Fallback using alpha_bar from scheduler if available
            if hasattr(scheduler, 'alphas_cumprod'):
                alphas_cum = scheduler.alphas_cumprod.to(latents.device)
                alpha_bar_t = alphas_cum[timesteps]
                sqrt_ab = alpha_bar_t.sqrt().view(-1, 1, 1, 1)
                sqrt_one_minus = (1 - alpha_bar_t).sqrt().view(-1, 1, 1, 1)
                noisy_latents = sqrt_ab * latents + sqrt_one_minus * noise
            else:
                # As a last resort, treat as identity (still allows code to run)
                noisy_latents = latents + noise

        # Get text embeddings (conditional only) and repeat for pairs
        model_id = getattr(self.policy, 'model_id', '').lower()
        is_sdxl = ('sdxl' in model_id) or ('xl' in model_id)
        added_cond_kwargs = None
        if is_sdxl:
            cond = self.policy.sdxl_conditioning(prompts, self.config.height, self.config.width)
            cond_embeds = cond['prompt_embeds']  # [B, seq, dim]
            pooled = cond['pooled_prompt_embeds']  # [B, dim]
            time_ids = cond['time_ids']  # [B, k]
            # Repeat for pairs
            cond_embeds_pairs = torch.repeat_interleave(cond_embeds, repeats=2, dim=0)
            pooled_pairs = torch.repeat_interleave(pooled, repeats=2, dim=0)
            time_ids_pairs = torch.repeat_interleave(time_ids, repeats=2, dim=0)
            added_cond_kwargs = {"time_ids": time_ids_pairs, "text_embeds": pooled_pairs}
        else:
            embeds_cf = self.policy._encode_prompts(prompts)  # [2B, ...] (uncond + cond)
            cond_embeds = embeds_cf[batch_size:]  # take conditional part [B, ...]
            cond_embeds_pairs = torch.repeat_interleave(cond_embeds, repeats=2, dim=0)  # [2B, ...]

        # Predict noise with current model
        if added_cond_kwargs is not None:
            model_pred = self.policy.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=cond_embeds_pairs,
                added_cond_kwargs=added_cond_kwargs,
            ).sample
        else:
            model_pred = self.policy.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=cond_embeds_pairs,
            ).sample

        # Target is the injected noise (epsilon prediction)
        target = noise

        # Compute per-sample (winner/loser) components
        model_diff_w, model_diff_l = (model_pred - target).chunk(2)
        model_losses_w = model_diff_w.pow(2).mean(dim=[1, 2, 3])
        model_losses_l = model_diff_l.pow(2).mean(dim=[1, 2, 3])
        raw_model_loss = 0.5 * (model_losses_w.mean() + model_losses_l.mean())
        model_diff = model_losses_w - model_losses_l  # [B]

        # Reference predictions (frozen) if provided
        if self.reference_policy is not None:
            with torch.no_grad():
                if added_cond_kwargs is not None:
                    ref_pred = self.reference_policy.policy.unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=cond_embeds_pairs,
                        added_cond_kwargs=added_cond_kwargs,
                    ).sample.detach()
                else:
                    ref_pred = self.reference_policy.policy.unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=cond_embeds_pairs,
                    ).sample.detach()
                ref_losses = (ref_pred - target).pow(2).mean(dim=[1, 2, 3])
                ref_losses_w, ref_losses_l = ref_losses.chunk(2)
                ref_diff = ref_losses_w - ref_losses_l  # [B]
                raw_ref_loss = ref_losses.mean()
        else:
            # No reference: equivalent to zeros with no grad
            ref_pred = torch.zeros_like(model_pred)
            ref_diff = torch.zeros_like(model_losses_w)
            raw_ref_loss = torch.tensor(0.0, device=latents.device)

        # DSPO loss terms (ported)
        beta_dpo = float(getattr(self.config, 'beta_dpo', getattr(self.config, 'beta', 0.1)))
        scale_term = -0.5 * beta_dpo
        inside_term = scale_term * (model_diff - ref_diff)  # [B]
        implicit_acc = (inside_term > 0).float().mean()

        # Only use winner half for pred2 as in reference
        pred2, _ = (model_pred - ref_pred).chunk(2)

        # Use config toggle if set, else heuristic detection
        if hasattr(self.config, 'sdxl') and isinstance(self.config.sdxl, bool) and self.config.sdxl:
            is_sdxl = True
        else:
            model_id = getattr(self.policy, 'model_id', '').lower()
            is_sdxl = ('sdxl' in model_id) or ('xl' in model_id)

        if is_sdxl:
            # Match reference behavior w/ magnitude check
            if pred2.pow(2).mean(dim=[1, 2, 3]).mean() >= 0.1:
                loss = ((1 - torch.sigmoid(inside_term))[:, None, None, None] * pred2).pow(2).mean(dim=[1, 2, 3]).mean()
            else:
                loss = (1 - torch.sigmoid(inside_term)).pow(2).mean()
        else:
            # SD1.5-style branch
            loss = (
                (model_diff_w - beta_dpo * (1 - torch.sigmoid(inside_term))[:, None, None, None] * pred2)
                .pow(2)
                .mean(dim=[1, 2, 3])
                .mean()
            )

        # Backprop and optimizer step
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.get_trainable_params(), self.config.max_grad_norm)
        self.optimizer.step()

        # Metrics
        metrics.update({
            "dspo_loss": float(loss.detach().item()),
            "implicit_acc": float(implicit_acc.detach().item()),
            "model_mse": float(raw_model_loss.detach().item()),
            "ref_mse": float(raw_ref_loss.detach().item()) if torch.is_tensor(raw_ref_loss) else float(raw_ref_loss),
        })

        return metrics
