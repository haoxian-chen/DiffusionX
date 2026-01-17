from typing import Dict
import torch
import torch.nn.functional as F

from algorithms.base import BaseTrainer
from algorithms.inpo.config import InPOConfig
from registry import register_algo


@register_algo("inpo")
class INPOTrainer(BaseTrainer):
    """Inversion Preference Optimization (InPO) trainer.

    Implements the DDIM reparametrization-based preference optimization:
    - Generate two images per prompt, pick winner/loser by judge
    - Encode to latents (posterior sampling)
    - Sample identical timestep per pair and construct x_t via forward noising
    - Train with logistic loss on MSE differences vs. reference UNet
    """

    ConfigClass = InPOConfig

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

        # Judge preferences: 1 if A preferred, else 0
        prefs = self._default_judge(images_a, images_b, prompts)
        B = len(prompts)

        winners, losers = [], []
        for i in range(B):
            if prefs[i] == 1:
                winners.append(images_a[i:i+1])
                losers.append(images_b[i:i+1])
            else:
                winners.append(images_b[i:i+1])
                losers.append(images_a[i:i+1])
        winners = torch.cat(winners, dim=0)
        losers = torch.cat(losers, dim=0)
        pixel_values = torch.cat([winners, losers], dim=0)  # [2B, 3, H, W]

        # Encode to latents (posterior sampling) and prepare paired noise and timesteps
        with torch.no_grad():
            x0 = self.policy._encode_images(pixel_values, sample=True)

        C, H, W = x0.shape[1], x0.shape[2], x0.shape[3]
        noise_pair = torch.randn(B, C, H, W, device=x0.device, dtype=x0.dtype)
        noise = torch.cat([noise_pair, noise_pair], dim=0)

        sched = self.policy.pipeline.scheduler
        Ttrain = getattr(sched.config, 'num_train_timesteps', 1000)
        pair_t = torch.randint(0, Ttrain, (B,), device=x0.device).long()
        timesteps = pair_t.repeat(2)

        # Construct x_t via forward noising: x_t = sqrt(alpha_bar)*x0 + sqrt(1-alpha_bar)*noise
        alphas_cum = sched.alphas_cumprod.to(x0.device)
        a_t = alphas_cum[timesteps]
        sqrt_ab = a_t.sqrt().view(-1, 1, 1, 1)
        sqrt_one_minus = (1 - a_t).sqrt().view(-1, 1, 1, 1)
        x_t = sqrt_ab * x0 + sqrt_one_minus * noise

        # Encode prompts / SDXL conditioning
        model_id = getattr(self.policy, 'model_id', '').lower()
        is_sdxl = ('sdxl' in model_id) or ('xl' in model_id)
        added_cond_kwargs = None
        if is_sdxl:
            cond = self.policy.sdxl_conditioning(prompts, self.config.height, self.config.width)
            cond_embeds = cond['prompt_embeds']
            pooled = cond['pooled_prompt_embeds']
            time_ids = cond['time_ids']
            cond_pairs = torch.repeat_interleave(cond_embeds, repeats=2, dim=0)
            pooled_pairs = torch.repeat_interleave(pooled, repeats=2, dim=0)
            time_ids_pairs = torch.repeat_interleave(time_ids, repeats=2, dim=0)
            added_cond_kwargs = {"time_ids": time_ids_pairs, "text_embeds": pooled_pairs}
        else:
            embeds_cf = self.policy._encode_prompts(prompts)
            cond_pairs = embeds_cf[B:]
            cond_pairs = torch.repeat_interleave(cond_pairs, repeats=2, dim=0)

        # Model epsilon prediction at (x_t, t)
        if added_cond_kwargs is not None:
            eps_pred = self.policy.unet(x_t, timesteps, encoder_hidden_states=cond_pairs, added_cond_kwargs=added_cond_kwargs).sample
        else:
            eps_pred = self.policy.unet(x_t, timesteps, encoder_hidden_states=cond_pairs).sample

        # Target epsilon is the sampled noise
        target = noise

        # Per-sample losses and differences across pairs
        losses = (eps_pred - target).pow(2).mean(dim=[1, 2, 3])
        loss_w, loss_l = losses.chunk(2)
        raw_model_loss = 0.5 * (loss_w.mean() + loss_l.mean())
        model_diff = loss_w - loss_l  # [B]

        # Reference differences
        if self.reference_policy is not None:
            with torch.no_grad():
                if added_cond_kwargs is not None:
                    ref_pred = self.reference_policy.policy.unet(x_t, timesteps, encoder_hidden_states=cond_pairs, added_cond_kwargs=added_cond_kwargs).sample.detach()
                else:
                    ref_pred = self.reference_policy.policy.unet(x_t, timesteps, encoder_hidden_states=cond_pairs).sample.detach()
                ref_losses = (ref_pred - target).pow(2).mean(dim=[1, 2, 3])
                ref_w, ref_l = ref_losses.chunk(2)
                ref_diff = ref_w - ref_l
                raw_ref_loss = ref_losses.mean()
        else:
            ref_diff = torch.zeros_like(model_diff)
            raw_ref_loss = torch.tensor(0.0, device=x0.device)

        # InPO logistic loss
        beta = float(getattr(self.config, 'beta_dpo', getattr(self.config, 'beta', 0.1)))
        inside = -0.5 * beta * (model_diff - ref_diff)
        implicit_acc = (inside > 0).float().mean()
        loss = -F.logsigmoid(inside).mean()

        # Backprop and step
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.get_trainable_params(), self.config.max_grad_norm)
        self.optimizer.step()

        # Metrics
        metrics.update({
            "inpo_loss": float(loss.detach().item()),
            "implicit_acc": float(implicit_acc.detach().item()),
            "model_mse": float(raw_model_loss.detach().item()),
            "ref_mse": float(raw_ref_loss.detach().item()) if torch.is_tensor(raw_ref_loss) else float(raw_ref_loss),
        })

        return metrics

    def _default_judge(self, images_a, images_b, prompts):
        if self.reward_fn is None:
            batch_size = len(prompts)
            return torch.randint(0, 2, (batch_size,)).tolist()
        rewards_a = self.reward_fn(images_a, prompts)
        rewards_b = self.reward_fn(images_b, prompts)
        return [1 if ra > rb else 0 for ra, rb in zip(rewards_a, rewards_b)]
