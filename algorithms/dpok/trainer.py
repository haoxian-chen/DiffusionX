from algorithms.ddpo.trainer import DDPOTrainer
from algorithms.ddpo.config import DDPOConfig
from registry import register_algo
from typing import Dict, Any, List
import torch
from core.kl import compute_kl_penalty


class DPOKConfig(DDPOConfig):
    # Additional KL to reference policy
    ref_kl_coeff: float = 0.05
    ref_kl_penalty_type: str = "linear"


@register_algo("dpok")
class DPOKTrainer(DDPOTrainer):
    ConfigClass = DPOKConfig

    def _compute_loss(self, batch: Dict[str, Any]) -> Dict[str, float]:
        # Base PPO-style loss from DDPO (uses stored transitions and ratio clipping)
        base = super()._compute_loss(batch)

        # Add DPoK-style KL regularizer comparing current UNet vs. frozen reference UNet
        # on the same per-step latents and timesteps, with CFG applied.
        if self.reference_policy is not None:
            prompts = batch["prompts"]
            traces = batch["traces"]

            # Encode prompts once (uncond + cond stacked) for CFG
            embeds = self.policy._encode_prompts(prompts)

            # Determine train timesteps
            total_T = self.config.num_inference_steps
            train_T = max(1, int(total_T * float(getattr(self.config, 'timestep_fraction', 1.0))))

            # Reference UNet handle
            ref_unet = getattr(self.reference_policy, 'unet', None)
            if ref_unet is None and hasattr(self.reference_policy, 'policy'):
                ref_unet = getattr(self.reference_policy.policy, 'unet', None)

            if ref_unet is not None:
                step_kls: List[torch.Tensor] = []
                # Prefer step timesteps from traces if present; else fall back to scheduler
                sched_timesteps = getattr(self.policy.pipeline, 'scheduler', None).timesteps if getattr(self.policy, 'pipeline', None) else None

                for j in range(train_T):
                    x_t = traces["latents"][j].to(self.device)
                    if "timesteps" in traces and len(traces["timesteps"]) > j:
                        t = traces["timesteps"][j]
                    else:
                        t = sched_timesteps[j] if sched_timesteps is not None else j

                    # Current model noise prediction with CFG
                    latent_model_input = torch.cat([x_t] * 2)
                    noise_pred = self.policy.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=embeds,
                    ).sample
                    n_u, n_t = noise_pred.chunk(2)
                    noise_pred = n_u + self.config.guidance_scale * (n_t - n_u)

                    # Reference model noise prediction with CFG (no grad)
                    with torch.no_grad():
                        ref_noise = ref_unet(
                            latent_model_input,
                            t,
                            encoder_hidden_states=embeds,
                        ).sample
                        r_u, r_t = ref_noise.chunk(2)
                        ref_noise = r_u + self.config.guidance_scale * (r_t - r_u)

                    # Squared difference as KL regularizer proxy
                    # Mean over all non-batch dims, then mean over batch
                    diff2 = (noise_pred - ref_noise) ** 2
                    kl_j = diff2.view(diff2.shape[0], -1).mean(dim=1).mean()
                    step_kls.append(kl_j)

                ref_kl = torch.stack(step_kls).mean()
                ref_penalty = compute_kl_penalty(ref_kl, getattr(self.config, 'ref_kl_coeff', 0.05), getattr(self.config, 'ref_kl_penalty_type', 'linear'))

                # Update total_loss (ensure it's tensor)
                total_loss = base["total_loss"]
                if not isinstance(total_loss, torch.Tensor):
                    total_loss = torch.tensor(total_loss, device=self.device)
                total_loss = total_loss + ref_penalty
                base["total_loss"] = total_loss
                base["ref_kl"] = float(ref_kl.detach().item())
                base["ref_kl_penalty"] = float(ref_penalty.detach().item())

        return base
