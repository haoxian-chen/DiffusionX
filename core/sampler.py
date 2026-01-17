"""Unified sampler interface for different schedulers."""

from typing import Optional, Union, Tuple, Dict, Any
import torch
import numpy as np
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    PNDMScheduler,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler,
)


class Sampler:
    """Unified interface for diffusion samplers with trajectory logging."""

    SCHEDULER_TYPES = {
        "ddim": DDIMScheduler,
        "ddpm": DDPMScheduler,
        "pndm": PNDMScheduler,
        "euler": EulerDiscreteScheduler,
        "euler_a": EulerAncestralDiscreteScheduler,
        "dpm": DPMSolverMultistepScheduler,
    }

    def __init__(
        self,
        scheduler_type: str = "ddim",
        num_inference_steps: int = 50,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = "scaled_linear",
        prediction_type: str = "epsilon",
        device: str = "cuda",
    ):
        """Initialize sampler with specified scheduler.

        Args:
            scheduler_type: Type of scheduler to use
            num_inference_steps: Number of denoising steps
            beta_start: Start value for beta schedule
            beta_end: End value for beta schedule
            beta_schedule: Type of beta schedule
            prediction_type: Prediction type (epsilon or v_prediction)
            device: Device to run on
        """
        self.scheduler_type = scheduler_type
        self.num_inference_steps = num_inference_steps
        self.device = device

        # Create scheduler
        scheduler_class = self.SCHEDULER_TYPES.get(scheduler_type)
        if scheduler_class is None:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

        self.scheduler = scheduler_class(
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
            prediction_type=prediction_type,
        )

        # Set timesteps
        self.scheduler.set_timesteps(num_inference_steps)
        self.timesteps = self.scheduler.timesteps.to(device)

    def sample(
        self,
        unet,
        latents: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        guidance_scale: float = 7.5,
        log_trajectory: bool = False,
        compute_log_probs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Sample from the diffusion model.

        Args:
            unet: UNet model for denoising
            latents: Initial noise latents
            encoder_hidden_states: Text embeddings
            guidance_scale: Classifier-free guidance scale
            log_trajectory: Whether to log the denoising trajectory
            compute_log_probs: Whether to compute log probabilities

        Returns:
            Final latents and trajectory info
        """
        trajectory = {
            "latents": [],
            "noise_preds": [],
            "log_probs": [],
            "timesteps": [],
        } if log_trajectory else {}

        batch_size = latents.shape[0]

        for i, t in enumerate(self.timesteps):
            # Expand latents for classifier-free guidance
            latent_model_input = torch.cat([latents] * 2)

            # Predict noise
            noise_pred = unet(
                latent_model_input,
                t,
                encoder_hidden_states=encoder_hidden_states,
            ).sample

            # Perform classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            # Log trajectory
            if log_trajectory:
                trajectory["latents"].append(latents.clone())
                trajectory["noise_preds"].append(noise_pred.clone())
                trajectory["timesteps"].append(t)

                if compute_log_probs:
                    log_prob = self._compute_step_log_prob(
                        latents, noise_pred, t, batch_size
                    )
                    trajectory["log_probs"].append(log_prob)

            # Compute previous noisy sample
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # Final latents
        if log_trajectory:
            trajectory["final_latents"] = latents.clone()

        return latents, trajectory

    def _compute_step_log_prob(
        self,
        latents: torch.Tensor,
        noise_pred: torch.Tensor,
        timestep: int,
        batch_size: int,
    ) -> torch.Tensor:
        """Compute log probability for a single denoising step.

        Args:
            latents: Current latents
            noise_pred: Predicted noise
            timestep: Current timestep
            batch_size: Batch size

        Returns:
            Log probability
        """
        # Cast timestep to int
        t_idx = int(timestep) if isinstance(timestep, int) else int(timestep.item() if torch.is_tensor(timestep) else int(timestep))

        # Compute posterior mean and variance
        alphas_cum = self.scheduler.alphas_cumprod.to(latents.device)
        alpha_bar_t = alphas_cum[t_idx]
        alpha_bar_prev = alphas_cum[t_idx - 1] if t_idx > 0 else torch.tensor(1.0, device=latents.device, dtype=alpha_bar_t.dtype)
        alpha_t = alpha_bar_t / alpha_bar_prev
        beta_t = 1.0 - alpha_t
        var = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t + 1e-12)

        # Posterior mean mu_theta
        mu = (latents - (beta_t / torch.sqrt(1.0 - alpha_bar_t + 1e-12)) * noise_pred) / torch.sqrt(alpha_t + 1e-12)

        # Compute next latents to serve as x_{t-1}
        step_out = self.scheduler.step(noise_pred, torch.tensor(t_idx, device=latents.device), latents)
        x_prev = step_out.prev_sample

        # Gaussian log-likelihood
        diff = (x_prev - mu).view(batch_size, -1)
        var_flat = var.view(1, 1).expand(batch_size, diff.shape[1])
        log_prob = -0.5 * (diff ** 2 / (var_flat + 1e-12) + torch.log(var_flat + 1e-12) + np.log(2 * np.pi)).sum(dim=1)

        return log_prob

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        """Add noise to samples for training.

        Args:
            original_samples: Original clean samples
            noise: Noise to add
            timesteps: Timesteps for noise level

        Returns:
            Noisy samples
        """
        return self.scheduler.add_noise(original_samples, noise, timesteps)

    def get_velocity(
        self,
        sample: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        """Get velocity for v-prediction models.

        Args:
            sample: Clean sample
            noise: Noise
            timesteps: Timesteps

        Returns:
            Velocity
        """
        alphas_cumprod = self.scheduler.alphas_cumprod.to(sample.device)
        sqrt_alpha_prod = alphas_cumprod[timesteps] ** 0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()
        while len(sqrt_alpha_prod.shape) < len(sample.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]) ** 0.5
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(sample.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        velocity = sqrt_alpha_prod * noise - sqrt_one_minus_alpha_prod * sample
        return velocity
