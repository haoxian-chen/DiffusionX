"""Configuration for Smoothed Preference Optimization (SmPO)."""

from dataclasses import dataclass
from algorithms.base import BaseConfig


@dataclass
class SmPOConfig(BaseConfig):
    """SmPO hyperparameters matching the reference implementation."""

    # Diffusion sampling
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    eta: float = 1.0
    height: int = 512
    width: int = 512

    # SmPO parameters
    beta_dpo: float = 2500.0
    scale_factor: float = 10.0
    num_noisy_latents: int = 1
    input_perturbation: float = 0.0

    # Model / optimisation
    model_id: str = "stabilityai/sd-turbo"
    enable_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0
    scheduler_type: str = "ddim"
