"""Configuration for TDPO trainer."""

from dataclasses import dataclass
from algorithms.base import BaseConfig


@dataclass
class TDPOConfig(BaseConfig):
    """Key hyperparameters mirroring the official TDPO implementation."""

    # Diffusion sampling
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    eta: float = 1.0
    height: int = 512
    width: int = 512

    # Preference temperature and scaling
    beta_dpo: float = 2500.0
    scale_factor: float = 10.0
    pref_temperature: float = 5.0

    # Model
    model_id: str = "stabilityai/sd-turbo"
    enable_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0
    scheduler_type: str = "ddim"
