"""Configuration for SDPO (Stepwise Diffusion Preference Optimisation)."""

from dataclasses import dataclass
from algorithms.base import BaseConfig


@dataclass
class SDPOConfig(BaseConfig):
    """SDPO configuration mirroring the public implementation."""

    # Sampling / rollout settings
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    eta: float = 1.0
    height: int = 512
    width: int = 512

    # Advantage / weighting parameters
    lam: float = 0.99                # exponential weighting per timestep
    log_scale: float = 1.0           # denominator for weighted log-ratio
    gamma: float = 0.0               # optional return discount (unused by default)
    adv_clip_max: float = 5.0        # clamp advantages to avoid explosion
    clip_range: float = 1e-4         # log-prob clipping range
    timestep_fraction: float = 1.0   # fraction of timesteps to train on each step

    # Model id and LoRA options
    model_id: str = "runwayml/stable-diffusion-v1-5"
    enable_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0
    scheduler_type: str = "ddim"
