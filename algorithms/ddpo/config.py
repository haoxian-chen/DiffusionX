"""Configuration for DDPO algorithm."""

from dataclasses import dataclass
from algorithms.base import BaseConfig


@dataclass
class DDPOConfig(BaseConfig):
    """DDPO-specific configuration."""

    # DDPO specific parameters
    kl_target: float = 0.1
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    num_inner_epochs: int = 1

    # Sampling parameters
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    eta: float = 0.0  # DDIM stochasticity for sampling/log-prob evaluation
    height: int = 512
    width: int = 512
    timestep_fraction: float = 1.0  # Fraction of timesteps used for training (1.0 = all)

    # Advantage estimation
    use_baseline: bool = True
    baseline_momentum: float = 0.9
    normalize_advantages: bool = True
    adv_clip_max: float = 10.0

    # KL control
    kl_penalty_type: str = "linear"  # linear, quadratic, exponential
    adaptive_kl: bool = False  # DDPO baseline does not use explicit adaptive KL

    # Buffer
    buffer_size: int = 10000

    # Model
    model_id: str = "runwayml/stable-diffusion-v1-5"
    enable_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0
    scheduler_type: str = "ddim"
