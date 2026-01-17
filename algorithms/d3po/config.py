"""Configuration for D3PO algorithm."""

from dataclasses import dataclass
from algorithms.base import BaseConfig


@dataclass
class D3POConfig(BaseConfig):
    """D3PO-specific configuration."""

    # D3PO specific parameters
    beta: float = 0.1  # DPO beta parameter
    use_reference: bool = True  # Whether to use reference policy
    label_smoothing: float = 0.0  # Label smoothing for preferences
    ratio_clip_eps: float = 0.0  # Optional ratio clipping in log-ratio space (0 disables)

    # Sampling parameters
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    eta: float = 0.0  # DDIM stochasticity; >0 to vary trajectories even with shared noise
    height: int = 512
    width: int = 512
    num_samples_per_prompt: int = 2  # Generate pairs for comparison
    share_noise: bool = True  # Share initial latents between A/B (common in D3PO)

    # Training
    buffer_size: int = 5000
    min_buffer_size: int = 100  # Minimum samples before training
    timestep_fraction: float = 1.0  # Fraction of timesteps used for training

    # Model
    model_id: str = "runwayml/stable-diffusion-v1-5"
    enable_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0
    scheduler_type: str = "ddim"
