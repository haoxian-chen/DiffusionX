"""Configuration for CoMat algorithm."""

from dataclasses import dataclass
from algorithms.common.diff_reward import DiffRewardConfig
from registry import register_config


@register_config("comat")
@dataclass
class CoMatConfig(DiffRewardConfig):
    """CoMat-specific configuration.

    Extends D3POConfig with concept reward weighting, augmentation,
    and partial-step gradient control to better match reference CoMat.
    """

    # Concept reward to drive weighting: 'blip', 'clip', or 'both'
    concept_reward: str = "blip"
    weight_power: float = 1.0  # exponent on margin before weighting
    weight_min: float = 0.0    # floor on weight
    weight_max: float = 1.0    # cap on weight

    # Data augmentation for concept scoring
    augment_crop: bool = True
    crop_ratio_min: float = 0.8  # min crop size as fraction of image
    crop_ratio_max: float = 1.0  # max crop size

    # Training timestep selection
    # If k_steps > 0, uniformly sample K training timesteps each step (CoMat style)
    # Otherwise, use grad_last_n from DiffRewardConfig for contiguous truncated backprop
    k_steps: int = 0
