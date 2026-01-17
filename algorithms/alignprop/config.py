"""Configuration for the AlignProp algorithm."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from algorithms.common.diff_reward import DiffRewardConfig


@dataclass
class AlignPropConfig(DiffRewardConfig):
    """AlignProp specific configuration parameters."""

    # Reward / loss settings
    reward_type: str = "aesthetic"  # "aesthetic" or "hps"
    loss_coeff: float = 0.01
    grad_scale: float = 1.0
    aesthetic_target: Optional[float] = None
    aesthetic_weights_path: Optional[str] = None

    # HPS specific settings
    hps_model_name: str = "ViT-H-14"
    hps_pretrained: str = "laion2B-s32B-b79K"
    hps_checkpoint_path: Optional[str] = None

    # Truncated backpropagation strategy
    backprop_strategy: str = "gaussian"  # gaussian, uniform, fixed, full
    backprop_gaussian_mean: float = 42.0
    backprop_gaussian_std: float = 5.0
    backprop_uniform_range: Tuple[int, int] = (0, 50)
    backprop_fixed_timestep: int = 49

    # Negative prompts (comma separated string or single prompt)
    negative_prompts: Optional[str] = None

    # Allow overriding torchvision resize/normalization kwargs if desired
    preprocess_kwargs: Dict[str, float] = field(default_factory=dict)

    # Numerical settings
    allow_tf32: bool = True
