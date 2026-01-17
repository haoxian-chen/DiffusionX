"""Configuration for DFusion algorithm (weighting version)."""

from dataclasses import dataclass
from algorithms.d3po.config import D3POConfig
from registry import register_config


@register_config("dfusion")
@dataclass
class DFusionConfig(D3POConfig):
    """DFusion-specific config for consistency-weighted DPO.

    This approximates D-Fusion's visually consistent sample construction by
    reweighting per-step losses using a consistency proxy between preferred
    and rejected trajectories.
    """

    # Weighting based on per-step latent/posterior proximity
    use_posterior_means: bool = True  # use posterior means if available, else latents
    per_step_normalize: bool = True   # normalize distances per step across batch
    consistency_power: float = 1.0    # exponent on consistency weights
    weight_min: float = 0.1           # floor for weights
    weight_max: float = 1.0           # cap for weights

