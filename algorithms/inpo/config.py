"""Configuration for InPO algorithm (weighting calibration version)."""

from dataclasses import dataclass
from algorithms.d3po.config import D3POConfig
from registry import register_config


@register_config("inpo")
@dataclass
class InPOConfig(D3POConfig):
    """InPO-specific configuration.

    Reparametrized DDIM preference optimization with logistic loss on per-pair
    MSE differences. Uses identical timestep per pair and epsilon targets from
    forward noising. SDXL conditioning supported via core.policy.
    """

    # DPO beta parameter specific to InPO (align with reference CLI)
    beta_dpo: float = 2000.0

    # Legacy knobs (not used in current trainer, kept for compatibility)
    k_steps: int = 1
    use_inversion_weights: bool = False
    inv_weight_min: float = 0.5
    inv_weight_max: float = 1.5
