"""Configuration for DSPO algorithm."""

from dataclasses import dataclass
from algorithms.d3po.config import D3POConfig
from registry import register_config


@register_config("dspo")
@dataclass
class DSPOConfig(D3POConfig):
    """DSPO-specific configuration.

    Extends D3POConfig with DSPO temperature and architecture toggle.
    """
    # DSPO temperature controlling strength of preference term
    beta_dpo: float = 5000.0

    # Toggle SDXL-specific loss handling (defaults to heuristic if False)
    sdxl: bool = False

