"""Algorithm implementations for DiffusionX."""

from algorithms.base import BaseConfig, BaseTrainer

# Import algorithm trainers to register them
try:
    from algorithms.ddpo.trainer import DDPOTrainer
    from algorithms.d3po.trainer import D3POTrainer
except ImportError:
    pass  # Algorithms will be registered when imported

__all__ = [
    "BaseConfig",
    "BaseTrainer",
]