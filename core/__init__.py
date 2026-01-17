"""Core modules for DiffusionX.

These modules provide the core functionality for RLHF with diffusion models.
Most require optional dependencies that can be installed as needed.
"""

import warnings

# Import with fallback
try:
    from core.policy import Policy, PolicyBase, MockPolicy
except ImportError as e:
    warnings.warn(f"Could not import Policy: {e}", ImportWarning)
    Policy = None
    PolicyBase = None
    MockPolicy = None

try:
    from core.reference import ReferencePolicy
except ImportError as e:
    warnings.warn(f"Could not import ReferencePolicy: {e}", ImportWarning)
    ReferencePolicy = None

try:
    from core.reward import (
        RewardModel,
        PairwiseJudge,
        AestheticScoreReward,
        CLIPScoreReward,
        HPSv2Reward,
        PickScoreReward,
        ImageRewardModel,
        RewardModelEnsemble,
    )
except ImportError as e:
    warnings.warn(f"Could not import reward models: {e}", ImportWarning)
    RewardModel = None
    PairwiseJudge = None
    AestheticScoreReward = None
    CLIPScoreReward = None
    HPSv2Reward = None
    PickScoreReward = None
    ImageRewardModel = None
    RewardModelEnsemble = None

try:
    from core.sampler import Sampler
except ImportError as e:
    warnings.warn(f"Could not import Sampler: {e}", ImportWarning)
    Sampler = None

# KL utilities don't strictly require torch
from core.kl import KLController, AdaptiveKLController
try:
    from core.kl import compute_kl_divergence
except ImportError:
    compute_kl_divergence = None

try:
    from core.rollout import RolloutBuffer, AsyncRolloutBuffer
except ImportError as e:
    warnings.warn(f"Could not import rollout buffers: {e}", ImportWarning)
    RolloutBuffer = None
    AsyncRolloutBuffer = None

try:
    from core.callbacks import (
        Callback,
        LoggingCallback,
        WandBCallback,
        TensorBoardCallback,
        CheckpointCallback,
        ImageSaveCallback,
        EarlyStopping,
        CallbackList,
    )
except ImportError as e:
    warnings.warn(f"Could not import callbacks: {e}", ImportWarning)
    Callback = None
    LoggingCallback = None
    WandBCallback = None
    TensorBoardCallback = None
    CheckpointCallback = None
    ImageSaveCallback = None
    EarlyStopping = None
    CallbackList = None

try:
    from core.engine import DistributedEngine, AsyncEngine, EngineConfig
except ImportError as e:
    warnings.warn(f"Could not import engines: {e}", ImportWarning)
    DistributedEngine = None
    AsyncEngine = None
    EngineConfig = None

# Build __all__ dynamically
__all__ = ["KLController", "AdaptiveKLController"]

_optional = [
    "Policy", "PolicyBase", "MockPolicy", "ReferencePolicy",
    "RewardModel", "PairwiseJudge", "AestheticScoreReward",
    "CLIPScoreReward", "HPSv2Reward", "PickScoreReward",
    "ImageRewardModel", "RewardModelEnsemble", "Sampler",
    "compute_kl_divergence", "RolloutBuffer", "AsyncRolloutBuffer",
    "Callback", "LoggingCallback", "WandBCallback",
    "TensorBoardCallback", "CheckpointCallback", "ImageSaveCallback",
    "EarlyStopping", "CallbackList", "DistributedEngine",
    "AsyncEngine", "EngineConfig",
]

for name in _optional:
    if globals().get(name) is not None:
        __all__.append(name)