"""DiffusionX: Unified RLHF package for diffusion models.

This package provides implementations of 25+ RLHF algorithms for diffusion models.
Most functionality requires optional dependencies which can be installed as needed.
"""

__version__ = "0.1.0"

import warnings
import sys

# Import-safe registry functions (always available - no dependencies)
try:
    # Use absolute import for registry
    from registry import (
        register_algo,
        register_config,
        register_reward,
        register_sampler,
        get_algorithm,
        get_config_class,
        get_reward_model,
        get_sampler,
        list_algorithms,
        list_configs,
        list_reward_models,
        list_samplers,
    )
except ImportError:
    # Try relative import as fallback
    try:
        from .registry import (
            register_algo,
            register_config,
            register_reward,
            register_sampler,
            get_algorithm,
            get_config_class,
            get_reward_model,
            get_sampler,
            list_algorithms,
            list_configs,
            list_reward_models,
            list_samplers,
        )
    except ImportError as e:
        # Registry should always be available
        warnings.warn(f"Could not import registry: {e}", ImportWarning)
        register_algo = None
        register_config = None
        register_reward = None
        register_sampler = None
        get_algorithm = None
        get_config_class = None
        get_reward_model = None
        get_sampler = None
        list_algorithms = None
        list_configs = None
        list_reward_models = None
        list_samplers = None

# Base classes - now truly optional!
_base_imported = False
BaseConfig = None
BaseTrainer = None

def _import_base_classes():
    """Lazy import base classes only when needed."""
    global BaseConfig, BaseTrainer, _base_imported
    if not _base_imported:
        try:
            from .algorithms.base import BaseConfig as _BaseConfig, BaseTrainer as _BaseTrainer
            BaseConfig = _BaseConfig
            BaseTrainer = _BaseTrainer
            _base_imported = True
        except ImportError as e:
            warnings.warn(f"Could not import base classes: {e}", ImportWarning)
    return BaseConfig, BaseTrainer

# Create lazy loading wrappers for base classes
class _LazyBaseConfig:
    def __new__(cls):
        config_cls, _ = _import_base_classes()
        if config_cls is None:
            raise ImportError("BaseConfig requires dependencies. Install with: pip install diffusionx[core]")
        return config_cls()

    def __init_subclass__(cls, **kwargs):
        # Handle subclassing
        config_cls, _ = _import_base_classes()
        if config_cls is None:
            raise ImportError("BaseConfig requires dependencies. Install with: pip install diffusionx[core]")
        return type.__init_subclass__(config_cls, **kwargs)

class _LazyBaseTrainer:
    def __new__(cls, *args, **kwargs):
        _, trainer_cls = _import_base_classes()
        if trainer_cls is None:
            raise ImportError("BaseTrainer requires dependencies. Install with: pip install diffusionx[core]")
        return trainer_cls(*args, **kwargs)

    def __init_subclass__(cls, **kwargs):
        # Handle subclassing
        _, trainer_cls = _import_base_classes()
        if trainer_cls is None:
            raise ImportError("BaseTrainer requires dependencies. Install with: pip install diffusionx[core]")
        return type.__init_subclass__(trainer_cls, **kwargs)

# Use lazy wrappers by default
BaseConfig = _LazyBaseConfig
BaseTrainer = _LazyBaseTrainer

# Core modules - all optional with lazy loading
_modules_cache = {}

def _lazy_import(module_name, names):
    """Lazy import helper for optional modules."""
    if module_name not in _modules_cache:
        try:
            if module_name == "core.policy":
                from .core.policy import Policy, PolicyBase, MockPolicy
                _modules_cache[module_name] = {
                    "Policy": Policy,
                    "PolicyBase": PolicyBase,
                    "MockPolicy": MockPolicy
                }
            elif module_name == "core.reference":
                from .core.reference import ReferencePolicy
                _modules_cache[module_name] = {"ReferencePolicy": ReferencePolicy}
            elif module_name == "core.reward":
                from .core.reward import (
                    RewardModel, PairwiseJudge, SimpleStatisticalReward,
                    AestheticScoreReward, CLIPScoreReward, HPSv2Reward,
                    PickScoreReward, ImageRewardModel, RewardModelEnsemble
                )
                _modules_cache[module_name] = {
                    "RewardModel": RewardModel,
                    "PairwiseJudge": PairwiseJudge,
                    "SimpleStatisticalReward": SimpleStatisticalReward,
                    "AestheticScoreReward": AestheticScoreReward,
                    "CLIPScoreReward": CLIPScoreReward,
                    "HPSv2Reward": HPSv2Reward,
                    "PickScoreReward": PickScoreReward,
                    "ImageRewardModel": ImageRewardModel,
                    "RewardModelEnsemble": RewardModelEnsemble
                }
            elif module_name == "core.sampler":
                from .core.sampler import Sampler
                _modules_cache[module_name] = {"Sampler": Sampler}
            elif module_name == "core.kl":
                from .core.kl import KLController, AdaptiveKLController, compute_kl_divergence
                _modules_cache[module_name] = {
                    "KLController": KLController,
                    "AdaptiveKLController": AdaptiveKLController,
                    "compute_kl_divergence": compute_kl_divergence
                }
            elif module_name == "core.rollout":
                from .core.rollout import RolloutBuffer, AsyncRolloutBuffer
                _modules_cache[module_name] = {
                    "RolloutBuffer": RolloutBuffer,
                    "AsyncRolloutBuffer": AsyncRolloutBuffer
                }
            elif module_name == "core.callbacks":
                from .core.callbacks import (
                    Callback, LoggingCallback, WandBCallback,
                    TensorBoardCallback, CheckpointCallback,
                    ImageSaveCallback, EarlyStopping, CallbackList
                )
                _modules_cache[module_name] = {
                    "Callback": Callback,
                    "LoggingCallback": LoggingCallback,
                    "WandBCallback": WandBCallback,
                    "TensorBoardCallback": TensorBoardCallback,
                    "CheckpointCallback": CheckpointCallback,
                    "ImageSaveCallback": ImageSaveCallback,
                    "EarlyStopping": EarlyStopping,
                    "CallbackList": CallbackList
                }
            elif module_name == "data.prompts":
                from .data.prompts import (
                    PromptDataset, CategoryPromptDataset,
                    create_prompt_function, StreamingPromptDataset
                )
                _modules_cache[module_name] = {
                    "PromptDataset": PromptDataset,
                    "CategoryPromptDataset": CategoryPromptDataset,
                    "create_prompt_function": create_prompt_function,
                    "StreamingPromptDataset": StreamingPromptDataset
                }
            elif module_name == "data.preferences":
                from .data.preferences import (
                    PreferenceDataset, SyntheticPreferenceDataset,
                    MultiRewardPreferenceDataset, PairwisePreferenceSampler
                )
                _modules_cache[module_name] = {
                    "PreferenceDataset": PreferenceDataset,
                    "SyntheticPreferenceDataset": SyntheticPreferenceDataset,
                    "MultiRewardPreferenceDataset": MultiRewardPreferenceDataset,
                    "PairwisePreferenceSampler": PairwisePreferenceSampler
                }
        except ImportError as e:
            warnings.warn(f"Could not import {module_name}: {e}", ImportWarning)
            _modules_cache[module_name] = {name: None for name in names}

    return _modules_cache.get(module_name, {})

# Set up lazy attribute access
def __getattr__(name):
    """Lazy loading for optional components."""
    # Map names to their modules
    module_map = {
        "Policy": ("core.policy", ["Policy", "PolicyBase", "MockPolicy"]),
        "PolicyBase": ("core.policy", ["Policy", "PolicyBase", "MockPolicy"]),
        "MockPolicy": ("core.policy", ["Policy", "PolicyBase", "MockPolicy"]),
        "ReferencePolicy": ("core.reference", ["ReferencePolicy"]),
        "RewardModel": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                       "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                       "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "PairwiseJudge": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                          "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                          "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "SimpleStatisticalReward": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                                    "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                                    "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "AestheticScoreReward": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                                 "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                                 "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "CLIPScoreReward": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                            "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                            "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "HPSv2Reward": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                        "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                        "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "PickScoreReward": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                            "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                            "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "ImageRewardModel": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                             "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                             "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "RewardModelEnsemble": ("core.reward", ["RewardModel", "PairwiseJudge", "SimpleStatisticalReward",
                                                "AestheticScoreReward", "CLIPScoreReward", "HPSv2Reward",
                                                "PickScoreReward", "ImageRewardModel", "RewardModelEnsemble"]),
        "Sampler": ("core.sampler", ["Sampler"]),
        "KLController": ("core.kl", ["KLController", "AdaptiveKLController", "compute_kl_divergence"]),
        "AdaptiveKLController": ("core.kl", ["KLController", "AdaptiveKLController", "compute_kl_divergence"]),
        "compute_kl_divergence": ("core.kl", ["KLController", "AdaptiveKLController", "compute_kl_divergence"]),
        "RolloutBuffer": ("core.rollout", ["RolloutBuffer", "AsyncRolloutBuffer"]),
        "AsyncRolloutBuffer": ("core.rollout", ["RolloutBuffer", "AsyncRolloutBuffer"]),
        "Callback": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                        "TensorBoardCallback", "CheckpointCallback",
                                        "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "LoggingCallback": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                               "TensorBoardCallback", "CheckpointCallback",
                                               "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "WandBCallback": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                             "TensorBoardCallback", "CheckpointCallback",
                                             "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "TensorBoardCallback": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                                   "TensorBoardCallback", "CheckpointCallback",
                                                   "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "CheckpointCallback": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                                  "TensorBoardCallback", "CheckpointCallback",
                                                  "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "ImageSaveCallback": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                                 "TensorBoardCallback", "CheckpointCallback",
                                                 "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "EarlyStopping": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                             "TensorBoardCallback", "CheckpointCallback",
                                             "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "CallbackList": ("core.callbacks", ["Callback", "LoggingCallback", "WandBCallback",
                                            "TensorBoardCallback", "CheckpointCallback",
                                            "ImageSaveCallback", "EarlyStopping", "CallbackList"]),
        "PromptDataset": ("data.prompts", ["PromptDataset", "CategoryPromptDataset",
                                           "create_prompt_function", "StreamingPromptDataset"]),
        "CategoryPromptDataset": ("data.prompts", ["PromptDataset", "CategoryPromptDataset",
                                                   "create_prompt_function", "StreamingPromptDataset"]),
        "create_prompt_function": ("data.prompts", ["PromptDataset", "CategoryPromptDataset",
                                                    "create_prompt_function", "StreamingPromptDataset"]),
        "StreamingPromptDataset": ("data.prompts", ["PromptDataset", "CategoryPromptDataset",
                                                    "create_prompt_function", "StreamingPromptDataset"]),
        "PreferenceDataset": ("data.preferences", ["PreferenceDataset", "SyntheticPreferenceDataset",
                                                   "MultiRewardPreferenceDataset", "PairwisePreferenceSampler"]),
        "SyntheticPreferenceDataset": ("data.preferences", ["PreferenceDataset", "SyntheticPreferenceDataset",
                                                            "MultiRewardPreferenceDataset", "PairwisePreferenceSampler"]),
        "MultiRewardPreferenceDataset": ("data.preferences", ["PreferenceDataset", "SyntheticPreferenceDataset",
                                                              "MultiRewardPreferenceDataset", "PairwisePreferenceSampler"]),
        "PairwisePreferenceSampler": ("data.preferences", ["PreferenceDataset", "SyntheticPreferenceDataset",
                                                           "MultiRewardPreferenceDataset", "PairwisePreferenceSampler"]),
    }

    if name in module_map:
        module_name, all_names = module_map[name]
        module = _lazy_import(module_name, all_names)
        return module.get(name)

    # Handle BaseConfig and BaseTrainer specially
    if name == "BaseConfig":
        config_cls, _ = _import_base_classes()
        return config_cls or _LazyBaseConfig
    elif name == "BaseTrainer":
        _, trainer_cls = _import_base_classes()
        return trainer_cls or _LazyBaseTrainer

    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

# Build __all__ with only what's guaranteed to be available
__all__ = [
    "__version__",
    "check_dependencies",
]

# Add registry functions if available
if register_algo is not None:
    __all__.extend([
        "register_algo",
        "register_config",
        "register_reward",
        "register_sampler",
        "get_algorithm",
        "get_config_class",
        "get_reward_model",
        "get_sampler",
        "list_algorithms",
        "list_configs",
        "list_reward_models",
        "list_samplers",
    ])

# Add base classes (will be lazy loaded)
__all__.extend(["BaseConfig", "BaseTrainer"])

def check_dependencies():
    """Check and report on available dependencies."""
    deps = {
        "numpy": False,
        "torch": False,
        "diffusers": False,
        "transformers": False,
        "peft": False,
        "scipy": False,
        "PIL": False,
    }

    for dep in deps:
        try:
            if dep == "PIL":
                __import__("PIL")
            else:
                __import__(dep)
            deps[dep] = True
        except ImportError:
            pass

    print("DiffusionX Dependency Status:")
    print("-" * 30)

    # Core dependencies (truly optional now!)
    core_deps = ["numpy"]
    print("Core (minimal):")
    for dep in core_deps:
        status = "✓ Installed" if deps.get(dep, False) else "✗ Not installed"
        print(f"  {dep:15} {status}")

    # ML framework dependencies
    print("\nML Framework (for training):")
    ml_deps = ["torch", "diffusers", "transformers", "peft"]
    for dep in ml_deps:
        status = "✓ Installed" if deps.get(dep, False) else "✗ Not installed"
        print(f"  {dep:15} {status}")

    # Optional dependencies
    print("\nOptional:")
    optional_deps = ["scipy", "PIL"]
    for dep in optional_deps:
        status = "✓ Installed" if deps.get(dep, False) else "✗ Not installed"
        req_note = " (previously required, now optional)" if dep == "scipy" else ""
        print(f"  {dep:15} {status}{req_note}")

    if not all(deps.get(d, False) for d in ml_deps):
        print("\nTo install ML dependencies for training:")
        print("pip install diffusionx[ml]")
        print("or")
        print("pip install torch diffusers transformers peft")

    return deps