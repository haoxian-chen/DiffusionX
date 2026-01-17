"""Algorithm registry for dynamic instantiation without circular imports."""

from typing import Dict, Type, Any, Optional, Callable


# Global registries
ALGO_REGISTRY: Dict[str, Type] = {}
CONFIG_REGISTRY: Dict[str, Type] = {}
REWARD_REGISTRY: Dict[str, Type] = {}
SAMPLER_REGISTRY: Dict[str, Type] = {}

# Lazy loading flags
_components_registered = False


def register_algo(name: str) -> Callable:
    """Decorator to register an algorithm trainer.

    Args:
        name: Algorithm name

    Returns:
        Decorator function
    """
    def wrapper(cls: Type):
        ALGO_REGISTRY[name] = cls
        # Also register config if it has one
        if hasattr(cls, "ConfigClass"):
            CONFIG_REGISTRY[name] = cls.ConfigClass
        return cls

    return wrapper


def register_config(name: str) -> Callable:
    """Decorator to register a config class.

    Args:
        name: Config name

    Returns:
        Decorator function
    """
    def wrapper(cls: Type):
        CONFIG_REGISTRY[name] = cls
        return cls

    return wrapper


def register_reward(name: str) -> Callable:
    """Decorator to register a reward model.

    Args:
        name: Reward model name

    Returns:
        Decorator function
    """
    def wrapper(cls: Type):
        REWARD_REGISTRY[name] = cls
        return cls

    return wrapper


def register_sampler(name: str) -> Callable:
    """Decorator to register a sampler.

    Args:
        name: Sampler name

    Returns:
        Decorator function
    """
    def wrapper(cls: Type):
        SAMPLER_REGISTRY[name] = cls
        return cls

    return wrapper


def get_algorithm(name: str) -> Type:
    """Get algorithm trainer class by name.

    Args:
        name: Algorithm name

    Returns:
        Trainer class

    Raises:
        ValueError: If algorithm not found
    """
    # Ensure algorithms are loaded
    _ensure_algorithms_loaded()

    if name not in ALGO_REGISTRY:
        available = list(ALGO_REGISTRY.keys())
        raise ValueError(
            f"Algorithm '{name}' not found. Available algorithms: {available}"
        )
    return ALGO_REGISTRY[name]


def get_config_class(name: str) -> Type:
    """Get config class by name.

    Args:
        name: Config name

    Returns:
        Config class

    Raises:
        ValueError: If config not found
    """
    # Ensure algorithms are loaded (configs come with them)
    _ensure_algorithms_loaded()

    if name not in CONFIG_REGISTRY:
        available = list(CONFIG_REGISTRY.keys())
        raise ValueError(f"Config '{name}' not found. Available configs: {available}")
    return CONFIG_REGISTRY[name]


def get_reward_model(name: str, **kwargs):
    """Get reward model instance by name.

    Args:
        name: Reward model name
        **kwargs: Keyword arguments for model initialization

    Returns:
        Reward model instance

    Raises:
        ValueError: If reward model not found
    """
    # Ensure components are loaded
    _ensure_components_loaded()

    if name not in REWARD_REGISTRY:
        available = list(REWARD_REGISTRY.keys())
        raise ValueError(
            f"Reward model '{name}' not found. Available models: {available}"
        )
    return REWARD_REGISTRY[name](**kwargs)


def get_sampler(name: str, **kwargs):
    """Get sampler instance by name.

    Args:
        name: Sampler name
        **kwargs: Keyword arguments for sampler initialization

    Returns:
        Sampler instance

    Raises:
        ValueError: If sampler not found
    """
    # Ensure components are loaded
    _ensure_components_loaded()

    if name not in SAMPLER_REGISTRY:
        available = list(SAMPLER_REGISTRY.keys())
        raise ValueError(
            f"Sampler '{name}' not found. Available samplers: {available}"
        )
    return SAMPLER_REGISTRY[name](**kwargs)


def list_algorithms() -> list:
    """List all registered algorithms.

    Returns:
        List of algorithm names
    """
    _ensure_algorithms_loaded()
    return list(ALGO_REGISTRY.keys())


def list_configs() -> list:
    """List all registered configs.

    Returns:
        List of config names
    """
    _ensure_algorithms_loaded()
    return list(CONFIG_REGISTRY.keys())


def list_reward_models() -> list:
    """List all registered reward models.

    Returns:
        List of reward model names
    """
    _ensure_components_loaded()
    return list(REWARD_REGISTRY.keys())


def list_samplers() -> list:
    """List all registered samplers.

    Returns:
        List of sampler names
    """
    _ensure_components_loaded()
    return list(SAMPLER_REGISTRY.keys())


def _ensure_components_loaded():
    """Lazy load core components to avoid circular imports."""
    global _components_registered

    if not _components_registered:
        try:
            # Import and register reward models
            from core.reward import (
                AestheticScoreReward,
                CLIPScoreReward,
                HPSv2Reward,
                PickScoreReward,
                ImageRewardModel,
                HumanPairwiseJudge,
                RewardModelEnsemble,
                RealCLIPScoreReward,
                RealAestheticScoreReward,
                RealBLIPCaptionReward,
            )

            register_reward("aesthetic")(AestheticScoreReward)
            register_reward("clip")(CLIPScoreReward)
            register_reward("aesthetic_real")(RealAestheticScoreReward)
            register_reward("clip_real")(RealCLIPScoreReward)
            register_reward("blip")(RealBLIPCaptionReward)
            register_reward("hpsv2")(HPSv2Reward)
            register_reward("pickscore")(PickScoreReward)
            register_reward("imagereward")(ImageRewardModel)
            register_reward("human_judge")(HumanPairwiseJudge)
            register_reward("ensemble")(RewardModelEnsemble)

            # Import and register samplers
            from core.sampler import Sampler

            # Register different scheduler types as separate samplers
            schedulers = ["ddim", "euler", "pndm", "dpmsolver", "lms", "heun"]
            for scheduler_type in schedulers:
                # Create a factory function for each scheduler type
                def create_sampler(sched_type=scheduler_type):
                    return lambda **kwargs: Sampler(scheduler_type=sched_type, **kwargs)

                register_sampler(scheduler_type)(create_sampler())

            _components_registered = True

        except ImportError as e:
            print(f"Warning: Could not load core components: {e}")


def _ensure_algorithms_loaded():
    """Lazy load algorithm implementations."""
    # Try to import algorithm modules which will trigger registration
    try:
        # Import algorithms - they self-register using decorators
        import algorithms.ddpo.trainer
        import algorithms.d3po.trainer
        import algorithms.sdpo.trainer
        import algorithms.dpok.trainer
        import algorithms.hero.trainer
        import algorithms.seiko.trainer
        import algorithms.largescale.trainer
        import algorithms.refl.trainer
        import algorithms.raft.trainer
        import algorithms.draft.trainer
        import algorithms.alignprop.trainer
        import algorithms.sharpening.trainer
        import algorithms.prdp.trainer
        import algorithms.comat.trainer
        import algorithms.overoptimization.trainer
        import algorithms.drs.trainer
        import algorithms.dspo.trainer
        import algorithms.npo.trainer
        import algorithms.inpo.trainer
        import algorithms.capo.trainer
        import algorithms.dfusion.trainer
        import algorithms.smpo.trainer
        # Add more algorithm imports as they are created
    except ImportError as e:
        # Algorithms might not be available yet
        pass


def clear_registry():
    """Clear all registries (mainly for testing)."""
    global _components_registered
    ALGO_REGISTRY.clear()
    CONFIG_REGISTRY.clear()
    REWARD_REGISTRY.clear()
    SAMPLER_REGISTRY.clear()
    _components_registered = False
