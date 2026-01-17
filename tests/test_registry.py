"""Tests for algorithm registry."""

import pytest
from unittest.mock import Mock, patch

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
    clear_registry,
    ALGO_REGISTRY,
    CONFIG_REGISTRY,
    REWARD_REGISTRY,
    SAMPLER_REGISTRY
)


class TestRegistry:
    """Test suite for registry system."""

    def setup_method(self):
        """Clear registries before each test."""
        clear_registry()

    def teardown_method(self):
        """Clear registries after each test."""
        clear_registry()

    def test_register_algo(self):
        """Test algorithm registration."""
        @register_algo("test_algo")
        class TestTrainer:
            pass

        assert "test_algo" in ALGO_REGISTRY
        assert ALGO_REGISTRY["test_algo"] == TestTrainer

    def test_register_algo_with_config(self):
        """Test algorithm registration with config class."""
        class TestConfig:
            pass

        @register_algo("test_algo_config")
        class TestTrainer:
            ConfigClass = TestConfig

        assert "test_algo_config" in ALGO_REGISTRY
        assert "test_algo_config" in CONFIG_REGISTRY
        assert CONFIG_REGISTRY["test_algo_config"] == TestConfig

    def test_register_config(self):
        """Test config registration."""
        @register_config("test_config")
        class TestConfig:
            pass

        assert "test_config" in CONFIG_REGISTRY
        assert CONFIG_REGISTRY["test_config"] == TestConfig

    def test_register_reward(self):
        """Test reward model registration."""
        @register_reward("test_reward")
        class TestReward:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        assert "test_reward" in REWARD_REGISTRY
        assert REWARD_REGISTRY["test_reward"] == TestReward

    def test_register_sampler(self):
        """Test sampler registration."""
        @register_sampler("test_sampler")
        class TestSampler:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        assert "test_sampler" in SAMPLER_REGISTRY
        assert SAMPLER_REGISTRY["test_sampler"] == TestSampler

    def test_get_algorithm(self):
        """Test getting algorithm by name."""
        @register_algo("get_test_algo")
        class TestTrainer:
            pass

        trainer_class = get_algorithm("get_test_algo")
        assert trainer_class == TestTrainer

    def test_get_algorithm_not_found(self):
        """Test error when algorithm not found."""
        with pytest.raises(ValueError, match="Algorithm 'nonexistent' not found"):
            get_algorithm("nonexistent")

    def test_get_config_class(self):
        """Test getting config class by name."""
        @register_config("get_test_config")
        class TestConfig:
            pass

        config_class = get_config_class("get_test_config")
        assert config_class == TestConfig

    def test_get_config_class_not_found(self):
        """Test error when config not found."""
        with pytest.raises(ValueError, match="Config 'nonexistent' not found"):
            get_config_class("nonexistent")

    def test_get_reward_model(self):
        """Test getting reward model instance."""
        @register_reward("get_test_reward")
        class TestReward:
            def __init__(self, param1="default"):
                self.param1 = param1

        # Mock components loading
        with patch("registry._ensure_components_loaded"):
            REWARD_REGISTRY["get_test_reward"] = TestReward
            reward = get_reward_model("get_test_reward", param1="custom")

        assert isinstance(reward, TestReward)
        assert reward.param1 == "custom"

    def test_get_reward_model_not_found(self):
        """Test error when reward model not found."""
        with pytest.raises(ValueError, match="Reward model 'nonexistent' not found"):
            get_reward_model("nonexistent")

    def test_get_sampler(self):
        """Test getting sampler instance."""
        @register_sampler("get_test_sampler")
        class TestSampler:
            def __init__(self, param1="default"):
                self.param1 = param1

        # Mock components loading
        with patch("registry._ensure_components_loaded"):
            SAMPLER_REGISTRY["get_test_sampler"] = TestSampler
            sampler = get_sampler("get_test_sampler", param1="custom")

        assert isinstance(sampler, TestSampler)
        assert sampler.param1 == "custom"

    def test_list_algorithms(self):
        """Test listing algorithms."""
        @register_algo("algo1")
        class Trainer1:
            pass

        @register_algo("algo2")
        class Trainer2:
            pass

        algos = list_algorithms()
        assert "algo1" in algos
        assert "algo2" in algos

    def test_list_configs(self):
        """Test listing configs."""
        @register_config("config1")
        class Config1:
            pass

        @register_config("config2")
        class Config2:
            pass

        configs = list_configs()
        assert "config1" in configs
        assert "config2" in configs

    def test_list_reward_models(self):
        """Test listing reward models."""
        # Mock components to avoid actual imports
        with patch("registry._ensure_components_loaded"):
            REWARD_REGISTRY["reward1"] = Mock
            REWARD_REGISTRY["reward2"] = Mock

            rewards = list_reward_models()

        assert "reward1" in rewards
        assert "reward2" in rewards

    def test_list_samplers(self):
        """Test listing samplers."""
        # Mock components to avoid actual imports
        with patch("registry._ensure_components_loaded"):
            SAMPLER_REGISTRY["sampler1"] = Mock
            SAMPLER_REGISTRY["sampler2"] = Mock

            samplers = list_samplers()

        assert "sampler1" in samplers
        assert "sampler2" in samplers

    def test_clear_registry(self):
        """Test clearing all registries."""
        # Add some items
        @register_algo("temp_algo")
        class TempTrainer:
            pass

        @register_config("temp_config")
        class TempConfig:
            pass

        REWARD_REGISTRY["temp_reward"] = Mock
        SAMPLER_REGISTRY["temp_sampler"] = Mock

        # Clear
        clear_registry()

        assert len(ALGO_REGISTRY) == 0
        assert len(CONFIG_REGISTRY) == 0
        assert len(REWARD_REGISTRY) == 0
        assert len(SAMPLER_REGISTRY) == 0

    def test_lazy_loading_components(self):
        """Test lazy loading of core components."""
        # Test that components aren't loaded initially
        import registry
        assert not registry._components_registered

        # Mock the import to avoid actual loading
        with patch("registry._ensure_components_loaded") as mock_load:
            list_reward_models()
            mock_load.assert_called_once()

    def test_lazy_loading_algorithms(self):
        """Test lazy loading of algorithms."""
        # Mock the import to avoid actual loading
        with patch("registry._ensure_algorithms_loaded") as mock_load:
            list_algorithms()
            mock_load.assert_called_once()

    def test_multiple_registrations(self):
        """Test that multiple registrations override."""
        @register_algo("multi_test")
        class FirstTrainer:
            pass

        @register_algo("multi_test")
        class SecondTrainer:
            pass

        assert ALGO_REGISTRY["multi_test"] == SecondTrainer

    def test_decorator_preserves_class(self):
        """Test that decorators preserve the original class."""
        @register_algo("preserve_test")
        class PreserveTrainer:
            test_attr = "test"

        assert PreserveTrainer.test_attr == "test"
        assert PreserveTrainer.__name__ == "PreserveTrainer"