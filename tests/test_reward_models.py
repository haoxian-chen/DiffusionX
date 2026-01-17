"""Tests for reward models."""

import pytest
import torch
import numpy as np
from PIL import Image

from core.reward import (
    CLIPScoreReward,
    AestheticScoreReward,
    HPSv2Reward,
    PickScoreReward,
    ImageRewardModel,
    HumanPairwiseJudge,
    RewardModelEnsemble
)


class TestRewardModels:
    """Test suite for reward models."""

    @pytest.fixture
    def sample_images(self):
        """Create sample images for testing."""
        # Create random RGB images
        batch_size = 4
        images = torch.rand(batch_size, 3, 256, 256)
        return images

    @pytest.fixture
    def sample_prompts(self):
        """Create sample prompts for testing."""
        return [
            "A beautiful sunset over the ocean",
            "A cute cat playing with a ball",
            "An abstract painting with vibrant colors",
            "A futuristic city with flying cars"
        ]

    @pytest.fixture
    def sample_pil_images(self):
        """Create sample PIL images for testing."""
        images = []
        for _ in range(4):
            img_array = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
            images.append(Image.fromarray(img_array))
        return images

    def test_clip_score_reward(self, sample_images, sample_prompts):
        """Test CLIP score reward model."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPScoreReward(device=device)

        # Test with tensor images
        scores = model(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)
        assert all(0 <= s <= 100 for s in scores)

    def test_clip_score_reward_pil(self, sample_pil_images, sample_prompts):
        """Test CLIP score with PIL images."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPScoreReward(device=device)

        # Test with PIL images
        scores = model(sample_pil_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)

    def test_aesthetic_score_reward(self, sample_images, sample_prompts):
        """Test aesthetic score reward model."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AestheticScoreReward(device=device)

        scores = model(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)
        assert all(0 <= s <= 10 for s in scores)  # Aesthetic scores are 0-10

    def test_hpsv2_reward(self, sample_images, sample_prompts):
        """Test HPSv2 reward model."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = HPSv2Reward(device=device)

        scores = model(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)
        assert all(0 <= s <= 100 for s in scores)

    def test_pickscore_reward(self, sample_images, sample_prompts):
        """Test PickScore reward model."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = PickScoreReward(device=device)

        scores = model(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)

    def test_imagereward_model(self, sample_images, sample_prompts):
        """Test ImageReward model."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ImageRewardModel(device=device)

        scores = model(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)

    def test_human_pairwise_judge(self, sample_images, sample_prompts):
        """Test human pairwise judge."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        judge = HumanPairwiseJudge()

        # Create two sets of images
        images_a = sample_images
        images_b = torch.rand_like(sample_images)

        preferences = judge.compare(images_a, images_b, sample_prompts)

        assert len(preferences) == len(sample_prompts)
        assert all(p in [0, 1] for p in preferences)

    def test_reward_model_ensemble(self, sample_images, sample_prompts):
        """Test reward model ensemble."""
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Create ensemble with specific models
        ensemble = RewardModelEnsemble(
            model_names=["clip", "aesthetic"],
            weights=[0.6, 0.4],
            device=device
        )

        scores = ensemble(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)

    def test_ensemble_default_models(self, sample_images, sample_prompts):
        """Test ensemble with default models."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ensemble = RewardModelEnsemble(device=device)

        scores = ensemble(sample_images, sample_prompts)

        assert len(scores) == len(sample_prompts)
        assert all(isinstance(s, float) for s in scores)

    def test_reward_consistency(self, sample_images, sample_prompts):
        """Test that reward models produce consistent outputs."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPScoreReward(device=device)

        # Run twice on same inputs
        scores1 = model(sample_images, sample_prompts)
        scores2 = model(sample_images, sample_prompts)

        # Should be identical (no randomness in inference)
        assert scores1 == scores2

    def test_batch_size_handling(self, sample_prompts):
        """Test different batch sizes."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPScoreReward(device=device)

        # Test with different batch sizes
        for batch_size in [1, 2, 8]:
            images = torch.rand(batch_size, 3, 256, 256)
            prompts = sample_prompts[:batch_size]

            scores = model(images, prompts)

            assert len(scores) == batch_size

    @pytest.mark.parametrize("model_class", [
        CLIPScoreReward,
        AestheticScoreReward,
        HPSv2Reward,
        PickScoreReward,
        ImageRewardModel
    ])
    def test_model_initialization(self, model_class):
        """Test that all models can be initialized."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model_class(device=device)
        assert model is not None
        assert model.device == device