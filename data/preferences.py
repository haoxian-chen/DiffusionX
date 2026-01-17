"""Preference datasets for pairwise comparison methods."""

import json
import random
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class PreferenceDataset(Dataset):
    """Dataset for pairwise preferences."""

    def __init__(
        self,
        data_path: Optional[str] = None,
        preferences: Optional[List[Dict]] = None,
        image_dir: Optional[str] = None,
    ):
        """Initialize preference dataset.

        Args:
            data_path: Path to preference data file
            preferences: List of preference dictionaries
            image_dir: Directory containing images
        """
        self.preferences = preferences or []
        self.image_dir = Path(image_dir) if image_dir else None

        if data_path is not None:
            self._load_from_file(data_path)

    def _load_from_file(self, data_path: str):
        """Load preferences from file.

        Args:
            data_path: Path to data file
        """
        with open(data_path, "r") as f:
            if data_path.endswith(".jsonl"):
                self.preferences = [json.loads(line) for line in f]
            else:
                self.preferences = json.load(f)

    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.preferences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get preference pair by index.

        Returns dictionary with:
            - prompt: Text prompt
            - image_a: First image (path or tensor)
            - image_b: Second image (path or tensor)
            - preference: 1 if A preferred, 0 if B preferred
            - metadata: Optional additional metadata
        """
        item = self.preferences[idx]

        result = {
            "prompt": item["prompt"],
            "preference": item["preference"],
        }

        # Load images if paths are provided
        if "image_a_path" in item and self.image_dir:
            image_a_path = self.image_dir / item["image_a_path"]
            result["image_a"] = self._load_image(image_a_path)
        elif "image_a" in item:
            result["image_a"] = item["image_a"]

        if "image_b_path" in item and self.image_dir:
            image_b_path = self.image_dir / item["image_b_path"]
            result["image_b"] = self._load_image(image_b_path)
        elif "image_b" in item:
            result["image_b"] = item["image_b"]

        # Include any additional metadata
        if "metadata" in item:
            result["metadata"] = item["metadata"]

        return result

    def _load_image(self, path: Path) -> torch.Tensor:
        """Load image from path.

        Args:
            path: Path to image

        Returns:
            Image tensor
        """
        image = Image.open(path).convert("RGB")
        image = np.array(image)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image


class SyntheticPreferenceDataset(Dataset):
    """Synthetic preference dataset generated from reward models."""

    def __init__(
        self,
        prompts: List[str],
        policy,
        reward_model,
        num_samples_per_prompt: int = 2,
        preference_threshold: float = 0.0,
    ):
        """Initialize synthetic preference dataset.

        Args:
            prompts: List of prompts
            policy: Policy for generating images
            reward_model: Model for scoring images
            num_samples_per_prompt: Number of samples per prompt
            preference_threshold: Minimum reward difference for preference
        """
        self.prompts = prompts
        self.policy = policy
        self.reward_model = reward_model
        self.num_samples_per_prompt = num_samples_per_prompt
        self.preference_threshold = preference_threshold

        self.preferences = []
        self._generate_preferences()

    def _generate_preferences(self):
        """Generate synthetic preferences."""
        for prompt in self.prompts:
            # Generate multiple samples
            images = []
            rewards = []

            with torch.no_grad():
                for _ in range(self.num_samples_per_prompt):
                    image, _ = self.policy.generate(
                        prompts=[prompt],
                        return_traces=False,
                    )
                    images.append(image)

                    reward = self.reward_model(image, [prompt])[0]
                    rewards.append(reward)

            # Create pairwise comparisons
            for i in range(len(images)):
                for j in range(i + 1, len(images)):
                    if abs(rewards[i] - rewards[j]) > self.preference_threshold:
                        preference = 1 if rewards[i] > rewards[j] else 0
                        self.preferences.append({
                            "prompt": prompt,
                            "image_a": images[i],
                            "image_b": images[j],
                            "preference": preference,
                            "reward_a": rewards[i],
                            "reward_b": rewards[j],
                        })

    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.preferences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get preference pair by index."""
        return self.preferences[idx]


class MultiRewardPreferenceDataset(PreferenceDataset):
    """Dataset with multi-dimensional reward preferences."""

    def __init__(
        self,
        data_path: Optional[str] = None,
        reward_dimensions: Optional[List[str]] = None,
    ):
        """Initialize multi-reward preference dataset.

        Args:
            data_path: Path to data file
            reward_dimensions: Names of reward dimensions
        """
        super().__init__(data_path)
        self.reward_dimensions = reward_dimensions or ["quality", "alignment", "safety"]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get multi-reward preference data.

        Returns dictionary with:
            - prompt: Text prompt
            - image_a: First image
            - image_b: Second image
            - preferences: Dictionary of preferences per dimension
            - rewards_a: Dictionary of rewards for image A
            - rewards_b: Dictionary of rewards for image B
        """
        item = super().__getitem__(idx)

        # Add multi-dimensional preferences if available
        if "preferences_multi" in self.preferences[idx]:
            item["preferences"] = self.preferences[idx]["preferences_multi"]
        else:
            # Use single preference for all dimensions
            item["preferences"] = {
                dim: item["preference"] for dim in self.reward_dimensions
            }

        # Add reward scores if available
        if "rewards_a" in self.preferences[idx]:
            item["rewards_a"] = self.preferences[idx]["rewards_a"]
        if "rewards_b" in self.preferences[idx]:
            item["rewards_b"] = self.preferences[idx]["rewards_b"]

        return item


class PairwisePreferenceSampler:
    """Sampler for creating balanced preference pairs."""

    def __init__(
        self,
        dataset: PreferenceDataset,
        balance_preferences: bool = True,
        augment_swaps: bool = True,
    ):
        """Initialize preference sampler.

        Args:
            dataset: Preference dataset
            balance_preferences: Whether to balance 0/1 preferences
            augment_swaps: Whether to augment by swapping A/B
        """
        self.dataset = dataset
        self.balance_preferences = balance_preferences
        self.augment_swaps = augment_swaps

        # Separate by preference
        self.prefer_a_indices = []
        self.prefer_b_indices = []

        for i in range(len(dataset)):
            if dataset[i]["preference"] == 1:
                self.prefer_a_indices.append(i)
            else:
                self.prefer_b_indices.append(i)

    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """Sample a balanced batch.

        Args:
            batch_size: Size of batch

        Returns:
            List of preference pairs
        """
        batch = []

        if self.balance_preferences:
            # Sample equal numbers of each preference
            n_prefer_a = batch_size // 2
            n_prefer_b = batch_size - n_prefer_a

            # Sample indices
            indices_a = random.sample(
                self.prefer_a_indices,
                min(n_prefer_a, len(self.prefer_a_indices))
            )
            indices_b = random.sample(
                self.prefer_b_indices,
                min(n_prefer_b, len(self.prefer_b_indices))
            )

            indices = indices_a + indices_b
        else:
            # Random sampling
            indices = random.sample(range(len(self.dataset)), batch_size)

        # Get items
        for idx in indices:
            item = self.dataset[idx]

            # Optionally augment by swapping
            if self.augment_swaps and random.random() < 0.5:
                item = {
                    "prompt": item["prompt"],
                    "image_a": item["image_b"],
                    "image_b": item["image_a"],
                    "preference": 1 - item["preference"],
                }

            batch.append(item)

        return batch