"""Prompt datasets and loaders for RLHF diffusion training."""

import json
import random
from typing import List, Optional, Union, Callable
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader


class PromptDataset(Dataset):
    """Dataset for text prompts."""

    def __init__(
        self,
        prompts: Optional[List[str]] = None,
        prompt_file: Optional[str] = None,
        categories: Optional[List[str]] = None,
        shuffle: bool = True,
    ):
        """Initialize prompt dataset.

        Args:
            prompts: List of prompts
            prompt_file: Path to file containing prompts (txt or jsonl)
            categories: Optional categories to filter by
            shuffle: Whether to shuffle prompts
        """
        self.prompts = []

        if prompts is not None:
            self.prompts = prompts
        elif prompt_file is not None:
            self._load_from_file(prompt_file, categories)
        else:
            # Use default prompts
            self.prompts = self._get_default_prompts()

        if shuffle:
            random.shuffle(self.prompts)

    def _load_from_file(self, prompt_file: str, categories: Optional[List[str]] = None):
        """Load prompts from file.

        Args:
            prompt_file: Path to prompt file
            categories: Optional categories to filter
        """
        path = Path(prompt_file)

        if path.suffix == ".txt":
            # Plain text file with one prompt per line
            with open(path, "r") as f:
                self.prompts = [line.strip() for line in f if line.strip()]

        elif path.suffix == ".json" or path.suffix == ".jsonl":
            # JSON or JSONL file
            with open(path, "r") as f:
                if path.suffix == ".json":
                    data = json.load(f)
                else:
                    data = [json.loads(line) for line in f]

                for item in data:
                    if isinstance(item, str):
                        self.prompts.append(item)
                    elif isinstance(item, dict):
                        # Expect format: {"prompt": "...", "category": "..."}
                        if categories is None or item.get("category") in categories:
                            self.prompts.append(item["prompt"])

    def _get_default_prompts(self) -> List[str]:
        """Get default prompts for testing.

        Returns:
            List of default prompts
        """
        return [
            "A serene landscape with mountains and a lake at sunset",
            "A futuristic city with flying cars and neon lights",
            "A cute robot playing with a kitten in a garden",
            "An abstract painting with vibrant colors and geometric shapes",
            "A medieval castle on a hilltop during a thunderstorm",
            "A steampunk airship flying through clouds",
            "A magical forest with glowing mushrooms and fireflies",
            "A cyberpunk street scene with rain and reflections",
            "A cozy cottage in the countryside with smoke from the chimney",
            "An underwater scene with coral reef and tropical fish",
        ]

    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.prompts)

    def __getitem__(self, idx: int) -> str:
        """Get prompt by index."""
        return self.prompts[idx]


class CategoryPromptDataset(PromptDataset):
    """Dataset with categorized prompts."""

    def __init__(
        self,
        categories_dict: Optional[dict] = None,
        prompt_file: Optional[str] = None,
        balance_categories: bool = True,
    ):
        """Initialize categorized prompt dataset.

        Args:
            categories_dict: Dictionary mapping categories to prompts
            prompt_file: Path to categorized prompt file
            balance_categories: Whether to balance sampling across categories
        """
        self.categories_dict = categories_dict or {}
        self.balance_categories = balance_categories

        if prompt_file is not None:
            self._load_categorized_file(prompt_file)
        elif not self.categories_dict:
            self.categories_dict = self._get_default_categorized_prompts()

        # Flatten for parent class
        all_prompts = []
        for prompts in self.categories_dict.values():
            all_prompts.extend(prompts)

        super().__init__(prompts=all_prompts, shuffle=False)

    def _load_categorized_file(self, prompt_file: str):
        """Load categorized prompts from file."""
        with open(prompt_file, "r") as f:
            self.categories_dict = json.load(f)

    def _get_default_categorized_prompts(self) -> dict:
        """Get default categorized prompts."""
        return {
            "nature": [
                "A serene landscape with mountains and a lake",
                "A tropical beach with palm trees",
                "A dense forest with sunlight filtering through",
            ],
            "urban": [
                "A modern city skyline at night",
                "A busy street market in Asia",
                "An abandoned warehouse with graffiti",
            ],
            "fantasy": [
                "A dragon flying over a medieval castle",
                "A wizard casting spells in a tower",
                "An enchanted forest with magical creatures",
            ],
            "sci-fi": [
                "A spaceship landing on an alien planet",
                "A robot uprising in a futuristic city",
                "A time machine in a laboratory",
            ],
        }

    def sample_category(self, category: str, n: int = 1) -> List[str]:
        """Sample prompts from a specific category.

        Args:
            category: Category name
            n: Number of prompts to sample

        Returns:
            List of sampled prompts
        """
        if category not in self.categories_dict:
            raise ValueError(f"Category {category} not found")

        prompts = self.categories_dict[category]
        return random.sample(prompts, min(n, len(prompts)))

    def sample_balanced(self, n: int) -> List[str]:
        """Sample prompts with balanced categories.

        Args:
            n: Total number of prompts to sample

        Returns:
            List of sampled prompts
        """
        categories = list(self.categories_dict.keys())
        prompts_per_category = n // len(categories)
        remainder = n % len(categories)

        sampled = []
        for i, category in enumerate(categories):
            num_samples = prompts_per_category + (1 if i < remainder else 0)
            sampled.extend(self.sample_category(category, num_samples))

        return sampled


def create_prompt_function(
    dataset: Union[PromptDataset, List[str], str],
    shuffle: bool = True,
    loop: bool = True,
) -> Callable[[int], List[str]]:
    """Create a prompt function from dataset or list.

    Args:
        dataset: PromptDataset, list of prompts, or path to prompt file
        shuffle: Whether to shuffle prompts
        loop: Whether to loop when exhausted

    Returns:
        Function that returns batches of prompts
    """
    if isinstance(dataset, str):
        dataset = PromptDataset(prompt_file=dataset, shuffle=shuffle)
    elif isinstance(dataset, list):
        dataset = PromptDataset(prompts=dataset, shuffle=shuffle)

    current_idx = 0

    def prompt_fn(batch_size: int) -> List[str]:
        nonlocal current_idx

        prompts = []
        for _ in range(batch_size):
            if current_idx >= len(dataset):
                if loop:
                    current_idx = 0
                    if shuffle:
                        random.shuffle(dataset.prompts)
                else:
                    break

            prompts.append(dataset[current_idx])
            current_idx += 1

        return prompts

    return prompt_fn


class StreamingPromptDataset:
    """Streaming dataset for very large prompt collections."""

    def __init__(
        self,
        prompt_files: List[str],
        buffer_size: int = 10000,
        shuffle: bool = True,
    ):
        """Initialize streaming dataset.

        Args:
            prompt_files: List of prompt files to stream from
            buffer_size: Size of in-memory buffer
            shuffle: Whether to shuffle buffer
        """
        self.prompt_files = prompt_files
        self.buffer_size = buffer_size
        self.shuffle = shuffle
        self.buffer = []
        self.file_idx = 0
        self.current_file = None

    def _fill_buffer(self):
        """Fill the buffer with prompts from files."""
        while len(self.buffer) < self.buffer_size and self.file_idx < len(self.prompt_files):
            if self.current_file is None:
                self.current_file = open(self.prompt_files[self.file_idx], "r")

            line = self.current_file.readline()
            if not line:
                self.current_file.close()
                self.current_file = None
                self.file_idx += 1
            else:
                prompt = line.strip()
                if prompt:
                    self.buffer.append(prompt)

        if self.shuffle:
            random.shuffle(self.buffer)

    def sample(self, batch_size: int) -> List[str]:
        """Sample a batch of prompts.

        Args:
            batch_size: Number of prompts to sample

        Returns:
            List of prompts
        """
        if len(self.buffer) < batch_size:
            self._fill_buffer()

        batch = []
        for _ in range(min(batch_size, len(self.buffer))):
            if self.buffer:
                batch.append(self.buffer.pop())

        return batch

    def close(self):
        """Close any open files."""
        if self.current_file is not None:
            self.current_file.close()