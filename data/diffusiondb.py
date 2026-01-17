"""Utilities for working with the DiffusionDB prompt collection."""

from __future__ import annotations

import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
from urllib.request import urlretrieve

try:
    import pandas as pd  # type: ignore
    PANDAS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    PANDAS_AVAILABLE = False

from data.prompts import PromptDataset


@dataclass
class DiffusionDBPromptSource:
    """Streaming prompt source that mirrors the release code dataset helper."""

    metadata_path: str = "./data/diffusiondb/metadata.parquet"
    metadata_url: str = (
        "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata.parquet"
    )
    split: str = "train"
    val_size: int = 2000
    seed: int = 1928

    def __post_init__(self):
        self._rng = random.Random(self.seed)
        self._prompts = self._load_prompts()
        if not self._prompts:
            raise RuntimeError("DiffusionDBPromptSource failed to load prompts.")
        self._cursor = 0

    # ------------------------------------------------------------------ #
    def sample(self, batch_size: int) -> List[str]:
        """Sample a batch of prompts in the same order as the reference code."""
        if batch_size <= 0:
            return []

        # Shuffle when we wrap around
        if self._cursor + batch_size > len(self._prompts):
            self._cursor = 0
            self._rng.shuffle(self._prompts)

        batch = self._prompts[self._cursor : self._cursor + batch_size]
        self._cursor += batch_size
        return batch

    # ------------------------------------------------------------------ #
    def _download_metadata(self, path: Path):
        """Download metadata parquet table, mirroring the reference script."""
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(self.metadata_url, str(path))
        except Exception as exc:  # pragma: no cover - network fallback
            raise RuntimeError(f"Unable to download DiffusionDB metadata: {exc}") from exc

    def _load_prompts(self) -> List[str]:
        """Load prompts from parquet, falling back to default prompts when needed."""
        if not PANDAS_AVAILABLE:
            warnings.warn(
                "pandas not available; falling back to default prompt list instead of DiffusionDB."
            )
            dataset = PromptDataset()
            return dataset.prompts

        metadata_path = Path(self.metadata_path)
        if not metadata_path.exists():
            self._download_metadata(metadata_path)

        try:
            table = pd.read_parquet(metadata_path)
        except Exception as exc:  # pragma: no cover - corrupted file
            warnings.warn(
                f"Failed to read DiffusionDB metadata ({exc}); using default prompts instead."
            )
            dataset = PromptDataset()
            return dataset.prompts

        prompts = [str(p) for p in table.get("prompt", []) if isinstance(p, str)]
        if not prompts:
            dataset = PromptDataset()
            return dataset.prompts

        self._rng.shuffle(prompts)
        if self.split == "train" and self.val_size < len(prompts):
            return prompts[:-self.val_size]
        if self.split == "val" and self.val_size < len(prompts):
            return prompts[-self.val_size :]
        return prompts
