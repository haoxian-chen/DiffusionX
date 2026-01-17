"""Evaluation metrics for DiffusionX.

Provides CPU-friendly proxy metrics to avoid heavy dependencies by default.
Real implementations can be added behind optional installs.
"""

from typing import Dict, Any, List, Callable, Optional
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore

from core.reward import SimpleStatisticalReward, CLIPScoreReward, AestheticScoreReward


def aesthetic_proxy(images, prompts: List[str]) -> List[float]:
    scorer = AestheticScoreReward()
    return scorer(images, prompts)


def clip_proxy(images, prompts: List[str]) -> List[float]:
    scorer = CLIPScoreReward()
    return scorer(images, prompts)


def create_metrics_runner(
    policy,
    prompts: List[str],
    height: int = 256,
    width: int = 256,
    num_inference_steps: int = 20,
) -> Callable[[Any, int], Dict[str, float]]:
    """Create an evaluation runner that samples from policy and computes metrics.

    Returns a function taking (trainer, step) -> metrics dict.
    """
    def run(trainer, step: int) -> Dict[str, float]:
        # Generate images
        if TORCH_AVAILABLE:
            with torch.no_grad():
                images, _ = policy.generate(
                    prompts=prompts,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=7.5,
                    height=height,
                    width=width,
                    return_traces=False,
                    requires_grad=False,
                )
        else:
            # Fallback to empty array
            images = np.zeros((len(prompts), 3, height, width), dtype=np.float32)

        # Compute proxy metrics
        aes = aesthetic_proxy(images, prompts)
        clip = clip_proxy(images, prompts)

        return {
            "eval/aesthetic_mean": float(np.mean(aes)),
            "eval/aesthetic_std": float(np.std(aes)),
            "eval/clip_mean": float(np.mean(clip)),
            "eval/clip_std": float(np.std(clip)),
        }

    return run

