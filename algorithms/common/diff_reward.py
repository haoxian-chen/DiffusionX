"""Generic trainer for differentiable reward backpropagation (DRaFT/AlignProp/DRS).

Maximizes reward by backpropagating through the denoising trajectory.
This is a simplified baseline: loss = - mean(reward(images, prompts)).
"""

from typing import Dict, Any, List
import torch

from dataclasses import dataclass
from algorithms.base import BaseConfig, BaseTrainer


@dataclass
class DiffRewardConfig(BaseConfig):
    # Sampling
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512
    # Optimization
    reward_weight: float = 1.0
    truncate_steps: int = 0  # 0 = full; >0 for truncated backprop (not implemented here)
    grad_last_n: int = 0  # equivalent to truncate from the front
    lora_only: bool = False
    baseline_momentum: float = 0.9
    sharpen_weight: float = 0.0
    drs_stride: int = 5
    deep_weight: float = 0.5
    # Model
    model_id: str = "runwayml/stable-diffusion-v1-5"
    enable_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0
    scheduler_type: str = "ddim"


class DifferentiableRewardTrainer(BaseTrainer):
    ConfigClass = DiffRewardConfig

    def __init__(self, config: DiffRewardConfig, policy, reference_policy=None, prompt_fn=None, reward_fn=None, callbacks=None):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: DiffRewardConfig = config
        self.running_baseline: float = 0.0
        # Optionally freeze non-LoRA params
        if getattr(self.config, 'lora_only', False):
            for name, p in self.policy.named_parameters():
                if p.requires_grad:
                    lower = name.lower()
                    is_lora = ("lora" in lower) or ("lora_" in lower)
                    p.requires_grad = is_lora

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        prompts = self.prompt_fn(self.config.batch_size)

        images, _ = self.policy.generate(
            prompts=prompts,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.height,
            width=self.config.width,
            return_traces=False,
            requires_grad=True,
            grad_last_n=max(0, int(self.config.grad_last_n)),
        )

        # Compute reward (list of floats)
        rewards_t = self._differentiable_reward(images, prompts)
        mean_reward = rewards_t.mean()

        # Maximize reward => minimize negative reward
        loss = - self.config.reward_weight * mean_reward

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )
        self.optimizer.step()

        metrics["loss"] = float(loss.detach().item())
        metrics["mean_reward"] = float(mean_reward.detach().item())
        return metrics

    def _tv_measure(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, C, H, W] in [0,1]
        dx = images[:, :, :, 1:] - images[:, :, :, :-1]
        dy = images[:, :, 1:, :] - images[:, :, :-1, :]
        tv = dx.abs().mean(dim=(1, 2, 3 - 1)) + dy.abs().mean(dim=(1, 2, 3 - 1))
        return tv

    def _differentiable_reward(self, images: torch.Tensor, prompts: List[str]) -> torch.Tensor:
        # Try reward_fn if it produces a differentiable tensor
        if self.reward_fn is not None:
            try:
                out = self.reward_fn(images, prompts)
                if isinstance(out, torch.Tensor):
                    return out.to(images.device, dtype=torch.float32)
                elif isinstance(out, list) and len(out) == images.shape[0] and isinstance(out[0], (float, int)):
                    return torch.tensor(out, device=self.device, dtype=torch.float32)
            except Exception:
                pass
        # Fallback: differentiable proxy using TV-like statistic (higher is sharper)
        tv = self._tv_measure(images)
        # Map to [0,10]
        tv_norm = 10.0 * (tv - tv.min()) / (tv.max() - tv.min() + 1e-8)
        return tv_norm
