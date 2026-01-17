from __future__ import annotations

import random
from typing import Dict, List

import numpy as np
import torch

from algorithms.alignprop.config import AlignPropConfig
from algorithms.alignprop.reward_utils import build_loss_function
from algorithms.common.diff_reward import DifferentiableRewardTrainer
from registry import register_algo


@register_algo("alignprop")
class AlignPropTrainer(DifferentiableRewardTrainer):
    """AlignProp trainer that mirrors the original implementation."""

    ConfigClass = AlignPropConfig

    def __init__(
        self,
        config: AlignPropConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        callbacks=None,
    ):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: AlignPropConfig = config

        if torch.cuda.is_available() and self.config.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True

        dtype = torch.float32
        if getattr(self.config, "mixed_precision", "no") == "fp16":
            dtype = torch.float16
        elif getattr(self.config, "mixed_precision", "no") == "bf16":
            dtype = torch.bfloat16

        device = self.device if hasattr(self, "device") and self.device is not None else torch.device("cpu")
        self.loss_fn = build_loss_function(
            reward_type=self.config.reward_type,
            device=device,
            torch_dtype=dtype,
            aesthetic_weights_path=self.config.aesthetic_weights_path,
            aesthetic_target=self.config.aesthetic_target,
            grad_scale=self.config.grad_scale,
            hps_model_name=self.config.hps_model_name,
            hps_pretrained=self.config.hps_pretrained,
            hps_checkpoint_path=self.config.hps_checkpoint_path,
        )

    # --------------------------------------------------------------------- #
    # Helper utilities
    # --------------------------------------------------------------------- #
    def _sample_grad_last_n(self) -> int:
        """Sample number of trailing diffusion steps to backprop through."""
        total_steps = int(self.config.num_inference_steps)
        if total_steps <= 0:
            return 0

        strategy = (self.config.backprop_strategy or "gaussian").lower()
        if strategy == "full":
            return total_steps

        if strategy == "gaussian":
            mean = self.config.backprop_gaussian_mean
            std = self.config.backprop_gaussian_std
            sampled = int(round(np.random.normal(mean, std)))
        elif strategy == "uniform":
            low, high = self.config.backprop_uniform_range
            sampled = random.randint(int(low), int(high))
        elif strategy == "fixed":
            sampled = int(self.config.backprop_fixed_timestep)
        else:
            # Fallback to config.grad_last_n if provided, otherwise full backprop
            grad_last_n_cfg = int(self.config.grad_last_n) if self.config.grad_last_n else total_steps
            return max(1, min(total_steps, grad_last_n_cfg))

        sampled = max(0, min(total_steps - 1, sampled))
        grad_last_n = total_steps - sampled
        return max(1, grad_last_n)

    # --------------------------------------------------------------------- #
    # Training step
    # --------------------------------------------------------------------- #
    def train_step(self, step: int) -> Dict[str, float]:
        if not torch.cuda.is_available() and self.config.device == "cuda":
            raise RuntimeError("CUDA requested but not available. Please set config.device='cpu'.")

        metrics: Dict[str, float] = {}
        self.policy.train()

        grad_windows: List[int] = []
        reward_values: List[torch.Tensor] = []
        loss_values: List[torch.Tensor] = []

        accumulation_steps = max(1, int(self.config.gradient_accumulation_steps))
        self.optimizer.zero_grad(set_to_none=True)

        last_images: torch.Tensor | None = None
        last_prompts: List[str] = []

        for _ in range(accumulation_steps):
            prompts = self.prompt_fn(self.config.batch_size)
            if isinstance(prompts, tuple):
                prompts = list(prompts)
            elif not isinstance(prompts, list):
                prompts = list(prompts)

            grad_last_n = self._sample_grad_last_n()
            grad_windows.append(grad_last_n)

            images, _ = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                height=self.config.height,
                width=self.config.width,
                return_traces=False,
                requires_grad=True,
                grad_last_n=grad_last_n,
            )

            loss_vec, rewards_vec = self.loss_fn(images, prompts)
            if not isinstance(loss_vec, torch.Tensor):
                loss_vec = torch.tensor(loss_vec, device=images.device, dtype=images.dtype)
            if not isinstance(rewards_vec, torch.Tensor):
                rewards_vec = torch.tensor(rewards_vec, device=images.device, dtype=images.dtype)

            # Ensure correct shape
            loss_vec = loss_vec.view(-1)
            rewards_vec = rewards_vec.view(-1)

            loss_mean = loss_vec.mean()
            scaled_loss = (loss_mean * self.config.loss_coeff) / accumulation_steps
            scaled_loss.backward()

            loss_values.append((loss_mean * self.config.loss_coeff).detach())
            reward_values.append(rewards_vec.detach())

            last_images = images.detach()
            last_prompts = list(prompts)

        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        if loss_values:
            stacked_loss = torch.stack(loss_values)
            metrics["alignprop_loss"] = float(stacked_loss.mean().item())
        else:
            metrics["alignprop_loss"] = 0.0

        if reward_values:
            reward_cat = torch.cat(reward_values)
            metrics["reward_mean"] = float(reward_cat.mean().item())
            if reward_cat.numel() > 1:
                metrics["reward_std"] = float(reward_cat.std(unbiased=False).item())
            else:
                metrics["reward_std"] = 0.0
        else:
            metrics["reward_mean"] = 0.0
            metrics["reward_std"] = 0.0

        if grad_windows:
            metrics["grad_last_n_mean"] = float(sum(grad_windows) / len(grad_windows))
            metrics["grad_last_n_min"] = float(min(grad_windows))
            metrics["grad_last_n_max"] = float(max(grad_windows))

        if last_images is not None:
            self._run_callbacks("on_sample", step=step, images=last_images, prompts=last_prompts)
            rewards_list = reward_values[-1].detach().cpu().tolist() if reward_values else []
            self._run_callbacks("on_reward", step=step, rewards=rewards_list)

        return metrics
