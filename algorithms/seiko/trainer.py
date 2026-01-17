"""SEIKO trainer: feedback-efficient online fine-tuning with optimistic exploration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import resize
from transformers import CLIPModel

from algorithms.base import BaseTrainer, BaseConfig
from registry import register_algo


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass
class SEIKOConfig(BaseConfig):
    """Configuration matching the public SEIKO implementation."""

    # Optimisation hyperparameters
    lr: float = 1e-4
    batch_size: int = 2
    total_steps: int = 400
    grad_scale: float = 1.0
    max_grad_norm: float = 1.0

    # Sampling
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    eta: float = 1.0
    height: int = 512
    width: int = 512

    # Online data collection
    new_samples_per_step: int = 32
    sample_batch_size: int = 8
    retrain_interval: int = 1
    min_surrogate_samples: int = 32
    surrogate_epochs: int = 100
    surrogate_batch_size: int = 256

    # Optimism variants: "none", "ucb", "bootstrap", "ts"
    optimism: str = "ucb"
    optimism_alpha: float = 1e-2
    optimism_lambda: float = 1e-3
    optimism_clip: float = 10.0
    bootstrap_heads: int = 4

    # Prompt controls
    good_prompt_prob: float = 0.0
    good_prompt_fn: Optional[str] = None

    # Target for reward shaping (None means maximise reward)
    aesthetic_target: Optional[float] = None


# --------------------------------------------------------------------------- #
# Helper modules
# --------------------------------------------------------------------------- #


class _MLPHead(nn.Module):
    """Small MLP used in the original SEIKO surrogate."""

    def __init__(self, in_dim: int = 768, hidden_dims: Sequence[int] = (1024, 128, 64, 16)):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for hid in hidden_dims:
            layers.append(nn.Linear(prev, hid))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.2 if hid >= 64 else 0.1))
            prev = hid
        self.hidden_dim = prev
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        out = self.head(features)
        if return_features:
            return out, features
        return out, features


class _OptimisticDataset:
    """Tracks explored samples, trains surrogate, and produces optimistic rewards."""

    def __init__(
        self,
        config: SEIKOConfig,
        device: torch.device,
        dtype: torch.dtype,
        clip_model_name: str = "openai/clip-vit-large-patch14",
    ):
        self.device = device
        self.dtype = dtype
        self.optimism = config.optimism.lower()
        self.alpha = float(config.optimism_alpha)
        self.lambda_reg = float(config.optimism_lambda)
        self.clip_cap = float(config.optimism_clip)
        self.bootstrap_heads = int(config.bootstrap_heads)

        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.clip_model = self.clip_model.to(device, dtype)
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.primary = _MLPHead().to(device, dtype)
        self.primary_optimizer: Optional[torch.optim.Optimizer] = None
        self.bootstrap_models: Optional[List[_MLPHead]] = None
        if self.optimism == "bootstrap":
            self.bootstrap_models = [
                _MLPHead().to(device, dtype) for _ in range(max(1, self.bootstrap_heads))
            ]

        self.features: List[torch.Tensor] = []
        self.rewards: List[torch.Tensor] = []
        self.cov_inv: Optional[torch.Tensor] = None
        self.residual_var: float = 1.0
        self.trained = False

    # ----------------------- Feature / data utilities ---------------------- #

    def __len__(self) -> int:
        return sum(f.shape[0] for f in self.features)

    def _preprocess(self, images: torch.Tensor) -> torch.Tensor:
        x = images.clamp(0.0, 1.0)
        x = resize(x, size=[224, 224], antialias=True)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean) / std
        return x

    def _clip_features(self, images: torch.Tensor, requires_grad: bool) -> torch.Tensor:
        if not requires_grad:
            with torch.no_grad():
                feats = self.clip_model.get_image_features(pixel_values=self._preprocess(images))
        else:
            feats = self.clip_model.get_image_features(pixel_values=self._preprocess(images))
        feats = F.normalize(feats, dim=-1)
        return feats

    def add_samples(self, images: torch.Tensor, rewards: torch.Tensor):
        feats = self._clip_features(images, requires_grad=False).detach().cpu()
        self.features.append(feats)
        self.rewards.append(rewards.detach().cpu())
        self.trained = False

    # ----------------------------- Surrogate fit --------------------------- #

    def fit(self, epochs: int, batch_size: int) -> float:
        if len(self) < 2:
            return 0.0
        features = torch.cat(self.features, dim=0).to(self.device, dtype=self.dtype)
        targets = torch.cat(self.rewards, dim=0).to(self.device, dtype=self.dtype).unsqueeze(-1)

        dataset = torch.utils.data.TensorDataset(features, targets)
        loader = torch.utils.data.DataLoader(dataset, batch_size=max(1, batch_size), shuffle=True)

        self.primary.train()
        self.primary_optimizer = torch.optim.Adam(self.primary.parameters(), lr=3e-4)
        mse = nn.MSELoss()
        last_loss = 0.0
        for _ in range(max(1, epochs)):
            for x, y in loader:
                pred, _ = self.primary(x, return_features=True)
                loss = mse(pred, y)
                self.primary_optimizer.zero_grad()
                loss.backward()
                self.primary_optimizer.step()
                last_loss = float(loss.detach().item())

        if self.bootstrap_models is not None:
            for head in self.bootstrap_models:
                head.train()
                opt = torch.optim.Adam(head.parameters(), lr=3e-4)
                for _ in range(max(1, epochs // 2)):
                    idx = torch.randint(0, features.shape[0], (features.shape[0],), device=self.device)
                    x = features[idx]
                    y = targets[idx]
                    pred, _ = head(x, return_features=True)
                    loss = mse(pred, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

        self.primary.eval()
        if self.bootstrap_models is not None:
            for head in self.bootstrap_models:
                head.eval()

        with torch.no_grad():
            preds, hidden = self.primary(features, return_features=True)
            residuals = targets - preds
            if residuals.numel() > 1:
                self.residual_var = float((residuals.pow(2).mean()).item())
            hidden_mean = hidden.mean(dim=0, keepdim=True)
            centered = hidden - hidden_mean
            cov = centered.t() @ centered / max(1, centered.shape[0] - 1)
            cov = cov + self.lambda_reg * torch.eye(cov.shape[0], device=self.device, dtype=self.dtype)
            try:
                self.cov_inv = torch.inverse(cov)
            except RuntimeError:
                self.cov_inv = torch.linalg.pinv(cov)

        self.trained = True
        return last_loss

    # -------------------------- Optimistic reward -------------------------- #

    def optimistic_reward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self._clip_features(images, requires_grad=True)
        preds, hidden = self.primary(feats, return_features=True)
        result = preds

        if self.optimism == "none" or not self.trained:
            return result.squeeze(-1)

        if self.optimism == "ucb":
            if self.cov_inv is None:
                bonus = torch.zeros_like(result)
            else:
                phi = hidden
                quad = (phi @ self.cov_inv) * phi
                bonus = self.alpha * torch.sqrt(torch.clamp(quad.sum(dim=1, keepdim=True), min=0.0))
                bonus = torch.clamp(bonus, max=self.clip_cap)
            return (result + bonus).squeeze(-1)

        if self.optimism == "bootstrap" and self.bootstrap_models is not None:
            scores = [result.squeeze(-1)]
            for head in self.bootstrap_models:
                pred, _ = head(feats, return_features=True)
                scores.append(pred.squeeze(-1))
            stacked = torch.stack(scores, dim=0)
            return stacked.max(dim=0).values

        if self.optimism == "ts":
            std = (self.residual_var / max(1, len(self))) ** 0.5
            noise = torch.randn_like(result) * std
            return (result + noise).squeeze(-1)

        return result.squeeze(-1)


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #


@register_algo("seiko")
class SEIKOTrainer(BaseTrainer):
    """Feedback-efficient fine-tuning with optimistic exploration."""

    ConfigClass = SEIKOConfig

    def __init__(
        self,
        config: SEIKOConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        callbacks=None,
    ):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        if reward_fn is None:
            raise RuntimeError("SEIKO requires a differentiable reward function.")

        self.config: SEIKOConfig = config
        self.dataset = _OptimisticDataset(config, self.device, self.policy.dtype)
        self.good_prompt_fn = None
        if config.good_prompt_fn:
            try:
                self.good_prompt_fn = getattr(__import__("data.prompts", fromlist=[config.good_prompt_fn]), config.good_prompt_fn)
            except AttributeError:
                self.good_prompt_fn = None

        self._step_counter = 0

    # ------------------------------ Utilities ------------------------------ #

    def _sample_prompts(self, n: int) -> List[str]:
        prompts: List[str] = []
        while len(prompts) < n:
            base = self.prompt_fn(1)
            if not base:
                break
            prompt = base[0]
            if self.good_prompt_fn and torch.rand(1).item() < self.config.good_prompt_prob:
                good = self.good_prompt_fn(1)
                if good:
                    prompt = good[0]
            prompts.append(prompt)
        return prompts

    def _to_tensor(self, rewards: Any) -> torch.Tensor:
        if isinstance(rewards, tuple):
            rewards = rewards[0]
        if isinstance(rewards, torch.Tensor):
            return rewards.to(self.device, dtype=torch.float32)
        return torch.tensor(list(rewards), device=self.device, dtype=torch.float32)

    # ------------------------------ Training ------------------------------- #

    def train_step(self, step: int) -> Dict[str, float]:
        self._step_counter += 1
        metrics: Dict[str, float] = {}

        # ----- Step 1: collect fresh samples without gradient -----
        new_prompts = self._sample_prompts(self.config.new_samples_per_step)
        if new_prompts:
            with torch.no_grad():
                new_images, _ = self.policy.generate(
                    prompts=new_prompts,
                    num_inference_steps=self.config.num_inference_steps,
                    guidance_scale=self.config.guidance_scale,
                    eta=self.config.eta,
                    height=self.config.height,
                    width=self.config.width,
                    return_traces=False,
                    requires_grad=False,
                )
            new_rewards = self._to_tensor(self.reward_fn(new_images, new_prompts))
            self.dataset.add_samples(new_images, new_rewards)
            metrics["seiko_new_reward_mean"] = float(new_rewards.mean().item())
            metrics["seiko_dataset_size"] = float(len(self.dataset))

        # ----- Step 2: retrain surrogate if needed -----
        if (
            len(self.dataset) >= self.config.min_surrogate_samples
            and (
                not self.dataset.trained
                or (self.config.retrain_interval > 0 and self._step_counter % self.config.retrain_interval == 0)
            )
        ):
            fit_loss = self.dataset.fit(self.config.surrogate_epochs, self.config.surrogate_batch_size)
            metrics["seiko_surrogate_loss"] = float(fit_loss)

        # ----- Step 3: policy update with optimistic reward -----
        train_prompts = self._sample_prompts(self.config.batch_size)
        if not train_prompts:
            return metrics

        images_train, _ = self.policy.generate(
            prompts=train_prompts,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            eta=self.config.eta,
            height=self.config.height,
            width=self.config.width,
            return_traces=False,
            requires_grad=True,
        )

        if len(self.dataset) >= self.config.min_surrogate_samples and self.dataset.trained:
            optimistic_scores = self.dataset.optimistic_reward(images_train)
            rewards_for_grad = optimistic_scores
        else:
            rewards_for_grad = self._to_tensor(self.reward_fn(images_train, train_prompts))

        if self.config.aesthetic_target is None:
            loss = -rewards_for_grad.mean() * self.config.grad_scale
        else:
            target = torch.tensor(self.config.aesthetic_target, device=self.device, dtype=rewards_for_grad.dtype)
            loss = F.l1_loss(rewards_for_grad, target) * self.config.grad_scale

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm and self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy.get_trainable_params(), self.config.max_grad_norm)
        self.optimizer.step()

        metrics["seiko_loss"] = float(loss.detach().item())
        metrics["seiko_train_reward_mean"] = float(rewards_for_grad.detach().mean().item())
        return metrics
