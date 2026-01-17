"""Callback system for logging, evaluation, and checkpointing."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import os
import json
import torch
from PIL import Image
import numpy as np
from datetime import datetime


class Callback(ABC):
    """Base callback class."""

    def on_train_begin(self, **kwargs):
        """Called at the beginning of training."""
        pass

    def on_train_end(self, **kwargs):
        """Called at the end of training."""
        pass

    def on_step_begin(self, step: int, **kwargs):
        """Called at the beginning of each step."""
        pass

    def on_step_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Called at the end of each step."""
        pass

    def on_sample(self, step: int, images: torch.Tensor, prompts: List[str], **kwargs):
        """Called after sampling images."""
        pass

    def on_reward(self, step: int, rewards: List[float], **kwargs):
        """Called after computing rewards."""
        pass

    def on_update(self, step: int, loss: float, **kwargs):
        """Called after model update."""
        pass

    def on_eval_begin(self, step: int, **kwargs):
        """Called at the beginning of evaluation."""
        pass

    def on_eval_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Called at the end of evaluation."""
        pass

    def on_checkpoint_save(self, step: int, path: str, **kwargs):
        """Called after saving checkpoint."""
        pass


class LoggingCallback(Callback):
    """Callback for logging metrics to console."""

    def __init__(self, log_interval: int = 100):
        """Initialize logging callback.

        Args:
            log_interval: Interval for logging
        """
        self.log_interval = log_interval

    def on_step_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Log metrics at intervals."""
        if step % self.log_interval == 0:
            print(f"Step {step}: {metrics}")

    def on_eval_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Log evaluation metrics."""
        print(f"Evaluation at step {step}: {metrics}")


class WandBCallback(Callback):
    """Callback for logging to Weights & Biases."""

    def __init__(self, project: str, config: Dict[str, Any], enabled: bool = True):
        """Initialize W&B callback.

        Args:
            project: W&B project name
            config: Configuration to log
            enabled: Whether W&B logging is enabled
        """
        self.enabled = enabled
        if enabled:
            try:
                import wandb
                self.wandb = wandb
                self.wandb.init(project=project, config=config)
            except ImportError:
                print("Warning: wandb not installed, disabling W&B logging")
                self.enabled = False

    def on_step_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Log step metrics to W&B."""
        if self.enabled:
            self.wandb.log({"train/" + k: v for k, v in metrics.items()}, step=step)

    def on_sample(self, step: int, images: torch.Tensor, prompts: List[str], **kwargs):
        """Log images to W&B."""
        if self.enabled:
            # Convert tensor to PIL images
            images_np = images.cpu().numpy()
            images_pil = []
            for img in images_np:
                img = (img * 255).astype(np.uint8)
                if img.shape[0] == 3:  # CHW -> HWC
                    img = np.transpose(img, (1, 2, 0))
                images_pil.append(Image.fromarray(img))

            # Log to W&B
            self.wandb.log(
                {
                    "samples": [
                        self.wandb.Image(img, caption=prompt)
                        for img, prompt in zip(images_pil, prompts)
                    ]
                },
                step=step,
            )

    def on_eval_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Log evaluation metrics to W&B."""
        if self.enabled:
            self.wandb.log({"eval/" + k: v for k, v in metrics.items()}, step=step)


class TensorBoardCallback(Callback):
    """Callback for TensorBoard logging."""

    def __init__(self, log_dir: str = "./logs"):
        """Initialize TensorBoard callback.

        Args:
            log_dir: Directory for TensorBoard logs
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.enabled = True
        except ImportError:
            print("Warning: tensorboard not installed")
            self.enabled = False

    def on_step_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Log metrics to TensorBoard."""
        if self.enabled:
            for key, value in metrics.items():
                self.writer.add_scalar(f"train/{key}", value, step)

    def on_sample(self, step: int, images: torch.Tensor, prompts: List[str], **kwargs):
        """Log images to TensorBoard."""
        if self.enabled:
            # Add images to tensorboard
            self.writer.add_images("samples", images, step)

            # Log prompts as text
            for i, prompt in enumerate(prompts):
                self.writer.add_text(f"prompts/{i}", prompt, step)

    def on_eval_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Log evaluation metrics to TensorBoard."""
        if self.enabled:
            for key, value in metrics.items():
                self.writer.add_scalar(f"eval/{key}", value, step)


class CheckpointCallback(Callback):
    """Callback for saving checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str = "./checkpoints",
        save_interval: int = 1000,
        keep_last_n: int = 5,
    ):
        """Initialize checkpoint callback.

        Args:
            checkpoint_dir: Directory for checkpoints
            save_interval: Interval for saving
            keep_last_n: Number of recent checkpoints to keep
        """
        self.checkpoint_dir = checkpoint_dir
        self.save_interval = save_interval
        self.keep_last_n = keep_last_n
        self.saved_checkpoints = []

        os.makedirs(checkpoint_dir, exist_ok=True)

    def on_checkpoint_save(self, step: int, path: str, **kwargs):
        """Track saved checkpoints and clean up old ones."""
        self.saved_checkpoints.append((step, path))

        # Remove old checkpoints if needed
        if len(self.saved_checkpoints) > self.keep_last_n:
            old_step, old_path = self.saved_checkpoints.pop(0)
            if os.path.exists(old_path):
                os.remove(old_path)
                print(f"Removed old checkpoint: {old_path}")


class ImageSaveCallback(Callback):
    """Callback for saving generated images to disk."""

    def __init__(self, save_dir: str = "./samples", save_interval: int = 500):
        """Initialize image save callback.

        Args:
            save_dir: Directory for saving images
            save_interval: Interval for saving
        """
        self.save_dir = save_dir
        self.save_interval = save_interval
        os.makedirs(save_dir, exist_ok=True)

    def on_sample(self, step: int, images: torch.Tensor, prompts: List[str], **kwargs):
        """Save sampled images to disk."""
        if step % self.save_interval == 0:
            # Create step directory
            step_dir = os.path.join(self.save_dir, f"step_{step}")
            os.makedirs(step_dir, exist_ok=True)

            # Save images
            images_np = images.cpu().numpy()
            for i, (img, prompt) in enumerate(zip(images_np, prompts)):
                img = (img * 255).astype(np.uint8)
                if img.shape[0] == 3:  # CHW -> HWC
                    img = np.transpose(img, (1, 2, 0))

                image_pil = Image.fromarray(img)
                image_path = os.path.join(step_dir, f"image_{i}.png")
                image_pil.save(image_path)

            # Save prompts
            prompts_path = os.path.join(step_dir, "prompts.json")
            with open(prompts_path, "w") as f:
                json.dump(prompts, f, indent=2)


class EarlyStopping(Callback):
    """Callback for early stopping based on evaluation metrics."""

    def __init__(
        self,
        monitor: str = "eval_loss",
        patience: int = 10,
        min_delta: float = 0.0001,
        mode: str = "min",
    ):
        """Initialize early stopping.

        Args:
            monitor: Metric to monitor
            patience: Number of steps to wait
            min_delta: Minimum change to consider improvement
            mode: 'min' or 'max'
        """
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best = float("inf") if mode == "min" else float("-inf")
        self.wait = 0
        self.stopped = False

    def on_eval_end(self, step: int, metrics: Dict[str, float], **kwargs):
        """Check if training should stop."""
        if self.monitor not in metrics:
            return

        current = metrics[self.monitor]

        if self.mode == "min":
            improved = current < self.best - self.min_delta
        else:
            improved = current > self.best + self.min_delta

        if improved:
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
                print(f"Early stopping triggered at step {step}")


class CallbackList:
    """Container for multiple callbacks."""

    def __init__(self, callbacks: List[Callback]):
        """Initialize callback list.

        Args:
            callbacks: List of callbacks
        """
        self.callbacks = callbacks

    def __getattr__(self, name):
        """Dispatch callback methods to all callbacks."""

        def method(*args, **kwargs):
            for callback in self.callbacks:
                if hasattr(callback, name):
                    getattr(callback, name)(*args, **kwargs)

        return method

    def append(self, callback: Callback):
        """Add a callback to the list."""
        self.callbacks.append(callback)

    def remove(self, callback: Callback):
        """Remove a callback from the list."""
        self.callbacks.remove(callback)