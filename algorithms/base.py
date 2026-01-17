"""Base classes for all RLHF diffusion algorithms."""

from dataclasses import dataclass
from typing import Callable, List, Any, Optional, Dict
from abc import ABC, abstractmethod
import warnings

# Handle optional torch import
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


@dataclass
class BaseConfig:
    """Base configuration for all algorithms - no dependencies required."""
    exp_name: str = "run"
    seed: int = 0
    total_steps: int = 10_000
    batch_size: int = 1
    lr: float = 1e-5
    kl_coeff: float = 0.01
    save_every: int = 1_000
    eval_every: int = 1_000
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    device: str = "cuda"
    mixed_precision: str = "no"  # "no", "fp16", "bf16"
    num_workers: int = 4
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"


class BaseTrainer(ABC):
    """Base trainer class for all RLHF diffusion algorithms."""

    def __init__(
        self,
        config: BaseConfig,
        policy,  # core.policy.Policy
        reference_policy=None,  # core.reference.ReferencePolicy or None
        prompt_fn: Callable[[int], List[str]] = None,
        reward_fn: Callable[[List[Any], List[str]], List[float]] = None,
        callbacks: List[Any] = None,
        eval_runner: Optional[Callable[[Any, int], dict]] = None,
    ):
        """Initialize the base trainer.

        Args:
            config: Configuration object
            policy: The policy to train
            reference_policy: Optional reference policy for KL regularization
            prompt_fn: Function that returns batches of prompts
            reward_fn: Function that scores images given prompts
            callbacks: List of callback objects for logging/evaluation
        """
        self.config = config
        self.policy = policy
        self.reference_policy = reference_policy
        self.prompt_fn = prompt_fn
        self.reward_fn = reward_fn
        self.callbacks = callbacks or []
        self.eval_runner = eval_runner

        self.global_step = 0
        self.optimizer = None
        self.scheduler = None

        # Only setup if torch is available
        if TORCH_AVAILABLE:
            self._setup_optimizer()
            self._setup_device()
        else:
            warnings.warn(
                "PyTorch not available. Training functionality will be limited. "
                "Install with: pip install torch",
                ImportWarning
            )
            self.device = None

    def _setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        if not TORCH_AVAILABLE:
            return

        self.optimizer = torch.optim.AdamW(
            self.policy.get_trainable_params(),
            lr=self.config.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
        )

    def _setup_device(self):
        """Setup device and mixed precision training."""
        if not TORCH_AVAILABLE:
            return

        if torch.cuda.is_available() and self.config.device == "cuda":
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

    def train(self):
        """Main training loop."""
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "Cannot run training without PyTorch. "
                "Install with: pip install torch"
            )

        for step in range(self.config.total_steps):
            # Training step
            metrics = self.train_step(step)

            # Callbacks
            self._run_callbacks("on_step_end", step=step, metrics=metrics)

            # Save checkpoint
            if (step + 1) % self.config.save_every == 0:
                self.save_checkpoint(step)

            # Evaluation
            if (step + 1) % self.config.eval_every == 0:
                eval_metrics = self.evaluate(step)
                self._run_callbacks("on_eval_end", step=step, metrics=eval_metrics)

            self.global_step = step + 1

    @abstractmethod
    def train_step(self, step: int) -> Dict[str, float]:
        """Single training step - must be implemented by subclass.

        Args:
            step: Current training step

        Returns:
            Dictionary of metrics for this step
        """
        raise NotImplementedError

    def evaluate(self, step: int) -> Dict[str, float]:
        """Evaluation step - can be overridden by subclass.

        Args:
            step: Current training step

        Returns:
            Dictionary of evaluation metrics
        """
        if self.eval_runner is not None:
            try:
                return self.eval_runner(self, step)
            except Exception:
                return {}
        return {}

    def save_checkpoint(self, step: int):
        """Save model checkpoint.

        Args:
            step: Current training step
        """
        if not TORCH_AVAILABLE:
            warnings.warn("Cannot save checkpoint without PyTorch", ImportWarning)
            return

        checkpoint = {
            "step": step,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
        }

        path = f"{self.config.checkpoint_dir}/{self.config.exp_name}_step_{step}.pt"
        torch.save(checkpoint, path)
        self._run_callbacks("on_checkpoint_save", step=step, path=path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint.

        Args:
            path: Path to checkpoint file
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "Cannot load checkpoint without PyTorch. "
                "Install with: pip install torch"
            )

        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["step"]

    def _run_callbacks(self, event: str, **kwargs):
        """Run callbacks for a given event.

        Args:
            event: Event name
            **kwargs: Additional arguments to pass to callbacks
        """
        for callback in self.callbacks:
            if hasattr(callback, event):
                getattr(callback, event)(**kwargs)

    def sync_distributed(self):
        """Synchronize weights across distributed processes."""
        # Placeholder for distributed synchronization
        pass
