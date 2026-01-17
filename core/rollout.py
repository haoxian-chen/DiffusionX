"""Rollout buffer for storing trajectories and experiences."""

from typing import Dict, List, Any, Optional, Tuple
import torch
import numpy as np
from collections import deque
import queue
import threading


class RolloutBuffer:
    """Buffer for storing sampled trajectories and rewards."""

    def __init__(
        self,
        buffer_size: int = 10000,
        device: str = "cuda",
    ):
        """Initialize rollout buffer.

        Args:
            buffer_size: Maximum buffer size
            device: Device for tensors
        """
        self.buffer_size = buffer_size
        self.device = device

        # Storage
        self.prompts = deque(maxlen=buffer_size)
        self.images = deque(maxlen=buffer_size)
        self.traces = deque(maxlen=buffer_size)
        self.rewards = deque(maxlen=buffer_size)
        self.advantages = deque(maxlen=buffer_size)
        self.returns = deque(maxlen=buffer_size)

        self.size = 0

    def add(
        self,
        prompts: List[str],
        images: torch.Tensor,
        traces: Dict[str, Any],
        rewards: List[float],
        advantages: Optional[torch.Tensor] = None,
        returns: Optional[torch.Tensor] = None,
    ):
        """Add experiences to buffer.

        Args:
            prompts: Text prompts
            images: Generated images
            traces: Denoising traces
            rewards: Scalar rewards
            advantages: Optional advantages
            returns: Optional returns
        """
        batch_size = len(prompts)

        for i in range(batch_size):
            self.prompts.append(prompts[i])
            self.images.append(images[i] if isinstance(images, list) else images[i:i+1])

            # Extract per-sample traces
            sample_traces = {}
            for key, value in traces.items():
                if isinstance(value, list):
                    sample_traces[key] = [v[i:i+1] if torch.is_tensor(v) else v[i] for v in value]
                elif torch.is_tensor(value) and value.shape[0] == batch_size:
                    sample_traces[key] = value[i:i+1]
                else:
                    sample_traces[key] = value

            self.traces.append(sample_traces)
            self.rewards.append(rewards[i])

            if advantages is not None:
                self.advantages.append(advantages[i])
            if returns is not None:
                self.returns.append(returns[i])

        self.size = min(self.size + batch_size, self.buffer_size)

    def sample(self, batch_size: int) -> Dict[str, Any]:
        """Sample a batch from the buffer.

        Args:
            batch_size: Batch size to sample

        Returns:
            Dictionary with sampled data
        """
        if self.size < batch_size:
            raise ValueError(f"Buffer size {self.size} < batch size {batch_size}")

        # Random sampling
        indices = np.random.choice(self.size, batch_size, replace=False)

        batch = {
            "prompts": [self.prompts[i] for i in indices],
            "images": torch.cat([self.images[i] for i in indices]),
            "rewards": torch.tensor([self.rewards[i] for i in indices], device=self.device),
        }

        # Aggregate traces
        batch_traces = {}
        for i in indices:
            for key, value in self.traces[i].items():
                if key not in batch_traces:
                    batch_traces[key] = []
                batch_traces[key].append(value)

        # Stack trace tensors
        for key, values in batch_traces.items():
            if isinstance(values[0], list):
                # List of lists - need to stack each element
                stacked = []
                for j in range(len(values[0])):
                    elements = [v[j] for v in values]
                    if torch.is_tensor(elements[0]):
                        stacked.append(torch.cat(elements))
                    else:
                        stacked.append(elements)
                batch_traces[key] = stacked
            elif torch.is_tensor(values[0]):
                batch_traces[key] = torch.cat(values)

        batch["traces"] = batch_traces

        if self.advantages:
            batch["advantages"] = torch.stack([self.advantages[i] for i in indices])
        if self.returns:
            batch["returns"] = torch.stack([self.returns[i] for i in indices])

        return batch

    def clear(self):
        """Clear the buffer."""
        self.prompts.clear()
        self.images.clear()
        self.traces.clear()
        self.rewards.clear()
        self.advantages.clear()
        self.returns.clear()
        self.size = 0

    def compute_returns_and_advantages(
        self,
        gamma: float = 0.99,
        lam: float = 0.95,
    ):
        """Compute returns and GAE advantages.

        Args:
            gamma: Discount factor
            lam: GAE lambda
        """
        rewards = torch.tensor(list(self.rewards), device=self.device)
        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)

        # Compute returns (backwards)
        returns[-1] = rewards[-1]
        for t in reversed(range(len(rewards) - 1)):
            returns[t] = rewards[t] + gamma * returns[t + 1]

        # Compute advantages using GAE
        last_advantage = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = returns[t + 1]

            delta = rewards[t] + gamma * next_value - returns[t]
            last_advantage = delta + gamma * lam * last_advantage
            advantages[t] = last_advantage

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Store computed values
        self.returns = deque(returns.cpu().tolist(), maxlen=self.buffer_size)
        self.advantages = deque(advantages.cpu().tolist(), maxlen=self.buffer_size)


class AsyncRolloutBuffer:
    """Asynchronous rollout buffer for distributed training."""

    def __init__(
        self,
        buffer_size: int = 10000,
        device: str = "cuda",
    ):
        """Initialize async rollout buffer.

        Args:
            buffer_size: Maximum buffer size
            device: Device for tensors
        """
        self.buffer = RolloutBuffer(buffer_size, device)
        self.queue = queue.Queue(maxsize=buffer_size)
        self.lock = threading.Lock()

    def add_async(self, data: Dict[str, Any]):
        """Add data asynchronously.

        Args:
            data: Dictionary with experience data
        """
        self.queue.put(data, block=True)

    def process_queue(self):
        """Process queued experiences."""
        while not self.queue.empty():
            try:
                data = self.queue.get(timeout=0.1)
                with self.lock:
                    self.buffer.add(**data)
            except queue.Empty:
                break

    def sample(self, batch_size: int) -> Dict[str, Any]:
        """Sample a batch from buffer.

        Args:
            batch_size: Batch size

        Returns:
            Sampled batch
        """
        # Process any pending items first
        self.process_queue()

        with self.lock:
            return self.buffer.sample(batch_size)

    def clear(self):
        """Clear the buffer."""
        with self.lock:
            self.buffer.clear()
        # Clear queue
        while not self.queue.empty():
            try:
                self.queue.get(block=False)
            except queue.Empty:
                break