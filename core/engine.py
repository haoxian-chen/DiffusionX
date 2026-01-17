"""Distributed training engine with support for DDP, FSDP, and DeepSpeed."""

import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class EngineConfig:
    """Configuration for distributed training engine."""

    backend: str = "nccl"  # nccl, gloo, mpi
    distributed: bool = False
    local_rank: int = 0
    world_size: int = 1
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "no"  # no, fp16, bf16
    deepspeed_config: Optional[Dict] = None
    fsdp_config: Optional[Dict] = None


class DistributedEngine:
    """Engine for distributed training."""

    def __init__(self, config: EngineConfig):
        """Initialize distributed engine.

        Args:
            config: Engine configuration
        """
        self.config = config
        self.initialized = False
        self.accelerator = None

        if config.distributed:
            self._init_distributed()

    def _init_distributed(self):
        """Initialize distributed training."""
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
        else:
            rank = self.config.local_rank
            world_size = self.config.world_size
            local_rank = self.config.local_rank

        # Initialize process group
        if not dist.is_initialized():
            dist.init_process_group(
                backend=self.config.backend,
                init_method="env://",
                world_size=world_size,
                rank=rank,
            )

        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank

        # Set device
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            self.device = torch.device(f"cuda:{local_rank}")
        else:
            self.device = torch.device("cpu")

        self.initialized = True

    def prepare_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """Prepare model for distributed training.

        Args:
            model: Model to prepare

        Returns:
            Prepared model
        """
        if not self.config.distributed:
            return model

        if self.config.deepspeed_config:
            # Use DeepSpeed
            try:
                import deepspeed

                model, _, _, _ = deepspeed.initialize(
                    model=model,
                    config=self.config.deepspeed_config,
                )
                return model
            except ImportError:
                print("DeepSpeed not available, falling back to DDP")

        if self.config.fsdp_config:
            # Use FSDP
            try:
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                model = FSDP(model, **self.config.fsdp_config)
                return model
            except ImportError:
                print("FSDP not available, falling back to DDP")

        # Default to DDP
        model = model.to(self.device)
        model = DDP(
            model,
            device_ids=[self.local_rank],
            output_device=self.local_rank,
        )
        return model

    def prepare_optimizer(
        self, optimizer: torch.optim.Optimizer, model: torch.nn.Module = None
    ) -> torch.optim.Optimizer:
        """Prepare optimizer for distributed training.

        Args:
            optimizer: Optimizer to prepare
            model: Optional model (needed for DeepSpeed)

        Returns:
            Prepared optimizer
        """
        if self.config.deepspeed_config and model is not None:
            # DeepSpeed handles optimizer internally
            return model.optimizer

        return optimizer

    @contextmanager
    def autocast(self):
        """Context manager for automatic mixed precision."""
        if self.config.mixed_precision == "fp16":
            with torch.cuda.amp.autocast(dtype=torch.float16):
                yield
        elif self.config.mixed_precision == "bf16":
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                yield
        else:
            yield

    def backward(self, loss: torch.Tensor, model: torch.nn.Module = None):
        """Backward pass with gradient accumulation.

        Args:
            loss: Loss tensor
            model: Optional model (needed for DeepSpeed)
        """
        if self.config.gradient_accumulation_steps > 1:
            loss = loss / self.config.gradient_accumulation_steps

        if self.config.deepspeed_config and model is not None:
            model.backward(loss)
        else:
            loss.backward()

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        model: torch.nn.Module = None,
        scheduler=None,
    ):
        """Optimizer step with gradient accumulation.

        Args:
            optimizer: Optimizer
            model: Optional model (needed for DeepSpeed)
            scheduler: Optional learning rate scheduler
        """
        if self.config.deepspeed_config and model is not None:
            model.step()
        else:
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

    def zero_grad(self, optimizer: torch.optim.Optimizer, model: torch.nn.Module = None):
        """Zero gradients.

        Args:
            optimizer: Optimizer
            model: Optional model (needed for DeepSpeed)
        """
        if self.config.deepspeed_config and model is not None:
            model.zero_grad()
        else:
            optimizer.zero_grad()

    def all_reduce(self, tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
        """All-reduce operation across processes.

        Args:
            tensor: Tensor to reduce
            op: Reduction operation

        Returns:
            Reduced tensor
        """
        if self.config.distributed:
            dist.all_reduce(tensor, op=op)
            if op == dist.ReduceOp.SUM:
                tensor = tensor / self.world_size
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast tensor from source process.

        Args:
            tensor: Tensor to broadcast
            src: Source process rank

        Returns:
            Broadcasted tensor
        """
        if self.config.distributed:
            dist.broadcast(tensor, src=src)
        return tensor

    def gather(self, tensor: torch.Tensor) -> List[torch.Tensor]:
        """Gather tensors from all processes.

        Args:
            tensor: Local tensor

        Returns:
            List of tensors from all processes
        """
        if not self.config.distributed:
            return [tensor]

        gathered = [torch.zeros_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(gathered, tensor)
        return gathered

    def barrier(self):
        """Synchronization barrier."""
        if self.config.distributed:
            dist.barrier()

    def is_main_process(self) -> bool:
        """Check if current process is main process.

        Returns:
            True if main process
        """
        if not self.config.distributed:
            return True
        return self.rank == 0

    def cleanup(self):
        """Cleanup distributed training."""
        if self.initialized:
            dist.destroy_process_group()
            self.initialized = False

    def save_checkpoint(self, state_dict: Dict, path: str):
        """Save checkpoint (only on main process).

        Args:
            state_dict: State dictionary to save
            path: Path to save checkpoint
        """
        if self.is_main_process():
            torch.save(state_dict, path)

    def load_checkpoint(self, path: str, map_location=None) -> Dict:
        """Load checkpoint.

        Args:
            path: Path to checkpoint
            map_location: Device mapping

        Returns:
            Loaded state dictionary
        """
        if map_location is None:
            map_location = self.device if self.config.distributed else "cpu"

        return torch.load(path, map_location=map_location)


class AsyncEngine(DistributedEngine):
    """Asynchronous training engine for actor-learner architecture."""

    def __init__(self, config: EngineConfig, role: str = "learner"):
        """Initialize async engine.

        Args:
            config: Engine configuration
            role: Process role (actor, learner, rewarder)
        """
        super().__init__(config)
        self.role = role

    def send_weights(self, model: torch.nn.Module, target_ranks: List[int]):
        """Send model weights to target processes.

        Args:
            model: Model to send weights from
            target_ranks: Target process ranks
        """
        if not self.config.distributed:
            return

        state_dict = model.state_dict()
        for name, param in state_dict.items():
            for target_rank in target_ranks:
                if self.rank == 0:  # Send from main process
                    dist.send(param, dst=target_rank)

    def receive_weights(self, model: torch.nn.Module, source_rank: int = 0):
        """Receive model weights from source process.

        Args:
            model: Model to update weights
            source_rank: Source process rank
        """
        if not self.config.distributed:
            return

        state_dict = model.state_dict()
        for name, param in state_dict.items():
            if self.rank != 0:  # Receive on non-main processes
                dist.recv(param, src=source_rank)

        model.load_state_dict(state_dict)

    def is_actor(self) -> bool:
        """Check if current process is an actor."""
        return self.role == "actor"

    def is_learner(self) -> bool:
        """Check if current process is a learner."""
        return self.role == "learner"

    def is_rewarder(self) -> bool:
        """Check if current process is a rewarder."""
        return self.role == "rewarder"