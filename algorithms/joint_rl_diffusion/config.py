"""Configuration for the joint RL diffusion algorithm (underscored module)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from algorithms.ddpo.config import DDPOConfig


@dataclass
class JointRLDiffusionConfig(DDPOConfig):
    """Configuration replicating Large-scale RL for diffusion models."""

    # Training schedule
    total_steps: int = 100_000
    gradient_accumulation_steps: int = 1
    lr: float = 2.0e-6

    # Model + pipeline
    pretrained_model_name: str = "stabilityai/stable-diffusion-2-base"
    model_id: str = "stabilityai/stable-diffusion-2-base"
    mixed_precision: str = "bf16"  # "no", "fp16", "bf16"
    enable_xformers: bool = True
    gradient_checkpointing: bool = True
    use_ema: bool = False

    # Sampling / DDPO parameters
    num_inference_steps: int = 50
    n_train_steps: int = 5
    guidance_scale: float = 7.0
    eta: float = 1.0
    train_cfg: bool = True
    resolution: int = 512
    height: int = 512
    width: int = 512
    clip_range: float = 1.0e-4
    adv_clip_max: float = 10.0
    ddpo_loss_scale: float = 1.0
    combine_ddpo_mse: bool = False
    mse_loss_scale: float = 1.0

    # Reward configuration
    reward_model: str = "imagereward"
    reward_device: str = "auto"
    reward_dtype: str = "bf16"
    reward_eps: float = 1.0e-7
    reward_clip: Optional[float] = None

    # Prompt configuration
    batch_size: int = 5
    prompt_source: str = "diffusiondb"
    diffusiondb_metadata_url: str = (
        "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata.parquet"
    )
    diffusiondb_metadata_path: str = "./data/diffusiondb/metadata.parquet"
    diffusiondb_val_prompts: int = 2000
    prompt_shuffle_seed: int = 1928

    # Distributed engine
    distributed: bool = False
    backend: str = "nccl"

    def __post_init__(self):
        """Sync derived fields with DDPO defaults."""
        self.height = self.resolution
        self.width = self.resolution

        if not self.model_id:
            self.model_id = self.pretrained_model_name

        path = Path(self.diffusiondb_metadata_path)
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
