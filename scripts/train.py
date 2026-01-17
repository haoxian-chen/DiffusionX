#!/usr/bin/env python
"""Main training script for DiffusionX algorithms."""

import argparse
import os
import sys
import yaml
import torch
from pathlib import Path
from typing import Dict, Any, Optional
from omegaconf import OmegaConf, DictConfig

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from registry import get_algorithm, get_config_class, list_algorithms
from core.policy import Policy
from core.reference import ReferencePolicy
from core.reward import (
    AestheticScoreReward,
    CLIPScoreReward,
    HPSv2Reward,
    PickScoreReward,
    ImageRewardModel,
    RewardModelEnsemble,
    RealCLIPScoreReward,
    RealAestheticScoreReward,
)
from core.callbacks import (
    LoggingCallback,
    WandBCallback,
    TensorBoardCallback,
    CheckpointCallback,
    ImageSaveCallback,
    EarlyStopping,
    CallbackList,
)
from data.prompts import create_prompt_function, PromptDataset
from eval.metrics import create_metrics_runner


def load_config(config_path: str, algorithm: str) -> DictConfig:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config file
        algorithm: Algorithm name

    Returns:
        Configuration object
    """
    if os.path.exists(config_path):
        config = OmegaConf.load(config_path)
    else:
        # Try to load from default configs directory
        default_path = Path(__file__).parent.parent / "configs" / f"{algorithm}.yaml"
        if default_path.exists():
            config = OmegaConf.load(default_path)
        else:
            # Use default config from algorithm
            config_class = get_config_class(algorithm)
            config = OmegaConf.create(config_class())

    return config


def setup_reward_model(config: DictConfig):
    """Setup reward model based on configuration.

    Args:
        config: Configuration object

    Returns:
        Reward model instance
    """
    reward_type = config.get("reward_model", "aesthetic")
    device = config.get("device", "cuda")

    if reward_type == "aesthetic":
        return AestheticScoreReward(device=device)
    elif reward_type == "clip":
        return CLIPScoreReward(device=device)
    elif reward_type == "aesthetic_real":
        return RealAestheticScoreReward(device=device)
    elif reward_type == "clip_real":
        return RealCLIPScoreReward(device=device)
    elif reward_type == "hpsv2":
        return HPSv2Reward(device=device)
    elif reward_type == "pickscore":
        return PickScoreReward(device=device)
    elif reward_type == "imagereward":
        return ImageRewardModel(device=device)
    elif reward_type == "ensemble":
        # Create ensemble of multiple reward models
        models = []
        weights = []
        for model_config in config.get("ensemble_models", []):
            model_type = model_config["type"]
            weight = model_config.get("weight", 1.0)

            if model_type == "aesthetic":
                models.append(AestheticScoreReward(device=device))
            elif model_type == "clip":
                models.append(CLIPScoreReward(device=device))
            elif model_type == "hpsv2":
                models.append(HPSv2Reward(device=device))

            weights.append(weight)

        return RewardModelEnsemble(models, weights)
    else:
        raise ValueError(f"Unknown reward model type: {reward_type}")


def setup_callbacks(config: DictConfig) -> CallbackList:
    """Setup callbacks based on configuration.

    Args:
        config: Configuration object

    Returns:
        List of callbacks
    """
    callbacks = []

    # Console logging
    if config.get("log_to_console", True):
        callbacks.append(LoggingCallback(log_interval=config.get("log_interval", 100)))

    # W&B logging
    if config.get("use_wandb", False):
        callbacks.append(
            WandBCallback(
                project=config.get("wandb_project", "diffusionx"),
                config=OmegaConf.to_container(config),
            )
        )

    # TensorBoard logging
    if config.get("use_tensorboard", False):
        callbacks.append(TensorBoardCallback(log_dir=config.get("log_dir", "./logs")))

    # Checkpointing
    callbacks.append(
        CheckpointCallback(
            checkpoint_dir=config.get("checkpoint_dir", "./checkpoints"),
            save_interval=config.get("save_every", 1000),
            keep_last_n=config.get("keep_last_n", 5),
        )
    )

    # Image saving
    if config.get("save_images", True):
        callbacks.append(
            ImageSaveCallback(
                save_dir=config.get("sample_dir", "./samples"),
                save_interval=config.get("sample_every", 500),
            )
        )

    # Early stopping
    if config.get("early_stopping", False):
        callbacks.append(
            EarlyStopping(
                monitor=config.get("early_stop_metric", "eval_loss"),
                patience=config.get("early_stop_patience", 10),
                mode=config.get("early_stop_mode", "min"),
            )
        )

    return CallbackList(callbacks)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train DiffusionX RLHF algorithms")
    parser.add_argument(
        "--algo",
        type=str,
        required=True,
        choices=list_algorithms() + ["list"],
        help="Algorithm to use",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Path to config file",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="",
        help="Path to prompts file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    # Parse arguments
    args = parser.parse_args()

    # List algorithms and exit
    if args.algo == "list":
        print("Available algorithms:")
        for algo in list_algorithms():
            print(f"  - {algo}")
        return

    # Load configuration
    config = load_config(args.config, args.algo)

    # Override config with command line arguments
    if args.device:
        config.device = args.device
    if args.seed:
        config.seed = args.seed

    # Set random seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)

    # Setup policy
    print(f"Initializing policy: {config.get('model_id', 'runwayml/stable-diffusion-v1-5')}")
    policy = Policy(
        model_id=config.get("model_id", "runwayml/stable-diffusion-v1-5"),
        device=config.device,
        dtype=torch.float16 if config.device == "cuda" else torch.float32,
        enable_lora=config.get("enable_lora", True),
        lora_rank=config.get("lora_rank", 4),
        lora_alpha=config.get("lora_alpha", 1.0),
        scheduler_type=config.get("scheduler_type", "ddim"),
    )

    # Setup reference policy if needed
    reference_policy = None
    if config.get("use_reference", False):
        print("Initializing reference policy")
        reference_policy = ReferencePolicy(policy)

    # Setup prompt function
    if args.prompts:
        prompt_dataset = PromptDataset(prompt_file=args.prompts)
    else:
        prompt_dataset = PromptDataset()  # Use default prompts

    prompt_fn = create_prompt_function(prompt_dataset)

    # Setup reward model
    print(f"Setting up reward model: {config.get('reward_model', 'aesthetic')}")
    reward_model = setup_reward_model(config)
    reward_fn = lambda images, prompts: reward_model(images, prompts)

    # Setup callbacks
    callbacks = setup_callbacks(config)

    # Get algorithm trainer
    print(f"Initializing {args.algo} trainer")
    trainer_class = get_algorithm(args.algo)

    # Create evaluation runner (proxy metrics) if enabled
    eval_prompts = config.get("eval_prompts", [])
    if not eval_prompts:
        # Use a small fixed set if not provided
        eval_prompts = [
            "A cozy cabin in the snow",
            "A futuristic city at night",
            "A portrait of a smiling person"
        ]

    eval_runner = create_metrics_runner(
        policy=policy,
        prompts=eval_prompts,
        height=config.get("eval_height", 256),
        width=config.get("eval_width", 256),
        num_inference_steps=config.get("eval_inference_steps", 20),
    )

    # Create trainer
    trainer = trainer_class(
        config=config,
        policy=policy,
        reference_policy=reference_policy,
        prompt_fn=prompt_fn,
        reward_fn=reward_fn,
        callbacks=callbacks,
        eval_runner=eval_runner,
    )

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"Loading checkpoint from {args.checkpoint}")
        trainer.load_checkpoint(args.checkpoint)

    # Start training
    print(f"Starting training for {config.total_steps} steps")
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        # Save checkpoint
        save_path = f"{config.checkpoint_dir}/interrupted_step_{trainer.global_step}.pt"
        trainer.save_checkpoint(trainer.global_step)
        print(f"Saved checkpoint to {save_path}")

    print("Training complete!")


if __name__ == "__main__":
    main()
