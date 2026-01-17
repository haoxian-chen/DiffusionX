#!/usr/bin/env python
"""Single-node orchestrator for pseudo-async actor/rewarder/learner.

This script wires together:
- Actor: generates images + traces from a Policy
- Rewarder: computes rewards from images/prompts
- Learner: consumes experiences and updates the policy via a Trainer

Uses multiprocessing queues and a simple weight broadcast to keep actor policy fresh.
The design keeps optional dependencies guarded and falls back to CPU-friendly paths.
"""

import argparse
import os
import sys
import time
import queue
from multiprocessing import Process, Queue, Event
from pathlib import Path
from typing import Dict, Any, List

import yaml
from omegaconf import OmegaConf

# Ensure project root is on path
sys.path.append(str(Path(__file__).parent.parent))

from registry import get_algorithm, get_config_class
from core.policy import Policy
from core.reference import ReferencePolicy
from core.reward import (
    AestheticScoreReward,
    CLIPScoreReward,
    HPSv2Reward,
    PickScoreReward,
    ImageRewardModel,
)
from data.prompts import PromptDataset, create_prompt_function


SENTINEL = None


def load_config(config_path: str, algorithm: str):
    if os.path.exists(config_path):
        return OmegaConf.load(config_path)
    default_path = Path(__file__).parent.parent / "configs" / f"{algorithm}.yaml"
    if default_path.exists():
        return OmegaConf.load(default_path)
    # Fall back to config class defaults
    return OmegaConf.create(get_config_class(algorithm)())


def setup_reward_model(config) -> Any:
    reward_type = config.get("reward_model", "aesthetic")
    device = config.get("device", "cuda")
    if reward_type == "aesthetic":
        return AestheticScoreReward(device=device)
    if reward_type == "clip":
        return CLIPScoreReward(device=device)
    if reward_type == "hpsv2":
        return HPSv2Reward(device=device)
    if reward_type == "pickscore":
        return PickScoreReward(device=device)
    if reward_type == "imagereward":
        return ImageRewardModel(device=device)
    raise ValueError(f"Unknown reward model type: {reward_type}")


def actor_proc(sample_q: Queue, control_event: Event, cfg_dict: dict, weights_path: str, prompts: List[str], mode: str = "ddpo"):
    # Lazy imports inside process
    import torch
    from omegaconf import OmegaConf

    config = OmegaConf.create(cfg_dict)
    policy = Policy(
        model_id=config.get("model_id", "runwayml/stable-diffusion-v1-5"),
        device=config.get("device", "cuda"),
        dtype=torch.float16 if config.get("device", "cuda") == "cuda" else torch.float32,
        enable_lora=config.get("enable_lora", True),
        lora_rank=config.get("lora_rank", 4),
        lora_alpha=config.get("lora_alpha", 1.0),
        scheduler_type=config.get("scheduler_type", "ddim"),
    )

    # Simple weight sync: actor loads latest weights file if present and newer
    last_mtime = 0.0

    idx = 0
    while not control_event.is_set():
        # Weight reload
        if weights_path and os.path.exists(weights_path):
            mtime = os.path.getmtime(weights_path)
            if mtime > last_mtime:
                try:
                    state = torch.load(weights_path, map_location=policy.device)
                    policy.load_state_dict(state, strict=False)
                    last_mtime = mtime
                except Exception:
                    pass

        # Batch prompts
        bs = config.get("batch_size", 1)
        batch_prompts = [prompts[idx % len(prompts)] for _ in range(bs)]
        idx += bs

        try:
            with torch.no_grad():
                if mode == "pairwise":
                    images_a, traces_a = policy.generate(
                        prompts=batch_prompts,
                        num_inference_steps=config.get("num_inference_steps", 30),
                        guidance_scale=config.get("guidance_scale", 7.5),
                        height=config.get("height", 256),
                        width=config.get("width", 256),
                        return_traces=True,
                        requires_grad=False,
                    )
                    images_b, traces_b = policy.generate(
                        prompts=batch_prompts,
                        num_inference_steps=config.get("num_inference_steps", 30),
                        guidance_scale=config.get("guidance_scale", 7.5),
                        height=config.get("height", 256),
                        width=config.get("width", 256),
                        return_traces=True,
                        requires_grad=False,
                    )
                    sample_q.put({
                        "mode": "pairwise",
                        "prompts": batch_prompts,
                        "images_a": images_a,
                        "traces_a": traces_a,
                        "images_b": images_b,
                        "traces_b": traces_b,
                    })
                else:
                    images, traces = policy.generate(
                        prompts=batch_prompts,
                        num_inference_steps=config.get("num_inference_steps", 30),
                        guidance_scale=config.get("guidance_scale", 7.5),
                        height=config.get("height", 256),
                        width=config.get("width", 256),
                        return_traces=True,
                        requires_grad=False,
                    )
                    sample_q.put({
                        "mode": "ddpo",
                        "prompts": batch_prompts,
                        "images": images,
                        "traces": traces,
                    })
        except Exception:
            # Avoid tight loop on failure
            time.sleep(0.1)

    # Signal end
    sample_q.put(SENTINEL)


def rewarder_proc(sample_q: Queue, scored_q: Queue, control_event: Event, cfg_dict: dict, mode: str = "ddpo"):
    # Lazy imports inside process
    from omegaconf import OmegaConf

    config = OmegaConf.create(cfg_dict)
    reward_model = setup_reward_model(config)

    while True:
        try:
            item = sample_q.get(timeout=0.5)
        except queue.Empty:
            if control_event.is_set():
                break
            continue

        if item is SENTINEL:
            scored_q.put(SENTINEL)
            break

        prompts = item["prompts"]
        if item.get("mode") == "pairwise":
            images_a = item["images_a"]
            images_b = item["images_b"]
            rewards_a = reward_model(images_a, prompts)
            rewards_b = reward_model(images_b, prompts)
            preferences = [1 if ra > rb else 0 for ra, rb in zip(rewards_a, rewards_b)]
            item["rewards_a"] = rewards_a
            item["rewards_b"] = rewards_b
            item["preferences"] = preferences
            scored_q.put(item)
        else:
            images = item["images"]
            rewards = reward_model(images, prompts)
            item["rewards"] = rewards
            scored_q.put(item)


def main():
    parser = argparse.ArgumentParser(description="Launch pseudo-async orchestrator")
    parser.add_argument("--algo", type=str, default="ddpo")
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--prompts", type=str, default="")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--weights_out", type=str, default="./shared_weights/latest_policy.pt")
    parser.add_argument("--mode", type=str, default="ddpo", choices=["ddpo", "pairwise"], help="Pipeline mode")
    parser.add_argument("--num_actors", type=int, default=1, help="Number of actor processes")
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config, args.algo)
    config.device = args.device

    # Setup policy/reference in learner
    import torch
    policy = Policy(
        model_id=config.get("model_id", "runwayml/stable-diffusion-v1-5"),
        device=config.get("device", "cuda"),
        dtype=torch.float16 if config.get("device", "cuda") == "cuda" else torch.float32,
        enable_lora=config.get("enable_lora", True),
        lora_rank=config.get("lora_rank", 4),
        lora_alpha=config.get("lora_alpha", 1.0),
        scheduler_type=config.get("scheduler_type", "ddim"),
    )

    reference_policy = ReferencePolicy(policy) if config.get("use_reference", False) else None

    # Setup prompts
    if args.prompts:
        prompt_dataset = PromptDataset(prompt_file=args.prompts)
    else:
        prompt_dataset = PromptDataset()

    base_prompts = prompt_dataset.prompts

    # Setup reward/ callbacks from scripts/train pattern not used here; we do rewarder process

    # Queues and control
    sample_q: Queue = Queue(maxsize=8)
    scored_q: Queue = Queue(maxsize=8)
    stop_event: Event = Event()

    # Ensure shared directory exists
    weights_path = args.weights_out
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)

    # Spawn actor and rewarder
    cfg_dict = OmegaConf.to_container(config, resolve=True)
    actors: List[Process] = []
    for _ in range(max(1, int(args.num_actors))):
        p = Process(target=actor_proc, args=(sample_q, stop_event, cfg_dict, weights_path, base_prompts, args.mode))
        p.start()
        actors.append(p)
    rewarder = Process(target=rewarder_proc, args=(sample_q, scored_q, stop_event, cfg_dict, args.mode))
    rewarder.start()
    rewarder.start()

    # Setup trainer in learner process
    trainer_class = get_algorithm(args.algo)

    # Minimal prompt function for the trainer (unused in this orchestrator path)
    prompt_fn = create_prompt_function(prompt_dataset)

    # Dummy reward function (unused by learner; rewarder supplies rewards)
    reward_fn = lambda images, prompts: [0.0] * len(prompts)

    # Build trainer
    trainer = trainer_class(
        config=config,
        policy=policy,
        reference_policy=reference_policy,
        prompt_fn=prompt_fn,
        reward_fn=reward_fn,
        callbacks=[],
    )

    # Learning loop consuming scored experiences
    steps = 0
    last_save = 0
    save_every = max(50, config.get("save_every", 1000))
    batch_size = config.get("batch_size", 1)

    try:
        while steps < args.steps:
            try:
                item = scored_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if item is SENTINEL:
                break

            if item.get("mode") == "pairwise":
                # Pairwise update path for DPO-style trainers
                try:
                    from algorithms.common.dpo_style import DPOStyleTrainer
                except Exception:
                    DPOStyleTrainer = None  # type: ignore
                if DPOStyleTrainer is not None and isinstance(trainer, DPOStyleTrainer):
                    prompts = item["prompts"]
                    traces_a = item["traces_a"]
                    traces_b = item["traces_b"]
                    prefs = item.get("preferences", [1] * len(prompts))
                    batch = []
                    for i, p in enumerate(prompts):
                        batch.append({
                            "prompt": p,
                            "preferred": traces_a if prefs[i] == 1 else traces_b,
                            "rejected": traces_b if prefs[i] == 1 else traces_a,
                        })
                    loss_info = trainer._compute_dpo_loss(batch)
                    total_loss = loss_info["total_loss"]
                    trainer.optimizer.zero_grad()
                    if not isinstance(total_loss, torch.Tensor):
                        total_loss = torch.tensor(total_loss, device=trainer.device, requires_grad=True)
                    total_loss.backward()
                    if trainer.config.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainer.policy.get_trainable_params(), trainer.config.max_grad_norm)
                    trainer.optimizer.step()
                    steps += 1
                    if weights_path and (steps - last_save >= save_every):
                        try:
                            torch.save(trainer.policy.state_dict(), weights_path)
                            last_save = steps
                        except Exception:
                            pass
                else:
                    # Non-DPO trainers ignore pairwise mode
                    pass
            else:
                prompts = item["prompts"]
                images = item["images"]
                traces = item["traces"]
                rewards = item["rewards"]

                # Compute simple advantages (normalized rewards)
                if len(rewards) > 0:
                    import numpy as np
                    r = np.array(rewards, dtype=np.float32)
                    adv = (r - r.mean()) / (r.std() + 1e-8)
                else:
                    adv = []

                # Add to trainer buffer (DDPO-compatible)
                if hasattr(trainer, 'rollout_buffer'):
                    import torch
                    adv_t = torch.tensor(adv, device=trainer.device) if len(adv) else None
                    trainer.rollout_buffer.add(
                        prompts=prompts,
                        images=images,
                        traces=traces,
                        rewards=rewards,
                        advantages=adv_t,
                    )

                # If enough samples, run an update using internal method
                if hasattr(trainer, 'rollout_buffer') and trainer.rollout_buffer.size >= batch_size:
                    batch = trainer.rollout_buffer.sample(batch_size)
                    loss_info = trainer._compute_loss(batch)
                    total_loss = loss_info["total_loss"]
                    trainer.optimizer.zero_grad()
                    if not isinstance(total_loss, torch.Tensor):
                        total_loss = torch.tensor(total_loss, device=trainer.device, requires_grad=True)
                    total_loss.backward()
                    if trainer.config.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            trainer.policy.get_trainable_params(),
                            trainer.config.max_grad_norm,
                        )
                    trainer.optimizer.step()
                    steps += 1

                    # Broadcast weights periodically
                    if weights_path and (steps - last_save >= save_every):
                        try:
                            torch.save(trainer.policy.state_dict(), weights_path)
                            last_save = steps
                        except Exception:
                            pass

    except KeyboardInterrupt:
        pass
    finally:
        # Signal shutdown
        stop_event.set()
        # Drain queues and propagate sentinel
        try:
            sample_q.put(SENTINEL)
        except Exception:
            pass

        for p in actors:
            p.join(timeout=5)
        rewarder.join(timeout=5)

    print(f"Orchestrator finished after {steps} learner updates.")


if __name__ == "__main__":
    main()
