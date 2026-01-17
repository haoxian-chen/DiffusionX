# DiffusionX

A unified RLHF package for diffusion models incorporating 25+ state-of-the-art algorithms.

## Overview

DiffusionX provides a modular, extensible framework for training diffusion models with reinforcement learning from human feedback (RLHF). The architecture is inspired by TRL (Trainer/Config pattern) and OpenRLHF (actor/reward/learner separation).

## Features

- **25+ Algorithms**: Comprehensive implementations including DDPO, D3PO, HERO, SEIKO, ReFL, RAFT, DRaFT, AlignProp, and more
- **Modular Architecture**: Clean separation of concerns with pluggable components
- **Multiple Training Paradigms**:
  - Policy-gradient/RL methods
  - Pairwise preference methods
  - Ranking/reward-weighting methods
  - Differentiable reward backpropagation
  - Novel/hybrid methods
- **Flexible Reward Models**: Support for aesthetic scores, CLIP scores, HPSv2, PickScore, and custom reward functions
- **Distributed Training**: Support for DDP, FSDP, and DeepSpeed
- **Asynchronous Pipeline**: Actor-learner architecture for scalable training

## Installation

```bash
pip install -e .
```

### Optional Dependencies

```bash
# For logging
pip install -e ".[logging]"

# For asynchronous training
pip install -e ".[async]"

# For development
pip install -e ".[dev]"
```

## Quick Start

### Training with DDPO

```bash
python scripts/train.py --algo ddpo --config configs/ddpo.yaml
```

### Training with D3PO

```bash
python scripts/train.py --algo d3po --config configs/d3po.yaml
```

### Using Custom Prompts

```bash
python scripts/train.py --algo ddpo --prompts path/to/prompts.txt
```

## Package Structure

```
diffusionx/
├── algorithms/          # Algorithm implementations
│   ├── base.py         # Base trainer and config
│   ├── ddpo/          # DDPO algorithm
│   ├── d3po/          # D3PO algorithm
│   └── ...            # 25+ algorithms
├── core/              # Core engine components
│   ├── policy.py      # Diffusion policy wrapper
│   ├── sampler.py     # Unified sampler interface
│   ├── reward.py      # Reward models
│   ├── reference.py   # Reference policy for KL
│   ├── rollout.py     # Trajectory buffer
│   ├── kl.py         # KL divergence utilities
│   ├── engine.py     # Distributed training
│   └── callbacks.py   # Logging and evaluation
├── data/             # Data management
│   ├── prompts.py    # Prompt datasets
│   └── preferences.py # Preference datasets
├── configs/          # YAML configurations
├── scripts/          # Training scripts
└── registry.py       # Algorithm registry
```

## Implemented Algorithms

### Policy-Gradient/RL Methods
- **DDPO**: Denoising Diffusion Policy Optimization
- **DPOK**: KL-Regularized DPO
- **HERO**: Human-Feedback Efficient RL
- **SEIKO**: Online RL with uncertainty models
- **Large-scale RL**: Scaled DDPO for millions of prompts

### Pairwise Preference Methods
- **D3PO**: Direct Preference for Denoising Diffusion
- **DSPO**: Direct Score Preference Optimization
- **PRDP**: Proximal Reward Difference Prediction
- **CaPO**: Calibrated Multi-Preference Optimization

### Ranking/Reward-Weighting
- **ReFL**: Reward Fine-Tuning
- **RAFT**: Reward rAnked Fine-Tuning

### Differentiable Reward Backpropagation
- **DRaFT**: Directly Fine-Tuning on Differentiable Rewards
- **AlignProp**: Reward backpropagation with LoRA

## Adding New Algorithms

1. Create a new directory under `algorithms/`
2. Implement config and trainer classes
3. Register the algorithm:

```python
from registry import register_algo
from algorithms.base import BaseTrainer

@register_algo("my_algo")
class MyAlgoTrainer(BaseTrainer):
    def train_step(self, step: int):
        # Implementation
        pass
```

## Configuration

Algorithms are configured via YAML files:

```yaml
# Basic configuration
exp_name: my_experiment
seed: 42
total_steps: 10000
batch_size: 4
lr: 1e-5

# Algorithm-specific parameters
kl_coeff: 0.01
clip_range: 0.2

# Model configuration
model_id: runwayml/stable-diffusion-v1-5
enable_lora: true
lora_rank: 4

# Reward model
reward_model: aesthetic
```

## License

MIT License

## Citation

If you use DiffusionX in your research, please cite:

```bibtex
@software{diffusionx2024,
  title={DiffusionX: A Unified RLHF Framework for Diffusion Models},
  year={2024}
}
```