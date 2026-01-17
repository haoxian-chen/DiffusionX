"""Setup script for DiffusionX package."""

from setuptools import setup, find_packages
import os

# Read long description from README
readme_path = "README.md"
long_description = ""
if os.path.exists(readme_path):
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()

# Define different requirement sets
# Core: minimal dependencies (basically just numpy)
core_requirements = [
    "numpy>=1.21.0",
]

# ML: requirements for training and inference
ml_requirements = core_requirements + [
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "diffusers>=0.21.0",
    "transformers>=4.30.0",
    "accelerate>=0.21.0",
    "safetensors>=0.3.1",
    "peft>=0.4.0",
]

# Full: ML + commonly used optional dependencies
full_requirements = ml_requirements + [
    "Pillow>=9.0.0",
    "tqdm>=4.65.0",
]

# All: everything including scipy and other optional dependencies
all_requirements = full_requirements + [
    "scipy>=1.10.0",
    "tensorboard>=2.13.0",
    "wandb>=0.15.0",
    "datasets>=2.14.0",
    "webdataset>=0.2.48",
    "pyarrow>=12.0.0",
    "pydantic>=2.0.0",
    "omegaconf>=2.3.0",
    "hydra-core>=1.3.0",
    "scikit-learn>=1.3.0",
    "matplotlib>=3.7.0",
    "pandas>=2.0.0",
    "jsonlines>=3.1.0",
    "filelock>=3.12.0",
]

# Development requirements
dev_requirements = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "pytest-xdist>=3.3.0",
    "black>=23.0.0",
    "flake8>=6.0.0",
    "isort>=5.12.0",
    "mypy>=1.4.0",
    "pre-commit>=3.3.0",
]

setup(
    name="diffusionx",
    version="0.1.0",
    author="DiffusionX Team",
    description="Unified library for diffusion model RLHF training with truly optional dependencies",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/diffusionx/diffusionx",
    packages=find_packages(exclude=["tests", "tests.*", "examples", "examples.*", "docs", "docs.*"]),

    # Minimal installation - just numpy
    install_requires=core_requirements,

    # Optional dependencies organized by use case
    extras_require={
        # ML framework dependencies for training
        "ml": ml_requirements,

        # Full installation with commonly used dependencies
        "full": full_requirements,

        # Everything including rarely used dependencies
        "all": all_requirements,

        # Development tools
        "dev": dev_requirements,

        # Individual optional features
        "scipy": ["scipy>=1.10.0"],
        "wandb": ["wandb>=0.15.0"],
        "tensorboard": ["tensorboard>=2.13.0"],
        "datasets": ["datasets>=2.14.0", "pyarrow>=12.0.0"],
        "config": ["pydantic>=2.0.0", "omegaconf>=2.3.0", "hydra-core>=1.3.0"],
        "viz": ["matplotlib>=3.7.0", "Pillow>=9.0.0"],

        # Reward model specific dependencies
        "rewards": [
            "clip-retrieval>=2.35.0",
            "open-clip-torch>=2.20.0",
            "aesthetic-predictor>=0.1.0",
            "ImageReward>=1.5.0",
        ],
    },

    python_requires=">=3.8",

    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],

    keywords=[
        "diffusion models",
        "RLHF",
        "reinforcement learning",
        "text-to-image",
        "stable diffusion",
        "machine learning",
        "deep learning",
        "AI alignment",
    ],

    project_urls={
        "Source": "https://github.com/diffusionx/diffusionx",
        "Issues": "https://github.com/diffusionx/diffusionx/issues",
        "Documentation": "https://diffusionx.readthedocs.io",
    },

    # Entry points for command-line tools (if any)
    entry_points={
        "console_scripts": [
            # Example: "diffusionx=diffusionx.cli:main",
        ],
    },
)

# Installation instructions printed after setup
print("\n" + "="*60)
print("DiffusionX Installation Options:")
print("="*60)
print("\nMinimal (core only):")
print("  pip install diffusionx")
print("\nFor ML training:")
print("  pip install diffusionx[ml]")
print("\nFull installation:")
print("  pip install diffusionx[full]")
print("\nEverything including optional dependencies:")
print("  pip install diffusionx[all]")
print("\nFor development:")
print("  pip install diffusionx[dev]")
print("\nSpecific features:")
print("  pip install diffusionx[scipy]  # For statistical rewards")
print("  pip install diffusionx[wandb]  # For W&B logging")
print("  pip install diffusionx[rewards]  # For advanced reward models")
print("="*60)