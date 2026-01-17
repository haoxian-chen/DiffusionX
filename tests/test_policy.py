"""Tests for policy module with LoRA integration."""

import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock

from core.policy import Policy, CustomLoRALinear, CustomLoRAConv2d


class TestPolicy:
    """Test suite for Policy class."""

    @pytest.fixture
    def mock_pipeline(self):
        """Mock diffusion pipeline for testing."""
        with patch("core.policy.StableDiffusionPipeline") as mock:
            pipeline = MagicMock()
            pipeline.unet = MagicMock()
            pipeline.vae = MagicMock()
            pipeline.text_encoder = MagicMock()
            pipeline.tokenizer = MagicMock()
            pipeline.scheduler = MagicMock()
            mock.from_pretrained.return_value = pipeline
            yield mock

    def test_policy_initialization(self, mock_pipeline):
        """Test basic policy initialization."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(
            model_id="test-model",
            device=device,
            dtype=torch.float32,
            enable_lora=False
        )

        assert policy.device == device
        assert policy.dtype == torch.float32
        assert not policy.enable_lora
        assert policy.unet is not None
        assert policy.vae is not None

    def test_policy_with_lora(self, mock_pipeline):
        """Test policy initialization with LoRA."""
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Mock PEFT not available to test custom LoRA
        with patch("core.policy.get_peft_model", side_effect=ImportError):
            policy = Policy(
                model_id="test-model",
                device=device,
                dtype=torch.float32,
                enable_lora=True,
                lora_rank=8,
                lora_alpha=16.0
            )

            assert policy.enable_lora
            assert policy.lora_rank == 8
            assert policy.lora_alpha == 16.0
            assert hasattr(policy, "lora_layers")

    def test_encode_prompts(self, mock_pipeline):
        """Test prompt encoding."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(device=device, enable_lora=False)

        # Mock tokenizer and encoder behavior
        policy.tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]])
        }
        policy.text_encoder.return_value = (torch.randn(1, 77, 768),)

        prompts = ["Test prompt"]
        embeddings = policy._encode_prompts(prompts)

        assert embeddings is not None
        assert embeddings.shape[0] == 2  # Unconditional + conditional

    def test_decode_latents(self, mock_pipeline):
        """Test latent decoding."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(device=device, enable_lora=False)

        # Mock VAE decoder
        mock_output = MagicMock()
        mock_output.sample = torch.randn(4, 3, 512, 512)
        policy.vae.decode.return_value = mock_output

        latents = torch.randn(4, 4, 64, 64)
        images = policy._decode_latents(latents)

        assert images is not None
        assert images.shape == (4, 3, 512, 512)
        assert images.min() >= 0
        assert images.max() <= 1

    def test_compute_log_prob(self, mock_pipeline):
        """Test log probability computation."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(device=device, enable_lora=False)

        # Set up scheduler with alpha values
        policy.pipeline.scheduler.alphas_cumprod = torch.linspace(0.999, 0.001, 1000)

        x_t = torch.randn(2, 4, 64, 64)
        noise = torch.randn(2, 4, 64, 64)
        timestep = 500
        x_t_prev = torch.randn(2, 4, 64, 64)

        log_prob = policy._compute_log_prob(x_t, noise, timestep, x_t_prev)

        assert log_prob is not None
        assert log_prob.shape == (2,)

    def test_generate_without_grad(self, mock_pipeline):
        """Test image generation without gradient tracking."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(device=device, enable_lora=False)

        # Mock necessary components
        policy.tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3], [1, 2, 3]])
        }
        policy.text_encoder.return_value = (torch.randn(2, 77, 768),)

        mock_output = MagicMock()
        mock_output.sample = torch.randn(2, 4, 64, 64)
        policy.unet.return_value = mock_output

        policy.pipeline.scheduler.timesteps = torch.tensor([999, 500, 0])
        policy.pipeline.scheduler.set_timesteps = MagicMock()

        mock_step_output = MagicMock()
        mock_step_output.prev_sample = torch.randn(2, 4, 64, 64)
        policy.pipeline.scheduler.step.return_value = mock_step_output

        mock_vae_output = MagicMock()
        mock_vae_output.sample = torch.randn(2, 3, 512, 512)
        policy.vae.decode.return_value = mock_vae_output

        prompts = ["Test 1", "Test 2"]
        images, traces = policy.generate(
            prompts=prompts,
            num_inference_steps=3,
            return_traces=True,
            requires_grad=False
        )

        assert images is not None
        assert traces is not None
        assert "latents" in traces
        assert "noise_preds" in traces

    def test_get_trainable_params(self, mock_pipeline):
        """Test getting trainable parameters."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(device=device, enable_lora=False)

        params = policy.get_trainable_params()
        assert isinstance(params, list)
        assert all(isinstance(p, nn.Parameter) for p in params)

    def test_state_dict_operations(self, mock_pipeline):
        """Test state dict save and load."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = Policy(device=device, enable_lora=False)

        # Get state dict
        state_dict = policy.state_dict()
        assert isinstance(state_dict, dict)

        # Create new policy and load state dict
        policy2 = Policy(device=device, enable_lora=False)
        policy2.load_state_dict(state_dict, strict=False)

    def test_scheduler_setup(self, mock_pipeline):
        """Test different scheduler types."""
        device = "cuda" if torch.cuda.is_available() else "cpu"

        for scheduler_type in ["ddim", "euler"]:
            policy = Policy(
                device=device,
                enable_lora=False,
                scheduler_type=scheduler_type
            )
            assert policy.pipeline.scheduler is not None


class TestCustomLoRA:
    """Test suite for custom LoRA implementations."""

    def test_lora_linear(self):
        """Test custom LoRA linear layer."""
        base_layer = nn.Linear(768, 512)
        lora_layer = CustomLoRALinear(
            base_layer,
            rank=4,
            alpha=1.0,
            dropout=0.1
        )

        # Check that base layer is frozen
        for param in base_layer.parameters():
            assert not param.requires_grad

        # Check LoRA parameters
        assert lora_layer.lora_A.shape == (768, 4)
        assert lora_layer.lora_B.shape == (4, 512)

        # Test forward pass
        x = torch.randn(32, 768)
        output = lora_layer(x)
        assert output.shape == (32, 512)

    def test_lora_conv2d(self):
        """Test custom LoRA Conv2d layer."""
        base_layer = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        lora_layer = CustomLoRAConv2d(
            base_layer,
            rank=8,
            alpha=16.0,
            dropout=0.0
        )

        # Check that base layer is frozen
        for param in base_layer.parameters():
            assert not param.requires_grad

        # Check LoRA convolution layers
        assert lora_layer.lora_A.in_channels == 256
        assert lora_layer.lora_A.out_channels == 8
        assert lora_layer.lora_B.in_channels == 8
        assert lora_layer.lora_B.out_channels == 512

        # Test forward pass
        x = torch.randn(4, 256, 64, 64)
        output = lora_layer(x)
        assert output.shape == (4, 512, 64, 64)

    def test_lora_scaling(self):
        """Test LoRA scaling factor."""
        base_layer = nn.Linear(128, 64)
        rank = 16
        alpha = 32.0

        lora_layer = CustomLoRALinear(
            base_layer,
            rank=rank,
            alpha=alpha
        )

        expected_scaling = alpha / rank
        assert lora_layer.scaling == expected_scaling

    def test_lora_with_dropout(self):
        """Test LoRA with dropout."""
        base_layer = nn.Linear(256, 128)
        lora_layer = CustomLoRALinear(
            base_layer,
            rank=8,
            alpha=8.0,
            dropout=0.5
        )

        # Check dropout is applied
        assert isinstance(lora_layer.dropout, nn.Dropout)
        assert lora_layer.dropout.p == 0.5

        # Test that output changes with dropout in training mode
        lora_layer.train()
        x = torch.randn(16, 256)

        outputs = []
        for _ in range(2):
            outputs.append(lora_layer(x))

        # Outputs should be different due to dropout
        assert not torch.allclose(outputs[0], outputs[1])

    def test_lora_without_dropout(self):
        """Test LoRA without dropout."""
        base_layer = nn.Linear(256, 128)
        lora_layer = CustomLoRALinear(
            base_layer,
            rank=8,
            alpha=8.0,
            dropout=0.0
        )

        # Check dropout is identity
        assert isinstance(lora_layer.dropout, nn.Identity)

        # Test that output is consistent
        lora_layer.eval()
        x = torch.randn(16, 256)

        output1 = lora_layer(x)
        output2 = lora_layer(x)

        assert torch.allclose(output1, output2)