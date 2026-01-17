"""Tests for KL divergence utilities."""

import pytest
import torch
import numpy as np

from core.kl import (
    KLController,
    AdaptiveKLController,
    compute_kl_divergence,
    compute_kl_penalty,
    compute_reverse_kl_divergence,
    compute_js_divergence,
    compute_trajectory_kl,
    estimate_kl_with_samples
)


class TestKLDivergence:
    """Test suite for KL divergence functions."""

    def test_compute_kl_divergence_basic(self):
        """Test basic KL divergence computation."""
        # Create log probabilities
        policy_log_probs = torch.log(torch.tensor([0.7, 0.2, 0.1]))
        reference_log_probs = torch.log(torch.tensor([0.5, 0.3, 0.2]))

        kl = compute_kl_divergence(policy_log_probs, reference_log_probs)

        assert isinstance(kl, torch.Tensor)
        assert kl.shape == ()  # Scalar

    def test_compute_kl_divergence_batch(self):
        """Test KL divergence with batched inputs."""
        batch_size = 4
        seq_len = 10

        policy_log_probs = torch.randn(seq_len, batch_size)
        reference_log_probs = torch.randn(seq_len, batch_size)

        # Test with summing over sequence
        kl = compute_kl_divergence(policy_log_probs, reference_log_probs, per_step=False)
        assert kl.shape == (batch_size,)

        # Test per-step KL
        kl_per_step = compute_kl_divergence(policy_log_probs, reference_log_probs, per_step=True)
        assert kl_per_step.shape == (seq_len, batch_size)

    def test_compute_kl_divergence_from_lists(self):
        """Test KL divergence from list inputs."""
        policy_log_probs = [torch.randn(4) for _ in range(5)]
        reference_log_probs = [torch.randn(4) for _ in range(5)]

        kl = compute_kl_divergence(policy_log_probs, reference_log_probs)
        assert isinstance(kl, torch.Tensor)
        assert kl.shape == (4,)

    def test_compute_kl_penalty_linear(self):
        """Test linear KL penalty."""
        kl_divergence = torch.tensor([0.1, 0.2, 0.3])
        kl_coeff = 0.5

        penalty = compute_kl_penalty(kl_divergence, kl_coeff, penalty_type="linear")

        expected = kl_coeff * kl_divergence
        assert torch.allclose(penalty, expected)

    def test_compute_kl_penalty_quadratic(self):
        """Test quadratic KL penalty."""
        kl_divergence = torch.tensor([0.1, 0.2, 0.3])
        kl_coeff = 0.5

        penalty = compute_kl_penalty(kl_divergence, kl_coeff, penalty_type="quadratic")

        expected = kl_coeff * (kl_divergence ** 2)
        assert torch.allclose(penalty, expected)

    def test_compute_kl_penalty_exponential(self):
        """Test exponential KL penalty."""
        kl_divergence = torch.tensor([0.1, 0.2, 0.3])
        kl_coeff = 0.5

        penalty = compute_kl_penalty(kl_divergence, kl_coeff, penalty_type="exponential")

        expected = kl_coeff * (torch.exp(kl_divergence) - 1)
        assert torch.allclose(penalty, expected)

    def test_compute_kl_penalty_hinge(self):
        """Test hinge KL penalty."""
        kl_divergence = torch.tensor([0.05, 0.15, 0.25])
        kl_coeff = 1.0

        penalty = compute_kl_penalty(kl_divergence, kl_coeff, penalty_type="hinge")

        # Hinge with threshold 0.1
        expected = torch.tensor([0.0, 0.05, 0.15])
        assert torch.allclose(penalty, expected, atol=1e-6)

    def test_compute_kl_penalty_with_clamp(self):
        """Test KL penalty with clamping."""
        kl_divergence = torch.tensor([0.1, 5.0, 10.0])
        kl_coeff = 1.0
        clamp_max = 2.0

        penalty = compute_kl_penalty(
            kl_divergence, kl_coeff, penalty_type="linear", clamp_max=clamp_max
        )

        # Values should be clamped
        assert penalty.max() <= clamp_max

    def test_compute_reverse_kl_divergence(self):
        """Test reverse KL divergence."""
        policy_log_probs = torch.log(torch.tensor([0.7, 0.2, 0.1]))
        reference_log_probs = torch.log(torch.tensor([0.5, 0.3, 0.2]))

        reverse_kl = compute_reverse_kl_divergence(
            policy_log_probs, reference_log_probs
        )

        assert isinstance(reverse_kl, torch.Tensor)
        assert reverse_kl.shape == ()

    def test_compute_js_divergence(self):
        """Test Jensen-Shannon divergence."""
        policy_log_probs = torch.log(torch.tensor([0.6, 0.3, 0.1]) + 1e-10)
        reference_log_probs = torch.log(torch.tensor([0.4, 0.4, 0.2]) + 1e-10)

        js_div = compute_js_divergence(policy_log_probs, reference_log_probs)

        assert isinstance(js_div, torch.Tensor)
        assert js_div >= 0  # JS divergence is non-negative
        # JS divergence is bounded by log(2) ≈ 0.693
        assert js_div <= 0.7

    def test_compute_trajectory_kl_gaussian(self):
        """Test trajectory KL with Gaussian approximation."""
        batch_size = 2
        seq_len = 5
        latent_dim = 4

        policy_traces = {
            "latents": [torch.randn(batch_size, latent_dim, 8, 8) for _ in range(seq_len)]
        }
        reference_traces = {
            "latents": [torch.randn(batch_size, latent_dim, 8, 8) for _ in range(seq_len)]
        }

        # Test mean reduction
        kl_mean = compute_trajectory_kl(
            policy_traces, reference_traces, reduction="mean", use_gaussian_kl=True
        )
        assert isinstance(kl_mean, torch.Tensor)
        assert kl_mean.shape == ()

        # Test sum reduction
        kl_sum = compute_trajectory_kl(
            policy_traces, reference_traces, reduction="sum", use_gaussian_kl=True
        )
        assert kl_sum > kl_mean  # Sum should be larger than mean

        # Test no reduction
        kl_none = compute_trajectory_kl(
            policy_traces, reference_traces, reduction="none", use_gaussian_kl=True
        )
        assert kl_none.shape == (seq_len, batch_size)

    def test_compute_trajectory_kl_log_probs(self):
        """Test trajectory KL with log probabilities."""
        batch_size = 2
        seq_len = 5

        policy_traces = {
            "latents": [torch.randn(batch_size, 4, 8, 8) for _ in range(seq_len)],
            "log_probs": [torch.randn(batch_size) for _ in range(seq_len)]
        }
        reference_traces = {
            "latents": [torch.randn(batch_size, 4, 8, 8) for _ in range(seq_len)],
            "log_probs": [torch.randn(batch_size) for _ in range(seq_len)]
        }

        kl = compute_trajectory_kl(
            policy_traces, reference_traces, reduction="mean", use_gaussian_kl=False
        )
        assert isinstance(kl, torch.Tensor)

    def test_estimate_kl_with_samples_nce(self):
        """Test KL estimation with NCE method."""
        batch_size = 32
        feature_dim = 128

        # Create samples from two different distributions
        policy_samples = torch.randn(batch_size, feature_dim) + 0.5
        reference_samples = torch.randn(batch_size, feature_dim) - 0.5

        kl_estimate = estimate_kl_with_samples(
            policy_samples, reference_samples, method="nce"
        )

        assert isinstance(kl_estimate, torch.Tensor)
        assert kl_estimate.shape == ()


class TestKLController:
    """Test suite for KL controller."""

    def test_kl_controller_initialization(self):
        """Test KL controller initialization."""
        controller = KLController(
            init_kl_coeff=0.01,
            target_kl=0.1,
            horizon=10000,
            adaptation_rate=1.01
        )

        assert controller.kl_coeff == 0.01
        assert controller.target_kl == 0.1
        assert len(controller.history) == 0

    def test_kl_controller_update(self):
        """Test KL controller adaptation."""
        controller = KLController(
            init_kl_coeff=0.01,
            target_kl=0.1,
            adaptation_rate=1.5
        )

        # Test increase when KL is too high
        high_kl = 0.2  # > 1.5 * target
        new_coeff = controller.update(high_kl)
        assert new_coeff > 0.01

        # Reset
        controller.kl_coeff = 0.01

        # Test decrease when KL is too low
        low_kl = 0.04  # < 0.5 * target
        new_coeff = controller.update(low_kl)
        assert new_coeff < 0.01

    def test_kl_controller_clamping(self):
        """Test KL coefficient clamping."""
        controller = KLController(init_kl_coeff=0.9)

        # Test upper bound
        controller.kl_coeff = 0.9
        new_coeff = controller.update(10.0)  # Very high KL
        assert new_coeff <= 1.0

        # Test lower bound
        controller.kl_coeff = 0.0002
        new_coeff = controller.update(0.001)  # Very low KL
        assert new_coeff >= 0.0001

    def test_kl_controller_get_coefficient(self):
        """Test getting KL coefficient with schedule."""
        controller = KLController(
            init_kl_coeff=0.1,
            horizon=1000
        )

        # Test scheduled decay
        coeff_0 = controller.get_coefficient(step=0)
        coeff_500 = controller.get_coefficient(step=500)
        coeff_900 = controller.get_coefficient(step=900)

        assert coeff_0 > coeff_500 > coeff_900

        # Test without step (returns current coefficient)
        current_coeff = controller.get_coefficient()
        assert current_coeff == controller.kl_coeff


class TestAdaptiveKLController:
    """Test suite for adaptive KL controller."""

    def test_adaptive_controller_constant(self):
        """Test constant strategy."""
        controller = AdaptiveKLController(
            init_kl_coeff=0.05,
            strategy="constant"
        )

        assert controller.get_coefficient(0) == 0.05
        assert controller.get_coefficient(1000) == 0.05
        assert controller.get_coefficient(5000) == 0.05

    def test_adaptive_controller_linear_decay(self):
        """Test linear decay strategy."""
        controller = AdaptiveKLController(
            init_kl_coeff=0.1,
            strategy="linear_decay",
            total_steps=2000,
            warmup_steps=500
        )

        # During warmup
        assert controller.get_coefficient(100) == 0.1

        # After warmup
        coeff_1000 = controller.get_coefficient(1000)
        coeff_1500 = controller.get_coefficient(1500)

        assert coeff_1000 > coeff_1500
        assert coeff_1500 > 0

    def test_adaptive_controller_cosine_decay(self):
        """Test cosine decay strategy."""
        controller = AdaptiveKLController(
            init_kl_coeff=0.1,
            strategy="cosine_decay",
            total_steps=2000,
            warmup_steps=500
        )

        # During warmup
        assert controller.get_coefficient(100) == 0.1

        # After warmup - should follow cosine curve
        coeff_750 = controller.get_coefficient(750)  # 1/4 through decay
        coeff_1250 = controller.get_coefficient(1250)  # 1/2 through decay

        assert 0 < coeff_1250 < coeff_750 < 0.1

    def test_adaptive_controller_exponential_decay(self):
        """Test exponential decay strategy."""
        controller = AdaptiveKLController(
            init_kl_coeff=0.1,
            strategy="exponential_decay",
            decay_rate=0.999
        )

        coeff_100 = controller.get_coefficient(100)
        coeff_1000 = controller.get_coefficient(1000)

        expected_100 = 0.1 * (0.999 ** 100)
        expected_1000 = 0.1 * (0.999 ** 1000)

        assert abs(coeff_100 - expected_100) < 1e-6
        assert abs(coeff_1000 - expected_1000) < 1e-6

    def test_adaptive_controller_bounds(self):
        """Test coefficient bounds."""
        controller = AdaptiveKLController(
            init_kl_coeff=0.1,
            strategy="linear_decay",
            min_kl_coeff=0.01,
            max_kl_coeff=0.5
        )

        # Should respect bounds
        controller.kl_coeff = 2.0
        coeff = controller.get_coefficient(0)
        assert coeff <= 0.5

        controller.kl_coeff = 0.0001
        controller.strategy = "adaptive"
        coeff = controller.get_coefficient(0)
        assert coeff >= 0.01

    def test_adaptive_controller_reset(self):
        """Test controller reset."""
        controller = AdaptiveKLController(
            init_kl_coeff=0.1,
            strategy="adaptive"
        )

        # Update and add history
        controller.update(0.2)
        controller.update(0.3)
        assert len(controller.history) == 2
        assert controller.kl_coeff != 0.1

        # Reset
        controller.reset()
        assert len(controller.history) == 0
        assert controller.kl_coeff == 0.1