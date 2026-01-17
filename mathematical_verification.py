#!/usr/bin/env python3
"""Comprehensive mathematical verification of the KL divergence implementation."""

import numpy as np
import torch
import sys
sys.path.insert(0, '.')

from core.kl import compute_kl_divergence

print("=" * 80)
print("MATHEMATICAL VERIFICATION OF KL DIVERGENCE IMPLEMENTATION")
print("=" * 80)

def test_categorical_kl():
    """Test exact KL divergence for categorical distributions."""
    print("\n1. TESTING CATEGORICAL KL DIVERGENCE")
    print("-" * 40)

    # Create two proper probability distributions
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.5, 0.3, 0.2])

    # Convert to log probabilities
    log_p = np.log(p)
    log_q = np.log(q)

    # Compute KL manually using the exact formula
    # KL(P||Q) = Σ P(x) * log(P(x)/Q(x))
    kl_manual = np.sum(p * (log_p - log_q))

    # Compute using the function
    kl_computed = compute_kl_divergence(log_p, log_q)

    print(f"Probability distributions:")
    print(f"  P = {p}")
    print(f"  Q = {q}")
    print(f"Manual KL(P||Q) = Σ P(x) * log(P(x)/Q(x)) = {kl_manual:.6f}")
    print(f"Function output: {kl_computed:.6f}")
    print(f"Difference: {abs(kl_manual - kl_computed):.2e}")

    # The function should detect it's a categorical distribution
    return abs(kl_manual - kl_computed) < 1e-6

def test_sample_based_kl():
    """Test sample-based KL divergence (for continuous distributions)."""
    print("\n2. TESTING SAMPLE-BASED KL (CONTINUOUS DISTRIBUTIONS)")
    print("-" * 40)

    # For continuous distributions with samples from P
    # KL(P||Q) ≈ E_P[log P(x) - log Q(x)] = mean(log_p - log_q)

    # Simulate log probabilities from a trajectory
    np.random.seed(42)
    batch_size = 4
    trajectory_length = 10

    # Shape: (trajectory_length, batch_size)
    log_p_samples = np.random.randn(trajectory_length, batch_size) - 1.0
    log_q_samples = log_p_samples - 0.5  # Q has lower log probs

    # Manual calculation: mean over trajectory for each sample
    log_ratio = log_p_samples - log_q_samples  # Shape: (T, B)
    kl_per_sample_manual = np.mean(log_ratio, axis=0)  # Shape: (B,)

    # Compute using function
    kl_computed = compute_kl_divergence(log_p_samples, log_q_samples)

    print(f"Input shape: {log_p_samples.shape}")
    print(f"Manual KL per sample: {kl_per_sample_manual}")
    print(f"Function output: {kl_computed}")
    print(f"Function output shape: {np.array(kl_computed).shape if hasattr(kl_computed, 'shape') else 'scalar'}")

    # The function should return per-sample KL
    if isinstance(kl_computed, np.ndarray):
        diff = np.abs(kl_per_sample_manual - kl_computed)
        print(f"Max difference: {np.max(diff):.2e}")
        return np.max(diff) < 1e-6
    else:
        print("ERROR: Expected per-sample vector, got scalar")
        return False

def test_identical_distributions():
    """Test that identical distributions yield KL = 0."""
    print("\n3. TESTING KL(P||P) = 0 PROPERTY")
    print("-" * 40)

    # Test with various shapes
    test_cases = [
        ("1D", np.array([-1.0, -2.0, -3.0])),
        ("2D trajectory", np.random.randn(5, 3)),
        ("Categorical", np.log([0.3, 0.5, 0.2]))
    ]

    all_pass = True
    for name, log_probs in test_cases:
        kl = compute_kl_divergence(log_probs, log_probs)

        # Check if scalar or array
        if isinstance(kl, np.ndarray):
            kl_values = kl.flatten()
            max_kl = np.max(np.abs(kl_values))
            print(f"{name}: max|KL| = {max_kl:.2e}")
            passed = max_kl < 1e-10
        else:
            print(f"{name}: KL = {kl:.2e}")
            passed = abs(kl) < 1e-10

        if not passed:
            print(f"  FAILED: KL(P||P) should be 0!")
            all_pass = False

    return all_pass

def test_non_negativity():
    """Test that KL divergence is always non-negative."""
    print("\n4. TESTING KL ≥ 0 PROPERTY")
    print("-" * 40)

    np.random.seed(123)

    test_cases = []
    for _ in range(5):
        # Random log probabilities
        log_p = np.random.randn(10) - 2.0
        log_q = np.random.randn(10) - 2.0
        test_cases.append((log_p, log_q))

    all_positive = True
    for i, (log_p, log_q) in enumerate(test_cases):
        kl = compute_kl_divergence(log_p, log_q)

        if isinstance(kl, np.ndarray):
            min_kl = np.min(kl)
            print(f"Test {i+1}: min(KL) = {min_kl:.6f}")
            if min_kl < -1e-10:
                print(f"  FAILED: KL should be non-negative!")
                all_positive = False
        else:
            print(f"Test {i+1}: KL = {kl:.6f}")
            if kl < -1e-10:
                print(f"  FAILED: KL should be non-negative!")
                all_positive = False

    return all_positive

def test_torch_consistency():
    """Test that PyTorch and NumPy implementations are consistent."""
    print("\n5. TESTING PYTORCH VS NUMPY CONSISTENCY")
    print("-" * 40)

    # Test data
    np.random.seed(42)
    log_p_np = np.random.randn(5, 3) - 1.0
    log_q_np = np.random.randn(5, 3) - 1.5

    # NumPy computation
    kl_numpy = compute_kl_divergence(log_p_np, log_q_np)

    # PyTorch computation
    log_p_torch = torch.tensor(log_p_np, dtype=torch.float32)
    log_q_torch = torch.tensor(log_q_np, dtype=torch.float32)
    kl_torch = compute_kl_divergence(log_p_torch, log_q_torch)

    print(f"Input shape: {log_p_np.shape}")
    print(f"NumPy KL: {kl_numpy}")
    print(f"PyTorch KL: {kl_torch}")

    # Convert torch to numpy for comparison
    if isinstance(kl_torch, torch.Tensor):
        kl_torch_np = kl_torch.detach().cpu().numpy()
    else:
        kl_torch_np = kl_torch

    if isinstance(kl_numpy, np.ndarray) and isinstance(kl_torch_np, np.ndarray):
        diff = np.abs(kl_numpy - kl_torch_np)
        print(f"Max difference: {np.max(diff):.2e}")
        return np.max(diff) < 1e-6
    elif not isinstance(kl_numpy, np.ndarray) and not isinstance(kl_torch_np, np.ndarray):
        diff = abs(kl_numpy - kl_torch_np)
        print(f"Difference: {diff:.2e}")
        return diff < 1e-6
    else:
        print("ERROR: Inconsistent output types!")
        return False

def test_return_mean_parameter():
    """Test the return_mean parameter."""
    print("\n6. TESTING return_mean PARAMETER")
    print("-" * 40)

    # 2D input: (trajectory, batch)
    log_p = torch.randn(10, 4)
    log_q = torch.randn(10, 4)

    # Default: should return per-sample
    kl_default = compute_kl_divergence(log_p, log_q)
    print(f"Default output shape: {kl_default.shape}")
    print(f"Default output: {kl_default}")

    # With return_mean=True: should return scalar
    kl_mean = compute_kl_divergence(log_p, log_q, return_mean=True)
    print(f"With return_mean=True: {kl_mean}")
    print(f"Is scalar? {kl_mean.dim() == 0}")

    # With return_mean=False: should return per-sample
    kl_no_mean = compute_kl_divergence(log_p, log_q, return_mean=False)
    print(f"With return_mean=False shape: {kl_no_mean.shape}")

    # Check consistency
    manual_mean = kl_default.mean()
    print(f"Manual mean of default: {manual_mean}")
    print(f"Difference from return_mean=True: {abs(manual_mean - kl_mean):.2e}")

    return kl_mean.dim() == 0 and abs(manual_mean - kl_mean) < 1e-6

# Run all tests
print("\n" + "=" * 80)
print("TEST RESULTS")
print("=" * 80)

results = {
    "Categorical KL": test_categorical_kl(),
    "Sample-based KL": test_sample_based_kl(),
    "KL(P||P) = 0": test_identical_distributions(),
    "KL ≥ 0": test_non_negativity(),
    "PyTorch/NumPy consistency": test_torch_consistency(),
    "return_mean parameter": test_return_mean_parameter(),
}

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

for test_name, passed in results.items():
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"{test_name:30s} {status}")

all_passed = all(results.values())
print("\n" + ("All tests passed!" if all_passed else "Some tests failed!"))
print("=" * 80)