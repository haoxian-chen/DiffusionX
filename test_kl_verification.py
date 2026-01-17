#!/usr/bin/env python3
"""Verification test for KL divergence implementation."""

import numpy as np
import sys
sys.path.insert(0, '.')

# Test 1: Basic import without torch
print("=" * 60)
print("TEST 1: Testing KL divergence without torch dependency")
print("=" * 60)

from core.kl import compute_kl_divergence

# Test 2: KL divergence returns scalar
print("\nTEST 2: Verify KL divergence returns scalar values")
print("-" * 40)

# Test case 1: Identical distributions should return 0
log_probs1 = np.array([-1.5, -2.0, -1.8])
log_probs2 = np.array([-1.5, -2.0, -1.8])
kl = compute_kl_divergence(log_probs1, log_probs2)
print(f"Identical distributions: KL = {kl}")
print(f"Type: {type(kl)}, Expected: scalar close to 0.0")
print(f"✓ PASS" if isinstance(kl, (float, int)) and abs(kl) < 1e-10 else "✗ FAIL")

# Test case 2: Different distributions should return positive scalar
log_probs1 = np.array([-1.0, -2.0, -3.0])
log_probs2 = np.array([-1.5, -2.5, -3.5])
kl = compute_kl_divergence(log_probs1, log_probs2)
print(f"\nDifferent distributions: KL = {kl}")
print(f"Type: {type(kl)}, Expected: positive scalar")
print(f"✓ PASS" if isinstance(kl, (float, int)) and kl > 0 else "✗ FAIL")

# Test case 3: Verify mathematical formula
print("\nTEST 3: Verify mathematical formula KL(P||Q) = E_P[log(P/Q)]")
print("-" * 40)
# For log probabilities: KL = mean(log_P - log_Q)
log_p = np.array([-1.0, -2.0, -1.5, -2.5])
log_q = np.array([-1.2, -2.3, -1.8, -2.2])
expected_kl = np.mean(log_p - log_q)
computed_kl = compute_kl_divergence(log_p, log_q)
print(f"Manual calculation: {expected_kl}")
print(f"Function output: {computed_kl}")
print(f"✓ PASS" if abs(expected_kl - computed_kl) < 1e-10 else "✗ FAIL")

# Test case 4: Multi-dimensional input (trajectory)
print("\nTEST 4: Multi-dimensional input handling")
print("-" * 40)
# Shape: (trajectory_length=3, batch_size=2)
trajectory_log_p = np.array([
    [-1.0, -1.5],
    [-2.0, -2.5],
    [-1.5, -2.0]
])
trajectory_log_q = np.array([
    [-1.2, -1.7],
    [-2.2, -2.7],
    [-1.7, -2.2]
])

kl = compute_kl_divergence(trajectory_log_p, trajectory_log_q)
print(f"Trajectory KL: {kl}")
print(f"Type: {type(kl)}, Expected: scalar")
print(f"✓ PASS" if isinstance(kl, (float, int)) else "✗ FAIL")

# Test case 5: Edge cases
print("\nTEST 5: Edge cases")
print("-" * 40)
# Very small differences
log_p = np.array([-10.0, -10.0, -10.0])
log_q = np.array([-10.00001, -10.00001, -10.00001])
kl = compute_kl_divergence(log_p, log_q)
print(f"Very small difference: KL = {kl}")
print(f"✓ PASS" if isinstance(kl, (float, int)) and kl >= 0 else "✗ FAIL")

print("\n" + "=" * 60)
print("VERIFICATION SUMMARY")
print("=" * 60)

# Try with torch if available
try:
    import torch
    print("\nTesting with PyTorch tensors...")
    log_p_torch = torch.tensor([-1.0, -2.0, -1.5])
    log_q_torch = torch.tensor([-1.2, -2.3, -1.8])
    kl_torch = compute_kl_divergence(log_p_torch, log_q_torch)
    print(f"PyTorch KL: {kl_torch}")
    print(f"Type: {type(kl_torch).__name__}")
    print(f"✓ Returns scalar tensor" if kl_torch.dim() == 0 else "✗ Returns vector!")
except ImportError:
    print("\nPyTorch not available - numpy tests only")