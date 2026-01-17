#!/usr/bin/env python3
"""Verification test for reward models."""

import numpy as np
import sys
sys.path.insert(0, '.')

print("=" * 60)
print("TEST: Reward Model Functionality Verification")
print("=" * 60)

# Import directly to avoid torch dependency
from core.reward import SimpleStatisticalReward

print("\n1. Testing SimpleStatisticalReward instantiation...")
try:
    reward_model = SimpleStatisticalReward()
    print("✓ PASS: Model instantiated successfully")
except Exception as e:
    print(f"✗ FAIL: {e}")
    sys.exit(1)

print("\n2. Testing with numpy array inputs...")
# Create a simple test image (RGB, 64x64)
test_image = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
test_prompts = ["A beautiful sunset"]

try:
    scores = reward_model([test_image], test_prompts)
    print(f"Scores: {scores}")
    print(f"Type: {type(scores)}, Score type: {type(scores[0])}")

    # Verify it returns meaningful scores
    if isinstance(scores, list) and len(scores) == 1:
        score = scores[0]
        if isinstance(score, (float, int)) and 0 <= score <= 10:
            print(f"✓ PASS: Returns meaningful score in [0, 10] range: {score}")
        else:
            print(f"✗ FAIL: Score out of expected range: {score}")
    else:
        print(f"✗ FAIL: Unexpected return format")
except ImportError as e:
    print(f"✗ FAIL: Missing dependency - {e}")
    print("Note: SimpleStatisticalReward requires scipy for image processing")
except Exception as e:
    print(f"✗ FAIL: {e}")

print("\n3. Testing with batch of images...")
# Create batch of test images
batch_images = [
    np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8),
    np.ones((64, 64, 3), dtype=np.uint8) * 128,  # Gray image
    np.zeros((64, 64, 3), dtype=np.uint8),  # Black image
]
batch_prompts = ["Image 1", "Image 2", "Image 3"]

try:
    scores = reward_model(batch_images, batch_prompts)
    print(f"Batch scores: {scores}")

    if len(scores) == 3:
        print("✓ PASS: Returns correct number of scores")

        # Check if scores are different (not random)
        if len(set(scores)) > 1:
            print("✓ PASS: Scores vary based on image content")
        else:
            print("⚠ WARNING: All scores are identical")
    else:
        print(f"✗ FAIL: Expected 3 scores, got {len(scores)}")

except Exception as e:
    print(f"✗ FAIL: {e}")

print("\n4. Testing determinism...")
# Same image should give same score
test_img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
try:
    score1 = reward_model([test_img], ["test"])[0]
    score2 = reward_model([test_img], ["test"])[0]

    if abs(score1 - score2) < 1e-6:
        print(f"✓ PASS: Deterministic scores: {score1} == {score2}")
    else:
        print(f"✗ FAIL: Non-deterministic: {score1} != {score2}")
except Exception as e:
    print(f"✗ FAIL: {e}")

print("\n" + "=" * 60)
print("REWARD MODEL VERIFICATION SUMMARY")
print("=" * 60)

# Test that it's honest about being a simplified model
print("\n5. Checking documentation honesty...")
if "simple" in SimpleStatisticalReward.__doc__.lower() or "working" in SimpleStatisticalReward.__doc__.lower():
    print("✓ PASS: Model is honest about being a simple implementation")
else:
    print("⚠ WARNING: Model documentation may be misleading")