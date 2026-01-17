#!/usr/bin/env python3
"""TRULY minimal import test - WITHOUT torch available."""

import sys
import os

# Remove torch from modules to simulate it not being installed
modules_to_block = ['torch', 'torchvision', 'diffusers', 'transformers', 'scipy']
for mod in modules_to_block:
    if mod in sys.modules:
        del sys.modules[mod]

# Block torch import entirely
import builtins
real_import = builtins.__import__

def mock_import(name, *args, **kwargs):
    """Mock import to simulate missing dependencies."""
    if any(name.startswith(blocked) for blocked in modules_to_block):
        raise ImportError(f"No module named '{name}' (simulated for testing)")
    return real_import(name, *args, **kwargs)

builtins.__import__ = mock_import

print("="*60)
print("TRULY MINIMAL IMPORT TEST")
print("(Simulating environment WITHOUT torch/diffusers/scipy)")
print("="*60)
print()

# Test 1: Can we import registry?
print("Test 1: Import registry module")
print("-"*40)
try:
    import registry
    print("✓ Registry module imports")
except ImportError as e:
    print(f"✗ Cannot import registry: {e}")
    sys.exit(1)

# Test 2: Can we use registry functions?
print()
print("Test 2: Use registry functions")
print("-"*40)
try:
    # This should work WITHOUT importing torch
    funcs = ['register_algo', 'register_config']
    for func in funcs:
        if hasattr(registry, func):
            print(f"✓ {func} exists")
        else:
            print(f"✗ {func} missing")
except Exception as e:
    print(f"✗ Error checking functions: {e}")

# Test 3: Can we list algorithms without importing torch?
print()
print("Test 3: List algorithms (THE CRITICAL TEST)")
print("-"*40)
try:
    algos = registry.list_algorithms()
    print(f"✓ list_algorithms() works WITHOUT torch!")
    print(f"  Found {len(algos)} algorithms: {algos}")
    print()
    print("SUCCESS: Package truly works without ML dependencies!")
except ImportError as e:
    print(f"✗ FAIL: list_algorithms() requires dependencies:")
    print(f"  {e}")
    print()
    print("VERDICT: Package LIES about optional dependencies!")
except Exception as e:
    print(f"✗ FAIL: Unexpected error: {e}")

# Test 4: Can we import the main package?
print()
print("Test 4: Import main package")
print("-"*40)
try:
    import __init__ as diffusionx
    print("✓ Main package imports")
    print(f"  Version: {diffusionx.__version__}")

    # Can we use registry from main package?
    if hasattr(diffusionx, 'list_algorithms'):
        try:
            algos = diffusionx.list_algorithms()
            print(f"✓ Can list algorithms from main package")
        except:
            print(f"✗ list_algorithms fails from main package")
except ImportError as e:
    print(f"✗ Cannot import main package: {e}")

print()
print("="*60)
print("FINAL VERDICT:")
print("="*60)

# Restore normal import
builtins.__import__ = real_import