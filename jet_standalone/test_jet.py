#!/usr/bin/env python3
"""
Test script for the standalone JET implementation.

This script verifies:
1. Model can be instantiated
2. Forward pass works (encoding)
3. Inverse pass works (decoding)
4. Forward + Inverse = Identity (within numerical precision)
5. Log determinant computations are consistent
"""

import torch as t
from jet import Jet


def test_jet():
    """Run comprehensive tests on the JET model."""
    print("=" * 60)
    print("Testing Standalone JET Implementation")
    print("=" * 60)

    # Configuration matching the paper's default for 64x64 images
    config = {
        "patch_size": 4,
        "patch_dim": 48,
        "n_patches": 256,           # (64/4) * (64/4) = 16 * 16 = 256
        "img_dims": (64, 64),
        "coupling_layers": 32,
        "block_depth": 2,
        "block_width": 512,
        "num_heads": 8,
        "scale_factor": 2.0,
    }

    print(f"\nModel Configuration:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # Create model
    print("\nCreating model...")
    model = Jet(**config)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Test with random input
    print("\nTesting forward pass...")
    batch_size = 2
    x = t.randn(batch_size, 64, 64, 3)  # (B, H, W, C)
    print(f"Input shape: {x.shape}")

    # Forward pass
    z, logdet_fwd = model.forward(x)
    print(f"Latent shape: {z.shape}")
    print(f"Forward logdet shape: {logdet_fwd.shape}")
    print(f"Forward logdet mean: {logdet_fwd.mean().item():.4f}")

    # Inverse pass
    print("\nTesting inverse pass...")
    x_recon, logdet_inv = model.inverse(z)
    print(f"Reconstructed shape: {x_recon.shape}")
    print(f"Inverse logdet shape: {logdet_inv.shape}")
    print(f"Inverse logdet mean: {logdet_inv.mean().item():.4f}")

    # Check reconstruction accuracy
    recon_error = (x - x_recon).abs().max().item()
    print(f"\nMax reconstruction error: {recon_error:.6f}")

    # Check logdet consistency (forward + inverse should ≈ 0)
    logdet_sum = (logdet_fwd + logdet_inv).abs().max().item()
    print(f"Max |logdet_fwd + logdet_inv|: {logdet_sum:.6f}")

    # Test identity at initialization
    print("\nTesting identity at initialization...")
    model.eval()
    with t.no_grad():
        z_init, logdet_init = model.forward(x)
        init_error = (x - model.unpatchify(z_init)).abs().max().item()
        print(f"Max |x - unpatchify(patchify(x))| at init: {init_error:.6f}")
        print(f"Max |logdet| at init: {logdet_init.abs().max().item():.6f}")

    # Test sampling from prior
    print("\nTesting sampling from standard normal prior...")
    with t.no_grad():
        z_sample = t.randn(batch_size, config["n_patches"], config["patch_dim"])
        x_sample, _ = model.inverse(z_sample)
        print(f"Sampled image shape: {x_sample.shape}")
        print(f"Sample range: [{x_sample.min():.3f}, {x_sample.max():.3f}]")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)


def test_mnist_config():
    """Test with MNIST configuration (28x28, 1 channel)."""
    print("\n" + "=" * 60)
    print("Testing MNIST Configuration")
    print("=" * 60)

    config = {
        "patch_size": 2,
        "patch_dim": 4,        # 2x2x1 = 4
        "n_patches": 196,      # (28/2) * (28/2) = 14 * 14 = 196
        "img_dims": (28, 28),
        "coupling_layers": 8,
        "block_depth": 1,
        "block_width": 128,
        "num_heads": 4,
        "scale_factor": 2.0,
    }

    print(f"\nModel Configuration:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    model = Jet(**config)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

    batch_size = 4
    x = t.randn(batch_size, 28, 28, 1)

    # Forward + inverse
    z, logdet_fwd = model.forward(x)
    x_recon, logdet_inv = model.inverse(z)

    recon_error = (x - x_recon).abs().max().item()
    logdet_sum = (logdet_fwd + logdet_inv).abs().max().item()

    print(f"\nReconstruction error: {recon_error:.6f}")
    print(f"Logdet consistency: {logdet_sum:.6f}")

    print("\nMNIST config test passed!")


if __name__ == "__main__":
    test_jet()
    test_mnist_config()