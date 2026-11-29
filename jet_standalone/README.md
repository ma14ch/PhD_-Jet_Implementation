# JET: Standalone Implementation

A complete, self-contained PyTorch implementation of the **JET (Joint Energy-based Training)** normalizing flow model.

## Features

- **Zero external dependencies** (only `torch` and `einops`)
- **Complete implementation** in a single file (`jet.py`)
- **Exact identity initialization** - model starts as perfect identity transform
- **Perfect invertibility** - forward + inverse = identity (numerically exact)
- **Configurable architecture** - patch size, coupling layers, transformer depth/width
- **Both channel and spatial coupling** - as described in the paper

## Installation

```bash
pip install torch einops
```

## Quick Start

```python
import torch as t
from jet import Jet

# Paper default configuration (64x64 images)
model = Jet(
    patch_size=4,
    patch_dim=48,
    n_patches=256,
    img_dims=(64, 64),
    coupling_layers=32,
    block_depth=2,
    block_width=512,
    num_heads=8,
    scale_factor=2.0,
)

# Forward pass: image -> latent
x = t.randn(2, 64, 64, 3)  # (batch, height, width, channels)
z, logdet = model.forward(x)

# Inverse pass: latent -> image
x_recon, logdet_inv = model.inverse(z)

# Sample from prior
z_sample = t.randn(2, 256, 48)
x_sample, _ = model.inverse(z_sample)
```

## Architecture Overview

### Coupling Flow Structure

JET uses a **patch-based coupling flow** with alternating coupling types:

1. **Channel Coupling** (4 layers): Mixes channels within each patch using learned permutations
2. **Spatial Coupling** (1 layer): Mixes patches using checkerboard/stripe patterns
3. **Repeated** for `coupling_layers` total (default 32 = 6 cycles of 4+1)

### Each Coupling Layer

```
Input (B, n_patches, patch_dim)
    │
    ├─ Split into x1, x2 (half channels or half patches)
    │
    ├─ DNN(x1) → bias, raw_scale
    │           scale = sigmoid(raw_scale) * scale_factor
    │
    ├─ x2' = (x2 + bias) * scale
    │
    └─ Merge x1, x2' → Output
```

### DNN (Transformer-based)

- Input projection: `patch_dim/2` → `block_width`
- Learned positional embeddings
- `block_depth` Transformer encoder blocks
- Output projection: `block_width` → `patch_dim` (split into bias/scale)
- **Zero-initialized output** for identity at initialization

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `patch_size` | 4 | Patch size in pixels |
| `patch_dim` | 48 | Patch dimension (must be even) |
| `n_patches` | 256 | Number of patches (H/ps × W/ps) |
| `img_dims` | (64, 64) | Input image dimensions |
| `coupling_layers` | 32 | Total coupling layers |
| `block_depth` | 2 | Transformer depth per coupling |
| `block_width` | 512 | Transformer width |
| `num_heads` | 8 | Attention heads |
| `scale_factor` | 2.0 | Max scale for affine coupling |
| `coupling_types` | 4×channel, 1×spatial | Coupling type pattern |
| `spatial_coupling_projs` | checkerboard±, vstripes±, hstripes± | Spatial patterns |

## MNIST Configuration

For 28×28 grayscale images:

```python
model = Jet(
    patch_size=2,
    patch_dim=4,        # 2×2×1
    n_patches=196,      # 14×14
    img_dims=(28, 28),
    coupling_layers=8,
    block_depth=1,
    block_width=128,
    num_heads=4,
)
```

## Training Loop (Minimal Example)

```python
optimizer = t.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

for epoch in range(epochs):
    for x_batch in dataloader:
        # Preprocess: [0, 1] → [-1, 1] + dequantization noise
        x = x_batch * 2 - 1 + t.rand_like(x_batch) / 128.0

        # Forward pass
        z, logdet = model.forward(x)

        # NLL = -log p(z) - logdet
        # For standard normal prior: -log p(z) = 0.5 * (z^2 + log(2π))
        gaussian_nll = 0.5 * (z**2 + t.log(t.tensor(2 * t.pi))).sum(dim=(1, 2))
        dequant_nll = t.log(t.tensor(128.0)) * z.shape[1] * z.shape[2]
        nll = gaussian_nll + dequant_nll - logdet.squeeze(-1)

        loss = nll.mean()

        optimizer.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
```

## Verification

Run the test suite:

```bash
python test_jet.py
```

Expected output:
- Reconstruction error: `0.000000`
- Logdet consistency: `0.000000`
- Identity at init: `0.000000`

## Paper Reference

This implementation is based on the JET normalizing flow architecture as described in the original paper and the official JAX implementation in `big_vision/models/proj/jet/jet.py`.

Key properties preserved from the official implementation:
- Exact identity initialization (zero-initialized final projection)
- Affine coupling with sigmoid scale bounded by `scale_factor`
- High-precision einsums for permutation matrices (`torch.set_float32_matmul_precision("highest")`)
- Same coupling mask constructions (channel permutations, spatial checkerboard/stripes)
- Transformer initialization (Xavier for attention, normal for positional embeddings)

## License

This implementation is derived from the Apache-2.0 licensed `btrude/jet-pytorch` which is a port of the Google Research `big_vision` JET implementation.