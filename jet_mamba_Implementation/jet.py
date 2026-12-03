"""
JET: A Modern Transformer-Based Normalizing Flow (PyTorch).

Paper: Kolesnikov, Susano Pinto, Tschannen.
"Jet: A Modern Transformer-Based Normalizing Flow", arXiv:2412.15129.

This is the self-contained PyTorch port vendored from
``jet_standalone/jet.py``. Inputs are channels-last: ``(B, H, W, C)``.
The default configuration is the paper's 64x64 setup (patch 4 -> 256 tokens
of dimension 48).

This file is a standalone, self-contained implementation with no external
dependencies other than PyTorch and einops.

Architecture:
- Patch-based coupling flow with alternating channel and spatial coupling layers
- Each coupling layer uses a bidirectional Mamba backbone for scale/bias prediction
- Supports both forward (encoding) and inverse (decoding/sampling) passes
- Exact identity initialization for stable training
"""

from contextlib import contextmanager
from typing import Optional, Tuple

import einops
import torch as t
import torch.nn as nn
import torch.nn.init as init
from torch import autocast

try:
    from .mamba import MambaDNN
except ImportError:  # running the script directly from this folder
    from mamba import MambaDNN


def get_channel_coupling(layers: int, channels: int) -> t.Tensor:
    """
    Create channel coupling permutation matrices.

    Each layer gets a random permutation of channels, split into two halves
    for the coupling transform.

    Args:
        layers: Number of coupling layers
        channels: Number of channels (must be even)

    Returns:
        Tensor of shape (layers, channels, channels) with permutation matrices
    """
    w = t.zeros((layers, channels, channels))
    generator = t.Generator()
    generator.manual_seed(0)

    for i in range(layers):
        p = t.randperm(channels, generator=generator)
        row_idx = t.ones(channels, dtype=t.long) * i
        col_idx = t.arange(channels)
        w[row_idx, p, col_idx] = 1.0
    return w


def get_spatial_coupling(
    layers: int,
    patch_size: int,
    height: int,
    width: int,
    proj_coupling_types: Tuple[str, ...]
) -> t.Tensor:
    """
    Create spatial coupling permutation matrices.

    Spatial coupling mixes patches (tokens) rather than channels.
    Uses various patterns: checkerboard, vertical stripes, horizontal stripes.

    Args:
        layers: Number of spatial coupling layers
        patch_size: Size of each patch
        height: Image height
        width: Image width
        proj_coupling_types: Tuple of projection types for each layer

    Returns:
        Tensor of shape (layers, n_patches, n_patches) with permutation matrices
    """
    nh = height // patch_size
    nw = width // patch_size
    n = nh * nw
    w = t.zeros((layers, n, n))

    if n % 2:
        raise ValueError("spatial coupling requires an even number of patches")

    for i in range(layers):
        if i >= len(proj_coupling_types):
            kind = "checkerboard"
        else:
            kind = proj_coupling_types[i]

        if kind.startswith("vstripes"):
            idx1 = t.arange(0, n, 2)
            idx2 = t.arange(1, n, 2)
        elif kind.startswith("hstripes"):
            idx1 = t.nonzero((t.arange(n) // nw) % 2 == 0, as_tuple=True)[0]
            idx2 = t.nonzero((t.arange(n) // nw) % 2 == 1, as_tuple=True)[0]
        elif kind.startswith("checkerboard"):
            vals = t.arange(nh).reshape(nh, 1) + t.arange(nw).reshape(1, nw)
            idx1 = t.nonzero((vals.flatten() % 2) == 0, as_tuple=True)[0]
            idx2 = t.nonzero((vals.flatten() % 2) == 1, as_tuple=True)[0]
        else:
            raise ValueError(f"unknown spatial coupling projection: {kind}")

        if kind.endswith("-inv"):
            idx1, idx2 = idx2, idx1

        w[i, idx1, t.arange(n // 2)] = 1
        w[i, idx2, t.arange(n // 2, n)] = 1
    return w


@contextmanager
def precision(precision: str):
    """Context manager for setting matrix multiplication precision."""
    prev = t.get_float32_matmul_precision()
    try:
        t.set_float32_matmul_precision(precision)
        yield
    finally:
        t.set_float32_matmul_precision(prev)


class Jet(nn.Module):
    """
    JET Normalizing Flow Model with Mamba coupling backbones.

    A patch-based coupling flow that alternates between channel and spatial
    coupling layers. Each coupling layer uses a bidirectional Mamba block to
    predict scale and bias parameters for the affine transformation.

    Args:
        patch_size: Size of image patches (default: 4)
        patch_dim: Dimension of each patch (must be even, default: 48)
        n_patches: Number of patches (default: 256)
        img_dims: Image dimensions (H, W) (default: (64, 64))
        coupling_layers: Number of coupling layers (default: 16)
        block_depth: Number of Mamba blocks per coupling (default: 4)
        block_width: Mamba model width (default: 256)
        mamba_d_state: SSM state size per channel (default: 16)
        mamba_expand: Expansion factor for the Mamba inner dimension (default: 2)
        mamba_bidirectional: Scan forward and backward and sum (default: True)
        mamba_scan_chunk: Chunk length for the triangular selective scan (default: 8)
        mamba_conv_kernel: Causal depthwise conv kernel inside Mamba (default: 4)
        mamba_dt_rank: Low-rank size for delta; None means ceil(width / 16)
        mamba_checkpointing: Recompute Mamba blocks in backward to save memory
        scale_factor: Maximum scale factor for affine coupling (default: 2.0)
        coupling_types: Types of coupling layers (default: 4 channel + 1 spatial)
        spatial_coupling_projs: Spatial projection patterns (default: checkerboard, vstripes, hstripes)
    """

    def __init__(
        self,
        patch_size: int = 4,
        patch_dim: int = 48,
        n_patches: int = 256,
        img_dims: Tuple[int, int] = (64, 64),
        coupling_layers: int = 16,
        block_depth: int = 4,
        block_width: int = 256,
        mamba_d_state: int = 16,
        mamba_expand: int = 2,
        mamba_bidirectional: bool = True,
        mamba_scan_chunk: int = 8,
        mamba_conv_kernel: int = 4,
        mamba_dt_rank: Optional[int] = None,
        mamba_checkpointing: bool = False,
        scale_factor: float = 2.0,
        coupling_types: Tuple[str, ...] = (
            "channels", "channels",
            "channels", "channels",
            "spatial",
        ),
        spatial_coupling_projs: Tuple[str, ...] = (
            "checkerboard", "checkerboard-inv",
            "vstripes", "vstripes-inv",
            "hstripes", "hstripes-inv",
        )
    ):
        super().__init__()

        # Validation
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if patch_dim % 2:
            raise ValueError("patch_dim must be even for affine coupling")
        if block_width <= 0 or block_depth <= 0:
            raise ValueError("block_width and block_depth must be positive")
        if mamba_scan_chunk <= 0:
            raise ValueError("mamba_scan_chunk must be positive")

        self.patch_size = patch_size
        self.img_height, self.img_width = img_dims

        if self.img_height % patch_size or self.img_width % patch_size:
            raise ValueError("img_dims must be divisible by patch_size")

        expected_patches = (self.img_height // patch_size) * (self.img_width // patch_size)
        if n_patches != expected_patches:
            raise ValueError(f"n_patches must be {expected_patches} for img_dims={img_dims}")

        if not coupling_types or any(kind not in {"channels", "spatial"} for kind in coupling_types):
            raise ValueError("coupling_types may only contain 'channels' and 'spatial'")

        self.coupling_layers = coupling_layers

        # Repeat coupling types to match number of layers
        coupling_types = tuple(coupling_types) * (coupling_layers // len(coupling_types) + 1)
        self.coupling_types = coupling_types[:coupling_layers]

        # Create coupling blocks
        self.blocks = nn.ModuleList([
            Coupling(
                patch_dim=patch_dim,
                depth=block_depth,
                n_patches=n_patches,
                width=block_width,
                mamba_d_state=mamba_d_state,
                mamba_expand=mamba_expand,
                mamba_bidirectional=mamba_bidirectional,
                mamba_scan_chunk=mamba_scan_chunk,
                mamba_conv_kernel=mamba_conv_kernel,
                mamba_dt_rank=mamba_dt_rank,
                mamba_checkpointing=mamba_checkpointing,
                scale_factor=scale_factor,
            )
            for _ in range(coupling_layers)
        ])

        # Build permutation matrices for channel and spatial coupling
        channels_indices = [i for i, k in enumerate(self.coupling_types) if k == "channels"]
        spatial_indices = [i for i, k in enumerate(self.coupling_types) if k == "spatial"]

        n_channels = len(channels_indices)
        n_spatial = len(spatial_indices)

        channel_projs = get_channel_coupling(n_channels, patch_dim)
        spatial_projs = get_spatial_coupling(
            n_spatial,
            patch_size,
            self.img_height,
            self.img_width,
            spatial_coupling_projs,
        )

        self.register_buffer("channel_projections", channel_projs)
        self.register_buffer("spatial_projections", spatial_projs)

        # Map layer index to projection index
        channel_proj_map = {i: idx for idx, i in enumerate(channels_indices)}
        spatial_proj_map = {i: idx for idx, i in enumerate(spatial_indices)}

        self.channel_indices = [channel_proj_map.get(i, -1) for i in range(coupling_layers)]
        self.spatial_indices = [spatial_proj_map.get(i, -1) for i in range(coupling_layers)]
        self.kind_flags = [k == "channels" for k in self.coupling_types]

    def patchify(self, x: t.Tensor) -> t.Tensor:
        """
        Convert image to patch tokens.

        Args:
            x: Input tensor of shape (B, H, W, C) or (B, C, H, W)

        Returns:
            Tensor of shape (B, n_patches, patch_dim)
        """
        return einops.rearrange(
            x,
            "b (h hp) (w wp) c -> b (h w) (hp wp c)",
            hp=self.patch_size,
            wp=self.patch_size,
        )

    def unpatchify(self, x: t.Tensor) -> t.Tensor:
        """
        Convert patch tokens back to image.

        Args:
            x: Tensor of shape (B, n_patches, patch_dim)

        Returns:
            Tensor of shape (B, H, W, C)
        """
        return einops.rearrange(
            x,
            "b (h w) (hp wp c) -> b (h hp) (w wp) c",
            h=self.img_height // self.patch_size,
            w=self.img_width // self.patch_size,
            hp=self.patch_size,
            wp=self.patch_size,
        )

    def forward(self, x: t.Tensor) -> Tuple[t.Tensor, t.Tensor]:
        """
        Forward pass (encoding): image -> latent + log determinant.

        Args:
            x: Input image tensor of shape (B, H, W, C)

        Returns:
            z: Latent tensor of shape (B, n_patches, patch_dim)
            logdet: Log determinant of Jacobian, shape (B, 1)
        """
        x = self.patchify(x)
        logdet = t.zeros((x.shape[0], 1), device=x.device)

        for i in range(len(self.blocks)):
            block = self.blocks[i]
            is_channel = self.kind_flags[i]
            channel_idx = self.channel_indices[i]
            spatial_idx = self.spatial_indices[i]

            channel_proj = self.channel_projections[channel_idx] if channel_idx >= 0 else None
            spatial_proj = self.spatial_projections[spatial_idx] if spatial_idx >= 0 else None

            x, layer_logdet = block(x, is_channel, channel_proj, spatial_proj)
            logdet += layer_logdet

        return x, logdet

    def inverse(self, z: t.Tensor) -> Tuple[t.Tensor, t.Tensor]:
        """
        Inverse pass (decoding): latent -> image + log determinant.

        Args:
            z: Latent tensor of shape (B, n_patches, patch_dim)

        Returns:
            x: Reconstructed image of shape (B, H, W, C)
            logdet: Log determinant of Jacobian, shape (B, 1)
        """
        logdet = t.zeros((z.shape[0], 1), device=z.device)

        for i in range(len(self.blocks) - 1, -1, -1):
            block = self.blocks[i]
            is_channel = self.kind_flags[i]

            channel_idx = self.channel_indices[i]
            spatial_idx = self.spatial_indices[i]

            channel_proj = self.channel_projections[channel_idx] if channel_idx >= 0 else None
            spatial_proj = self.spatial_projections[spatial_idx] if spatial_idx >= 0 else None

            z, layer_logdet = block.inverse(z, is_channel, channel_proj, spatial_proj)
            logdet += layer_logdet

        return self.unpatchify(z), logdet


class Coupling(nn.Module):
    """
    Affine Coupling Layer with a Mamba backbone.

    Splits input into two parts, uses a bidirectional Mamba network to predict
    scale and bias for one part conditioned on the other, then applies the
    affine transformation.
    """

    def __init__(
        self,
        patch_dim: int = 48,
        depth: int = 4,
        n_patches: int = 256,
        width: int = 256,
        mamba_d_state: int = 16,
        mamba_expand: int = 2,
        mamba_bidirectional: bool = True,
        mamba_scan_chunk: int = 8,
        mamba_conv_kernel: int = 4,
        mamba_dt_rank: Optional[int] = None,
        mamba_checkpointing: bool = False,
        scale_factor: float = 2.0,
    ):
        super().__init__()
        self.depth = depth
        self.width = width
        self.scale_factor = scale_factor

        # Mamba network predicts bias and scale for the coupling transform
        self.dnn = MambaDNN(
            out_dim=patch_dim,
            n_patches=n_patches,
            depth=depth,
            width=width,
            d_state=mamba_d_state,
            expand=mamba_expand,
            bidirectional=mamba_bidirectional,
            scan_chunk=mamba_scan_chunk,
            conv_kernel=mamba_conv_kernel,
            dt_rank=mamba_dt_rank,
            checkpointing=mamba_checkpointing,
        )

    @autocast(enabled=False, device_type="cuda")
    def _split_channels(
        self, x: t.Tensor, channel_proj: t.Tensor
    ) -> Tuple[t.Tensor, t.Tensor]:
        """Split channels using permutation matrix for channel coupling."""
        with precision("highest"):
            x = t.einsum("ntk,km->ntm", x, channel_proj)
        x1, x2 = t.chunk(x, 2, dim=-1)
        return x1, x2

    @autocast(enabled=False, device_type="cuda")
    def _merge_channels(
        self, x1: t.Tensor, x2: t.Tensor, channel_proj: t.Tensor
    ) -> t.Tensor:
        """Merge channels using inverse permutation matrix."""
        x = t.cat([x1, x2], dim=-1)
        with precision("highest"):
            x = t.einsum("ntk,km->ntm", x, channel_proj.T)
        return x

    @autocast(enabled=False, device_type="cuda")
    def _split_spatial(
        self, x: t.Tensor, spatial_proj: t.Tensor
    ) -> Tuple[t.Tensor, t.Tensor]:
        """Split patches using permutation matrix for spatial coupling."""
        with precision("highest"):
            x = t.einsum("ntk,tm->nmk", x, spatial_proj)
        x1, x2 = t.chunk(x, 2, dim=-2)

        # Rearrange to interleave the split patches
        x1 = einops.rearrange(x1, "... n (s c) -> ... (n s) c", s=2)
        x2 = einops.rearrange(x2, "... n (s c) -> ... (n s) c", s=2)
        return x1, x2

    @autocast(enabled=False, device_type="cuda")
    def _merge_spatial(
        self, x1: t.Tensor, x2: t.Tensor, spatial_proj: t.Tensor
    ) -> t.Tensor:
        """Merge patches using inverse permutation matrix."""
        x1 = einops.rearrange(x1, "... (n s) c -> ... n (s c)", s=2)
        x2 = einops.rearrange(x2, "... (n s) c -> ... n (s c)", s=2)

        x = t.cat([x1, x2], dim=-2)
        with precision("highest"):
            x = t.einsum("ntk,tm->nmk", x, spatial_proj.T)
        return x

    def _setup(
        self,
        x: t.Tensor,
        is_channel: bool,
        channel_proj: t.Tensor,
        spatial_proj: t.Tensor,
    ) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        """Common setup for forward and inverse passes."""
        if is_channel:
            x1, x2 = self._split_channels(x, channel_proj)
        else:
            x1, x2 = self._split_spatial(x, spatial_proj)

        bias, raw_scale = self.dnn(x1)
        scale = t.sigmoid(raw_scale) * self.scale_factor
        logdet = t.nn.functional.logsigmoid(raw_scale) + t.log(
            t.tensor(self.scale_factor, device=x.device)
        )
        logdet = logdet.sum(dim=tuple(range(1, logdet.dim()))).unsqueeze(-1)
        return x1, x2, bias, scale, logdet

    def forward(
        self,
        x: t.Tensor,
        is_channel: bool,
        channel_proj: t.Tensor,
        spatial_proj: t.Tensor,
    ) -> Tuple[t.Tensor, t.Tensor]:
        """Forward coupling transform."""
        x1, x2, bias, scale, logdet = self._setup(x, is_channel, channel_proj, spatial_proj)
        x2 = (x2 + bias) * scale

        if is_channel:
            x = self._merge_channels(x1, x2, channel_proj)
        else:
            x = self._merge_spatial(x1, x2, spatial_proj)

        return x, logdet

    def inverse(
        self,
        x: t.Tensor,
        is_channel: bool,
        channel_proj: t.Tensor,
        spatial_proj: t.Tensor,
    ) -> Tuple[t.Tensor, t.Tensor]:
        """Inverse coupling transform."""
        x1, x2, bias, scale, logdet = self._setup(x, is_channel, channel_proj, spatial_proj)
        x2 = (x2 / scale) - bias

        if is_channel:
            x = self._merge_channels(x1, x2, channel_proj)
        else:
            x = self._merge_spatial(x1, x2, spatial_proj)

        return x, -logdet
