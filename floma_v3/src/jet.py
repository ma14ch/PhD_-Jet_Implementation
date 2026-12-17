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
- Each coupling layer uses a hierarchical MambaVision CNN/Mamba/attention backbone
- Supports both forward (encoding) and inverse (decoding/sampling) passes
- Exact identity initialization for stable training
"""

import math
from contextlib import contextmanager
from typing import Optional, Tuple

import einops
import torch as t
import torch.nn as nn
import torch.nn.init as init
from torch import autocast

try:
    from .mambavision import MambaVisionDNN
except ImportError:  # running the script directly from this folder
    from mambavision import MambaVisionDNN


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
    JET Normalizing Flow Model with a hierarchical MambaVision coupling backbone.

    A patch-based coupling flow that alternates between channel and spatial
    coupling layers. Each coupling layer uses the MambaVision U-Net backbone
    (CNN stages 1-2, MambaVision/self-attention stages 3-4, decoder with skips)
    to predict scale and bias parameters for the affine transformation.

    Args:
        patch_size: Size of image patches (default: 4)
        patch_dim: Dimension of each patch (must be even, default: 48)
        n_patches: Number of patches (default: 256)
        img_dims: Image dimensions (H, W) (default: (64, 64))
        coupling_layers: Number of coupling layers (default: 16)
        scale_factor: Maximum scale factor for affine coupling (default: 2.0)
        coupling_types: Types of coupling layers (default: 4 channel + 1 spatial)
        spatial_coupling_projs: Spatial projection patterns
        backbone_kwargs: Keyword arguments for MambaVisionDNN (dims, depths, ...)
    """

    def __init__(
        self,
        patch_size: int = 4,
        patch_dim: int = 48,
        n_patches: int = 256,
        img_dims: Tuple[int, int] = (64, 64),
        coupling_layers: int = 16,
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
        ),
        backbone_kwargs: Optional[dict] = None,
    ):
        super().__init__()

        # Validation
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if patch_dim % 2:
            raise ValueError("patch_dim must be even for affine coupling")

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
                n_patches=n_patches,
                scale_factor=scale_factor,
                backbone_kwargs=backbone_kwargs or {},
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

        # -- FLoMA-v3 noise-level conditioning ------------------------------
        # Sinusoidal t -> small MLP -> added to the conditioner token stream.
        # The last layer is zero-initialised, so the embedding is exactly zero
        # for every t at step 0 and the v3 flow starts as the v2 flow.
        time_dim = int((backbone_kwargs or {}).get("dim", 64))
        self.time_channels = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(64, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        init.zeros_(self.time_mlp[2].weight)
        init.zeros_(self.time_mlp[2].bias)

    def time_embedding(self, t_level: Optional[t.Tensor]) -> Optional[t.Tensor]:
        """(B,) noise levels in [0, 1] -> (B, dim) conditioner embedding."""
        if t_level is None:
            return None
        if not t_level.is_floating_point():
            t_level = t_level.float()
        t_level = t_level.reshape(-1, 1)
        half = 32
        freqs = t.exp(
            t.arange(0, half, device=t_level.device, dtype=t_level.dtype)
            * (-math.log(10000.0) / half)
        )
        args = t_level * freqs
        emb = t.cat([t.sin(args), t.cos(args)], dim=-1)   # (B, 64)
        return self.time_mlp(emb)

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

    def forward(
        self, x: t.Tensor, t_level: Optional[t.Tensor] = None
    ) -> Tuple[t.Tensor, t.Tensor]:
        """
        Forward pass (encoding): image -> latent + log determinant.

        Args:
            x: Input image tensor of shape (B, H, W, C)
            t_level: Optional (B,) noise levels in [0, 1] (FLoMA-v3).

        Returns:
            z: Latent tensor of shape (B, n_patches, patch_dim)
            logdet: Log determinant of Jacobian, shape (B, 1)
        """
        x = self.patchify(x)
        logdet = t.zeros((x.shape[0], 1), device=x.device)
        t_emb = self.time_embedding(t_level)

        for i in range(len(self.blocks)):
            block = self.blocks[i]
            is_channel = self.kind_flags[i]
            channel_idx = self.channel_indices[i]
            spatial_idx = self.spatial_indices[i]

            channel_proj = self.channel_projections[channel_idx] if channel_idx >= 0 else None
            spatial_proj = self.spatial_projections[spatial_idx] if spatial_idx >= 0 else None

            x, layer_logdet = block(x, is_channel, channel_proj, spatial_proj, t_emb)
            logdet += layer_logdet

        return x, logdet

    def inverse(
        self, z: t.Tensor, t_level: Optional[t.Tensor] = None
    ) -> Tuple[t.Tensor, t.Tensor]:
        """
        Inverse pass (decoding): latent -> image + log determinant.

        Args:
            z: Latent tensor of shape (B, n_patches, patch_dim)
            t_level: Optional (B,) noise levels in [0, 1] (FLoMA-v3).

        Returns:
            x: Reconstructed image of shape (B, H, W, C)
            logdet: Log determinant of Jacobian, shape (B, 1)
        """
        logdet = t.zeros((z.shape[0], 1), device=z.device)
        t_emb = self.time_embedding(t_level)

        for i in range(len(self.blocks) - 1, -1, -1):
            block = self.blocks[i]
            is_channel = self.kind_flags[i]

            channel_idx = self.channel_indices[i]
            spatial_idx = self.spatial_indices[i]

            channel_proj = self.channel_projections[channel_idx] if channel_idx >= 0 else None
            spatial_proj = self.spatial_projections[spatial_idx] if spatial_idx >= 0 else None

            z, layer_logdet = block.inverse(z, is_channel, channel_proj, spatial_proj, t_emb)
            logdet += layer_logdet

        return self.unpatchify(z), logdet


class Coupling(nn.Module):
    """
    Affine Coupling Layer with a hierarchical MambaVision backbone.

    Splits input into two parts, uses the MambaVision U-Net to predict scale
    and bias for one part conditioned on the other, then applies the affine
    transformation.
    """

    def __init__(
        self,
        patch_dim: int = 48,
        n_patches: int = 256,
        scale_factor: float = 2.0,
        backbone_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.scale_factor = scale_factor

        # MambaVision predicts bias and scale for the coupling transform.
        self.dnn = MambaVisionDNN(
            out_dim=patch_dim,
            n_patches=n_patches,
            **(backbone_kwargs or {}),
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
        t_emb: Optional[t.Tensor] = None,
    ) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        """Common setup for forward and inverse passes."""
        if is_channel:
            x1, x2 = self._split_channels(x, channel_proj)
        else:
            x1, x2 = self._split_spatial(x, spatial_proj)

        bias, raw_scale = self.dnn(x1, t_emb)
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
        t_emb: Optional[t.Tensor] = None,
    ) -> Tuple[t.Tensor, t.Tensor]:
        """Forward coupling transform."""
        x1, x2, bias, scale, logdet = self._setup(
            x, is_channel, channel_proj, spatial_proj, t_emb
        )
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
        t_emb: Optional[t.Tensor] = None,
    ) -> Tuple[t.Tensor, t.Tensor]:
        """Inverse coupling transform."""
        x1, x2, bias, scale, logdet = self._setup(
            x, is_channel, channel_proj, spatial_proj, t_emb
        )
        x2 = (x2 / scale) - bias

        if is_channel:
            x = self._merge_channels(x1, x2, channel_proj)
        else:
            x = self._merge_spatial(x1, x2, spatial_proj)

        return x, -logdet
