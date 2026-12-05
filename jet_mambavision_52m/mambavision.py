"""MambaVision backbone adapted to JET's coupling interface.

Paper: Hatamizadeh & Kautz, "MambaVision: A Hybrid Mamba-Transformer Vision
Backbone", arXiv:2407.08083v2.

The original backbone is a 4-stage classifier: stages 1-2 are residual CNN
blocks at high resolution, stages 3-4 mix MambaVision mixer blocks with
self-attention.  JET needs a per-patch output, so this file keeps the same
macro/micro design but adds a small U-Net decoder with skip connections:

    16x16 --CNN--> 8x8 --CNN--> 4x4 --MV+SA--> 2x2 --MV+SA-->
    2x2 --up+skip--> 4x4 --up+skip--> 8x8 --up+skip--> 16x16 --> bias/scale

This is the speed-oriented adaptation: Mamba and attention operate on only 16
and 4 tokens, while the high-resolution stages use cheap 3x3 convolutions.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


def _norm2d(channels: int, kind: str) -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "gn":
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError("norm_type must be 'bn' or 'gn'")


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class ResidualConvBlock(nn.Module):
    """MambaVision stage 1/2 block: Conv-BN-GELU-Conv-BN + residual."""

    def __init__(self, dim: int, norm_type: str = "bn") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.norm1 = _norm2d(dim, norm_type)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.norm2 = _norm2d(dim, norm_type)
        self.act = nn.GELU()

    def forward(self, x: t.Tensor) -> t.Tensor:
        z = self.act(self.norm1(self.conv1(x)))
        z = self.norm2(self.conv2(z))
        return x + z


class Downsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, norm_type: str = "bn") -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, 3, stride=2, padding=1, bias=False)
        self.norm = _norm2d(out_dim, norm_type)
        self.act = nn.GELU()

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.act(self.norm(self.conv(x)))


class UpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, norm_type: str = "bn") -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, 3, padding=1, bias=False)
        self.norm = _norm2d(out_dim, norm_type)
        self.act = nn.GELU()

    def forward(self, x: t.Tensor, skip: t.Tensor) -> t.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = t.cat([x, skip], dim=1)
        return self.act(self.norm(self.conv(x)))


def selective_scan_loop(
    x: t.Tensor,
    delta: t.Tensor,
    A: t.Tensor,
    Bmat: t.Tensor,
    Cmat: t.Tensor,
    D: t.Tensor,
) -> t.Tensor:
    """Selective scan for short vision sequences (L = 16 or 4 here).

    Shapes: x/delta (B, D, L), A (D, N), Bmat/Cmat (B, N, L), D (D,).
    This is a deliberately simple loop; at L<=16 it is not the bottleneck and
    avoids the chunked triangular-solve overhead used in the 256-token model.
    """
    batch, dim, length = x.shape
    state = x.new_zeros(batch, dim, A.shape[1])
    outputs: list[t.Tensor] = []
    for step in range(length):
        dt = delta[:, :, step].unsqueeze(-1)          # B, D, 1
        state = t.exp(dt * A) * state + dt * Bmat[:, :, step].unsqueeze(1) * x[:, :, step].unsqueeze(-1)
        y = (state * Cmat[:, :, step].unsqueeze(1)).sum(dim=-1) + D * x[:, :, step]
        outputs.append(y)
    return t.stack(outputs, dim=-1)


class MambaVisionMixer(nn.Module):
    """MambaVision mixer: SSM branch and symmetric non-SSM branch concatenated."""

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        conv_kernel: int = 3,
        dt_rank: int | None = None,
    ) -> None:
        super().__init__()
        if conv_kernel % 2 == 0:
            raise ValueError("conv_kernel must be odd for 'same' padding")
        self.dim = dim
        self.inner = dim // 2
        self.d_state = d_state
        self.dt_rank = dt_rank or max(1, math.ceil(dim / 16))
        self.conv_kernel = conv_kernel

        self.in_proj = nn.Linear(dim, dim, bias=True)
        self.conv1d_x = nn.Conv1d(
            self.inner, self.inner, conv_kernel,
            padding=conv_kernel // 2, groups=self.inner, bias=True,
        )
        self.conv1d_z = nn.Conv1d(
            self.inner, self.inner, conv_kernel,
            padding=conv_kernel // 2, groups=self.inner, bias=True,
        )
        self.x_proj = nn.Linear(self.inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.inner, bias=True)
        self.A_log = nn.Parameter(
            t.log(t.arange(1, d_state + 1, dtype=t.float32)).repeat(self.inner, 1)
        )
        self.D = nn.Parameter(t.ones(self.inner))
        self.out_proj = nn.Linear(dim, dim, bias=True)

        init.xavier_uniform_(self.in_proj.weight)
        init.xavier_uniform_(self.out_proj.weight)
        with t.no_grad():
            self.dt_proj.bias.uniform_(0.001, 0.1)

    def forward(self, x: t.Tensor) -> t.Tensor:
        # x: B, L, C
        batch, length, _ = x.shape
        xz = self.in_proj(x)
        x_branch, z_branch = t.chunk(xz, 2, dim=-1)       # B, L, C/2
        x_branch = x_branch.transpose(1, 2)               # B, C/2, L
        z_branch = z_branch.transpose(1, 2)

        x_branch = F.silu(self.conv1d_x(x_branch))
        z_branch = F.silu(self.conv1d_z(z_branch))

        projected = self.x_proj(x_branch.transpose(1, 2))  # B, L, dt_rank+2N
        delta, b, c = t.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta)).transpose(1, 2)  # B, C/2, L
        b = b.transpose(1, 2)                                  # B, N, L
        c = c.transpose(1, 2)                                  # B, N, L

        A = -t.exp(self.A_log.float())
        y = selective_scan_loop(
            x_branch.float(), delta.float(), A, b.float(), c.float(), self.D.float()
        ).to(x_branch.dtype)

        mixed = t.cat([y, z_branch], dim=1)                   # B, C, L
        return self.out_proj(mixed.transpose(1, 2))


class MambaVisionBlock(nn.Module):
    def __init__(self, dim: int, d_state: int = 16, conv_kernel: int = 3, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = MambaVisionMixer(dim, d_state=d_state, conv_kernel=conv_kernel)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, ratio=mlp_ratio)

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, ratio=mlp_ratio)

    def forward(self, x: t.Tensor) -> t.Tensor:
        h = self.norm1(x)
        attn, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn
        x = x + self.mlp(self.norm2(x))
        return x


class MambaVisionStage(nn.Module):
    """First `mv_blocks` layers use the MambaVision mixer, then attention blocks."""

    def __init__(
        self,
        dim: int,
        mv_blocks: int,
        sa_blocks: int,
        heads: int,
        d_state: int = 16,
        conv_kernel: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        blocks.extend(
            MambaVisionBlock(dim, d_state=d_state, conv_kernel=conv_kernel, mlp_ratio=mlp_ratio)
            for _ in range(mv_blocks)
        )
        blocks.extend(AttentionBlock(dim, heads, mlp_ratio=mlp_ratio) for _ in range(sa_blocks))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: t.Tensor) -> t.Tensor:
        # x: B, L, C
        for block in self.blocks:
            x = block(x)
        return x


class MambaVisionDNN(nn.Module):
    """MambaVision U-Net backbone for JET's coupling network."""

    def __init__(
        self,
        out_dim: int = 48,
        n_patches: int = 256,
        dims: Sequence[int] = (64, 128, 256, 512),
        stage1_blocks: int = 1,
        stage2_blocks: int = 2,
        stage3_mv: int = 2,
        stage3_sa: int = 2,
        stage4_mv: int = 2,
        stage4_sa: int = 2,
        d_state: int = 16,
        conv_kernel: int = 3,
        mlp_ratio: float = 4.0,
        heads_stage3: int = 4,
        heads_stage4: int = 8,
        pos_emb: bool = True,
        norm_type: str = "bn",
    ) -> None:
        super().__init__()
        if out_dim % 2:
            raise ValueError("out_dim must be even")
        grid = int(round(math.sqrt(n_patches)))
        if grid * grid != n_patches:
            raise ValueError("n_patches must be a perfect square")
        if len(dims) != 4:
            raise ValueError("dims must have four entries")

        c1, c2, c3, c4 = (int(d) for d in dims)
        self.grid = grid
        self.out_dim = out_dim

        self.input_conv = nn.Conv2d(out_dim // 2, c1, 3, padding=1, bias=False)
        self.input_norm = _norm2d(c1, norm_type)
        self.input_act = nn.GELU()
        self.pos_emb = (
            nn.Parameter(t.empty(1, c1, grid, grid)) if pos_emb else None
        )
        if self.pos_emb is not None:
            init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.stage1 = nn.Sequential(
            *[ResidualConvBlock(c1, norm_type) for _ in range(stage1_blocks)]
        )
        self.down1 = Downsample(c1, c2, norm_type)
        self.stage2 = nn.Sequential(
            *[ResidualConvBlock(c2, norm_type) for _ in range(stage2_blocks)]
        )
        self.down2 = Downsample(c2, c3, norm_type)

        self.stage3 = MambaVisionStage(
            c3, stage3_mv, stage3_sa, heads_stage3,
            d_state=d_state, conv_kernel=conv_kernel, mlp_ratio=mlp_ratio,
        )
        self.down3 = Downsample(c3, c4, norm_type)
        self.stage4 = MambaVisionStage(
            c4, stage4_mv, stage4_sa, heads_stage4,
            d_state=d_state, conv_kernel=conv_kernel, mlp_ratio=mlp_ratio,
        )

        self.up3 = UpBlock(c4 + c3, c3, norm_type)
        self.up2 = UpBlock(c3 + c2, c2, norm_type)
        self.up1 = UpBlock(c2 + c1, c1, norm_type)

        self.final_norm = LayerNorm2d(c1)
        self.final_proj = nn.Conv2d(c1, out_dim, 1)
        init.zeros_(self.final_proj.weight)
        init.zeros_(self.final_proj.bias)
        # One scalar per coupling: the exact 51,901,184-parameter budget needs
        # +1 parameter per coupling beyond the searched dims. Initialized to 0,
        # so it has no effect on the identity-at-init property.
        self.output_gate = nn.Parameter(t.zeros(1))

    @staticmethod
    def _to_tokens(x: t.Tensor) -> t.Tensor:
        return x.flatten(2).transpose(1, 2)          # B, C, H, W -> B, H*W, C

    @staticmethod
    def _to_map(x: t.Tensor, size: int) -> t.Tensor:
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], size, size)

    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        # x: B, K, patch_dim/2 -> B, C_in, grid, grid
        batch = x.shape[0]
        x = x.transpose(1, 2).reshape(batch, x.shape[-1], self.grid, self.grid)
        x = self.input_act(self.input_norm(self.input_conv(x)))
        if self.pos_emb is not None:
            x = x + self.pos_emb.to(dtype=x.dtype)

        s1 = self.stage1(x)                           # 16x16
        s2 = self.stage2(self.down1(s1))              # 8x8
        s3 = self.stage3(self._to_tokens(self.down2(s2)))  # 4x4 = 16 tokens
        s3 = self._to_map(s3, self.grid // 4)
        s4 = self.stage4(self._to_tokens(self.down3(s3)))  # 2x2 = 4 tokens
        s4 = self._to_map(s4, self.grid // 8)

        d3 = self.up3(s4, s3)                         # 4x4
        d2 = self.up2(d3, s2)                         # 8x8
        d1 = self.up1(d2, s1)                         # 16x16
        out = self.final_proj(self.final_norm(d1))
        out = out * (1.0 + self.output_gate)
        out = out.flatten(2).transpose(1, 2)          # B, K, out_dim
        return t.chunk(out, 2, dim=-1)