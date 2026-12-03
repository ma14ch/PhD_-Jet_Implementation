"""Pure-PyTorch selective state-space (Mamba) blocks for JET couplings.

This module intentionally has no dependency on ``mamba_ssm`` or
``causal_conv1d``: neither is installed in the project environment and the
CUDA toolkit needed to build them is not available.  The selective scan is
instead evaluated in chunks with a batched triangular solve, which keeps the
recurrence exact while using dense GPU operations instead of a Python loop per
token.

The scan solves, for each channel d and state n,

    h_t = a_t h_{t-1} + b_t,        a_t = exp(delta_t * A_dn) in (0, 1]

as the unit-lower-bidiagonal system

    h_t - a_t h_{t-1} = b_t.

For a chunk of length C this is a batched C x C triangular solve, so gradients
flow through the exact recurrence.  ``scan_chunk`` controls the memory/speed
trade-off; 8 is a good default for 256 tokens and batch sizes up to ~16.
"""

from __future__ import annotations

import math
from typing import Optional

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.utils.checkpoint import checkpoint


def selective_scan(
    u: t.Tensor,
    delta: t.Tensor,
    A: t.Tensor,
    Bmat: t.Tensor,
    Cmat: t.Tensor,
    D: t.Tensor,
    chunk: int = 8,
) -> t.Tensor:
    """Selective scan of a diagonal SSM.

    Args:
        u: input of shape ``(B, L, d_inner)``.
        delta: per-step timescale of shape ``(B, L, d_inner)``, strictly positive.
        A: diagonal state matrix of shape ``(d_inner, d_state)``, negative.
        Bmat: input projection of shape ``(B, L, d_state)``.
        Cmat: output projection of shape ``(B, L, d_state)``.
        D: skip connection of shape ``(d_inner,)``.
        chunk: chunk length for the batched triangular solve.

    Returns:
        ``y`` of shape ``(B, L, d_inner)``.
    """
    if u.ndim != 3:
        raise ValueError("u must have shape (B, L, d_inner)")
    if chunk < 1:
        raise ValueError("chunk must be positive")

    batch, length, d_inner = u.shape
    d_state = A.shape[1]
    h = u.new_zeros(batch, d_inner, d_state)
    outputs: list[t.Tensor] = []

    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        size = end - start

        delta_chunk = delta[:, start:end]                     # B, C, D
        u_chunk = u[:, start:end]                             # B, C, D
        # a_t = exp(delta_t A) is in (0, 1] because A < 0 and delta > 0.
        a = t.exp(delta_chunk.unsqueeze(-1) * A)              # B, C, D, N
        b = (
            delta_chunk.unsqueeze(-1)
            * Bmat[:, start:end].unsqueeze(2)
            * u_chunk.unsqueeze(-1)
        )                                                     # B, C, D, N

        # Build the unit-lower-bidiagonal system in (B, D, N, C, C) layout.
        a_perm = a.permute(0, 2, 3, 1)                        # B, D, N, C
        lower = t.zeros(
            batch, d_inner, d_state, size, size,
            device=u.device, dtype=u.dtype,
        )
        index = t.arange(size, device=u.device)
        lower[..., index, index] = 1.0
        if size > 1:
            lower[..., index[1:], index[:-1]] = -a_perm[..., 1:]

        rhs = b.permute(0, 2, 3, 1).clone()                   # B, D, N, C
        rhs[..., 0] += a_perm[..., 0] * h                     # carry state in
        solved = t.linalg.solve_triangular(
            lower,
            rhs.unsqueeze(-1),
            upper=False,
            unitriangular=True,
        ).squeeze(-1)                                         # B, D, N, C
        h_chunk = solved.permute(0, 3, 1, 2)                 # B, C, D, N

        y_chunk = (
            h_chunk * Cmat[:, start:end].unsqueeze(2)
        ).sum(dim=-1) + D * u_chunk
        outputs.append(y_chunk)
        h = h_chunk[:, -1]

    return t.cat(outputs, dim=1)


class MambaMixer(nn.Module):
    """One Mamba mixer: causal conv -> SiLU -> selective SSM, gated by SiLU(z)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        conv_kernel: int = 4,
        scan_chunk: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.expand = int(expand)
        self.d_inner = int(expand * d_model)
        self.dt_rank = int(dt_rank) if dt_rank is not None else max(1, math.ceil(d_model / 16))
        self.conv_kernel = int(conv_kernel)
        self.scan_chunk = int(scan_chunk)

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.conv_kernel,
            groups=self.d_inner,
            padding=self.conv_kernel - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * self.d_state, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # A = -exp(A_log), initialized to -(1, ..., d_state) per channel.
        self.A_log = nn.Parameter(
            t.log(t.arange(1, self.d_state + 1, dtype=t.float32)).repeat(self.d_inner, 1)
        )
        self.D = nn.Parameter(t.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

        init.xavier_uniform_(self.in_proj.weight)
        init.xavier_uniform_(self.out_proj.weight)
        with t.no_grad():
            self.dt_proj.bias.uniform_(0.001, 0.1)

    def forward(self, x: t.Tensor) -> t.Tensor:
        batch, length, _ = x.shape
        projected = self.in_proj(x)
        x_branch, gate = t.chunk(projected, 2, dim=-1)

        # Causal depthwise convolution: pad then drop the future tail.
        x_conv = self.conv1d(x_branch.transpose(1, 2))[..., :length]
        x_conv = F.silu(x_conv.transpose(1, 2))

        projected_dt = self.x_proj(x_conv)
        delta_raw, Bmat, Cmat = t.split(
            projected_dt,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        delta = F.softplus(self.dt_proj(delta_raw))
        A = -t.exp(self.A_log.float())

        # The triangular solve is numerically sensitive in bf16; run it in fp32
        # and cast the result back to the autocast dtype for the output projection.
        y = selective_scan(
            x_conv.float(),
            delta.float(),
            A,
            Bmat.float(),
            Cmat.float(),
            self.D.float(),
            chunk=self.scan_chunk,
        ).to(x_conv.dtype)
        return self.out_proj(y * F.silu(gate))


class BiMambaBlock(nn.Module):
    """Pre-norm Mamba block; bidirectional mode scans the sequence both ways.

    The coupling predicts parameters for *all* patches at once, so it is not an
    autoregressive model over patches.  A single causal scan would let each
    patch see only earlier patches in row-major order; summing a forward and a
    reversed scan gives both sides while sharing the mixer weights.
    """

    def __init__(
        self,
        width: int,
        d_state: int = 16,
        expand: int = 2,
        bidirectional: bool = True,
        scan_chunk: int = 8,
        conv_kernel: int = 4,
        dt_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.bidirectional = bool(bidirectional)
        self.norm = nn.LayerNorm(width)
        self.mixer = MambaMixer(
            width,
            d_state=d_state,
            expand=expand,
            dt_rank=dt_rank,
            conv_kernel=conv_kernel,
            scan_chunk=scan_chunk,
        )

    def forward(self, x: t.Tensor) -> t.Tensor:
        h = self.norm(x)
        y = self.mixer(h)
        if self.bidirectional:
            y = y + self.mixer(h.flip(1)).flip(1)
        return x + y


class MambaDNN(nn.Module):
    """Drop-in replacement for the ViT ``DNN`` used inside a JET coupling.

    Maps ``(B, K, patch_dim/2)`` to ``(bias, raw_scale)``, each of shape
    ``(B, K, patch_dim/2)``.  The final projection is zero-initialized, so the
    coupling starts as the identity exactly as in the paper.
    """

    def __init__(
        self,
        out_dim: int = 48,
        depth: int = 4,
        n_patches: int = 256,
        width: int = 256,
        d_state: int = 16,
        expand: int = 2,
        bidirectional: bool = True,
        scan_chunk: int = 8,
        conv_kernel: int = 4,
        dt_rank: Optional[int] = None,
        checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if out_dim % 2:
            raise ValueError("out_dim must be even for bias/scale splitting")
        self.checkpointing = bool(checkpointing)
        self.init_proj = nn.Linear(out_dim // 2, width)
        self.pos_emb = nn.Parameter(t.empty(1, n_patches, width, dtype=t.float32))
        init.normal_(self.pos_emb, mean=0.0, std=1.0 / width ** 0.5)
        self.blocks = nn.ModuleList(
            [
                BiMambaBlock(
                    width,
                    d_state=d_state,
                    expand=expand,
                    bidirectional=bidirectional,
                    scan_chunk=scan_chunk,
                    conv_kernel=conv_kernel,
                    dt_rank=dt_rank,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(width)
        self.final_proj = nn.Linear(width, out_dim)
        init.zeros_(self.final_proj.weight)
        init.zeros_(self.final_proj.bias)

    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        x = self.init_proj(x) + self.pos_emb.to(dtype=x.dtype)
        for block in self.blocks:
            if self.checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.final_norm(x)
        x = self.final_proj(x)
        return t.chunk(x, 2, dim=-1)