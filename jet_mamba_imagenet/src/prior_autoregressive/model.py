"""Causal latent priors for JET: a Mamba arm and a Transformer arm.

The flow (jet.py / mambavision.py) is frozen; this model only learns p(z) over the
256 latent tokens.  Both arms are strictly causal so that position t may use only
tokens < t, exactly like an autoregressive prior.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch as t
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mambavision import selective_scan_loop  # same scan the flow arm uses


class CausalConv1d(nn.Module):
    """Depthwise conv over the token axis, left-padded so y_t never sees x_{t+1}."""

    def __init__(self, dim: int, kernel: int = 3) -> None:
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(dim, dim, kernel, groups=dim)

    def forward(self, x: t.Tensor) -> t.Tensor:  # (B, D, L)
        return self.conv(F.pad(x, (self.kernel - 1, 0)))


class MambaMixer(nn.Module):
    """Mamba-1 selective scan, causal by construction (no mask needed)."""

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 3) -> None:
        super().__init__()
        self.d_state = d_state
        self.dt_rank = max(1, math.ceil(dim / 16))
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.conv1d = CausalConv1d(dim, d_conv)
        self.x_proj = nn.Linear(dim, self.dt_rank + 2 * d_state)
        self.dt_proj = nn.Linear(self.dt_rank, dim)
        self.A_log = nn.Parameter(t.log(t.arange(1, d_state + 1, dtype=t.float32)).repeat(dim, 1))
        self.D = nn.Parameter(t.ones(dim))
        self.out_proj = nn.Linear(2 * dim, dim)
        nn.init.uniform_(self.dt_proj.bias, 0.001, 0.1)

    def forward(self, x: t.Tensor) -> t.Tensor:  # (B, L, D)
        batch, length, dim = x.shape
        xz = self.in_proj(x).transpose(1, 2)          # (B, 2D, L)
        xs, zs = xz.chunk(2, dim=1)
        A = -t.exp(self.A_log.float())                # (D, N) negative
        xs = F.silu(self.conv1d(xs))
        zs = F.silu(self.conv1d(zs))
        x_dbl = self.x_proj(xs.transpose(1, 2))       # (B, L, dt_rank+2N)
        dt, bmat, cmat = t.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt).transpose(1, 2))
        y = selective_scan_loop(xs.float(), dt.float(), A, bmat.transpose(1, 2).float(),
                                cmat.transpose(1, 2).float(), self.D.float()).to(xs.dtype)
        return self.out_proj(t.cat([y, zs], dim=1).transpose(1, 2))


class CausalAttention(nn.Module):
    """Multi-head self-attention with an is_causal mask."""

    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} not divisible by heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: t.Tensor) -> t.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(batch, length, dim)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    """Pre-norm residual block; `kind` selects the causal mixer."""

    def __init__(self, dim: int, kind: str, heads: int = 4, d_state: int = 16,
                 mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = MambaMixer(dim, d_state=d_state) if kind == "m" else CausalAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Prior(nn.Module):
    """Autoregressive prior over JET latents with a mixture-of-Gaussians head.

    ``spec`` is the block recipe, one character per block: ``m`` = Mamba mixer,
    ``a`` = causal attention.  ``"mmmm"`` and ``"aa"`` are the two arms.
    """

    def __init__(self, token_dim: int = 48, n_tokens: int = 256, d_model: int = 256,
                 spec: str = "mmmm", heads: int = 4, n_mixtures: int = 16,
                 d_state: int = 16, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.n_tokens = n_tokens
        self.n_mixtures = n_mixtures
        self.emb = nn.Linear(token_dim, d_model)
        self.bos = nn.Parameter(t.zeros(1, 1, d_model))
        self.pos = nn.Parameter(t.zeros(1, n_tokens, d_model) * 0.0 + t.randn(1, n_tokens, d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(d_model, k, heads, d_state, mlp_ratio) for k in spec])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_mixtures * (2 * token_dim + 1))

    def forward(self, z: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        """z: (B, L, token_dim) -> (log_pi, loc, log_scale)."""
        batch, length, _ = z.shape
        e = self.emb(z)
        e = t.cat([self.bos.expand(batch, 1, -1), e[:, :-1]], dim=1)  # position t sees < t
        h = e + self.pos[:, :length]
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        out = self.head(h)
        k, d = self.n_mixtures, self.token_dim
        log_pi, loc, log_scale = t.split(out, [k, k * d, k * d], dim=-1)
        loc = loc.view(batch, length, k, d)
        log_scale = log_scale.view(batch, length, k, d).clamp(-7.0, 7.0)
        return log_pi, loc, log_scale

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def prior_nll(z: t.Tensor, log_pi: t.Tensor, loc: t.Tensor, log_scale: t.Tensor) -> t.Tensor:
    """Mean NLL in bits per latent dimension (nats -> bits, divided by token_dim)."""
    scale = F.softplus(log_scale)
    d = z.shape[-1]
    residual = (z.unsqueeze(2) - loc) / scale
    log_prob = -0.5 * residual.pow(2) - log_scale - 0.5 * math.log(2.0 * math.pi)
    log_prob = log_prob.sum(-1)                                   # (B, L, K) nats
    nll = -t.logsumexp(F.log_softmax(log_pi, -1) + log_prob, dim=-1)  # (B, L)
    return nll.mean() * (1.0 / math.log(2.0)) / d


def build_prior(cfg: dict[str, Any]) -> Prior:
    return Prior(**cfg)