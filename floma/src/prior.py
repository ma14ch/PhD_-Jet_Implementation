"""Part II of FLoMA: a causal Mamba prior over the flow's latent tokens.

The prior models an exact autoregressive factorisation

    p(z) = prod_t p(z_t | z_<t),      z in R^{T x d},  T=256, d=48

with a full-covariance Gaussian head per token.  Causality is structural:
the scan is causal, the depthwise convolution is left-padded only, and the
head at position t reads the hidden state produced from ``[BOS, z_0..z_{t-1}]``,
so token t never sees itself.

At initialisation the head is zero and ``square_plus(0) == 1``, so the prior is
exactly N(0, I) and the step-0 BPD gate is the untrained identity-flow floor
(8.9517 on dequantised Tiny-ImageNet), not a pretrained 3.99.

The scan here is the readable Python loop: exact, memory-light, and used for
correctness and small batches.  A fused kernel (mamba_ssm) or a chunked SSD
scan is required before a 200-epoch run at micro-batch 512; see DESIGN.html.
"""

from __future__ import annotations

import math
from typing import Optional

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

try:  # optional fused CUDA kernel; absent on the local conda env
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _FUSED_SCAN
except Exception:  # pragma: no cover - depends on the host
    _FUSED_SCAN = None

_SCAN_BACKEND = "loop"


def square_plus(x: t.Tensor) -> t.Tensor:
    """Smooth positive map with square_plus(0) == 1 (JetFormer's scale map)."""
    return (x + t.sqrt(x * x + 4.0)) / 2.0


def selective_scan_loop(
    x: t.Tensor,
    delta: t.Tensor,
    A: t.Tensor,
    Bmat: t.Tensor,
    Cmat: t.Tensor,
    D: t.Tensor,
    state: Optional[t.Tensor] = None,
) -> tuple[t.Tensor, t.Tensor]:
    """Exact causal Mamba-1 scan.

    Shapes: x/delta ``(B, D, L)``, A ``(D, N)``, Bmat/Cmat ``(B, N, L)``,
    D ``(D,)``.  Returns ``(y, state)`` with y ``(B, D, L)`` and the final
    recurrent state ``(B, D, N)`` for incremental decoding.
    """
    batch, dim, length = x.shape
    if state is None:
        state = x.new_zeros(batch, dim, A.shape[1])
    outputs: list[t.Tensor] = []
    for step in range(length):
        dt = delta[:, :, step].unsqueeze(-1)
        state = t.exp(dt * A) * state + dt * Bmat[:, :, step].unsqueeze(1) * x[:, :, step].unsqueeze(-1)
        outputs.append((state * Cmat[:, :, step].unsqueeze(1)).sum(dim=-1) + D * x[:, :, step])
    return t.stack(outputs, dim=-1), state


def set_scan_backend(name: str = "auto") -> str:
    """Select the scan implementation: ``auto``, ``loop``, or ``fused``."""
    global _SCAN_BACKEND
    if name == "auto":
        _SCAN_BACKEND = "fused" if _FUSED_SCAN is not None else "loop"
    elif name in {"loop", "fused"}:
        if name == "fused" and _FUSED_SCAN is None:
            raise RuntimeError(
                "fused scan requested but mamba_ssm is not importable; "
                "install mamba-ssm/causal-conv1d or use --scan loop"
            )
        _SCAN_BACKEND = name
    else:
        raise ValueError(f"unknown scan backend {name!r}")
    return _SCAN_BACKEND


def scan_backend_name() -> str:
    return _SCAN_BACKEND


def selective_scan(
    x: t.Tensor,
    delta: t.Tensor,
    A: t.Tensor,
    Bmat: t.Tensor,
    Cmat: t.Tensor,
    D: t.Tensor,
    state: Optional[t.Tensor] = None,
) -> tuple[t.Tensor, Optional[t.Tensor]]:
    """Dispatch to mamba_ssm's fused kernel or the exact Python loop."""
    if _SCAN_BACKEND == "fused":
        if _FUSED_SCAN is None:
            raise RuntimeError("fused scan selected but mamba_ssm is unavailable")
        y = _FUSED_SCAN(
            x.contiguous(),
            delta.contiguous(),
            A.contiguous(),
            Bmat.contiguous(),
            Cmat.contiguous(),
            D.contiguous(),
            delta_softplus=False,
        )
        return y, None
    return selective_scan_loop(x, delta, A, Bmat, Cmat, D, state=state)


class CausalMambaMixer(nn.Module):
    """One causal Mamba mixer: in_proj -> causal conv -> SiLU -> selective SSM.

    The gate branch is SiLU(gate) * y, as in Mamba-1.  The depthwise
    convolution is left-padded by ``d_conv - 1`` so position t only consumes
    positions <= t; symmetric padding would leak the future and invalidate the
    likelihood.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 8,
        expand: int = 2,
        d_conv: int = 3,
        dt_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(expand * d_model)
        self.d_conv = int(d_conv)
        self.dt_rank = int(dt_rank) if dt_rank is not None else max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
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
        u, gate = t.chunk(projected, 2, dim=-1)

        u = t.nn.functional.pad(u.transpose(1, 2), (self.d_conv - 1, 0))
        u = self.conv1d(u).transpose(1, 2)[:, :length]
        u = F.silu(u)

        projected_dt = self.x_proj(u)
        delta_raw, Bmat, Cmat = t.split(
            projected_dt, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta_raw))
        A = -t.exp(self.A_log.float())

        # The scan is numerically sensitive in bf16; run it in fp32 and cast back.
        y, _ = selective_scan(
            u.float().transpose(1, 2),
            delta.float().transpose(1, 2),
            A,
            Bmat.float().transpose(1, 2),
            Cmat.float().transpose(1, 2),
            self.D.float(),
        )
        y = y.to(u.dtype).transpose(1, 2)
        return self.out_proj(y * F.silu(gate))


class CausalMambaBlock(nn.Module):
    """Pre-norm residual block around a causal Mamba mixer."""

    def __init__(
        self,
        width: int,
        d_state: int = 8,
        expand: int = 2,
        d_conv: int = 3,
        dt_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mixer = CausalMambaMixer(width, d_state, expand, d_conv, dt_rank)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return x + self.mixer(self.norm(x))


class CausalMambaPrior(nn.Module):
    """Causal Mamba prior with a per-token full-covariance Gaussian head.

    ``log_prob(z)`` is exact: position t of the head reads ``[BOS, z_0..z_{t-1}]``
    and emits ``mu_t`` plus the lower triangle of ``L_t``; the density is
    ``N(mu_t, L_t L_t^T)``.  The head is zero-initialised so the prior starts
    as N(0, I).
    """

    def __init__(
        self,
        token_dim: int = 48,
        tokens: int = 256,
        width: int = 512,
        depth: int = 12,
        d_state: int = 8,
        expand: int = 2,
        d_conv: int = 3,
        dt_rank: Optional[int] = None,
        checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.tokens = int(tokens)
        self.width = int(width)
        self.checkpointing = bool(checkpointing)

        self.inp = nn.Linear(self.token_dim, self.width)
        self.pos = nn.Parameter(t.empty(1, self.tokens, self.width))
        init.normal_(self.pos, mean=0.0, std=0.02)
        self.bos = nn.Parameter(t.empty(1, 1, self.width))
        init.normal_(self.bos, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [
                CausalMambaBlock(self.width, d_state, expand, d_conv, dt_rank)
                for _ in range(int(depth))
            ]
        )
        self.final_norm = nn.LayerNorm(self.width)

        num_tri = self.token_dim * (self.token_dim + 1) // 2
        self.head = nn.Linear(self.width, self.token_dim + num_tri)
        init.zeros_(self.head.weight)
        init.zeros_(self.head.bias)

        tri = t.tril_indices(self.token_dim, self.token_dim)
        self.register_buffer("tri_i", tri[0], persistent=False)
        self.register_buffer("tri_j", tri[1], persistent=False)
        # square_plus maps 0 -> 1, which is the right diagonal scale but the
        # wrong off-diagonal covariance.  Apply it to the diagonal only.
        self.register_buffer("tri_diag", tri[0] == tri[1], persistent=False)

    def _dist(self, z: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        """Return per-token means ``(B, T, d)`` and Cholesky factors ``(B, T, d, d)``."""
        batch, length, _ = z.shape
        if length > self.tokens:
            raise ValueError(f"sequence length {length} exceeds tokens={self.tokens}")

        prev = self.inp(z[:, :-1])
        bos = self.bos.expand(batch, -1, -1).to(dtype=prev.dtype)
        u = t.cat([bos, prev], dim=1) + self.pos[:, :length].to(dtype=prev.dtype)

        h = u
        for block in self.blocks:
            if self.training and self.checkpointing:
                h = t.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.final_norm(h)
        # The head and the density are float32 even when the backbone runs in
        # bf16: Cholesky/log-prob precision is not negotiable.
        with t.autocast(device_type=h.device.type, enabled=False):
            out = self.head(h.float())

        mu = out[..., : self.token_dim]
        raw = out[..., self.token_dim :]
        vals = t.where(self.tri_diag, square_plus(raw), raw)
        lower = raw.new_zeros(batch, length, self.token_dim, self.token_dim)
        lower[..., self.tri_i, self.tri_j] = vals
        return mu, lower

    def log_prob(self, z: t.Tensor, return_tokens: bool = False):
        """Exact log p(z); returns per-sample and optionally per-token values."""
        mu, lower = self._dist(z)
        d = self.token_dim
        diff = (z - mu).float()
        lower = lower.float()

        solved = t.linalg.solve_triangular(
            lower, diff.unsqueeze(-1), upper=False
        ).squeeze(-1)
        quad = (solved * solved).sum(dim=-1)
        diag = t.diagonal(lower, dim1=-2, dim2=-1)
        logdet = 2.0 * t.log(diag).sum(dim=-1)
        logp_tokens = -0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)
        logp = logp_tokens.sum(dim=-1)
        if return_tokens:
            return logp, logp_tokens
        return logp

    @t.no_grad()
    def sample_head(
        self,
        z_context: t.Tensor,
        generator: t.Generator | None = None,
        temperature: float = 1.0,
    ):
        """Draw one token from p(. | z_context) for a full context.

        ``z_context`` is ``(B, t, d)`` with t < tokens; this is the slow
        (recompute) path used by the P0 sanity check.  A cached-state sampler
        is a P3 concern.  ``temperature`` scales only the noise term; 0 gives
        the conditional mean.
        """
        batch = z_context.shape[0]
        pad = z_context.new_zeros(batch, self.tokens, self.token_dim)
        pad[:, : z_context.shape[1]] = z_context
        mu, lower = self._dist(pad)
        t_index = z_context.shape[1]
        eps = t.randn(batch, self.token_dim, device=z_context.device, generator=generator)
        noise = (lower[:, t_index] @ eps.unsqueeze(-1)).squeeze(-1)
        return mu[:, t_index] + float(temperature) * noise