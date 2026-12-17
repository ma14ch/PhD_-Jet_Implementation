"""FLoMA-v2 part II: a group-wise non-autoregressive Mamba prior.

Three fixes are combined here:

1. **Coarse-to-fine groups.** The 16x16 latent grid is split into four
   non-overlapping groups: even-even (the coarse 8x8 grid), then even-odd,
   odd-even, odd-odd.  The group order is the generation order.
2. **Non-AR within a group.**  For group g the conditioner sees the already
   observed groups (the current/future groups are zeros) and predicts all
   tokens of g in one pass.  The group's tokens are conditionally independent
   given the observed groups, so the density is exact and the generation is
   four steps, not 256.
3. **Corruption-robust training.**  While training, the observed context is
   corrupted with per-sample noise before predicting the true next group.
   The clean forward (evaluation) remains the exact density; the corrupted
   forward is an auxiliary robustness term that teaches the model to recover
   from its own sampling errors.

The backbone is a bidirectional Mamba (shared mixer weights, forward and
reversed scans); the head is a per-token full-covariance Gaussian, the same
parameterisation as the FLoMA-AR prior.
"""

from __future__ import annotations

import math
from typing import Optional

import torch as t
import torch.nn as nn
from torch.nn import init

try:
    from .prior import CausalMambaMixer, square_plus
except ImportError:
    from prior import CausalMambaMixer, square_plus


class BiMambaBlock(nn.Module):
    """Pre-norm block with a bidirectional Mamba mixer (shared weights)."""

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
        h = self.norm(x)
        y = self.mixer(h) + self.mixer(h.flip(1)).flip(1)
        return x + y


class GroupMambaPrior(nn.Module):
    """Group-wise non-AR prior with a masked bidirectional Mamba conditioner."""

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
        corrupt_prob: float = 0.2,
        corrupt_std: float = 0.5,
        init_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.tokens = int(tokens)
        self.width = int(width)
        self.checkpointing = bool(checkpointing)
        self.corrupt_prob = float(corrupt_prob)
        self.corrupt_std = float(corrupt_std)
        self.init_std = float(init_std)

        size = int(round(math.sqrt(self.tokens)))
        if size * size != self.tokens:
            raise ValueError("tokens must be a perfect square")
        self.grid = size

        grid = t.arange(self.tokens).reshape(size, size)
        rows = grid // size
        cols = grid % size
        groups = [
            (rows % 2 == 0) & (cols % 2 == 0),  # coarse 8x8
            (rows % 2 == 0) & (cols % 2 == 1),  # horizontal detail
            (rows % 2 == 1) & (cols % 2 == 0),  # vertical detail
            (rows % 2 == 1) & (cols % 2 == 1),  # diagonal detail
        ]
        masks = t.stack([g.flatten() for g in groups])  # (4, tokens) bool
        observed = t.zeros_like(masks)
        for g in range(1, masks.shape[0]):
            observed[g] = observed[g - 1] | masks[g - 1]
        self.num_groups = int(masks.shape[0])
        self.register_buffer("group_masks", masks, persistent=False)
        self.register_buffer("observed_masks", observed, persistent=False)

        self.inp = nn.Linear(self.token_dim, self.width)
        self.pos = nn.Parameter(t.empty(1, self.tokens, self.width))
        init.normal_(self.pos, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [BiMambaBlock(self.width, d_state, expand, d_conv, dt_rank) for _ in range(int(depth))]
        )
        self.final_norm = nn.LayerNorm(self.width)

        num_tri = self.token_dim * (self.token_dim + 1) // 2
        self.head = nn.Linear(self.width, self.token_dim + num_tri)
        init.zeros_(self.head.weight)
        init.zeros_(self.head.bias)

        tri = t.tril_indices(self.token_dim, self.token_dim)
        self.register_buffer("tri_i", tri[0], persistent=False)
        self.register_buffer("tri_j", tri[1], persistent=False)
        self.register_buffer("tri_diag", tri[0] == tri[1], persistent=False)

        # Start from N(0, init_std^2 I) instead of N(0, I): the flow's latent
        # has std ~7.9, so a unit prior would score ~61 BPD at step 0.
        if self.init_std != 1.0:
            with t.no_grad():
                diag_raw = self.init_std - 1.0 / self.init_std
                diag_idx = self.tri_diag.nonzero(as_tuple=False).squeeze(-1) + self.token_dim
                self.head.bias[diag_idx] = diag_raw

    # ---- conditioner -----------------------------------------------------
    def _encode(self, observed: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        """Return mu and Cholesky factors for all tokens conditioned on the observed ones."""
        batch = observed.shape[0]
        h = self.inp(observed) + self.pos.to(observed.dtype)
        for block in self.blocks:
            if self.training and self.checkpointing:
                h = t.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.final_norm(h)
        with t.autocast(device_type=h.device.type, enabled=False):
            out = self.head(h.float())

        mu = out[..., : self.token_dim]
        raw = out[..., self.token_dim :]
        vals = t.where(self.tri_diag, square_plus(raw), raw)
        lower = raw.new_zeros(batch, self.tokens, self.token_dim, self.token_dim)
        lower[..., self.tri_i, self.tri_j] = vals
        return mu, lower

    @staticmethod
    def _token_logp(z_group: t.Tensor, mu: t.Tensor, lower: t.Tensor) -> t.Tensor:
        diff = (z_group - mu).float()
        lower = lower.float()
        solved = t.linalg.solve_triangular(lower, diff.unsqueeze(-1), upper=False).squeeze(-1)
        quad = (solved * solved).sum(dim=-1)
        diag = t.diagonal(lower, dim1=-2, dim2=-1)
        logdet = 2.0 * t.log(diag).sum(dim=-1)
        d = z_group.shape[-1]
        return -0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)

    # ---- exact group likelihood -----------------------------------------
    def log_prob(self, z: t.Tensor, return_tokens: bool = False):
        """Exact group factorisation; corruption is training-only."""
        batch, length, _ = z.shape
        if length != self.tokens:
            raise ValueError(f"expected {self.tokens} tokens, got {length}")

        observed = z.new_zeros(batch, self.tokens, self.token_dim)
        logp = z.new_zeros(batch)
        tokens = z.new_zeros(batch, self.tokens)

        for g in range(self.num_groups):
            mask = self.group_masks[g]
            inp = observed
            if self.training and self.corrupt_prob > 0.0:
                present = self.observed_masks[g].to(dtype=z.dtype).view(1, self.tokens, 1)
                keep = (t.rand(batch, 1, 1, device=z.device) < self.corrupt_prob).to(dtype=z.dtype)
                inp = observed + t.randn_like(observed) * self.corrupt_std * present * keep

            mu, lower = self._encode(inp)
            logp_g = self._token_logp(z[:, mask], mu[:, mask], lower[:, mask])
            tokens[:, mask] = logp_g
            logp = logp + logp_g.sum(dim=-1)

            observed = observed.clone()
            observed[:, mask] = z[:, mask]

        if return_tokens:
            return logp, tokens
        return logp

    # ---- four-step generation -------------------------------------------
    @t.no_grad()
    def sample(
        self,
        n: int,
        device: t.device,
        generator: t.Generator | None = None,
        temperature: float = 1.0,
    ) -> t.Tensor:
        z = t.zeros(n, self.tokens, self.token_dim, device=device)
        for g in range(self.num_groups):
            mask = self.group_masks[g]
            mu, lower = self._encode(z)
            eps = t.randn(n, int(mask.sum()), self.token_dim, device=device, generator=generator)
            noise = t.matmul(lower[:, mask], eps.unsqueeze(-1)).squeeze(-1)
            z[:, mask] = mu[:, mask] + float(temperature) * noise
        return z