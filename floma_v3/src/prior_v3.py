"""FLoMA-v3 part II: group-wise prior with a local conditional flow per group.

Same four coarse-to-fine groups as v2 (64 tokens each, in the order
even-even, even-odd, odd-even, odd-odd).  What changes: the tokens inside a
group are no longer conditionally independent.  A small exact-likelihood flow
F_g maps the group's 64 tokens onto the Gaussian base that the v2 head
predicts,

    p(z_g | z_<g) = N(u ; mu_g, L_g L_g^T) * |det dF_g/dz_g|,
    u = F_g(z_g ; z_<g)

so the group density is still exact and the sampler still needs four group
steps (plus four coupling layers per group).

F_g is four affine coupling layers over the group's 64 tokens.  Its
conditioner is a bidirectional Mamba over the 256-token canvas: the earlier
groups and the observed half of the current group are visible, the target half
is zero.  The final projection of every coupling layer is zero-initialised, so
at step 0 F_g is exactly the identity and the model is exactly v2.

No attention is used anywhere in this file.
"""

from __future__ import annotations

import math
from typing import Optional

import torch as t
import torch.nn as nn
from torch.nn import init

try:
    from .prior import CausalMambaMixer, square_plus
except ImportError:  # scripts run from floma_v3/src
    from prior import CausalMambaMixer, square_plus


def floored_positive(x: t.Tensor, floor: float) -> t.Tensor:
    """Bound a positive quantity below by ``floor`` without moving ``x = 1``.

    ``sqrt(x^2 + f^2) / sqrt(1 + f^2)`` is monotone and smooth, so the gradient
    never dies (a hard clamp would pin a collapsed scale there forever), it
    tends to ``floor`` as ``x -> 0``, and it is exactly ``1`` at ``x = 1``.  That
    last property keeps the zero-initialised head and the step-0 BPD gate
    untouched: with both floors at 0.05 the untrained model is still v2.
    """
    if floor <= 0.0:
        return x
    return t.sqrt(x * x + floor * floor) * (1.0 / math.sqrt(1.0 + floor * floor))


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


class TimeEmbed(nn.Module):
    """Sinusoidal noise level -> additive token embedding (zero at step 0)."""

    def __init__(self, dim: int, channels: int = 64) -> None:
        super().__init__()
        self.channels = int(channels)
        self.mlp = nn.Sequential(
            nn.Linear(self.channels, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        init.zeros_(self.mlp[2].weight)
        init.zeros_(self.mlp[2].bias)

    def forward(self, t_level: Optional[t.Tensor]) -> Optional[t.Tensor]:
        if t_level is None:
            return None
        if not t_level.is_floating_point():
            t_level = t_level.float()
        t_level = t_level.reshape(-1, 1)
        half = self.channels // 2
        freqs = t.exp(
            t.arange(0, half, device=t_level.device, dtype=t_level.dtype)
            * (-math.log(10000.0) / half)
        )
        args = t_level * freqs
        return self.mlp(t.cat([t.sin(args), t.cos(args)], dim=-1))


class LocalCoupling(nn.Module):
    """One affine coupling layer of the local group flow.

    It reads the canvas (earlier groups + the observed half of this group),
    runs a BiMamba stack and predicts bias / raw scale for the target half.
    """

    def __init__(
        self,
        token_dim: int,
        width: int,
        depth: int,
        d_state: int,
        expand: int,
        d_conv: int,
        dt_rank: Optional[int],
        checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.checkpointing = bool(checkpointing)
        self.inp = nn.Linear(token_dim, width)
        self.blocks = nn.ModuleList(
            [BiMambaBlock(width, d_state, expand, d_conv, dt_rank) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 2 * token_dim)
        init.zeros_(self.head.weight)
        init.zeros_(self.head.bias)

    def forward(
        self,
        canvas: t.Tensor,
        positions: t.Tensor,
        pos: t.Tensor,
        group_emb: t.Tensor,
        t_emb: Optional[t.Tensor] = None,
    ) -> tuple[t.Tensor, t.Tensor]:
        h = self.inp(canvas) + pos.to(canvas.dtype) + group_emb.to(canvas.dtype)
        if t_emb is not None:
            h = h + t_emb.to(canvas.dtype)[:, None, :]
        for block in self.blocks:
            if self.training and self.checkpointing:
                h = t.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.norm(h)
        # Keep the coupling parameters (and therefore the logdet) in fp32 even
        # under bf16 autocast: a bf16 log-scale would cost ~1e-2 BPD of noise.
        with t.autocast(device_type=h.device.type, enabled=False):
            out = self.head(h[:, positions].float())
        bias, raw_scale = out.chunk(2, dim=-1)
        return bias, raw_scale


class LocalFlow(nn.Module):
    """Exact flow over one group's 64 tokens, conditioned on the canvas."""

    def __init__(
        self,
        token_dim: int = 48,
        tokens: int = 256,
        width: int = 256,
        depth: int = 4,
        layers: int = 4,
        d_state: int = 8,
        expand: int = 2,
        d_conv: int = 3,
        dt_rank: Optional[int] = None,
        scale_factor: float = 2.0,
        checkpointing: bool = False,
        scale_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.tokens = int(tokens)
        self.layers = int(layers)
        self.scale_factor = float(scale_factor)
        self.scale_floor = float(scale_floor)
        self.pos = nn.Parameter(t.empty(1, self.tokens, width))
        init.normal_(self.pos, mean=0.0, std=0.02)
        self.group_emb = nn.Parameter(t.zeros(4, width))
        # The local conditioner has its own width, so it needs its own
        # noise-level embedding; sharing the prior's width-512 vector would
        # not broadcast against these tokens.
        self.time_embed = TimeEmbed(width)
        self.couplings = nn.ModuleList(
            [
                LocalCoupling(
                    self.token_dim, width, depth, d_state, expand, d_conv, dt_rank, checkpointing
                )
                for _ in range(self.layers)
            ]
        )
        self.register_buffer("log_two", t.tensor(math.log(self.scale_factor)), persistent=False)

    def _canvas(
        self, observed: t.Tensor, group_idx: t.Tensor, cond_idx: t.Tensor, cond_vals: t.Tensor
    ) -> t.Tensor:
        canvas = observed.clone()
        canvas[:, group_idx] = 0.0
        canvas[:, cond_idx] = cond_vals
        return canvas

    def _scale(self, raw_scale: t.Tensor) -> t.Tensor:
        """Effective coupling scale; ``raw_scale = 0`` still gives exactly 1.0."""
        return floored_positive(t.sigmoid(raw_scale) * self.scale_factor, self.scale_floor)

    def _logdet(self, raw_scale: t.Tensor, scale: t.Tensor) -> t.Tensor:
        # With no floor the analytic logsigmoid form is kept so existing
        # checkpoints reproduce bit-for-bit; with a floor the density must be
        # the log of the scale forward() actually applied, or the likelihood
        # and the sampler would describe two different maps.
        if self.scale_floor > 0.0:
            return t.log(scale).sum(dim=(1, 2))
        return (
            t.nn.functional.logsigmoid(raw_scale) + self.log_two.to(raw_scale.dtype)
        ).sum(dim=(1, 2))

    def forward(
        self,
        z_group: t.Tensor,
        observed: t.Tensor,
        group_idx: t.Tensor,
        t_level: Optional[t.Tensor] = None,
        group: int = 0,
    ) -> tuple[t.Tensor, t.Tensor]:
        """z_g -> u_g plus the exact log|det du/dz|."""
        half = z_group.shape[1] // 2
        a, b = z_group[:, :half], z_group[:, half:]
        logdet = z_group.new_zeros(z_group.shape[0])
        t_emb = self.time_embed(t_level)
        for layer, coupling in enumerate(self.couplings):
            if layer % 2 == 0:
                cond_vals, cond_idx = a, group_idx[:half]
                tgt_vals, tgt_idx = b, group_idx[half:]
            else:
                cond_vals, cond_idx = b, group_idx[half:]
                tgt_vals, tgt_idx = a, group_idx[:half]

            canvas = self._canvas(observed, group_idx, cond_idx, cond_vals)
            bias, raw_scale = coupling(
                canvas, tgt_idx, self.pos, self.group_emb[group:group + 1], t_emb
            )
            scale = self._scale(raw_scale)
            tgt_vals = (tgt_vals + bias) * scale
            logdet = logdet + self._logdet(raw_scale, scale)

            if layer % 2 == 0:
                b = tgt_vals
            else:
                a = tgt_vals
        return t.cat([a, b], dim=1), logdet

    def inverse(
        self,
        u_group: t.Tensor,
        observed: t.Tensor,
        group_idx: t.Tensor,
        t_level: Optional[t.Tensor] = None,
        group: int = 0,
    ) -> t.Tensor:
        """u_g -> z_g (no logdet: the decoder does not need it)."""
        half = u_group.shape[1] // 2
        a, b = u_group[:, :half], u_group[:, half:]
        t_emb = self.time_embed(t_level)
        for layer in range(self.layers - 1, -1, -1):
            coupling = self.couplings[layer]
            if layer % 2 == 0:
                cond_vals, cond_idx = a, group_idx[:half]
                tgt_vals, tgt_idx = b, group_idx[half:]
            else:
                cond_vals, cond_idx = b, group_idx[half:]
                tgt_vals, tgt_idx = a, group_idx[:half]

            canvas = self._canvas(observed, group_idx, cond_idx, cond_vals)
            bias, raw_scale = coupling(
                canvas, tgt_idx, self.pos, self.group_emb[group:group + 1], t_emb
            )
            scale = self._scale(raw_scale)
            tgt_vals = tgt_vals / scale - bias

            if layer % 2 == 0:
                b = tgt_vals
            else:
                a = tgt_vals
        return t.cat([a, b], dim=1)


class GroupFlowPrior(nn.Module):
    """v2 base density + a local exact flow inside every group."""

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
        local_width: int = 256,
        local_depth: int = 4,
        local_layers: int = 4,
        local_checkpointing: bool = False,
        diag_floor: float = 0.0,
        scale_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.tokens = int(tokens)
        self.width = int(width)
        self.checkpointing = bool(checkpointing)
        self.diag_floor = float(diag_floor)
        self.scale_floor = float(scale_floor)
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
        self.register_buffer(
            "group_indices", t.stack([m.nonzero(as_tuple=True)[0] for m in masks]),
            persistent=False,
        )

        self.inp = nn.Linear(self.token_dim, self.width)
        self.pos = nn.Parameter(t.empty(1, self.tokens, self.width))
        init.normal_(self.pos, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [BiMambaBlock(self.width, d_state, expand, d_conv, dt_rank) for _ in range(int(depth))]
        )
        self.final_norm = nn.LayerNorm(self.width)
        self.time_embed = TimeEmbed(self.width)

        num_tri = self.token_dim * (self.token_dim + 1) // 2
        self.head = nn.Linear(self.width, self.token_dim + num_tri)
        init.zeros_(self.head.weight)
        init.zeros_(self.head.bias)

        tri = t.tril_indices(self.token_dim, self.token_dim)
        self.register_buffer("tri_i", tri[0], persistent=False)
        self.register_buffer("tri_j", tri[1], persistent=False)
        self.register_buffer("tri_diag", tri[0] == tri[1], persistent=False)

        # Start from N(0, init_std^2 I) instead of N(0, I): the flow's latent
        # has std ~7.9 for a warm flow, 1.0 keeps the from-scratch arm sane.
        if self.init_std != 1.0:
            with t.no_grad():
                diag_raw = self.init_std - 1.0 / self.init_std
                diag_idx = self.tri_diag.nonzero(as_tuple=False).squeeze(-1) + self.token_dim
                self.head.bias[diag_idx] = diag_raw

        self.local = LocalFlow(
            token_dim=self.token_dim,
            tokens=self.tokens,
            width=local_width,
            depth=local_depth,
            layers=local_layers,
            d_state=d_state,
            expand=expand,
            d_conv=d_conv,
            dt_rank=dt_rank,
            checkpointing=local_checkpointing,
            scale_floor=self.scale_floor,
        )

    # ---- conditioner -----------------------------------------------------
    def _encode(
        self, observed: t.Tensor, t_emb: Optional[t.Tensor] = None
    ) -> tuple[t.Tensor, t.Tensor]:
        """Return mu and Cholesky factors for all tokens conditioned on the observed ones."""
        batch = observed.shape[0]
        h = self.inp(observed) + self.pos.to(observed.dtype)
        if t_emb is not None:
            h = h + t_emb.to(h.dtype)[:, None, :]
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
        diag = floored_positive(square_plus(raw), self.diag_floor)
        vals = t.where(self.tri_diag, diag, raw)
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

    def _corrupt(self, observed: t.Tensor, g: int) -> t.Tensor:
        if not (self.training and self.corrupt_prob > 0.0):
            return observed
        present = self.observed_masks[g].to(dtype=observed.dtype).view(1, self.tokens, 1)
        keep = (t.rand(observed.shape[0], 1, 1, device=observed.device) < self.corrupt_prob)
        return observed + t.randn_like(observed) * self.corrupt_std * present * keep.to(
            observed.dtype
        )

    # ---- exact group likelihood -----------------------------------------
    def log_prob(
        self,
        z: t.Tensor,
        return_tokens: bool = False,
        t_level: Optional[t.Tensor] = None,
    ):
        """Exact group factorisation; corruption is training-only."""
        batch, length, _ = z.shape
        if length != self.tokens:
            raise ValueError(f"expected {self.tokens} tokens, got {length}")

        t_emb = self.time_embed(t_level)
        observed = z.new_zeros(batch, self.tokens, self.token_dim)
        logp = z.new_zeros(batch)
        tokens = z.new_zeros(batch, self.tokens)

        for g in range(self.num_groups):
            mask = self.group_masks[g]
            group_idx = self.group_indices[g]
            inp = self._corrupt(observed, g)

            mu, lower = self._encode(inp, t_emb)
            u_g, flow_logdet = self.local(z[:, mask], inp, group_idx, t_level, g)
            logp_g = self._token_logp(u_g, mu[:, mask], lower[:, mask])
            # Spread the group's flow logdet evenly so summing the stored
            # token logps still reproduces the exact group log density.
            logp_g = logp_g + flow_logdet[:, None] / float(group_idx.numel())

            tokens[:, mask] = logp_g
            logp = logp + logp_g.sum(dim=-1)

            observed = observed.clone()
            observed[:, mask] = z[:, mask]

        if return_tokens:
            return logp, tokens
        return logp

    def base_log_prob(
        self, z: t.Tensor, t_level: Optional[t.Tensor] = None
    ) -> t.Tensor:
        """v2 density (no local flow); used by the P0 identity gate."""
        t_emb = self.time_embed(t_level)
        observed = z.new_zeros(z.shape[0], self.tokens, self.token_dim)
        logp = z.new_zeros(z.shape[0])
        for g in range(self.num_groups):
            mask = self.group_masks[g]
            mu, lower = self._encode(observed, t_emb)
            logp = logp + self._token_logp(z[:, mask], mu[:, mask], lower[:, mask]).sum(dim=-1)
            observed = observed.clone()
            observed[:, mask] = z[:, mask]
        return logp

    # ---- four-step generation -------------------------------------------
    @t.no_grad()
    def sample(
        self,
        n: int,
        device: t.device,
        generator: t.Generator | None = None,
        temperature: float = 1.0,
        t_level: Optional[t.Tensor] = None,
    ) -> t.Tensor:
        z = t.zeros(n, self.tokens, self.token_dim, device=device)
        t_emb = self.time_embed(t_level)
        for g in range(self.num_groups):
            mask = self.group_masks[g]
            group_idx = self.group_indices[g]
            mu, lower = self._encode(z, t_emb)
            eps = t.randn(
                n, int(mask.sum()), self.token_dim, device=device, generator=generator
            )
            noise = t.matmul(lower[:, mask], eps.unsqueeze(-1)).squeeze(-1)
            u_g = mu[:, mask] + float(temperature) * noise
            z[:, mask] = self.local.inverse(u_g, z, group_idx, t_level, g)
        return z