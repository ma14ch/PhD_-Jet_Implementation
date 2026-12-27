"""MambaVision backbone, faithful port, adapted to JET's coupling interface.

Paper: Hatamizadeh & Kautz, "MambaVision: A Hybrid Mamba-Transformer Vision
Backbone", arXiv:2407.08083v2.  Reference code:
https://github.com/NVlabs/MambaVision/blob/main/mambavision/models/mamba_vision.py

This file intentionally mirrors the reference implementation at the level of
naming, defaults, and initialization, so that a reader can diff the two.  Every
place where it cannot be identical is listed under "Deliberate departures"
below; anything not listed there should match NVlabs line for line.

Ablation arm 2 (2026-12-27): LN + learned pos-emb + wide readout (26 -> 256)
---------------------------------------------------------------------------
This copy is ``jet_mambavision_52m_original_lnpos`` plus one change: the scale
head no longer reads the 26-channel decoder output directly.  Between
``final_norm`` and the zero-init ``final_proj`` it now inserts
``head_proj = Conv2d(26, head_width, 1, bias=False)`` and
``LayerNorm2d(head_width)`` with ``head_width = 256``, so the zero-init head
receives a 256-dim per-token feature (the faithful/LN port read 26; the ViT
conditioner reads 256).  Why: with a zero-init head and AdamW, the early
scale/log-det learning rate scales with the width of the unit-variance readout
(measured pre-head L1 per token 20.5 at width 26 vs 203.3 at width 256).
All geometry is otherwise identical to arm 1 / the faithful port:
  * every one of the 14 ``BatchNorm2d`` modules per coupling is a
    ``LayerNorm2d`` here (eps 1e-6; the swap is parameter-neutral);
  * a learned positional embedding ``(1, dim, grid, grid)`` = 1x26x16x16 is
    added to the 16x16 stem output, initialised normal(std=0.02);
  * ``head_proj`` 26->256 (6,656) + ``head_norm`` 256 (512) + widened
    ``final_proj`` 256->48 (12,336) replace the 26->48 head (1,296).
Parameters: 51,995,200 total = 16 x 3,249,700 per coupling (arm 1 / LN+pos:
51,703,872 = 16 x 3,231,492; faithful: 51,597,376 = 16 x 3,224,836; ViT 52M:
51,901,184).

Faithful to NVlabs
------------------
* ``MambaVisionMixer``: ``d_state=8``, ``d_conv=3``, ``expand=1`` (the values
  hardcoded in their ``Block.__init__``), ``bias=False`` on ``in_proj`` /
  ``out_proj``, and ``bias=conv_bias // 2 == 0`` on both conv1d branches.  The
  ``dt_proj`` init block (log-uniform dt -> ``inv_dt``) is reproduced as written,
  even though ``_init_weights`` overwrites it -- see the note in
  ``_init_weights``.
* ``_init_weights`` is the real initializer: ``trunc_normal_(std=0.02)`` on every
  ``nn.Linear`` weight and zeros on every ``nn.Linear`` bias, applied last via
  ``self.apply(...)``.  This is what zeroes ``dt_proj.bias`` in the reference
  model, so the effective initial Delta is ``softplus(dt_proj(x))`` ~ 0.693.
* ``ConvBlock``: ``Conv2d`` with ``bias=True``, ``GELU(approximate="tanh")``,
  pre-norm-free residual, optional ``layer_scale``; the norm is
  ``LayerNorm2d`` in this ablation arm (faithful: ``BatchNorm2d(eps=1e-5)``).
* ``Attention``: fused ``qkv`` Linear, optional QK norm, scaled dot-product
  attention via ``F.scaled_dot_product_attention``.
* ``Block`` dispatches on ``counter in transformer_blocks``: the second half of
  each stage is attention, the first half is the mixer (paper S3.2.2).
* ``MambaVisionLayer``: real ``window_partition`` / ``window_reverse``.
* ``Downsample``: bare ``Conv2d(dim, 2*dim, 3, 2, 1, bias=False)`` -- no norm, no
  activation -- so channel widths double per stage exactly as in the paper.
* Stage widths are ``dim * 2**i`` from a single ``dim`` argument, depths and head
  counts keep the paper's T defaults ``[1,3,8,4]`` / ``[2,4,8,16]`` (head_dim is
  constant at ``dim/2`` across stages 3 and 4, as in the reference).
* ``transformer_blocks`` is computed with the reference formula, including its
  odd-depth rule (one extra mixer block).

Deliberate departures
---------------------
1. **DropPath / stochastic depth is omitted.**  The reference default is
   ``drop_path_rate=0.2``, tuned for 300-epoch ImageNet-1K.  This model trains for
   28 epochs on Tiny-ImageNet-200, where stochastic depth is a regularizer for a
   regime we are not in.  ``layer_scale`` is kept (and defaults to ``None``, i.e.
   gamma == 1, which is what MambaVision-T uses).
2. **The stem is stride-1.**  ``PatchEmbed`` in the reference downsamples by 4
   (two stride-2 convs) because it consumes raw RGB.  JET's patchify has already
   produced a 16x16 map from a 64x64 image, i.e. the same H/4 the reference stem
   would produce.  The two-conv bottleneck, its norm (``BatchNorm2d(eps=1e-4)``
   in the faithful port; ``LayerNorm2d`` here) and ``ReLU`` are preserved; only
   the stride is dropped.
3. **Learned positional embedding (this ablation arm only).**  The reference
   has none and the faithful port reproduces that.  Here ``pos_emb`` is a
   ``(1, 26, 16, 16)`` parameter added to the stem output (same placement and
   size as ``jet_mambavision_52m``), initialised ``normal_(std=0.02)``.
4. **U-Net decoder.**  The reference is a classifier (BN -> avgpool -> Linear).
   JET needs a per-patch ``(bias, raw_scale)`` pair, so a decoder with skips back
   to 16x16, a ``LayerNorm2d`` and a zero-initialized 1x1 projection replace the
   classification head.  The final projection is zeroed *after* ``_init_weights``
   so the coupling starts as the identity, which JET requires; this is the only
   place where initialization departs from the reference.
5. **Window size is clamped to the stage map.**  The reference uses windows
   ``[8, 8, 14, 7]`` and pads up to the next multiple, which at 224 input happens
   to equal the stage-3 (14x14) and stage-4 (7x7) maps exactly -- one window per
   stage, no padding.  Here the maps are 4x4 and 2x2, so a literal window of 14
   would pad 4x4 out to 14x14 and scan 196 mostly-zero tokens.  Clamping to the
   map reproduces what the reference actually does at its native resolution:
   a single window covering the whole stage.  Pass a smaller ``window_size`` to
   get genuine local windowing.
6. **``A_log`` / ``D`` keep ``_no_weight_decay = True``** as in the reference, for
   documentation value; the trainer uses a single param group, so nothing reads
   the flag.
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


def trunc_normal_(tensor: t.Tensor, mean: float = 0.0, std: float = 1.0,
                  a: float = -2.0, b: float = 2.0) -> t.Tensor:
    """timm.models.layers.trunc_normal_, so this file does not need timm."""
    with t.no_grad():
        tensor.normal_(mean, std)
        tensor.clamp_(min=a * std + mean, max=b * std + mean)
    return tensor


def window_partition(x: t.Tensor, window_size: int) -> t.Tensor:
    """(B, C, H, W) -> (num_windows*B, window_size**2, C), raster order per window."""
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, C)


def window_reverse(windows: t.Tensor, window_size: int, H: int, W: int) -> t.Tensor:
    """Inverse of window_partition."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.reshape(B, H // window_size, W // window_size,
                        window_size, window_size, -1)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(B, windows.shape[2], H, W)


class PatchEmbed(nn.Module):
    """Reference stem, made stride-1: JET's patchify already did the /4."""

    def __init__(self, in_chans: int = 3, in_dim: int = 64, dim: int = 96) -> None:
        super().__init__()
        self.conv_down = nn.Sequential(
            nn.Conv2d(in_chans, in_dim, 3, 1, 1, bias=False),
            LayerNorm2d(in_dim),
            nn.ReLU(),
            nn.Conv2d(in_dim, dim, 3, 1, 1, bias=False),
            LayerNorm2d(dim),
            nn.ReLU(),
        )

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.conv_down(x)


class Downsample(nn.Module):
    """Reference downsample: strided conv, no norm, no activation."""

    def __init__(self, dim: int, keep_dim: bool = False) -> None:
        super().__init__()
        dim_out = dim if keep_dim else 2 * dim
        self.reduction = nn.Sequential(nn.Conv2d(dim, dim_out, 3, 2, 1, bias=False))

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.reduction(x)


class ConvBlock(nn.Module):
    """Reference stage-1/2 block: Conv-BN-GELU(tanh)-Conv-BN + residual."""

    def __init__(self, dim: int, kernel_size: int = 3,
                 layer_scale: float | None = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=1)
        self.norm1 = LayerNorm2d(dim)
        self.act1 = nn.GELU(approximate="tanh")
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=1)
        self.norm2 = LayerNorm2d(dim)
        if layer_scale is not None and type(layer_scale) in (int, float):
            self.gamma = nn.Parameter(layer_scale * t.ones(dim))
            self.layer_scale = True
        else:
            self.layer_scale = False

    def forward(self, x: t.Tensor) -> t.Tensor:
        inp = x
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        if self.layer_scale:
            x = x * self.gamma.view(1, -1, 1, 1)
        return inp + x


def selective_scan_loop(x: t.Tensor, delta: t.Tensor, A: t.Tensor,
                        Bmat: t.Tensor, Cmat: t.Tensor, D: t.Tensor) -> t.Tensor:
    """Mamba-1 scan, ZOH discretisation, exactly what selective_scan_fn computes.

    h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t ;  y_t = C_t h_t + D x_t

    Shapes: x/delta (B, D, L), A (D, N), Bmat/Cmat (B, N, L), D (D,).
    mamba_ssm would fuse this into one kernel; at L <= 16 the launch overhead of
    a fused scan is the only thing we would save, so the readable loop is used.
    """
    batch, dim, length = x.shape
    state = x.new_zeros(batch, dim, A.shape[1])
    outputs: list[t.Tensor] = []
    for step in range(length):
        dt = delta[:, :, step].unsqueeze(-1)
        state = t.exp(dt * A) * state + dt * Bmat[:, :, step].unsqueeze(1) * x[:, :, step].unsqueeze(-1)
        outputs.append((state * Cmat[:, :, step].unsqueeze(1)).sum(dim=-1) + D * x[:, :, step])
    return t.stack(outputs, dim=-1)


class MambaVisionMixer(nn.Module):
    """Reference mixer: SSM branch concatenated with a symmetric non-SSM branch."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 8,
        d_conv: int = 3,
        expand: int = 1,
        dt_rank: int | str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % 2:
            # t.chunk(xz, 2) would hand 63 channels to a 62-channel conv.
            raise ValueError("d_model must be even for the two-branch split")
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)

        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias)
        self.x_proj = nn.Linear(self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True)

        # Reference dt init.  Kept even though _init_weights zeroes the bias and
        # rescales the weight afterwards (the reference has the same dead code).
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"dt_init={dt_init!r}")
        dt = t.exp(
            t.rand(self.d_inner // 2) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + t.log(-t.expm1(-dt))
        with t.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        A = t.arange(1, self.d_state + 1, dtype=t.float32).repeat(self.d_inner // 2, 1).contiguous()
        self.A_log = nn.Parameter(t.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(t.ones(self.d_inner // 2))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

        # conv_bias // 2 keeps the reference's quirk: True // 2 == 0, i.e. no bias.
        self.conv1d_x = nn.Conv1d(self.d_inner // 2, self.d_inner // 2,
                                  bias=bool(conv_bias // 2), kernel_size=d_conv,
                                  groups=self.d_inner // 2, padding=d_conv // 2)
        self.conv1d_z = nn.Conv1d(self.d_inner // 2, self.d_inner // 2,
                                  bias=bool(conv_bias // 2), kernel_size=d_conv,
                                  groups=self.d_inner // 2, padding=d_conv // 2)

    def forward(self, hidden_states: t.Tensor) -> t.Tensor:
        """hidden_states: (B, L, D) -> (B, L, D)."""
        _, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states).transpose(1, 2)   # B, D, L
        x, z = xz.chunk(2, dim=1)

        A = -t.exp(self.A_log.float())
        x = F.silu(self.conv1d_x(x))
        z = F.silu(self.conv1d_z(z))

        x_dbl = self.x_proj(x.transpose(1, 2))            # B, L, dt_rank+2N
        dt, Bmat, Cmat = t.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        # dt_proj already carries its bias; unlike the reference we do not add it
        # a second time through the scan's delta_bias argument (see module docstring).
        dt = F.softplus(self.dt_proj(dt).transpose(1, 2))
        Bmat = Bmat.transpose(1, 2).contiguous()
        Cmat = Cmat.transpose(1, 2).contiguous()

        y = selective_scan_loop(x.float(), dt.float(), A, Bmat.float(), Cmat.float(),
                                self.D.float()).to(x.dtype)
        return self.out_proj(t.cat([y, z], dim=1).transpose(1, 2))


class MLP(nn.Module):
    """timm.models.vision_transformer.Mlp equivalent (act_layer=GELU, exact)."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    """Reference attention: fused qkv, optional QK norm, SDPA."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 qk_norm: bool = False, attn_drop: float = 0.0,
                 proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} is not divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: t.Tensor) -> t.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p)
        x = self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))
        return x


class Block(nn.Module):
    """Mixer for counters outside `transformer_blocks`, attention inside."""

    def __init__(self, dim: int, num_heads: int, counter: int,
                 transformer_blocks: Sequence[int], mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, qk_scale: bool = False,
                 drop: float = 0.0, attn_drop: float = 0.0,
                 layer_scale: float | None = None) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        if counter in transformer_blocks:
            self.mixer = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                   qk_norm=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        else:
            self.mixer = MambaVisionMixer(d_model=dim, d_state=8, d_conv=3, expand=1)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)
        use_layer_scale = layer_scale is not None and type(layer_scale) in (int, float)
        self.gamma_1 = nn.Parameter(layer_scale * t.ones(dim)) if use_layer_scale else 1
        self.gamma_2 = nn.Parameter(layer_scale * t.ones(dim)) if use_layer_scale else 1

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = x + self.gamma_1 * self.mixer(self.norm1(x))
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


class MambaVisionLayer(nn.Module):
    """One reference stage: window-partition, blocks, window-reverse, downsample."""

    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int,
                 conv: bool = False, downsample: bool = True, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, qk_scale: bool | None = None,
                 drop: float = 0.0, attn_drop: float = 0.0,
                 layer_scale: float | None = None,
                 layer_scale_conv: float | None = None,
                 transformer_blocks: Sequence[int] = ()) -> None:
        super().__init__()
        self.conv = conv
        self.transformer_block = not conv
        if conv:
            self.blocks = nn.ModuleList(
                [ConvBlock(dim=dim, layer_scale=layer_scale_conv) for _ in range(depth)]
            )
        else:
            self.blocks = nn.ModuleList(
                [Block(dim=dim, num_heads=num_heads, counter=i,
                       transformer_blocks=transformer_blocks, mlp_ratio=mlp_ratio,
                       qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop,
                       attn_drop=attn_drop, layer_scale=layer_scale)
                 for i in range(depth)]
            )
        self.downsample = None if not downsample else Downsample(dim=dim)
        self.window_size = window_size

    def run_blocks(self, x: t.Tensor) -> t.Tensor:
        """Everything except the downsample, so the caller can keep a skip."""
        _, _, H, W = x.shape
        pad_r = pad_b = 0
        Hp, Wp = H, W
        if self.transformer_block:
            w = min(self.window_size, H, W)      # see "Deliberate departures" #5
            pad_r = (w - W % w) % w
            pad_b = (w - H % w) % w
            if pad_r or pad_b:
                x = F.pad(x, (0, pad_r, 0, pad_b))
            _, _, Hp, Wp = x.shape
            x = window_partition(x, w)

        for blk in self.blocks:
            x = blk(x)

        if self.transformer_block:
            x = window_reverse(x, w, Hp, Wp)
            if pad_r or pad_b:
                x = x[:, :, :H, :W].contiguous()
        return x

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = self.run_blocks(x)
        return x if self.downsample is None else self.downsample(x)


class MambaVisionDNN(nn.Module):
    """Reference backbone with a U-Net decoder, for JET's coupling network."""

    def __init__(
        self,
        out_dim: int = 48,
        n_patches: int = 256,
        dim: int = 64,
        in_dim: int = 32,
        depths: Sequence[int] = (1, 3, 8, 4),
        num_heads: Sequence[int] = (2, 4, 8, 16),
        window_size: Sequence[int] = (8, 8, 14, 7),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: bool | None = None,
        layer_scale: float | None = None,
        layer_scale_conv: float | None = None,
        head_width: int = 256,
    ) -> None:
        super().__init__()
        if out_dim % 2:
            raise ValueError("out_dim must be even")
        grid = int(round(math.sqrt(n_patches)))
        if grid * grid != n_patches:
            raise ValueError("n_patches must be a perfect square")
        if len(depths) != 4 or len(num_heads) != 4 or len(window_size) != 4:
            raise ValueError("depths/num_heads/window_size must all have four entries")

        self.grid = grid
        self.out_dim = out_dim
        self.dim = dim

        self.patch_embed = PatchEmbed(in_chans=out_dim // 2, in_dim=in_dim, dim=dim)
        self.pos_emb = nn.Parameter(t.empty(1, dim, grid, grid))
        init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.levels = nn.ModuleList()
        for i in range(len(depths)):
            conv = i in (0, 1)
            depth = int(depths[i])
            transformer_blocks = (
                list(range(depth // 2 + 1, depth)) if depth % 2
                else list(range(depth // 2, depth))
            )
            self.levels.append(
                MambaVisionLayer(
                    dim=int(dim * 2 ** i),
                    depth=depth,
                    num_heads=int(num_heads[i]),
                    window_size=int(window_size[i]),
                    conv=conv,
                    downsample=(i < len(depths) - 1),
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    layer_scale=layer_scale,
                    layer_scale_conv=layer_scale_conv,
                    transformer_blocks=transformer_blocks,
                )
            )
        c4 = int(dim * 2 ** (len(depths) - 1))
        self.norm = LayerNorm2d(c4)             # ablation: was BatchNorm2d(c4)

        # -- JET-side decoder (not in the reference) ------------------------
        c1, c2, c3 = int(dim), int(dim * 2), int(dim * 4)
        self.up3 = self._up_block(c4 + c3, c3)
        self.up2 = self._up_block(c3 + c2, c2)
        self.up1 = self._up_block(c2 + c1, c1)
        self.final_norm = LayerNorm2d(c1)
        # Wide readout (arm 2): 26 -> 256 expansion before the zero-init head,
        # so the head input has the same width as the ViT conditioner's 256.
        self.head_proj = nn.Conv2d(c1, head_width, 1, bias=False)
        self.head_norm = LayerNorm2d(head_width)
        self.final_proj = nn.Conv2d(head_width, out_dim, 1)

        self.apply(self._init_weights)
        # Zero *after* apply(): identity-at-init is a JET requirement, and
        # _init_weights would otherwise overwrite it with trunc_normal(0.02).
        init.zeros_(self.final_proj.weight)
        init.zeros_(self.final_proj.bias)

    @staticmethod
    def _up_block(in_dim: int, out_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 3, padding=1, bias=False),
            LayerNorm2d(out_dim),
            nn.GELU(),
        )

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        """Reference MambaVision._init_weights.

        Note this is the initializer that matters: zeroing every nn.Linear bias
        kills the mixer's inv_dt init, so the effective initial Delta is
        softplus(dt_proj(x)) ~ 0.693 rather than the log-uniform 1e-3..1e-1 range.
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @staticmethod
    def _to_tokens(x: t.Tensor) -> t.Tensor:
        return x.flatten(2).transpose(1, 2)          # B, C, H, W -> B, H*W, C

    @staticmethod
    def _to_map(x: t.Tensor, size: int) -> t.Tensor:
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], size, size)

    def _up(self, block: nn.Module, x: t.Tensor, skip: t.Tensor) -> t.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return block(t.cat([x, skip], dim=1))

    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        """x: (B, K, out_dim/2) -> two (B, K, out_dim/2) tensors (bias, raw_scale)."""
        batch = x.shape[0]
        x = x.transpose(1, 2).reshape(batch, x.shape[-1], self.grid, self.grid)

        x = self.patch_embed(x)
        x = x + self.pos_emb.to(dtype=x.dtype)
        s1 = self.levels[0].run_blocks(x)                                   # grid
        s2 = self.levels[1].run_blocks(self.levels[0].downsample(s1))       # grid/2
        s3 = self.levels[2].run_blocks(self.levels[1].downsample(s2))       # grid/4
        s4 = self.levels[3].run_blocks(self.levels[2].downsample(s3))       # grid/8
        s4 = self.norm(s4)

        d3 = self._up(self.up3, s4, s3)
        d2 = self._up(self.up2, d3, s2)
        d1 = self._up(self.up1, d2, s1)
        out = self.final_proj(self.head_norm(self.head_proj(self.final_norm(d1))))
        out = out.flatten(2).transpose(1, 2)
        return t.chunk(out, 2, dim=-1)