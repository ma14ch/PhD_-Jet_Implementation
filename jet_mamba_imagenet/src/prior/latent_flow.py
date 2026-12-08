"""Stage 2: a second JET flow on the *latent tokens* of stage 1.

Same architecture as stage 1 (MambaVision conditioner), same 256x48 token grid,
but the input is a latent from the frozen image flow instead of an image, so
patchify/unpatchify are identities and there is no dequantization term.

BPD decomposes exactly:  BPD_total = BPD_stage1 + BPD_stage2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jet import Jet


class LatentFlow(Jet):
    """JET's coupling stack with patchify/unpatchify replaced by identity."""

    def patchify(self, x: t.Tensor) -> t.Tensor:
        return x

    def unpatchify(self, x: t.Tensor) -> t.Tensor:
        return x