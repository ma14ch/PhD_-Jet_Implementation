"""FLoMA: the joint two-part model.

Part I  : the existing JET flow with the MambaVision conditioner (bidirectional).
Part II : a causal Mamba prior over the flow's latent tokens.

The forward pass computes both terms of the exact image likelihood in one
graph, so a single optimizer updates both parts:

    BPD = [ -log p2(z) - logdet J1 + D * ln(127.5) ] / (D * ln 2)

There is no detach, no frozen stage, and no cached latent.
"""

from __future__ import annotations

import math
from typing import Any

import torch as t
import torch.nn as nn

try:
    from .jet import Jet
    from .prior import CausalMambaPrior
    from .group_prior import GroupMambaPrior
except ImportError:  # scripts run from floma/src
    from jet import Jet
    from prior import CausalMambaPrior
    from group_prior import GroupMambaPrior

DEFAULT_DEQUANT_SCALE = 127.5


class FLoMA(nn.Module):
    def __init__(self, flow_kwargs: dict[str, Any], prior_kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.flow = Jet(**flow_kwargs)
        prior_type = prior_kwargs.get("type", "ar")
        if prior_type == "group":
            kwargs = {k: v for k, v in prior_kwargs.items() if k != "type"}
            self.prior = GroupMambaPrior(**kwargs)
        else:
            self.prior = CausalMambaPrior(**prior_kwargs)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FLoMA":
        model = config["model"]
        flow_kwargs = {k: v for k, v in model.items() if k not in {"prior"}}
        return cls(flow_kwargs=flow_kwargs, prior_kwargs=model["prior"])

    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        z, logdet = self.flow(x)
        logp, logp_tokens = self.prior.log_prob(z, return_tokens=True)
        return z, logdet, logp, logp_tokens

    def bits_per_dim(
        self,
        x: t.Tensor,
        dequant_scale: float = DEFAULT_DEQUANT_SCALE,
        prior_chunk: int | None = None,
    ) -> tuple[t.Tensor, dict[str, t.Tensor]]:
        """Return per-sample BPD and its three additive components (all BPD units).

        ``prior_chunk`` splits the batch before the prior.  The 512x256x48x48
        Cholesky tensor is 1.2 GB at batch 512, so the trainer evaluates the
        prior in chunks of 64 while Part I keeps its measured micro-batch.
        """
        z, logdet = self.flow(x)
        if prior_chunk is None or prior_chunk >= z.shape[0]:
            logp, logp_tokens = self.prior.log_prob(z, return_tokens=True)
        else:
            logps: list[t.Tensor] = []
            token_logps: list[t.Tensor] = []
            for chunk in z.split(int(prior_chunk), dim=0):
                chunk_logp, chunk_tokens = self.prior.log_prob(chunk, return_tokens=True)
                logps.append(chunk_logp)
                token_logps.append(chunk_tokens)
            logp = t.cat(logps, dim=0)
            logp_tokens = t.cat(token_logps, dim=0)

        dim_count = z.shape[-1] * z.shape[-2]
        normalizer = dim_count * math.log(2.0)

        prior_bpd = -logp / normalizer
        neg_logdet_bpd = -logdet.reshape(-1).float() / normalizer
        dequant_bpd = math.log(dequant_scale) / math.log(2.0)
        bpd = prior_bpd + neg_logdet_bpd + dequant_bpd

        return bpd, {
            "prior_bpd": prior_bpd,
            "neg_logdet_bpd": neg_logdet_bpd,
            "dequant_bpd": dequant_bpd,
            "logp_tokens": logp_tokens,
            "z": z,
        }

    @t.no_grad()
    def sample_from_prior(
        self,
        n: int,
        device: t.device,
        generator: t.Generator | None = None,
        steps: int | None = None,
        temperature: float = 1.0,
    ) -> t.Tensor:
        """Slow ancestral sampler (recompute path); used only for diagnostics.

        A cached-state sampler is a P3 optimisation.  Returns images in
        channels-last ``[-1, 1]`` layout.  The group prior exposes ``sample``
        (four group steps); the AR prior uses the token loop below.
        """
        if hasattr(self.prior, "sample") and callable(self.prior.sample):
            z = self.prior.sample(n, device, generator=generator, temperature=temperature)
            images, _ = self.flow.inverse(z)
            return images

        total = self.prior.tokens if steps is None else int(steps)
        z = t.zeros(n, 0, self.prior.token_dim, device=device)
        for _ in range(total):
            nxt = self.prior.sample_head(z, generator=generator, temperature=temperature)
            z = t.cat([z, nxt.unsqueeze(1)], dim=1)
        images, _ = self.flow.inverse(z)
        return images

    def param_counts(self) -> dict[str, int]:
        return {
            "flow": sum(p.numel() for p in self.flow.parameters()),
            "prior": sum(p.numel() for p in self.prior.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }