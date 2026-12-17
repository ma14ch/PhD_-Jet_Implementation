"""FLoMA-v3: the joint two-part model with TarFlow noise levels and a local
conditional flow inside every prior group.

Part I  : the same JET/MambaVision flow as v1/v2, now conditioned on a noise
          level ``t`` (zero-initialised embedding, so t = 0 is the v2 flow).
Part II : four coarse-to-fine groups whose within-group density is an exact
          local flow (``prior_v3.GroupFlowPrior``).

Both parts see one graph and one optimizer; there is no detach, no frozen
stage and no cached latent:

    BPD = [ -log p2(z | t) - logdet J1(x | t) + D ln(127.5) ] / (D ln 2)

At ``t = 0`` this is the exact likelihood of the model on clean, dequantised
data.  At ``t > 0`` it is the exact likelihood of the noisy distribution the
flow was trained on (the TarFlow smoothed objective).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch as t
import torch.nn as nn

try:
    from .jet import Jet
    from .prior_v3 import GroupFlowPrior
except ImportError:  # scripts run from floma_v3/src
    from jet import Jet
    from prior_v3 import GroupFlowPrior

DEFAULT_DEQUANT_SCALE = 127.5
DEFAULT_NOISE_MAX = 0.1


class FLoMAv3(nn.Module):
    def __init__(
        self,
        flow_kwargs: dict[str, Any],
        prior_kwargs: dict[str, Any],
        noise_max: float = DEFAULT_NOISE_MAX,
    ) -> None:
        super().__init__()
        self.flow = Jet(**flow_kwargs)
        kwargs = {k: v for k, v in prior_kwargs.items() if k != "type"}
        self.prior = GroupFlowPrior(**kwargs)
        self.noise_max = float(noise_max)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FLoMAv3":
        model = config["model"]
        flow_kwargs = {k: v for k, v in model.items() if k not in {"prior", "noise_max"}}
        return cls(
            flow_kwargs=flow_kwargs,
            prior_kwargs=model["prior"],
            noise_max=float(model.get("noise_max", DEFAULT_NOISE_MAX)),
        )

    def forward(
        self, x: t.Tensor, t_level: Optional[t.Tensor] = None
    ) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        z, logdet = self.flow(x, t_level)
        logp, logp_tokens = self.prior.log_prob(z, return_tokens=True, t_level=t_level)
        return z, logdet, logp, logp_tokens

    def bits_per_dim(
        self,
        x: t.Tensor,
        dequant_scale: float = DEFAULT_DEQUANT_SCALE,
        prior_chunk: int | None = None,
        t_level: Optional[t.Tensor] = None,
    ) -> tuple[t.Tensor, dict[str, t.Tensor]]:
        """Per-sample BPD and its additive components, all in BPD units.

        ``t_level`` is ``None`` (or zeros) for the clean model, a tensor of
        values in ``[0, 1]`` for the noise-augmented (smoothed) objective.
        ``prior_chunk`` splits the batch before the prior so the 256x48x48
        Cholesky tensor never inflates to the full micro-batch.
        """
        z, logdet = self.flow(x, t_level)
        if prior_chunk is None or prior_chunk >= z.shape[0]:
            logp, logp_tokens = self.prior.log_prob(z, return_tokens=True, t_level=t_level)
        else:
            logps: list[t.Tensor] = []
            token_logps: list[t.Tensor] = []
            start = 0
            for chunk in z.split(int(prior_chunk), dim=0):
                end = start + chunk.shape[0]
                chunk_t = None if t_level is None else t_level[start:end]
                chunk_logp, chunk_tokens = self.prior.log_prob(
                    chunk, return_tokens=True, t_level=chunk_t
                )
                logps.append(chunk_logp)
                token_logps.append(chunk_tokens)
                start = end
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
        temperature: float = 1.0,
        denoise_steps: int = 0,
        denoise_sigma: float | None = None,
    ) -> t.Tensor:
        """Four-group ancestral sample; optional TarFlow annealed denoising.

        The plain path is the joint model's own sampler: z ~ prior, then the
        inverse flow at ``t = 0``.  With ``denoise_steps > 0`` the image is
        re-encoded at a noise level and decoded at ``t = 0`` for each level,
        which is the post-training denoising pass of TarFlow.  The refined
        images are a diagnostic of the flow side; the exact likelihood is not
        affected either way.
        """
        zeros = None
        z = self.prior.sample(n, device, generator=generator, temperature=temperature)
        images, _ = self.flow.inverse(z, zeros)

        if denoise_steps > 0:
            sigma_max = float(self.noise_max if denoise_sigma is None else denoise_sigma)
            for k in range(int(denoise_steps), 0, -1):
                sigma = sigma_max * float(k) / float(denoise_steps)
                noise = t.randn(images.shape, device=device, generator=generator)
                noisy = images + sigma * noise
                level = t.full((n,), sigma / max(sigma_max, 1e-8), device=device)
                zt, _ = self.flow(noisy, level)
                images, _ = self.flow.inverse(zt, zeros)
        return images

    def param_counts(self) -> dict[str, int]:
        return {
            "flow": sum(p.numel() for p in self.flow.parameters()),
            "prior": sum(p.numel() for p in self.prior.parameters()),
            "prior_backbone": sum(p.numel() for p in self.prior.blocks.parameters())
            + sum(p.numel() for p in self.prior.head.parameters())
            + sum(p.numel() for p in self.prior.inp.parameters())
            + sum(p.numel() for p in self.prior.final_norm.parameters())
            + self.prior.pos.numel()
            + sum(p.numel() for p in self.prior.time_embed.parameters()),
            "local_flow": sum(p.numel() for p in self.prior.local.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }