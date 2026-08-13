import math
import os
from functools import partial

import torch as t
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.distributions import Normal
from torch.optim.lr_scheduler import LambdaLR

from .data.image_folder import ImageFolderDataset


def get_pretrained():
    pretrained_path = "models/jet_imagenet64x64_200m/jet_imagenet64x64_200m.safetensors"
    os.makedirs("models", exist_ok=True)

    if not os.path.exists(pretrained_path):
        _ = hf_hub_download(
            repo_id="btrude/jet_imagenet64x64_200m",
            filename="jet_imagenet64x64_200m.safetensors",
            local_dir="models/jet_imagenet64x64_200m",
        )
    return load_file(pretrained_path)


def _cosine_schedule(
    current_step,
    *,
    num_warmup_steps,
    num_training_steps,
    min_lr_scale,
    num_cycles,
):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))

    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(
        min_lr_scale,
        min_lr_scale + 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * (2.0) * progress)) * (1.0 - min_lr_scale),
    )


def cosine_schedule(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    min_lr_scale=0.1,
    num_cycles=0.5,
    last_epoch=-1,
):
    lr_lambda = partial(
        _cosine_schedule,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_scale=min_lr_scale,
        num_cycles=num_cycles,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


ImageDataset = ImageFolderDataset


def preprocess(x):
    """Uniformly dequantize [0, 1] image tensors and map them to [-1, 1).

    The datasets are stored as integer pixels.  Training normalises them to
    ``[0, 1]`` before this function, so this is the exact continuous version
    of ``x = 2 * (I + U(0, 1)) / 256 - 1``.  The resulting bin width is
    ``1 / 128`` and must match the correction in :func:`bits_per_dim`.
    """
    pixels = x * 255.0
    x = 2.0 * (pixels + t.rand_like(pixels)) / 256.0 - 1.0
    return x.permute(0, 2, 3, 1)


def postprocess(x):
    return (x + 1) / 2  # -1,1 -> 0,1


def likelihood_terms(logits, logdet, dim_count, pdf=None):
    """Return likelihood components in both BPD and nats-per-dimension.

    Keeping the Gaussian prior term and log-determinant separate makes it
    possible to spot a flow that compresses its latents towards zero while
    compensating through the Jacobian.
    """
    if pdf is None:
        pdf = Normal(0.0, 1.0)

    gaussian_nll = -pdf.log_prob(logits)
    gaussian_nll = t.sum(gaussian_nll, dim=tuple(range(1, gaussian_nll.dim()))).unsqueeze(-1)
    # The transform from one integer-valued pixel to [-1, 1) has bin width
    # 2 / 256 = 1 / 128, hence the continuous-density correction log(128).
    dequantization_nll = t.full_like(gaussian_nll, t.log(t.tensor(128.0, device=logits.device)))
    nll = gaussian_nll + dequantization_nll

    bits = nll - logdet
    normalizer = t.log(t.tensor(2, device=nll.device)) * dim_count

    return {
        "bpd": bits.mean() / normalizer,
        "nll": nll.mean() / normalizer,
        "logdet": logdet.mean() / normalizer,
        "gaussian_nll_per_dim": gaussian_nll.mean() / dim_count,
        "neg_logdet_per_dim": -logdet.mean() / dim_count,
        "total_nll_per_dim": bits.mean() / dim_count,
    }


def bits_per_dim(logits, logdet, dim_count, pdf=None):
    """Backward-compatible three-value BPD interface."""
    terms = likelihood_terms(logits, logdet, dim_count, pdf)
    return terms["bpd"], terms["nll"], terms["logdet"]
