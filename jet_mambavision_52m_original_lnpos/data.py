"""Tiny-ImageNet loading, dequantization, and the paper's likelihood terms.

The data path follows the paper and the official ``big_vision`` trainer:

* pixels are mapped from ``{0, ..., 255}`` to ``[-1, 1]``;
* training and evaluation both add uniform dequantization noise
  ``U(0, 1 / 127.5)`` (``trainers/proj/jet/train.py``);
* the log-likelihood correction ``log(127.5)`` is added **per element**, inside
  the sum, before the reduction to bits per dimension.

The last point is easy to get wrong: adding one ``log(127.5)`` after summing
deletes the factor of ``D`` and produces a BPD that is far too optimistic.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}
DEFAULT_DEQUANT_SCALE = 127.5


class TinyImageNet(Dataset):
    """Unlabelled Tiny-ImageNet split for density modelling.

    Layout expected under ``root``::

        train/nXXXXXXXX/images/*.JPEG   (100,000 images)
        val/images/*.JPEG               (10,000 images)
        test/images/*.JPEG              (10,000 images)

    Labels are irrelevant for a normalizing flow, so only images are returned.
    Each item is a ``uint8`` tensor of shape ``(H, W, 3)`` (channels-last).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: int = 64,
        max_images: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = int(image_size)
        if not self.root.is_absolute():
            self.root = PROJECT_ROOT / self.root
        self.files = self._discover(split)
        if max_images is not None:
            self.files = self.files[: int(max_images)]
        if not self.files:
            raise FileNotFoundError(
                f"no images found for split={split!r} under {self.root}. "
                "Expected the standard Tiny-ImageNet train/val/test layout."
            )

    def _discover(self, split: str) -> list[Path]:
        if split == "train":
            patterns = ["train/*/images/*"]
        elif split in {"val", "valid", "validation"}:
            patterns = ["val/images/*"]
        elif split == "test":
            patterns = ["test/images/*"]
        else:
            raise ValueError(f"unknown split {split!r}; use train, val, or test")

        files: list[Path] = []
        for pattern in patterns:
            files.extend(
                p
                for p in self.root.glob(pattern)
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        return sorted(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.files[index]) as source:
            image = source.convert("RGB")
            if image.size != (self.image_size, self.image_size):
                resampling = getattr(Image, "Resampling", Image)
                image = image.resize(
                    (self.image_size, self.image_size), resampling.BICUBIC
                )
            array = np.asarray(image, dtype=np.uint8)
        # ``np.asarray`` can be read-only; copy before handing it to torch.
        return torch.from_numpy(array.copy())


def build_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool,
    num_workers: int = 8,
    pin_memory: bool = True,
    drop_last: bool = True,
    seed: int | None = None,
) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(0 if seed is None else int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=False,
    )


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Generator on the exact device (including CUDA index) being randomized."""
    return torch.Generator(device=device).manual_seed(int(seed))


def dequantize(batch_u8: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Map uint8 ``(B, H, W, 3)`` to continuous ``[-1, 1]`` with paper noise.

    ``x = I / 127.5 - 1 + U(0, 1/127.5)``.  The bin width is ``1/127.5``,
    which is the constant that :func:`likelihood_terms` must add per element.
    """
    images = batch_u8.to(dtype=torch.float32) / 127.5 - 1.0
    noise = torch.rand(images.shape, dtype=torch.float32, device=images.device, generator=generator)
    return images + noise / 127.5


def likelihood_terms(
    latent: torch.Tensor,
    logdet: torch.Tensor,
    dim_count: int,
    dequant_scale: float = DEFAULT_DEQUANT_SCALE,
) -> dict[str, torch.Tensor]:
    """Return per-sample BPD, NLL, and log-det in BPD units.

    The Gaussian NLL and the dequantization correction are both summed over all
    data dimensions *before* division by ``dim_count * log(2)``.
    """
    gaussian = 0.5 * (latent * latent + math.log(2.0 * math.pi))
    per_element = gaussian + math.log(dequant_scale)
    nll = per_element.flatten(1).sum(dim=1)
    flat_logdet = logdet.reshape(-1)
    bits = nll - flat_logdet
    normalizer = float(dim_count) * math.log(2.0)
    return {
        "bpd": bits / normalizer,
        "nll": nll / normalizer,
        "logdet": flat_logdet / normalizer,
    }