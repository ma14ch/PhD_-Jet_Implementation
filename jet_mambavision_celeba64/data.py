"""Dataset loading, dequantization, and the paper's likelihood terms.

This is the ``jet_mambavision_52m_original`` data path with the dataset layer
generalised from Tiny-ImageNet-only to the formats these ImageNet-1k / CIFAR-10
arms need:

* ``memmap`` -- a ``uint8`` ``(N, H, W, 3)`` ``.npy`` built by ``prepare_data.py``
  from the paper-protocol images.  One random row read costs microseconds and the
  train split stays in page cache, so the dataloader cannot become the bottleneck
  at 1.28M images/epoch.  Preferred.
* ``folder`` -- any folder-of-images corpus, described by per-split glob patterns,
  read (and if necessary downsampled) on the fly.
* ``tinyimagenet`` -- the original layout, kept so a config can still point at
  ``datasets/tiny-imagenet-200``.

The likelihood path is unchanged and follows the paper and the official
``big_vision`` trainer:

* pixels are mapped from ``{0, ..., 255}`` to ``[-1, 1]``;
* training and evaluation both add uniform dequantization noise
  ``U(0, 1 / 127.5)`` (``trainers/proj/jet/train.py``);
* the log-likelihood correction ``log(127.5)`` is added **per element**, inside
  the sum, before the reduction to bits per dimension.

The last point is easy to get wrong: adding one ``log(127.5)`` after summing
deletes the factor of ``D`` and produces a BPD that is far too optimistic.

No data augmentation is applied anywhere -- the paper is explicit that results
must stay comparable to the literature.  ``resample`` only ever brings an image
to the target resolution and is a no-op on the pre-downsampled builds.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".bmp", ".ppm"}
DEFAULT_DEQUANT_SCALE = 127.5

# "area" is the paper's tf.image.resize(method="AREA"); PIL's box filter is the
# matching area-average, LANCZOS is the sharpening one that must not be used for
# decimation here.
_RESAMPLING = {
    "area": "BOX",
    "box": "BOX",
    "lanczos": "LANCZOS",
    "bicubic": "BICUBIC",
    "bilinear": "BILINEAR",
    "nearest": "NEAREST",
}

_TINYIMAGENET_PATTERNS = {
    "train": ["train/*/images/*"],
    "val": ["val/images/*"],
    "valid": ["val/images/*"],
    "validation": ["val/images/*"],
    "test": ["test/images/*"],
}


def _resolve(root: str | Path) -> Path:
    path = Path(root)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resize_filter(name: str | None):
    resampling = getattr(Image, "Resampling", Image)
    return getattr(resampling, _RESAMPLING[str(name or "area").lower()])


class MemmapImages(Dataset):
    """``uint8`` ``(N, H, W, 3)`` memmap written by ``prepare_data.py``.

    The mapping is opened lazily: an ``np.memmap`` does not survive being pickled
    into a ``DataLoader`` worker, so only the path crosses the process boundary.
    """

    def __init__(
        self,
        path: str | Path,
        image_size: int | None = None,
        max_images: int | None = None,
    ) -> None:
        self.path = str(_resolve(path))
        if not Path(self.path).is_file():
            raise FileNotFoundError(
                f"missing memmap {self.path}; build it with prepare_data.py"
            )
        array = np.load(self.path, mmap_mode="r")
        if array.dtype != np.uint8 or array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError(
                f"{self.path} must be uint8 (N, H, W, 3), got {array.dtype} {array.shape}"
            )
        self.count = int(array.shape[0])
        self.width, self.height = int(array.shape[2]), int(array.shape[1])
        if max_images is not None:
            self.count = min(self.count, int(max_images))
        if image_size is not None and (self.height, self.width) != (
            int(image_size),
            int(image_size),
        ):
            raise ValueError(
                f"{self.path} holds {self.width}x{self.height} images but the config asks "
                f"for image_size={image_size}. These arms never resize at train time: "
                "rebuild the memmap at the resolution the model expects."
            )
        self._array: np.memmap | None = None

    def _open(self) -> np.memmap:
        if self._array is None:
            self._array = np.load(self.path, mmap_mode="r")
        return self._array

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> torch.Tensor:
        row = self._open()[int(index) % self.count]
        # np.array copies, so the tensor handed to torch owns writable memory.
        return torch.from_numpy(np.array(row))


class ImageFolder(Dataset):
    """Unlabelled folder-of-images corpus for density modelling.

    ``patterns`` are globs relative to ``root``, e.g. the folder tree the lab
    server holds at 224x224::

        ["train/*/*.jpg", "train/*/*.JPEG"]

    Labels are irrelevant to a normalizing flow, so only images are returned.
    Each item is a ``uint8`` tensor of shape ``(H, W, 3)`` (channels-last),
    matching :class:`MemmapImages`.
    """

    def __init__(
        self,
        root: str | Path,
        patterns: list[str],
        image_size: int = 64,
        max_images: int | None = None,
        resample: str = "area",
    ) -> None:
        self.root = _resolve(root)
        self.image_size = int(image_size)
        self.resample = _resize_filter(resample)
        self.files = self._discover(patterns)
        if max_images is not None:
            self.files = self.files[: int(max_images)]
        if not self.files:
            raise FileNotFoundError(
                f"no images found under {self.root} for patterns {patterns}"
            )

    def _discover(self, patterns: list[str]) -> list[Path]:
        files: list[Path] = []
        for pattern in patterns:
            files.extend(
                p
                for p in self.root.glob(pattern)
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        # Sorted, so two hosts and two runs agree on split membership.
        return sorted(set(files))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.files[index]) as source:
            image = source.convert("RGB")
            if image.size != (self.image_size, self.image_size):
                image = image.resize((self.image_size, self.image_size), self.resample)
            array = np.asarray(image, dtype=np.uint8)
        return torch.from_numpy(array.copy())


class TinyImageNet(Dataset):
    """Tiny-ImageNet-200 split, the layout the earlier arms used.

    Layout expected under ``root``::

        train/nXXXXXXXX/images/*.JPEG   (100,000 images)
        val/images/*.JPEG               (10,000 images)
        test/images/*.JPEG              (10,000 images)
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: int = 64,
        max_images: int | None = None,
    ) -> None:
        patterns = _TINYIMAGENET_PATTERNS.get(split)
        if patterns is None:
            raise ValueError(f"unknown split {split!r}; use train, val, or test")
        self.inner = ImageFolder(
            root, patterns, image_size=image_size, max_images=max_images
        )

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.inner[index]


def build_dataset(
    data_config: dict,
    split: str,
    image_size: int,
    max_images: int | None = None,
) -> Dataset:
    """Instantiate the dataset described by ``data_config`` for one split.

    ``data.format`` picks the reader and ``data.root`` is shared by all splits.
    A ``minitrain`` slice is simply ``train`` capped at N images, which is what
    the official config's ``train[:4096]`` evaluation means.
    """
    fmt = str(data_config.get("format", "tinyimagenet")).lower()
    root = Path(data_config.get("root", "datasets/tiny-imagenet-200"))
    if fmt == "memmap":
        files = data_config.get("memmap_files") or {}
        candidates = [files.get(split)] if files.get(split) else []
        candidates += [f"{split}.npy", "validation.npy" if split != "train" else "train.npy"]
        for name in candidates:
            path = root / name
            if _resolve(path).is_file():
                return MemmapImages(
                    _resolve(path), image_size=image_size, max_images=max_images
                )
        raise FileNotFoundError(
            f"no memmap for split {split!r} under {_resolve(root)} (tried {candidates})"
        )
    if fmt == "folder":
        patterns = (data_config.get("folder_patterns") or {}).get(split)
        if patterns is None:
            patterns = _TINYIMAGENET_PATTERNS.get(split)
        if patterns is None:
            raise ValueError(f"unknown split {split!r} for data.format=folder")
        return ImageFolder(
            root,
            patterns,
            image_size=image_size,
            max_images=max_images,
            resample=data_config.get("resample", "area"),
        )
    if fmt == "tinyimagenet":
        return TinyImageNet(
            root, split=split, image_size=image_size, max_images=max_images
        )
    raise ValueError(f"unknown data.format {fmt!r}; use memmap, folder or tinyimagenet")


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


def dequantize(
    batch_u8: torch.Tensor,
    generator: torch.Generator | None = None,
    dequant_scale: float = DEFAULT_DEQUANT_SCALE,
) -> torch.Tensor:
    """Map uint8 ``(B, H, W, 3)`` to continuous ``[-1, 1]`` with paper noise.

    ``x = I / 127.5 - 1 + U(0, 1/dequant_scale)``.  The ``127.5`` slope belongs to
    the uint8 storage and stays fixed; the noise step follows the bit depth,
    ``dequant_scale = (2**bits - 1) / 2`` (127.5 for 8-bit, 3.5 for 3-bit).  That
    step is the constant :func:`likelihood_terms` adds per element.
    """
    images = batch_u8.to(dtype=torch.float32) / 127.5 - 1.0
    noise = torch.rand(
        images.shape, dtype=torch.float32, device=images.device, generator=generator
    )
    return images + noise / dequant_scale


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
