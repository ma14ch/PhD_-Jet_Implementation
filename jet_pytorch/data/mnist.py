"""Readers for the downloaded MNIST and paired MNIST-M archives."""

from __future__ import annotations

import gzip
import pickle
import struct
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _read_idx_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as file:
        magic, count, height, width = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"invalid MNIST image archive: {path}")
        array = np.frombuffer(file.read(), dtype=np.uint8).reshape(count, height, width)
    return torch.from_numpy(array.copy()).unsqueeze(1)


class _BaseMNISTDataset(Dataset):
    _FILENAMES = {
        "train": "train-images-idx3-ubyte.gz",
        "test": "t10k-images-idx3-ubyte.gz",
    }

    def __init__(self, root: str | Path, split: str, transform=None):
        if split not in self._FILENAMES:
            raise ValueError("split must be 'train' or 'test'")
        self.root = Path(root)
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = self.images[index]
        return self.transform(image) if self.transform else image


class MNISTDataset(_BaseMNISTDataset):
    """The original one-channel 28x28 MNIST images."""

    def __init__(self, root: str | Path = "datasets", split: str = "train", transform=None):
        super().__init__(root, split, transform)
        self.images = _read_idx_images(self.root / "mnist" / "raw" / self._FILENAMES[split])


class MNISTMDataset(_BaseMNISTDataset):
    """The RGB MNIST-M images aligned index-for-index with MNIST."""

    def __init__(self, root: str | Path = "datasets", split: str = "train", transform=None):
        super().__init__(root, split, transform)
        path = self.root / "mnist_m" / "keras_mnistm.pkl.gz"
        with gzip.open(path, "rb") as file:
            archive = pickle.load(file, encoding="latin1")
        images = np.asarray(archive[split], dtype=np.uint8)
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(f"invalid MNIST-M archive: {path}")
        self.images = torch.from_numpy(images.copy()).permute(0, 3, 1, 2)
