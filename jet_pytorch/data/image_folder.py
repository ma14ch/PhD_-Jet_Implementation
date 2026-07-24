from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageFolderDataset(Dataset):
    """Recursively load same-sized PNG images without using class labels."""

    def __init__(self, root: str | Path, transform=None):
        self.root = Path(root)
        self.files = sorted(self.root.rglob("*.png"))
        self.transform = transform
        if not self.files:
            raise ValueError(f"no PNG images found under {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        with Image.open(self.files[index]) as source:
            array = np.asarray(source.convert("RGB" if source.mode != "L" else "L"), dtype=np.uint8)
        image = torch.from_numpy(array.copy())
        if image.ndim == 2:
            image = image.unsqueeze(0)
        else:
            image = image.permute(2, 0, 1)
        return self.transform(image) if self.transform else image
