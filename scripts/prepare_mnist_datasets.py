"""Export paired MNIST and MNIST-M samples as PNG files and contact sheets."""

from __future__ import annotations

import argparse
import gzip
import pickle
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def load_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        magic, count, height, width = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file")
        images = np.frombuffer(file.read(), dtype=np.uint8)
    return images.reshape(count, height, width)


def load_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file")
        labels = np.frombuffer(file.read(), dtype=np.uint8)
    if len(labels) != count:
        raise ValueError(f"{path} contains an unexpected number of labels")
    return labels


def prepare_output(directory: Path, overwrite: bool) -> None:
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{directory} already contains files; rerun with --overwrite to replace it"
        )
    directory.mkdir(parents=True, exist_ok=True)


def export_split(images: np.ndarray, labels: np.ndarray, output: Path) -> None:
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        Image.fromarray(image).save(output / f"{index:05d}_label-{label}.png")


def contact_sheet(images: np.ndarray, output: Path, mode: str, columns: int = 10) -> None:
    rows = (len(images) + columns - 1) // columns
    height, width = images.shape[1:3]
    channels = 1 if mode == "L" else 3
    canvas = np.full((rows * height, columns * width, channels), 255, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        if channels == 1:
            canvas[row * height : (row + 1) * height, column * width : (column + 1) * width, 0] = image
        else:
            canvas[row * height : (row + 1) * height, column * width : (column + 1) * width] = image
    image = Image.fromarray(canvas.squeeze(-1) if channels == 1 else canvas, mode=mode)
    image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST).save(output)


def paired_contact_sheet(mnist: np.ndarray, mnist_m: np.ndarray, output: Path) -> None:
    pairs = min(10, len(mnist), len(mnist_m))
    height, width = mnist.shape[1:]
    canvas = np.full((2 * height, pairs * width, 3), 255, dtype=np.uint8)
    for index in range(pairs):
        canvas[:height, index * width : (index + 1) * width] = np.repeat(
            mnist[index, :, :, None], 3, axis=-1
        )
        canvas[height:, index * width : (index + 1) * width] = mnist_m[index]
    image = Image.fromarray(canvas, mode="RGB")
    image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST).save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    mnist_raw = args.root / "mnist" / "raw"
    mnist_m_path = args.root / "mnist_m" / "keras_mnistm.pkl.gz"
    with gzip.open(mnist_m_path, "rb") as file:
        mnist_m = pickle.load(file, encoding="latin1")

    splits = {
        "train": (
            load_idx_images(mnist_raw / "train-images-idx3-ubyte.gz"),
            load_idx_labels(mnist_raw / "train-labels-idx1-ubyte.gz"),
            np.asarray(mnist_m["train"], dtype=np.uint8),
        ),
        "test": (
            load_idx_images(mnist_raw / "t10k-images-idx3-ubyte.gz"),
            load_idx_labels(mnist_raw / "t10k-labels-idx1-ubyte.gz"),
            np.asarray(mnist_m["test"], dtype=np.uint8),
        ),
    }

    for split, (mnist_images, labels, mnist_m_images) in splits.items():
        if len(mnist_images) != len(mnist_m_images) or len(labels) != len(mnist_images):
            raise ValueError(f"{split} samples are not aligned")
        mnist_output = args.root / "mnist_png" / split
        mnist_m_output = args.root / "mnist_m_png" / split
        prepare_output(mnist_output, args.overwrite)
        prepare_output(mnist_m_output, args.overwrite)
        export_split(mnist_images, labels, mnist_output)
        export_split(mnist_m_images, labels, mnist_m_output)

    previews = args.root / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    train_mnist, _, train_mnist_m = splits["train"]
    contact_sheet(train_mnist[:100], previews / "mnist_train.png", mode="L")
    contact_sheet(train_mnist_m[:100], previews / "mnist_m_train.png", mode="RGB")
    paired_contact_sheet(train_mnist, train_mnist_m, previews / "mnist_vs_mnist_m.png")


if __name__ == "__main__":
    main()
