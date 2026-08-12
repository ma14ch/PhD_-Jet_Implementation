"""Sample Jet checkpoints using their recorded model configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import Jet
from .utils import postprocess


def save_grid(images: torch.Tensor, output: str | Path, columns: int | None = None) -> Path:
    images = postprocess(images).clamp(0, 1).mul(255).byte().cpu().permute(0, 3, 1, 2)
    count, channels, height, width = images.shape
    columns = min(columns or 8, count)
    rows = (count + columns - 1) // columns
    grid = torch.zeros((channels, rows * height, columns * width), dtype=torch.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        grid[:, row * height : (row + 1) * height, column * width : (column + 1) * width] = image
    array = grid.squeeze(0).numpy() if channels == 1 else grid.permute(1, 2, 0).numpy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array)).save(output)
    return output


def sample_checkpoint(
    checkpoint_path: str | Path,
    output: str | Path,
    count: int = 64,
    device: str = "cuda",
    seed: int | None = None,
    latent_output: str | Path | None = None,
) -> Path:
    """Sample a checkpoint, optionally making the exact latent batch persistent.

    ``seed`` makes a sampling run repeatable.  When ``latent_output`` is set,
    the pre-image latent tensor is saved too, so a notebook can show the same
    samples without attempting to recover them from an 8-bit PNG.
    """
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("model_config")
    if not model_config:
        raise ValueError("checkpoint has no model_config metadata")
    model = Jet(**model_config).to(device_obj)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device_obj)
        generator.manual_seed(seed)
    latent = torch.randn(
        count,
        model_config["n_patches"],
        model_config["patch_dim"],
        device=device_obj,
        generator=generator,
    )
    with torch.no_grad():
        images, _ = model.inverse(latent)
    output_path = save_grid(images, output)
    if latent_output is not None:
        latent_path = Path(latent_output)
        latent_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "latent": latent.cpu(),
                "seed": seed,
                "model_config": model_config,
                "grid_columns": min(8, count),
            },
            latent_path,
        )
    return output_path
