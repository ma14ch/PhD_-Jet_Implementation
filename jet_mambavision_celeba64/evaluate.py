"""Evaluation, checkpoint loading, and sampling helpers for the Tiny-ImageNet Jet run."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

# Support both `python jet_mambavision_52m/evaluate.py` and `python -m jet_mambavision_52m.evaluate`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (
    DEFAULT_DEQUANT_SCALE,
    PROJECT_ROOT,
    TinyImageNet,
    build_loader,
    dequantize,
    likelihood_terms,
    make_generator,
)
from jet import Jet


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def choose_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_model(model_config: dict[str, Any], device: torch.device) -> Jet:
    return Jet(**model_config).to(device)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(resolve_path(path), map_location=device, weights_only=False)
    state = checkpoint["model"]
    if any(key.startswith("_orig_mod.") for key in state):
        state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
        checkpoint["model"] = state
    return checkpoint


def evaluate_model(
    model: Jet,
    dataset: TinyImageNet,
    *,
    batch_size: int,
    device: torch.device,
    amp: bool = True,
    max_images: int | None = None,
    seed: int = 1234,
    num_workers: int = 8,
    dequant_scale: float = DEFAULT_DEQUANT_SCALE,
    reconstruction_images: int = 0,
) -> dict[str, float]:
    """Evaluate BPD and latent statistics on a fixed, dequantized pass.

    The dequantization noise is drawn from one fixed generator, so the same
    image always receives the same noise across epochs.  That makes checkpoint
    selection comparable instead of partly noise-driven.
    """
    model.eval()
    loader = build_loader(
        dataset,
        batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    generator = make_generator(device, seed)
    limit = len(dataset) if max_images is None else min(int(max_images), len(dataset))
    total = 0
    sums = {"bpd": 0.0, "nll": 0.0, "logdet": 0.0}
    latent_sum = 0.0
    latent_sq_sum = 0.0
    latent_abs_sum = 0.0
    latent_count = 0
    reconstruction_mse: float | None = None
    reconstruction_target: torch.Tensor | None = None
    reconstruction_prediction: torch.Tensor | None = None
    dim_count = int(dataset[0].numel())

    with torch.no_grad():
        for batch in loader:
            if total >= limit:
                break
            remaining = limit - total
            if batch.shape[0] > remaining:
                batch = batch[:remaining]
            images_u8 = batch.to(device, non_blocking=True)
            images = dequantize(images_u8, generator=generator, dequant_scale=dequant_scale)
            with autocast_context(device, amp):
                latent, logdet = model(images)
            terms = likelihood_terms(
                latent.float(), logdet.float(), dim_count, dequant_scale
            )
            n = int(images.shape[0])
            for key in sums:
                sums[key] += float(terms[key].sum().item())
            flat = latent.float()
            latent_sum += float(flat.sum(dtype=torch.float64).item())
            latent_sq_sum += float((flat.double() * flat.double()).sum().item())
            latent_abs_sum += float(flat.abs().sum(dtype=torch.float64).item())
            latent_count += int(flat.numel())
            if reconstruction_images and reconstruction_target is None:
                take = min(reconstruction_images, n)
                reconstruction_target = images[:take].detach()
                with autocast_context(device, amp):
                    reconstruction_prediction, _ = model.inverse(latent[:take])
                reconstruction_prediction = reconstruction_prediction.detach()
            total += n

    result = {
        "images": total,
        **{key: value / total for key, value in sums.items()},
        "latent_mean": latent_sum / latent_count,
        "latent_energy": latent_sq_sum / latent_count,
        "latent_std": math.sqrt(
            max(0.0, latent_sq_sum / latent_count - (latent_sum / latent_count) ** 2)
        ),
        "latent_mean_abs": latent_abs_sum / latent_count,
    }
    if reconstruction_target is not None:
        reconstruction_mse = float(
            torch.mean(
                (reconstruction_prediction.float() - reconstruction_target.float()) ** 2
            ).item()
        )
        result["reconstruction_mse"] = reconstruction_mse
    model.train()
    return result


def save_sample_grid(
    model: Jet,
    model_config: dict[str, Any],
    path: str | Path,
    *,
    count: int,
    seed: int,
    device: torch.device,
    amp: bool = True,
    latent_path: str | Path | None = None,
) -> Path:
    """Decode fixed Gaussian latents and save a PNG grid."""
    from torchvision.utils import make_grid, save_image

    model.eval()
    generator = make_generator(device, seed)
    latent = torch.randn(
        int(count),
        int(model_config["n_patches"]),
        int(model_config["patch_dim"]),
        device=device,
        generator=generator,
    )
    with torch.no_grad():
        with autocast_context(device, amp):
            images, _ = model.inverse(latent)
    images = ((images.float() + 1.0) / 2.0).clamp(0.0, 1.0).permute(0, 3, 1, 2)
    grid = make_grid(images.cpu(), nrow=int(round(count**0.5)), padding=2)
    output = resolve_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, output)
    if latent_path is not None:
        latent_output = resolve_path(latent_path)
        latent_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "latent": latent.cpu(),
                "seed": int(seed),
                "model_config": model_config,
            },
            latent_output,
        )
    model.train()
    return output


def save_reconstruction_grid(
    model: Jet,
    images_u8: torch.Tensor,
    path: str | Path,
    *,
    seed: int,
    device: torch.device,
    amp: bool = True,
    dequant_scale: float = DEFAULT_DEQUANT_SCALE,
) -> Path:
    """Save [original | reconstruction] pairs from a fixed uint8 batch."""
    from torchvision.utils import make_grid, save_image

    model.eval()
    generator = make_generator(device, seed)
    images = dequantize(
        images_u8.to(device), generator=generator, dequant_scale=dequant_scale
    )
    with torch.no_grad():
        with autocast_context(device, amp):
            latent, _ = model(images)
            reconstructed, _ = model.inverse(latent)
    originals = ((images.float() + 1.0) / 2.0).clamp(0.0, 1.0).permute(0, 3, 1, 2)
    reconstructed = ((reconstructed.float() + 1.0) / 2.0).clamp(0.0, 1.0).permute(0, 3, 1, 2)
    pairs = torch.stack((originals, reconstructed), dim=1).flatten(0, 1)
    grid = make_grid(pairs.cpu(), nrow=2, padding=2)
    output = resolve_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, output)
    model.train()
    return output


def load_run_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    if "config" in checkpoint:
        return checkpoint["config"]
    return {
        "model": checkpoint["model_config"],
        "train": checkpoint.get("train_config", {}),
        "data": checkpoint.get("data_config", {}),
        "loss": checkpoint.get("loss_config", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Jet checkpoint on Tiny-ImageNet")
    parser.add_argument("--checkpoint", required=True, help="path to last.pt / best.pt / epoch_XXXX.pt")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = load_run_config(checkpoint)
    model_config = config["model"]
    data_config = config.get("data", {})
    train_config = config.get("train", {})
    image_size = int(data_config.get("image_size", 64))
    dataset = TinyImageNet(
        data_config.get("root", "datasets/tiny-imagenet-200"),
        split=args.split,
        image_size=image_size,
        max_images=args.max_images,
    )
    model = build_model(model_config, device)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate_model(
        model,
        dataset,
        batch_size=args.batch_size,
        device=device,
        amp=bool(train_config.get("amp", True)),
        max_images=args.max_images,
        seed=int(train_config.get("eval_seed", 1234)),
        num_workers=args.num_workers,
        dequant_scale=float(config.get("loss", {}).get("dequant_scale", DEFAULT_DEQUANT_SCALE)),
        reconstruction_images=8,
    )
    report = {
        "checkpoint": str(resolve_path(args.checkpoint)),
        "split": args.split,
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        **metrics,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.output_json:
        output = resolve_path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()