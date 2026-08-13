"""Config-driven training for Jet experiments."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import Jet
from .data import ImageFolderDataset, MNISTDataset, MNISTMDataset
from .sampling import save_grid
from .utils import cosine_schedule, likelihood_terms, preprocess


def create_dataset(spec: dict, split: str):
    name = spec["name"]
    if name == "mnist":
        return MNISTDataset(spec.get("root", "datasets"), split)
    if name == "mnist_m":
        return MNISTMDataset(spec.get("root", "datasets"), split)
    if name == "image_folder":
        return ImageFolderDataset(spec[f"{split}_path"])
    raise ValueError(f"unknown dataset: {name}")


def _normalise_images(images: torch.Tensor) -> torch.Tensor:
    return images.float().div(255)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _write_evaluation_report(history: list[dict], output_dir: Path) -> None:
    (output_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    figure, axes = plt.subplots(1, 4, figsize=(20, 4))
    epochs = [item["epoch"] for item in history]
    for axis, metric, title in zip(
        axes[:3],
        ("bpd", "nll", "logdet"),
        ("Bits per dimension", "NLL (BPD units)", "Log determinant (BPD units)"),
    ):
        axis.plot(epochs, [item[f"train_{metric}"] for item in history], label="train")
        axis.plot(epochs, [item[f"validation_{metric}"] for item in history], label="validation")
        axis.set(title=title, xlabel="epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    axes[3].plot(epochs, [item["validation_latent_std_avg"] for item in history], label="mean std(z)")
    axes[3].plot(epochs, [item["validation_latent_energy"] for item in history], label="E[z²]")
    axes[3].axhline(1.0, color="black", linewidth=1, linestyle="--", label="N(0, I)")
    axes[3].set(title="Latent Gaussianity", xlabel="epoch")
    axes[3].grid(alpha=0.25)
    axes[3].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "metrics.png", dpi=160)
    plt.close(figure)


def _write_visual_examples(
    model: Jet,
    images: torch.Tensor,
    model_config: dict,
    output_dir: Path,
    epoch: int,
    sample_count: int,
    sample_seed: int,
) -> None:
    """Save reconstruction pairs and a reproducible, recoverable sample batch."""
    model.eval()
    with torch.no_grad():
        latent, _ = model(images)
        reconstructions, _ = model.inverse(latent)
        generator = torch.Generator(device=images.device)
        # Always use the same Gaussian inputs, so grids across epochs reflect
        # learning rather than a different noise draw.
        generator.manual_seed(sample_seed)
        generated_latent = torch.randn(
            sample_count,
            model_config["n_patches"],
            model_config["patch_dim"],
            device=images.device,
            generator=generator,
        )
        generated, _ = model.inverse(generated_latent)
    pairs = torch.stack((images, reconstructions), dim=1).flatten(0, 1)
    save_grid(pairs, output_dir / f"reconstructions_epoch_{epoch:03d}.png", columns=2)
    save_grid(generated, output_dir / f"samples_epoch_{epoch:03d}.png")
    torch.save(
        {
            "latent": generated_latent.cpu(),
            "seed": sample_seed,
            "epoch": epoch,
            "model_config": model_config,
            "grid_columns": min(8, sample_count),
        },
        output_dir / f"sample_latents_epoch_{epoch:03d}.pt",
    )


def _init_latent_moments(dim_count: int, device: torch.device) -> dict[str, torch.Tensor | int]:
    return {
        "count": 0,
        "sum1": torch.zeros(dim_count, device=device),
        "sum2": torch.zeros(dim_count, device=device),
        "sum3": torch.zeros(dim_count, device=device),
        "sum4": torch.zeros(dim_count, device=device),
    }


def _update_latent_moments(moments: dict[str, torch.Tensor | int], latent: torch.Tensor) -> None:
    values = latent.detach().float().reshape(latent.shape[0], -1)
    moments["count"] += values.shape[0]
    for power, key in ((1, "sum1"), (2, "sum2"), (3, "sum3"), (4, "sum4")):
        moments[key].add_((values ** power).sum(dim=0))


def _finalise_latent_moments(moments: dict[str, torch.Tensor | int]) -> dict[str, float]:
    count = moments["count"]
    if not count:
        raise ValueError("cannot calculate latent diagnostics from an empty validation set")
    raw1, raw2, raw3, raw4 = (moments[f"sum{i}"] / count for i in range(1, 5))
    variance = (raw2 - raw1.square()).clamp_min(1e-12)
    std = variance.sqrt()
    central3 = raw3 - 3 * raw1 * raw2 + 2 * raw1.pow(3)
    central4 = raw4 - 4 * raw1 * raw3 + 6 * raw1.square() * raw2 - 3 * raw1.pow(4)
    skew = central3 / std.pow(3)
    excess_kurtosis = central4 / variance.square() - 3.0
    mean_abs = raw1.abs().mean()
    std_gap = (std - 1.0).abs().mean()
    energy_gap = (raw2.mean() - 1.0).abs()
    return {
        "latent_mean_abs": mean_abs.item(),
        "latent_std_avg": std.mean().item(),
        "latent_energy": raw2.mean().item(),
        "latent_skew_avg": skew.mean().item(),
        "latent_skew_abs_avg": skew.abs().mean().item(),
        "latent_excess_kurtosis_avg": excess_kurtosis.mean().item(),
        "gaussianity_mean_gap": mean_abs.item(),
        "gaussianity_std_gap": std_gap.item(),
        "gaussianity_energy_gap": energy_gap.item(),
        "gaussianity_score": (mean_abs + std_gap + energy_gap).item(),
    }


def train_experiment(config: dict, checkpoint_path: str | Path | None = None) -> Path:
    """Train one experiment and return the written checkpoint path."""
    train_spec = config["train"]
    device = torch.device(train_spec.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_float32_matmul_precision(train_spec.get("matmul_precision", "medium"))

    train_dataset = create_dataset(config["dataset"], "train")
    valid_dataset = create_dataset(config["dataset"], "test")
    batch_size = train_spec.get("batch_size", 128)
    worker_count = train_spec.get("num_workers", 4)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=worker_count,
        pin_memory=pin_memory,
        drop_last=False,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=worker_count,
        pin_memory=pin_memory,
    )
    if not len(train_loader) or not len(valid_loader):
        raise ValueError("training and validation datasets must both be non-empty")

    original_model = Jet(**config["model"]).to(device)
    model = torch.compile(original_model) if train_spec.get("compile", True) else original_model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_spec.get("learning_rate", 3e-4),
        betas=tuple(train_spec.get("adam_betas", [0.9, 0.95])),
        weight_decay=train_spec.get("weight_decay", 1e-5),
    )
    accumulation = train_spec.get("accumulate_steps", 1)
    epochs = train_spec.get("epochs", 50)
    updates_per_epoch = (len(train_loader) + accumulation - 1) // accumulation
    scheduler = cosine_schedule(
        optimizer,
        num_warmup_steps=int(epochs * updates_per_epoch * train_spec.get("warmup_percentage", 0.1)),
        num_training_steps=epochs * updates_per_epoch,
        min_lr_scale=train_spec.get("min_lr_scale", 0.01),
    )
    dim_count = train_dataset[0].numel()
    checkpoint = Path(checkpoint_path or train_spec.get("checkpoint_path", "checkpoints/jet.pt"))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    autocast_enabled = train_spec.get("mixed_precision", True)
    evaluation_spec = config.get("evaluation", {})
    output_dir = Path(evaluation_spec.get("output_dir", f"outputs/{config['dataset']['name']}"))
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_interval = evaluation_spec.get("visual_interval", 1)
    visual_count = evaluation_spec.get("visual_count", 16)
    sample_count = evaluation_spec.get("sample_count", 64)
    sample_seed = evaluation_spec.get("sample_seed", 0)
    history: list[dict] = []
    best_val_bpd = float("inf")
    best_gaussianity = float("inf")
    best_bpd_checkpoint = checkpoint.with_name(f"{checkpoint.stem}_best_val_bpd{checkpoint.suffix}")
    best_gaussianity_checkpoint = checkpoint.with_name(
        f"{checkpoint.stem}_best_latent_gaussianity{checkpoint.suffix}"
    )
    checkpoint_epochs = set(evaluation_spec.get("checkpoint_epochs", []))

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {
            "bpd": 0.0,
            "nll": 0.0,
            "logdet": 0.0,
            "gaussian_nll_per_dim": 0.0,
            "neg_logdet_per_dim": 0.0,
            "total_nll_per_dim": 0.0,
        }
        window_size = 0
        progress = tqdm(train_loader, desc=f"train {epoch + 1}/{epochs}")
        for batch_index, images in enumerate(progress):
            images = preprocess(_normalise_images(images).to(device, non_blocking=True))
            with _autocast(device, autocast_enabled):
                latent, logdet = model(images)
            # Likelihood numerics stay float32 even when the model uses AMP.
            terms = likelihood_terms(latent.float(), logdet.float(), dim_count)
            bpd = terms["bpd"]
            (bpd / accumulation).backward()
            window_size += 1
            for key in totals:
                totals[key] += terms[key].detach().item()
            is_last = batch_index + 1 == len(train_loader)
            if window_size == accumulation or is_last:
                if window_size < accumulation:
                    correction = accumulation / window_size
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                clip_grad_norm_(model.parameters(), train_spec.get("max_grad_norm", 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                window_size = 0
                progress.set_postfix(bpd=f"{totals['bpd'] / (batch_index + 1):.3f}")

        model.eval()
        validation = {key: 0.0 for key in totals}
        latent_moments = _init_latent_moments(dim_count, device)
        visual_batch = None
        with torch.no_grad():
            for images in tqdm(valid_loader, desc="validate", leave=False):
                images = preprocess(_normalise_images(images).to(device, non_blocking=True))
                if visual_batch is None:
                    visual_batch = images[:visual_count]
                with _autocast(device, autocast_enabled):
                    latent, logdet = model(images)
                terms = likelihood_terms(latent.float(), logdet.float(), dim_count)
                _update_latent_moments(latent_moments, latent)
                for key in validation:
                    validation[key] += terms[key].item()
        validation = {key: value / len(valid_loader) for key, value in validation.items()}
        validation.update(_finalise_latent_moments(latent_moments))
        train_metrics = {key: value / len(train_loader) for key, value in totals.items()}
        entry = {
            "epoch": epoch + 1,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation.items()},
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(entry)
        _write_evaluation_report(history, output_dir)
        if visual_interval and (epoch + 1) % visual_interval == 0:
            _write_visual_examples(
                original_model,
                visual_batch,
                config["model"],
                output_dir,
                epoch + 1,
                sample_count,
                sample_seed,
            )
        print(
            f"epoch={epoch + 1} validation_bpd={validation['bpd']:.4f} "
            f"std(z)={validation['latent_std_avg']:.3f} E[z²]={validation['latent_energy']:.3f}"
        )
        payload = {
            "model": original_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch + 1,
            "model_config": config["model"],
            "dataset_config": config["dataset"],
            "train_config": train_spec,
            "validation": validation,
            "history": history,
        }
        torch.save(payload, checkpoint)
        if validation["bpd"] < best_val_bpd:
            best_val_bpd = validation["bpd"]
            torch.save(payload, best_bpd_checkpoint)
        if validation["gaussianity_score"] < best_gaussianity:
            best_gaussianity = validation["gaussianity_score"]
            torch.save(payload, best_gaussianity_checkpoint)
        if epoch + 1 in checkpoint_epochs:
            torch.save(payload, checkpoint.with_name(f"{checkpoint.stem}_epoch_{epoch + 1:03d}{checkpoint.suffix}"))
    return checkpoint
