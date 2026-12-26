"""Train JET with a hierarchical MambaVision coupling backbone, paper protocol.

Same model as ``jet_mambavision_in1k_32``, byte-for-byte; the one variable is the
corpus -- CelebA, center-cropped to 160x160 out of its 218x178 frames and
area-resized to 32x32 by ``prepare_data.py``.  Everything else follows
arXiv:2412.15129 section 3 -- no augmentation, cosine decay, and the official
validation metric (mean BPD on the full held-out split, plus ``train[:4096]`` as
minitrain).

JET paper: Kolesnikov, Susano Pinto, Tschannen.
"Jet: A Modern Transformer-Based Normalizing Flow", arXiv:2412.15129.
MambaVision paper: Hatamizadeh, Kautz.
"MambaVision: A Hybrid Mamba-Transformer Vision Backbone", arXiv:2407.08083.

Faithful-port MambaVision variant implemented here
--------------------------------------------------
* 32x32 RGB images, patch 2 -> K=256 tokens of dimension 12.
* 16 coupling layers; each coupling uses a 4-stage MambaVision U-Net:
  16x16 CNN -> 8x8 CNN -> 4x4 MambaVision+attention -> 2x2 MambaVision+attention,
  then a decoder with skip connections back to 16x16.
* The backbone follows NVlabs' MambaVision reference (d_state=8, expand=1,
  bias-free projections, GELU(approximate="tanh"), BatchNorm(eps=1e-4) + ReLU
  stem, bare strided downsample, geometric stage widths dim*2**i, heads
  [2,4,8,16], reference _init_weights).  See mambavision.py for the full list of
  departures -- DropPath is the only reference component that is omitted.
* Width dim=26 gives **51,498,880 parameters** (3,218,680 per coupling layer,
  every coupling equal), i.e. 0.78% under the ViT 52M rung rather than an exact
  match.  There is no parameter-budget gate in this variant.
* AdamW, lr 3e-4, weight decay 1e-5, beta2 0.95, gradient clip 1.0.
* Cosine decay with 10% linear warmup.
* Dequantization U(0, 1/s) on inputs in [-1, 1], in training and evaluation, with
  s = loss.dequant_scale = (2**bits - 1)/2 (127.5 for 8-bit, 3.5 for 3-bit).
* NLL in bits per dimension with the correction log(s) added per element, so BPD
  is capped at the data's own entropy (3.0 bits/subpixel for 3-bit data).

The effective batch is 1024 (micro-batch 512 x 2 accumulation in the default
config). See README.md for measured throughput and the speed rationale.

Run from anywhere:
    python train.py --config configs/<dataset>_mambavision.json [--epochs N] [--max-steps N]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

# Support both `python jet_mambavision_52m/train.py` and `python -m jet_mambavision_52m.train`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (
    DEFAULT_DEQUANT_SCALE,
    build_dataset,
    build_loader,
    dequantize,
    likelihood_terms,
    make_generator,
)
from evaluate import (
    autocast_context,
    build_model,
    choose_device,
    evaluate_model,
    load_checkpoint,
    resolve_path,
    save_reconstruction_grid,
    save_sample_grid,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "celeba32_mambavision_200ep.json"


def load_config(path: str | Path) -> dict[str, Any]:
    resolved = resolve_path(path)
    with resolved.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(resolved)
    return config


def validate_config(config: dict[str, Any]) -> None:
    model = config["model"]
    data = config["data"]
    image_size = int(data.get("image_size", 64))
    patch_size = int(model["patch_size"])
    if image_size % patch_size:
        raise ValueError("data.image_size must be divisible by model.patch_size")
    if (image_size // patch_size) ** 2 != int(model["n_patches"]):
        raise ValueError("model.n_patches must equal (image_size / patch_size) ** 2")
    if patch_size * patch_size * 3 != int(model["patch_dim"]):
        raise ValueError("model.patch_dim must equal patch_size**2 * 3 for RGB")
    if int(data["batch_size"]) * int(data["grad_accum"]) <= 0:
        raise ValueError("batch_size and grad_accum must be positive")


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_percent: float) -> LambdaLR:
    warmup_steps = max(1, int(round(total_steps * float(warmup_percent)))) if warmup_percent else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step) / float(warmup_steps)
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def checkpoint_payload(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    config: dict[str, Any],
    epoch: int,
    batch_in_epoch: int,
    global_step: int,
    best_val_bpd: float,
    history: list[dict[str, Any]],
    total_steps: int,
    best_epoch: int | None = None,
    wall_clock_seconds: float = 0.0,
) -> dict[str, Any]:
    return {
        "format": "jet-tinyimagenet-pytorch-v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "batch_in_epoch": int(batch_in_epoch),
        "global_step": int(global_step),
        "best_val_bpd": float(best_val_bpd),
        "best_epoch": best_epoch,
        "wall_clock_seconds": float(wall_clock_seconds),
        "total_steps": int(total_steps),
        "history": history,
        "config": config,
        "model_config": config["model"],
        "data_config": config["data"],
        "train_config": config["train"],
        "loss_config": config.get("loss", {}),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def write_epoch_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(history[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def format_eta(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h{minutes:02d}m"


class RunLog:
    r"""Plain-text, timestamped training log.

    Step lines are written to the file with ``echo=False`` so the terminal stays
    a clean tqdm progress bar; epoch/start/finish lines are echoed too.
    ``\r`` never enters this file, so ``grep '^\[....'`` works.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("a", encoding="utf-8", buffering=1)

    def write(self, message: str, echo: bool = True) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
        self.handle.write(line + "\n")
        if echo:
            print(line, flush=True)

    def close(self) -> None:
        self.handle.close()


def write_results(
    path: Path,
    *,
    status: str,
    best_val_bpd: float,
    best_epoch: int | None,
    global_step: int,
    total_steps: int,
    history: list[dict[str, Any]],
    started_at: float,
    output_dir: Path,
    checkpoint_dir: Path,
    config_path: str,
) -> None:
    """Write a compact machine-readable run summary next to the logs."""
    now = time.time()
    payload = {
        "status": status,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": now - started_at,
        "elapsed": format_eta(now - started_at),
        "best_val_bpd": None if math.isinf(best_val_bpd) else best_val_bpd,
        "best_epoch": best_epoch,
        "global_step": global_step,
        "total_steps": total_steps,
        "epochs_completed": len(history),
        "last_epoch": history[-1] if history else None,
        "config": config_path,
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "files": {
            "train_log": str(output_dir / "train.log"),
            "metrics_jsonl": str(output_dir / "metrics.jsonl"),
            "metrics_csv": str(output_dir / "metrics.csv"),
            "history_json": str(output_dir / "history.json"),
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Jet on Tiny-ImageNet")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="JSON experiment config")
    parser.add_argument("--device", default=None, help="cuda, cuda:1, cpu, ...")
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this global optimizer step")
    parser.add_argument("--batch-size", type=int, default=None, help="override data.batch_size")
    parser.add_argument("--grad-accum", type=int, default=None, help="override data.grad_accum")
    parser.add_argument("--num-workers", type=int, default=None, help="override data.num_workers")
    parser.add_argument("--eval-max-images", type=int, default=None, help="override train.eval_max_images")
    parser.add_argument("--seed", type=int, default=None, help="override train.seed")
    parser.add_argument("--resume", default=None, help="auto, none, or a checkpoint path")
    parser.add_argument("--output-dir", default=None, help="override train.output_dir")
    parser.add_argument("--checkpoint-dir", default=None, help="override train.checkpoint_dir")
    parser.add_argument("--no-amp", action="store_true", help="disable bfloat16 autocast")
    args = parser.parse_args()

    config = load_config(args.config)
    train_config = config["train"]
    data_config = config["data"]
    loss_config = config.get("loss", {})

    if args.epochs is not None:
        train_config["epochs"] = args.epochs
    if args.batch_size is not None:
        data_config["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        data_config["grad_accum"] = args.grad_accum
    if args.num_workers is not None:
        data_config["num_workers"] = args.num_workers
    if args.eval_max_images is not None:
        train_config["eval_max_images"] = args.eval_max_images
    if args.seed is not None:
        train_config["seed"] = args.seed
    if args.output_dir is not None:
        train_config["output_dir"] = args.output_dir
    if args.checkpoint_dir is not None:
        train_config["checkpoint_dir"] = args.checkpoint_dir
    validate_config(config)

    device = choose_device(args.device)
    amp = bool(train_config.get("amp", True)) and not args.no_amp and device.type == "cuda"
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.set_float32_matmul_precision("high")

    seed = int(train_config.get("seed", 0))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    image_size = int(data_config.get("image_size", 64))
    train_split = str(data_config.get("split", "train"))
    val_split = str(data_config.get("val_split", "val"))
    train_dataset = build_dataset(
        data_config, train_split, image_size, data_config.get("max_train_images")
    )
    val_dataset = build_dataset(
        data_config, val_split, image_size, data_config.get("max_val_images")
    )
    # The official config scores a second likelihood on train[:4096] ("minitrain")
    # to expose the overfitting onset that is the paper's main ImageNet-1k finding.
    minitrain_images = int(train_config.get("minitrain_images", 0) or 0)
    minitrain_dataset = (
        build_dataset(data_config, train_split, image_size, minitrain_images)
        if minitrain_images
        else None
    )
    batch_size = int(data_config["batch_size"])
    grad_accum = int(data_config["grad_accum"])
    num_workers = int(data_config.get("num_workers", 8))
    pin_memory = bool(data_config.get("pin_memory", True)) and device.type == "cuda"
    eval_batch_size = int(train_config.get("eval_batch_size", 32))

    probe_loader = build_loader(
        train_dataset,
        batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )
    micro_batches_per_epoch = len(probe_loader)
    steps_per_epoch = micro_batches_per_epoch // grad_accum
    if steps_per_epoch <= 0:
        raise ValueError(
            f"dataset has {micro_batches_per_epoch} micro-batches but grad_accum={grad_accum}; "
            "reduce grad_accum or batch_size"
        )
    del probe_loader
    epochs = int(train_config["epochs"])
    total_steps = epochs * steps_per_epoch
    stop_step = total_steps if args.max_steps is None else min(total_steps, int(args.max_steps))
    dim_count = int(train_dataset[0].numel())
    dequant_scale = float(loss_config.get("dequant_scale", DEFAULT_DEQUANT_SCALE))

    model = build_model(config["model"], device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_config["lr"]),
        betas=tuple(float(b) for b in train_config.get("betas", [0.9, 0.95])),
        weight_decay=float(train_config.get("weight_decay", 1e-5)),
    )
    scheduler = make_scheduler(
        optimizer, total_steps, float(train_config.get("warmup_percent", 0.1))
    )

    checkpoint_dir = resolve_path(train_config.get("checkpoint_dir", "checkpoints/jet_mambavision_52m"))
    output_dir = resolve_path(train_config.get("output_dir", "outputs/jet_mambavision_52m"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    metrics_jsonl = output_dir / "metrics.jsonl"
    metrics_csv = output_dir / "metrics.csv"
    history_json = output_dir / "history.json"
    train_log_path = output_dir / "train.log"
    results_json = output_dir / "results.json"
    logger = RunLog(train_log_path)

    resume_setting = args.resume if args.resume is not None else train_config.get("resume", "auto")
    resume_path: Path | None = None
    if str(resume_setting).lower() == "auto":
        candidate = checkpoint_dir / "last.pt"
        resume_path = candidate if candidate.exists() else None
    elif str(resume_setting).lower() in {"none", "off", "false"}:
        resume_path = None
    else:
        resume_path = resolve_path(str(resume_setting))

    history: list[dict[str, Any]] = []
    best_val_bpd = float("inf")
    best_epoch: int | None = None
    # Last scored validation numbers, reused on epochs that are not scored.
    # Epoch 1 always scores (score_now tests epoch == 0), so these are populated
    # before the first history row is built.
    last_validation: dict[str, float] | None = None
    last_minitrain: dict[str, float] | None = None
    val_at_epoch = 0
    start_epoch = 0
    start_batch = 0
    global_step = 0
    fresh_start = resume_path is None
    run_start = time.time()

    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path, device)
        if checkpoint["model_config"] != config["model"]:
            raise ValueError(
                "checkpoint model_config differs from the current config; refusing to resume"
            )
        if int(checkpoint["total_steps"]) != total_steps:
            raise ValueError(
                f"checkpoint planned {checkpoint['total_steps']} optimizer steps but the "
                f"current config plans {total_steps}. Keep epochs/batch/accum unchanged, or start "
                "a new checkpoint directory."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"])
        start_batch = int(checkpoint["batch_in_epoch"])
        global_step = int(checkpoint["global_step"])
        best_val_bpd = float(checkpoint.get("best_val_bpd", float("inf")))
        best_epoch = checkpoint.get("best_epoch")
        history = list(checkpoint.get("history", []))
        # The carried-forward val numbers live only in the process on a fresh start,
        # so a resume that lands on a non-scoring epoch would otherwise have
        # last_validation=None and crash when the history row is built.
        for row in reversed(history):
            if int(row.get("evaluated", 0)) == 1:
                last_validation = {
                    key[len("val_"):]: value
                    for key, value in row.items()
                    if key.startswith("val_") and key != "val_at_epoch"
                }
                last_minitrain = (
                    {
                        key[len("minitrain_"):]: value
                        for key, value in row.items()
                        if key.startswith("minitrain_")
                    }
                    or None
                )
                val_at_epoch = int(row.get("val_at_epoch", 0))
                break
        run_start = time.time() - float(checkpoint.get("wall_clock_seconds", 0.0))
        logger.write(
            f"resume checkpoint={resume_path} epoch={start_epoch + 1} "
            f"batch={start_batch} step={global_step}"
        )

    if fresh_start:
        gate_images = min(64, len(val_dataset))
        gate_dataset = build_dataset(data_config, val_split, image_size, gate_images)
        gate = evaluate_model(
            model,
            gate_dataset,
            batch_size=min(eval_batch_size, gate_images),
            device=device,
            amp=False,
            max_images=gate_images,
            seed=int(train_config.get("eval_seed", 1234)),
            num_workers=0,
            dequant_scale=dequant_scale,
        )
        print(f"init gate: val_bpd={gate['bpd']:.4f} on {gate_images} images")
        # The identity Jet scores mean(0.5(z^2+log 2pi))/ln2 + log2(dequant_scale);
        # the first term is ~1.45 bits on image data, so log2(scale)+1 is the floor.
        floor_bpd = math.log2(dequant_scale) + 1.0
        if gate["bpd"] < floor_bpd:
            raise RuntimeError(
                "an untrained Jet must be the identity and score at least "
                f"{floor_bpd:.2f} bpd at dequant_scale={dequant_scale:g} "
                f"({math.log2(2 * dequant_scale + 1):.0f}-bit data); this value is below "
                "the floor, so the BPD/dequantization convention is wrong"
            )

    n_params = sum(p.numel() for p in model.parameters())
    effective_batch = batch_size * grad_accum
    print(
        f"device={device} amp={amp} params={n_params:,} "
        f"micro_batch={batch_size} x accum={grad_accum} = effective {effective_batch}"
    )
    print(
        f"train={len(train_dataset)} val={len(val_dataset)} "
        f"steps/epoch={steps_per_epoch} total_steps={total_steps} stop_step={stop_step}"
    )
    logger.write(
        f"run start config={config.get('_config_path')} device={device} amp={amp} "
        f"params={n_params:,} train={len(train_dataset)} val={len(val_dataset)} "
        f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} stop_step={stop_step} "
        f"micro_batch={batch_size} grad_accum={grad_accum} effective_batch={effective_batch}"
    )
    logger.write(f"logs: {train_log_path} | metrics: {metrics_jsonl} | results: {results_json}")
    # One small file that fixes what this run *is*, so the speed / simplicity /
    # accuracy comparison against the paper can be rebuilt from artifacts alone.
    run_spec = {
        "params": n_params,
        "model": {
            "coupling_layers": int(config["model"]["coupling_layers"]),
            "coupling_types": list(config["model"]["coupling_types"]),
            "image_dims": list(config["model"]["img_dims"]),
            "patch_size": int(config["model"]["patch_size"]),
            "patch_dim": int(config["model"]["patch_dim"]),
            "n_patches": int(config["model"]["n_patches"]),
            "token_grid": (
                int(config["model"]["img_dims"][0]) // int(config["model"]["patch_size"])
            ),
            "dim_count": dim_count,
            "backbone_kwargs": config["model"].get("backbone_kwargs", {}),
        },
        "data": {
            "format": data_config.get("format"),
            "root": str(data_config.get("root")),
            "image_size": image_size,
            "train_images": len(train_dataset),
            "val_images": len(val_dataset),
            "minitrain_images": minitrain_images,
            "augmentation": None,
            "dequant_scale": dequant_scale,
        },
        "schedule": {
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "micro_batch": batch_size,
            "grad_accum": grad_accum,
            "effective_batch": effective_batch,
            "optimizer": "AdamW",
            "lr": float(train_config["lr"]),
            "betas": list(train_config.get("betas", [0.9, 0.95])),
            "weight_decay": float(train_config.get("weight_decay", 1e-5)),
            "grad_clip": float(train_config.get("grad_clip", 1.0)),
            "warmup_percent": float(train_config.get("warmup_percent", 0.1)),
            "decay": "cosine",
            "amp": "bfloat16" if amp else "float32",
            "eval_every_epochs": int(train_config.get("eval_every_epochs", 1)),
            "seed": seed,
        },
    }
    (output_dir / "run_spec.json").write_text(
        json.dumps(run_spec, indent=2), encoding="utf-8"
    )

    if global_step >= stop_step:
        logger.write(f"nothing to do: global_step={global_step} >= stop_step={stop_step}")
        write_results(
            results_json,
            status="finished",
            best_val_bpd=best_val_bpd,
            best_epoch=best_epoch,
            global_step=global_step,
            total_steps=total_steps,
            history=history,
            started_at=run_start,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            config_path=config.get("_config_path", ""),
        )
        logger.close()
        return

    write_results(
        results_json,
        status="running",
        best_val_bpd=best_val_bpd,
        best_epoch=best_epoch,
        global_step=global_step,
        total_steps=total_steps,
        history=history,
        started_at=run_start,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        config_path=config.get("_config_path", ""),
    )

    session_start_step = global_step
    session_start_time = time.time()

    for epoch in range(start_epoch, epochs):
        if global_step >= stop_step:
            break
        loader = build_loader(
            train_dataset,
            batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            seed=seed + epoch,
        )
        noise_generator = make_generator(device, seed + 1_000_003 * epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_bpd_sum = 0.0
        run_count = 0
        epoch_bpd_sum = 0.0
        epoch_image_count = 0
        epoch_start = time.time()
        micro_seen = 0
        stop_now = False

        micro_limit = steps_per_epoch * grad_accum
        start_micro = start_batch if epoch == start_epoch else 0
        remaining_micro = max(0, micro_limit - start_micro)
        progress = tqdm(
            islice(loader, start_micro, micro_limit),
            total=remaining_micro,
            desc=f"epoch {epoch + 1}/{epochs}",
            unit="micro-batch",
            dynamic_ncols=True,
            leave=True,
            mininterval=1.0,
        )
        last_step_time = time.time()
        try:
            for local_index, batch in enumerate(progress):
                absolute_micro = start_micro + local_index + 1
                images = dequantize(
                    batch.to(device, non_blocking=True),
                    generator=noise_generator,
                    dequant_scale=dequant_scale,
                )
                with autocast_context(device, amp):
                    latent, logdet = model(images)
                terms = likelihood_terms(
                    latent.float(), logdet.float(), dim_count, dequant_scale
                )
                loss = terms["bpd"].mean() / grad_accum
                loss.backward()
                run_bpd_sum += float(terms["bpd"].sum().item())
                run_count += int(images.shape[0])
                epoch_bpd_sum += float(terms["bpd"].sum().item())
                epoch_image_count += int(images.shape[0])
                micro_seen += 1

                if micro_seen % grad_accum == 0:
                    clip_grad_norm_(model.parameters(), float(train_config.get("grad_clip", 1.0)))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                    now = time.time()
                    step_seconds = now - last_step_time
                    last_step_time = now
                    elapsed = now - session_start_time
                    done = global_step - session_start_step
                    eta = (stop_step - global_step) * (elapsed / done) if done else 0.0
                    train_bpd = run_bpd_sum / max(1, run_count)
                    lr = scheduler.get_last_lr()[0]
                    gpu_gib = (
                        torch.cuda.max_memory_allocated(device) / 2**30
                        if device.type == "cuda"
                        else 0.0
                    )
                    images_per_second = (
                        (batch_size * grad_accum) / step_seconds if step_seconds > 0 else 0.0
                    )
                    record = {
                        "kind": "step",
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "epoch": epoch + 1,
                        "micro_batch": absolute_micro,
                        "global_step": global_step,
                        "train_bpd": train_bpd,
                        "lr": lr,
                        "step_seconds": step_seconds,
                        "avg_step_seconds": elapsed / done if done else 0.0,
                        "images_per_second": images_per_second,
                        "gpu_allocated_gib": gpu_gib,
                        "elapsed_seconds": elapsed,
                        "eta_seconds": eta,
                        "eta": format_eta(eta),
                    }
                    logger.write(
                        f"epoch={epoch + 1}/{epochs} step={global_step}/{stop_step} "
                        f"train_bpd={train_bpd:.4f} lr={lr:.2e} "
                        f"step_time={step_seconds:.2f}s img/s={images_per_second:.0f} "
                        f"gpu={gpu_gib:.2f}GiB elapsed={format_eta(elapsed)} "
                        f"eta={format_eta(eta)}",
                        echo=False,
                    )
                    append_jsonl(metrics_jsonl, record)
                    progress.set_postfix(
                        step=f"{global_step}/{stop_step}",
                        bpd=f"{train_bpd:.3f}",
                        lr=f"{lr:.1e}",
                        eta=format_eta(eta),
                    )
                    run_bpd_sum = 0.0
                    run_count = 0

                    if (
                        train_config.get("ckpt_every_steps")
                        and global_step % int(train_config["ckpt_every_steps"]) == 0
                    ):
                        atomic_save(
                            checkpoint_payload(
                                model=model,
                                optimizer=optimizer,
                                scheduler=scheduler,
                                config=config,
                                epoch=epoch,
                                batch_in_epoch=absolute_micro,
                                global_step=global_step,
                                best_val_bpd=best_val_bpd,
                                best_epoch=best_epoch,
                                wall_clock_seconds=time.time() - run_start,
                                history=history,
                                total_steps=total_steps,
                            ),
                            checkpoint_dir / "last.pt",
                        )
                    if stop_step < total_steps and global_step >= stop_step:
                        atomic_save(
                            checkpoint_payload(
                                model=model,
                                optimizer=optimizer,
                                scheduler=scheduler,
                                config=config,
                                epoch=epoch,
                                batch_in_epoch=absolute_micro,
                                global_step=global_step,
                                best_val_bpd=best_val_bpd,
                                best_epoch=best_epoch,
                                wall_clock_seconds=time.time() - run_start,
                                history=history,
                                total_steps=total_steps,
                            ),
                            checkpoint_dir / "last.pt",
                        )
                        stop_now = True
                        break
        finally:
            progress.close()

        if stop_now:
            logger.write(f"stopped at global_step={global_step}; checkpoint written")
            break

        epoch_duration = time.time() - epoch_start
        train_bpd = epoch_bpd_sum / max(1, epoch_image_count)
        # Official JET cadence: score the held-out split (and train[:4096]) every
        # eval_every_epochs rather than every epoch -- on ImageNet-1k a full 50k
        # pass is the paper's val_bits.  Between scoring passes the last measured
        # numbers are carried forward and tagged, so metrics.csv never reports a
        # value that was not actually computed.
        score_now = (
            epoch == 0
            or (epoch + 1) % max(1, int(train_config.get("eval_every_epochs", 1))) == 0
            or epoch + 1 == epochs
        )
        if score_now:
            validation = evaluate_model(
                model,
                val_dataset,
                batch_size=eval_batch_size,
                device=device,
                amp=amp,
                max_images=train_config.get("eval_max_images"),
                seed=int(train_config.get("eval_seed", 1234)),
                num_workers=num_workers,
                dequant_scale=dequant_scale,
                reconstruction_images=8,
            )
            minitrain = (
                evaluate_model(
                    model,
                    minitrain_dataset,
                    batch_size=eval_batch_size,
                    device=device,
                    amp=amp,
                    max_images=minitrain_images,
                    seed=int(train_config.get("eval_seed", 1234)),
                    num_workers=num_workers,
                    dequant_scale=dequant_scale,
                )
                if minitrain_dataset is not None
                else None
            )
            last_validation, last_minitrain = validation, minitrain
            val_at_epoch = epoch + 1
        validation, minitrain = last_validation, last_minitrain
        entry = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_bpd": train_bpd,
            **(
                {f"val_{key}": value for key, value in validation.items()}
                if validation
                else {}
            ),
            **(
                {
                    f"minitrain_{key}": value
                    for key, value in minitrain.items()
                    if key != "images"
                }
                if minitrain
                else {}
            ),
            "evaluated": int(score_now),
            "val_at_epoch": val_at_epoch,
            "learning_rate": scheduler.get_last_lr()[0],
            "epoch_seconds": epoch_duration,
        }
        history.append(entry)
        history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
        write_epoch_csv(metrics_csv, history)
        append_jsonl(metrics_jsonl, {"kind": "epoch", **entry})
        logger.write(
            f"epoch={epoch + 1}/{epochs} done step={global_step}/{stop_step} "
            f"train_bpd={train_bpd:.4f} val_bpd={validation['bpd']:.4f} "
            f"val_nll={validation['nll']:.4f} val_logdet={validation['logdet']:.4f} "
            f"latent_std={validation['latent_std']:.3f} "
            f"latent_energy={validation['latent_energy']:.3f} "
            + (f"minitrain_bpd={minitrain['bpd']:.4f} " if minitrain else "")
            + f"epoch_time={format_eta(epoch_duration)} best_val_bpd={best_val_bpd:.4f}"
            + ("" if score_now else f" (val carried from epoch {val_at_epoch})")
        )

        payload = checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            epoch=epoch + 1,
            batch_in_epoch=0,
            global_step=global_step,
            best_val_bpd=best_val_bpd,
            best_epoch=best_epoch,
            wall_clock_seconds=time.time() - run_start,
            history=history,
            total_steps=total_steps,
        )
        atomic_save(payload, checkpoint_dir / "last.pt")
        if validation["bpd"] < best_val_bpd:
            best_val_bpd = float(validation["bpd"])
            best_epoch = epoch + 1
            payload["best_val_bpd"] = best_val_bpd
            payload["best_epoch"] = best_epoch
            atomic_save(payload, checkpoint_dir / "best.pt")
            logger.write(
                f"new best checkpoint epoch={best_epoch} val_bpd={best_val_bpd:.4f} "
                f"-> {checkpoint_dir / 'best.pt'}"
            )

        write_results(
            results_json,
            status="running",
            best_val_bpd=best_val_bpd,
            best_epoch=best_epoch,
            global_step=global_step,
            total_steps=total_steps,
            history=history,
            started_at=run_start,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            config_path=config.get("_config_path", ""),
        )

        checkpoint_epochs = train_config.get("ckpt_every_epochs", 0)
        if checkpoint_epochs and (epoch + 1) % int(checkpoint_epochs) == 0:
            atomic_save(payload, checkpoint_dir / f"epoch_{epoch + 1:04d}.pt")

        sample_epochs = train_config.get("sample_every_epochs", 0)
        if sample_epochs and (epoch + 1) % int(sample_epochs) == 0:
            sample_dir = output_dir / "samples"
            save_sample_grid(
                model,
                config["model"],
                sample_dir / f"samples_epoch_{epoch + 1:04d}.png",
                count=int(train_config.get("sample_count", 16)),
                seed=int(train_config.get("sample_seed", 0)),
                device=device,
                amp=amp,
                latent_path=sample_dir / f"latents_epoch_{epoch + 1:04d}.pt",
            )
            fixed = torch.stack([val_dataset[i] for i in range(min(8, len(val_dataset)))])
            save_reconstruction_grid(
                model,
                fixed,
                sample_dir / f"reconstructions_epoch_{epoch + 1:04d}.png",
                seed=int(train_config.get("eval_seed", 1234)),
                device=device,
                amp=amp,
                dequant_scale=dequant_scale,
            )

    run_status = "finished" if global_step >= total_steps else "stopped"
    best_text = "n/a" if math.isinf(best_val_bpd) else f"{best_val_bpd:.4f}"
    wall = format_eta(time.time() - run_start)
    logger.write(
        f"run {run_status} best_val_bpd={best_text} best_epoch={best_epoch} "
        f"global_step={global_step}/{total_steps} wall={wall} "
        f"checkpoints={checkpoint_dir}"
    )
    write_results(
        results_json,
        status=run_status,
        best_val_bpd=best_val_bpd,
        best_epoch=best_epoch,
        global_step=global_step,
        total_steps=total_steps,
        history=history,
        started_at=run_start,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        config_path=config.get("_config_path", ""),
    )
    logger.write(
        f"files: log={train_log_path} metrics={metrics_jsonl} "
        f"csv={metrics_csv} results={results_json}"
    )
    logger.close()


if __name__ == "__main__":
    main()