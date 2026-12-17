#!/usr/bin/env python3
"""Joint trainer for FLoMA-v3.

One loss, one optimizer, one graph:

    BPD = [ -log p2(z | t) - logdet J1(x_tilde | t) + D ln(127.5) ] / (D ln 2)

Part I is never frozen and no latent is cached.  On a fraction ``1 - clean_prob``
of samples a noise level ``t ~ U(0,1)`` is drawn, ``x_tilde = x + noise_max * t * eps``
is formed and the exact density of that noisy sample is optimised (the TarFlow
smoothed objective).  The remaining samples use ``t = 0`` and are the exact
clean likelihood that stays comparable with v1/v2.  Validation is always clean.

Usage (smoke):
    python floma_v3/src/train_v3.py --config floma_v3/configs/floma_v3.json \
        --device cuda:1 --limit-steps 20 --max-train-images 0 --max-val-images 128
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch as t
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma_v3 import FLoMAv3  # noqa: E402
from prior import set_scan_backend  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def autocast_context(device: t.device, enabled: bool):
    if enabled and device.type == "cuda":
        return t.autocast(device_type="cuda", dtype=t.bfloat16)
    return contextlib.nullcontext()


def make_scheduler(optimizer, total_steps: int, warmup_percent: float) -> LambdaLR:
    warmup = max(1, int(round(total_steps * warmup_percent))) if warmup_percent else 0

    def lr_lambda(step: int) -> float:
        if warmup and step < warmup:
            return float(step) / float(warmup)
        progress = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    return LambdaLR(optimizer, lr_lambda)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    t.save(payload, tmp)
    tmp.replace(path)


def noise_levels(
    batch: int, device: t.device, clean_prob: float, generator: t.Generator | None = None
) -> t.Tensor:
    """Bernoulli(clean_prob) at t=0, otherwise t ~ U(0,1)."""
    u = t.rand(batch, device=device, generator=generator)
    t_level = t.where(
        u < float(clean_prob),
        t.zeros_like(u),
        t.rand(batch, device=device, generator=generator),
    )
    return t_level


@t.no_grad()
def validate(model: FLoMAv3, loader, device: t.device, dequant_scale: float, prior_chunk: int) -> dict:
    model.eval()
    gen = data_mod.make_generator(device, 1234)
    total_bpd = 0.0
    total_prior = 0.0
    total_logdet = 0.0
    count = 0
    token_sum = None
    for batch_u8 in loader:
        x = data_mod.dequantize(batch_u8.to(device), generator=gen)
        bpd, terms = model.bits_per_dim(
            x, dequant_scale=dequant_scale, prior_chunk=prior_chunk, t_level=None
        )
        total_bpd += bpd.sum().item()
        total_prior += terms["prior_bpd"].sum().item()
        total_logdet += terms["neg_logdet_bpd"].sum().item()
        tok = terms["logp_tokens"].mean(dim=0)  # (T,)
        token_sum = tok * x.shape[0] if token_sum is None else token_sum + tok * x.shape[0]
        count += x.shape[0]
    model.train()
    return {
        "bpd": total_bpd / max(1, count),
        "prior_bpd": total_prior / max(1, count),
        "neg_logdet_bpd": total_logdet / max(1, count),
        "count": count,
        "prior_nll_per_token": (token_sum / max(1, count)).cpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="floma_v3/configs/floma_v3.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--limit-steps", type=int, default=None)
    parser.add_argument("--max-train-images", type=int, default=None)
    parser.add_argument("--max-val-images", type=int, default=None)
    parser.add_argument("--prior-chunk", type=int, default=None)
    parser.add_argument("--scan", choices=["auto", "loop", "fused"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-noise", action="store_true", help="force noise_max = 0 (v2-comparable)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config_path = resolve(args.config)
    config = json.loads(config_path.read_text())
    config["_config_path"] = str(config_path)

    data_cfg = config["data"]
    train_cfg = config["train"]
    model_cfg = config["model"]
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        data_cfg["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        data_cfg["grad_accum"] = args.grad_accum
    if args.max_train_images is not None:
        data_cfg["max_train_images"] = None if args.max_train_images <= 0 else args.max_train_images
    if args.max_val_images is not None:
        train_cfg["eval_max_images"] = args.max_val_images
    if args.output_dir is not None:
        train_cfg["output_dir"] = args.output_dir
        train_cfg["checkpoint_dir"] = args.output_dir.replace("outputs/", "checkpoints/", 1)
    if args.prior_chunk is not None:
        train_cfg["prior_chunk"] = args.prior_chunk
    if args.no_noise:
        model_cfg["noise_max"] = 0.0

    noise_max = float(model_cfg.get("noise_max", 0.0))
    clean_prob = float(train_cfg.get("clean_prob", 0.5))

    device = t.device(args.device if t.cuda.is_available() else "cpu")
    if device.type == "cuda":
        t.cuda.set_device(device)
    amp = bool(train_cfg.get("amp", True)) and not args.no_amp and device.type == "cuda"
    t.manual_seed(int(train_cfg.get("seed", 0)))
    if device.type == "cuda":
        t.cuda.manual_seed_all(int(train_cfg.get("seed", 0)))
    t.set_float32_matmul_precision("high")

    output_dir = resolve(train_cfg["output_dir"])
    ckpt_dir = resolve(train_cfg["checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = data_mod.TinyImageNet(
        data_cfg["root"],
        split=data_cfg.get("split", "train"),
        image_size=data_cfg["image_size"],
        max_images=data_cfg.get("max_train_images"),
    )
    val_ds = data_mod.TinyImageNet(
        data_cfg["root"],
        split=data_cfg.get("val_split", "val"),
        image_size=data_cfg["image_size"],
        max_images=train_cfg.get("eval_max_images"),
    )
    train_loader = data_mod.build_loader(
        train_ds,
        data_cfg["batch_size"],
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", True)),
        drop_last=True,
        seed=int(train_cfg.get("seed", 0)),
    )
    val_loader = data_mod.build_loader(
        val_ds,
        int(train_cfg.get("eval_batch_size", 32)),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        seed=None,
    )

    model = FLoMAv3.from_config(config).to(device)
    counts = model.param_counts()
    try:
        if device.type != "cuda" and args.scan == "fused":
            raise SystemExit("--scan fused requires CUDA")
        backend = set_scan_backend("loop" if device.type != "cuda" else args.scan)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"device={device} amp={amp} scan={backend} noise_max={noise_max} clean_prob={clean_prob}"
    )
    print(
        f"params: flow={counts['flow']:,} prior={counts['prior']:,} "
        f"(backbone={counts['prior_backbone']:,} local_flow={counts['local_flow']:,}) "
        f"total={counts['total']:,}"
    )
    if backend == "loop" and args.scan == "auto":
        print(
            "WARNING: mamba_ssm is not importable; using the Python scan. "
            "This arm is much heavier than v2 (four local flows per step); "
            "install mamba-ssm on this host or use --scan fused."
        )
    print(f"train images={len(train_ds)} val images={len(val_ds)}")

    grad_accum = int(data_cfg["grad_accum"])
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    if args.limit_steps is not None:
        steps_per_epoch = min(steps_per_epoch, args.limit_steps)
    epochs = int(train_cfg["epochs"])
    total_steps = steps_per_epoch * epochs

    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        betas=tuple(train_cfg.get("betas", (0.9, 0.95))),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )
    scheduler = make_scheduler(optimizer, total_steps, float(train_cfg.get("warmup_percent", 0.1)))
    dequant_scale = float(config.get("loss", {}).get("dequant_scale", 127.5))
    prior_chunk = int(train_cfg.get("prior_chunk", 64))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    last_ckpt = ckpt_dir / "last.pt"
    if last_ckpt.exists() and not args.no_resume:
        ckpt = t.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"])
        global_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val_bpd", float("inf")))
        print(f"resumed {last_ckpt} epoch={start_epoch} step={global_step} best={best_val:.4f}")

    csv_path = output_dir / "metrics.csv"
    if not csv_path.exists():
        with csv_path.open("w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "step", "train_bpd", "val_bpd", "val_prior_bpd",
                 "val_neg_logdet_bpd", "lr", "epoch_seconds", "best_val_bpd"]
            )

    print(
        f"steps/epoch={steps_per_epoch} x accum={grad_accum} "
        f"effective_batch={data_cfg['batch_size'] * grad_accum} epochs={epochs}"
    )

    for epoch in range(start_epoch, epochs):
        model.train()
        gen = data_mod.make_generator(device, int(train_cfg.get("seed", 0)) + epoch)
        micro_limit = steps_per_epoch * grad_accum
        run_bpd = 0.0
        run_prior = 0.0
        run_logdet = 0.0
        run_count = 0
        run_bpd_clean = 0.0
        run_count_clean = 0
        epoch_bpd_sum = 0.0
        epoch_prior_sum = 0.0
        epoch_logdet_sum = 0.0
        epoch_count = 0
        train_start = time.time()
        last_log_time = time.time()
        last_log_step = global_step
        optimizer.zero_grad(set_to_none=True)

        for micro, batch_u8 in enumerate(train_loader):
            if micro >= micro_limit:
                break
            x = data_mod.dequantize(batch_u8.to(device), generator=gen)
            level = None
            if noise_max > 0.0:
                level = noise_levels(x.shape[0], device, clean_prob, generator=gen)
                sigma = (level * noise_max).view(-1, 1, 1, 1)
                x_in = x + sigma * t.randn_like(x)
            else:
                x_in = x
            with autocast_context(device, amp):
                bpd, terms = model.bits_per_dim(
                    x_in, dequant_scale=dequant_scale, prior_chunk=prior_chunk, t_level=level
                )
                loss = bpd.mean() / grad_accum
            loss.backward()
            run_bpd += bpd.detach().sum().item()
            run_prior += terms["prior_bpd"].detach().sum().item()
            run_logdet += terms["neg_logdet_bpd"].detach().sum().item()
            run_count += x.shape[0]
            if level is not None:
                clean = level <= 0
                run_bpd_clean += bpd.detach()[clean].sum().item()
                run_count_clean += int(clean.sum().item())
            else:
                run_bpd_clean += bpd.detach().sum().item()
                run_count_clean += x.shape[0]
            epoch_bpd_sum += bpd.detach().sum().item()
            epoch_prior_sum += terms["prior_bpd"].detach().sum().item()
            epoch_logdet_sum += terms["neg_logdet_bpd"].detach().sum().item()
            epoch_count += x.shape[0]

            if (micro + 1) % grad_accum == 0:
                t.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                log_every = int(train_cfg.get("log_every_steps", 1))
                if global_step % log_every == 0 or global_step == total_steps:
                    now = time.time()
                    steps_since = max(1, global_step - last_log_step)
                    step_seconds = (now - last_log_time) / steps_since
                    mem = t.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
                    lr = scheduler.get_last_lr()[0]
                    print(
                        f"epoch={epoch + 1}/{epochs} step={global_step}/{total_steps} "
                        f"train_bpd={run_bpd / max(1, run_count):.4f} "
                        f"clean_bpd={run_bpd_clean / max(1, run_count_clean):.4f} "
                        f"prior={run_prior / max(1, run_count):.4f} "
                        f"neg_logdet={run_logdet / max(1, run_count):.4f} "
                        f"lr={lr:.2e} step_s={step_seconds:.2f} mem={mem:.1f}GB"
                    )
                    run_bpd = run_prior = run_logdet = 0.0
                    run_count = 0
                    run_bpd_clean = 0.0
                    run_count_clean = 0
                    last_log_time = now
                    last_log_step = global_step

        train_seconds = time.time() - train_start
        val_start = time.time()
        val = validate(model, val_loader, device, dequant_scale, prior_chunk)
        val_seconds = time.time() - val_start
        train_bpd = epoch_bpd_sum / max(1, epoch_count)
        print(
            f"epoch={epoch + 1} done train_bpd={train_bpd:.4f} val_bpd={val['bpd']:.4f} "
            f"val_prior={val['prior_bpd']:.4f} val_neg_logdet={val['neg_logdet_bpd']:.4f} "
            f"train_seconds={train_seconds:.1f} val_seconds={val_seconds:.1f}"
        )

        with csv_path.open("a", newline="") as f:
            csv.writer(f).writerow(
                [epoch + 1, global_step, train_bpd, val["bpd"], val["prior_bpd"],
                 val["neg_logdet_bpd"], scheduler.get_last_lr()[0], train_seconds, best_val]
            )

        better = val["bpd"] < best_val
        if better:
            best_val = val["bpd"]
            atomic_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "step": global_step,
                    "best_val_bpd": best_val,
                    "config": config,
                },
                ckpt_dir / "best.pt",
            )
        atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "step": global_step,
                "best_val_bpd": best_val,
                "config": config,
            },
            last_ckpt,
        )
        t.save(val["prior_nll_per_token"], output_dir / f"prior_nll_per_token_epoch_{epoch + 1:04d}.pt")
        if better:
            print(f"new best val_bpd={best_val:.4f}")

    if device.type == "cuda":
        print(f"peak_gpu_memory={t.cuda.max_memory_allocated(device) / 1e9:.2f} GB")
    print(f"done best_val_bpd={best_val:.4f}")


if __name__ == "__main__":
    main()