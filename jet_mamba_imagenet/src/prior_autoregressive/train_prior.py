"""Train a causal latent prior on baked JET latents (Tiny-ImageNet).

Two arms share this script; only `model.spec` differs:
    "mmmm"  causal Mamba blocks
    "aa"    causal attention blocks
Metric: bits/dim on the latent, comparable to the flow's val_nll baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from model import build_prior, prior_nll  # noqa: E402


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


class Latents:
    """Memmap-backed reader: returns float32 batches from a fp16 .npy array."""

    def __init__(self, path: Path) -> None:
        self.array = np.load(path, mmap_mode="r")
        self.n = self.array.shape[0]

    def batch(self, idx: np.ndarray, device: t.device) -> t.Tensor:
        chunk = np.asarray(self.array[idx], dtype=np.float32)
        return t.from_numpy(chunk).to(device, non_blocking=True)


def cosine(optimizer, total_steps: int, warmup: int) -> LambdaLR:
    def fn(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, fn)


def evaluate(model, data: Latents, batch_size: int, device: t.device, amp: bool) -> float:
    model.eval()
    total, count = 0.0, 0
    with t.no_grad():
        for start in range(0, data.n, batch_size):
            idx = np.arange(start, min(start + batch_size, data.n))
            z = data.batch(idx, device)
            with t.autocast(device_type=device.type, dtype=t.bfloat16, enabled=amp):
                log_pi, loc, log_scale = model(z)
            total += float(prior_nll(z.float(), log_pi.float(), loc.float(), log_scale.float())) * len(idx)
            count += len(idx)
    model.train()
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    device = t.device(cfg["train"].get("device", "cuda:0"))
    torch_seed = int(cfg["train"].get("seed", 0))
    t.manual_seed(torch_seed)
    np.random.seed(torch_seed)

    lat_dir = resolve(cfg["data"]["latents"])
    train_data = Latents(lat_dir / "train.npy")
    val_data = Latents(lat_dir / "val.npy")
    meta = json.loads((lat_dir / "meta.json").read_text())

    model = build_prior(cfg["model"]).to(device)
    n_params = model.param_count()

    out_dir = resolve(cfg["train"]["output_dir"])
    ckpt_dir = resolve(cfg["train"]["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    results_path = out_dir / "results.json"
    csv_path = out_dir / "metrics.csv"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    batch_size = int(cfg["data"]["batch_size"])
    epochs = int(cfg["train"]["epochs"])
    steps_per_epoch = max(1, train_data.n // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(total_steps * float(cfg["train"].get("warmup_percent", 0.05))))
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    optimizer = AdamW(model.parameters(), lr=float(cfg["train"]["lr"]),
                      weight_decay=float(cfg["train"].get("weight_decay", 0.0)))
    scheduler = cosine(optimizer, total_steps, warmup)

    start_epoch, best = 0, float("inf")
    history: list[dict] = []
    resume_path = resolve(cfg["train"]["checkpoint_dir"]) / "last.pt"
    if str(cfg["train"].get("resume", "auto")).lower() == "auto" and resume_path.exists():
        ck = t.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"])
        best = float(ck.get("best_bits", float("inf")))
        history = list(ck.get("history", []))
        log(f"resume epoch={start_epoch} best={best:.4f}")

    log(f"prior spec={cfg['model']['spec']} params={n_params:,} "
        f"train={train_data.n} val={val_data.n} steps/epoch={steps_per_epoch} total={total_steps} "
        f"flow={meta['flow_checkpoint']} (ep {meta['flow_epoch']}) batch={batch_size} amp={amp}")

    base_bits = evaluate(model, val_data, batch_size, device, amp) if start_epoch == 0 else None
    if base_bits is not None:
        log(f"init gate: val bits/dim={base_bits:.4f}")

    order = np.arange(train_data.n)
    for epoch in range(start_epoch, epochs):
        np.random.shuffle(order)
        running, seen, t0 = 0.0, 0, time.time()
        for step in range(steps_per_epoch):
            idx = order[step * batch_size:(step + 1) * batch_size]
            z = train_data.batch(idx, device)
            with t.autocast(device_type=device.type, dtype=t.bfloat16, enabled=amp):
                log_pi, loc, log_scale = model(z)
            loss = prior_nll(z.float(), log_pi.float(), loc.float(), log_scale.float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["train"].get("grad_clip"):
                t.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
            optimizer.step()
            scheduler.step()
            running += float(loss) * len(idx)
            seen += len(idx)
        val_bits = evaluate(model, val_data, batch_size, device, amp)
        row = {
            "epoch": epoch + 1,
            "train_bits": running / max(1, seen),
            "val_bits": val_bits,
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        log(f"epoch={epoch + 1}/{epochs} train={row['train_bits']:.4f} val={val_bits:.4f} "
            f"lr={row['lr']:.2e} {row['epoch_seconds']:.0f}s")

        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
                   "best_bits": min(best, val_bits), "history": history,
                   "model_config": cfg["model"], "n_params": n_params}
        t.save(payload, ckpt_dir / "last.pt")
        if val_bits < best:
            best = val_bits
            payload["best_bits"] = best
            t.save(payload, ckpt_dir / "best.pt")

    results_path.write_text(json.dumps({
        "status": "finished", "spec": cfg["model"]["spec"], "params": n_params,
        "best_val_bits_per_dim": best, "baseline_n0i_bits_per_dim": 8.9517,
        "epochs": epochs, "history": history, "latents": meta,
    }, indent=2) + "\n")
    log(f"done best={best:.4f} (baseline N(0,I) on this latent: 8.9517)")


if __name__ == "__main__":
    main()