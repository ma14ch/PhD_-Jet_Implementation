"""Train stage 2: a MambaVision flow over stage-1 latents (no AR, no mask).

Usage:
    python src/prior/train_latent_flow.py --config configs/stage2_mambavision.json

At initialisation the flow is the identity (final_proj is zero-init), so the
init gate must reproduce the *latent* part of stage 1's NLL:

    stage1 val_nll 8.9517 = latent NLL under N(0,I) + log2(127.5)
                          = 1.9576 + 6.9941

and stage 2 has no dequantization term, so the gate must read ~1.956.  The two
stages then combine to

    BPD_total = bpd2 + log2(127.5) - logdet1 = bpd2 + 2.0353.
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
sys.path.insert(0, str(HERE.parent))

from data import likelihood_terms  # noqa: E402
from latent_flow import LatentFlow  # noqa: E402


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


class Latents:
    def __init__(self, path: Path) -> None:
        self.array = np.load(path, mmap_mode="r")
        self.n = int(self.array.shape[0])

    def batch(self, idx: np.ndarray, device: t.device) -> t.Tensor:
        return t.from_numpy(np.asarray(self.array[idx], dtype=np.float32)).to(device, non_blocking=True)


def cosine(optimizer, total: int, warmup: int) -> LambdaLR:
    def fn(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, fn)


def evaluate(model, data: Latents, batch: int, device: t.device, dim_count: int,
             amp: bool) -> dict[str, float]:
    model.eval()
    sums = {"bpd": 0.0, "nll": 0.0, "logdet": 0.0}
    count = 0
    with t.no_grad():
        for start in range(0, data.n, batch):
            idx = np.arange(start, min(start + batch, data.n))
            z = data.batch(idx, device)
            with t.autocast(device_type=device.type, dtype=t.bfloat16, enabled=amp):
                latent, logdet = model(z)
            terms = likelihood_terms(latent.float(), logdet.float(), dim_count, dequant_scale=1.0)
            for key in sums:
                sums[key] += float(terms[key].mean()) * len(idx)
            count += len(idx)
    model.train()
    return {k: v / max(1, count) for k, v in sums.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    device = t.device(cfg["train"].get("device", "cuda:0"))
    seed = int(cfg["train"].get("seed", 0))
    t.manual_seed(seed)
    np.random.seed(seed)

    lat_dir = resolve(cfg["data"]["latents"])
    train_data = Latents(lat_dir / "train.npy")
    val_data = Latents(lat_dir / "val.npy")
    meta = json.loads((lat_dir / "meta.json").read_text())

    model = LatentFlow(**cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    dim_count = int(cfg["model"]["n_patches"]) * int(cfg["model"]["patch_dim"])

    out_dir = resolve(cfg["train"]["output_dir"])
    ckpt_dir = resolve(cfg["train"]["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    csv_path = out_dir / "metrics.csv"
    results_path = out_dir / "results.json"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    batch = int(cfg["data"]["batch_size"])
    accum = int(cfg["data"]["grad_accum"])
    epochs = int(cfg["train"]["epochs"])
    steps_per_epoch = max(1, (train_data.n // batch) // accum)
    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(total_steps * float(cfg["train"].get("warmup_percent", 0.1))))
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    optimizer = AdamW(model.parameters(), lr=float(cfg["train"]["lr"]),
                      betas=tuple(cfg["train"].get("betas", (0.9, 0.95))),
                      weight_decay=float(cfg["train"].get("weight_decay", 0.0)))
    scheduler = cosine(optimizer, total_steps, warmup)

    resume_path = ckpt_dir / "last.pt"
    start_epoch, best, history = 0, float("inf"), []
    if str(cfg["train"].get("resume", "auto")).lower() == "auto" and resume_path.exists():
        ck = t.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"])
        best = float(ck.get("best_bpd", float("inf")))
        history = list(ck.get("history", []))
        log(f"resume epoch={start_epoch} best={best:.4f}")

    log(f"stage2 start params={n_params:,} tokens={cfg['model']['n_patches']}x{cfg['model']['patch_dim']} "
        f"micro={batch} x accum={accum} steps/epoch={steps_per_epoch} total={total_steps} "
        f"latents={meta['flow_checkpoint']} (ep {meta['flow_epoch']}) amp={amp}")

    if start_epoch == 0:
        gate = evaluate(model, val_data, batch, device, dim_count, amp)
        log(f"init gate: val_bpd={gate['bpd']:.4f} nll={gate['nll']:.4f} logdet={gate['logdet']:.4f} "
            f"(expected ~1.956 = 8.9517 - log2(127.5); see the module docstring)")

    stop = args.max_steps
    global_step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, epochs):
        perm = np.random.permutation(train_data.n)
        running, seen, t0 = 0.0, 0, time.time()
        optimizer.zero_grad(set_to_none=True)
        for step in range(steps_per_epoch):
            for micro in range(accum):
                start = step * accum * batch + micro * batch
                idx = perm[start:start + batch]
                z = train_data.batch(idx, device)
                with t.autocast(device_type=device.type, dtype=t.bfloat16, enabled=amp):
                    latent, logdet = model(z)
                terms = likelihood_terms(latent.float(), logdet.float(), dim_count, dequant_scale=1.0)
                loss = terms["bpd"].mean() / accum
                loss.backward()
                running += float(terms["bpd"].mean().detach()) * len(idx)
                seen += len(idx)
            if cfg["train"].get("grad_clip"):
                t.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if stop is not None and global_step >= stop:
                break
        val = evaluate(model, val_data, batch, device, dim_count, amp)
        row = {"epoch": epoch + 1, "global_step": global_step, "train_bpd": running / max(1, seen),
               "val_bpd": val["bpd"], "val_nll": val["nll"], "val_logdet": val["logdet"],
               "lr": scheduler.get_last_lr()[0], "epoch_seconds": round(time.time() - t0, 1)}
        history.append(row)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        log(f"epoch={epoch + 1}/{epochs} step={global_step}/{total_steps} train_bpd={row['train_bpd']:.4f} "
            f"val_bpd={row['val_bpd']:.4f} nll={row['val_nll']:.4f} logdet={row['val_logdet']:.4f} "
            f"lr={row['lr']:.2e} {row['epoch_seconds']:.0f}s")

        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
                   "global_step": global_step, "total_steps": total_steps,
                   "best_bpd": min(best, row["val_bpd"]), "history": history,
                   "model_config": cfg["model"], "n_params": n_params, "latents": meta}
        t.save(payload, ckpt_dir / "last.pt")
        if row["val_bpd"] < best:
            best = row["val_bpd"]
            payload["best_bpd"] = best
            t.save(payload, ckpt_dir / "best.pt")
        if stop is not None and global_step >= stop:
            log(f"stopped at global_step={global_step}")
            break

    offset = math.log2(127.5) - 4.9588      # dequant constant minus stage-1 logdet
    total = float(best + offset) if math.isfinite(best) else None
    results_path.write_text(json.dumps({
        "status": "finished", "params": n_params, "best_val_bpd_stage2": best,
        "stage1_val_bpd": 3.9908, "log2_dequant": round(math.log2(127.5), 4),
        "stage1_logdet_bits": 4.9588, "offset": round(offset, 4), "total_bpd": total,
        "epochs": epochs, "history": history, "latents": meta,
    }, indent=2) + "\n")
    log(f"done best_stage2={best:.4f} => total BPD = {best:.4f} + {offset:.4f} = {total:.4f}")


if __name__ == "__main__":
    main()