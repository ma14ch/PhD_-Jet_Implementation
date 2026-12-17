#!/usr/bin/env python3
"""FLoMA-v3 FID: InceptionV3 pool3 features for prior samples vs real images.

Why this file exists: the arm comparison so far rests on exact likelihood, and
likelihood is exactly the metric that can look good while samples are incoherent.
FID closes that gap for the two checkpoints that exist on this machine.

Protocol (all of it is written into the JSON so the number is auditable):
  * features  : torchvision InceptionV3 (IMAGENET1K_V1), aux_logits off,
                transform_input off, fc replaced by Identity -> 2048-d pool3
  * images    : 64x64 -> 299x299 bilinear with antialias, kept in [-1, 1]
  * real      : --real-images train images, dequantised WITHOUT dither noise
  * gen       : model.sample_from_prior (4 group steps + inverse flow), clamped
  * distance  : mu/cov Frechet distance, cov square root via numpy eigh
                (no scipy on this host)
  * n sweep   : FID is upward biased at small n, so it is reported for several
                sample counts from the same feature pool.

Usage:
    python floma_v3/src/fid_v3.py \
        --checkpoint floma_v3/checkpoints/floma_v3_50ep/best.pt \
        --samples 10000 --real-images 50000 \
        --weights /home/cs/jet_run/weights/inception_v3_google-0cc3c7bd.pth \
        --out floma_v3/reports/fid_best.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn as nn
from torchvision import transforms as T
from torchvision.models.inception import inception_v3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma_v3 import FLoMAv3  # noqa: E402
from prior import set_scan_backend  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def build_inception(weights: Path, device: t.device) -> nn.Module:
    net = inception_v3(weights=None, aux_logits=False, transform_input=False, init_weights=False)
    sd = t.load(str(weights), map_location="cpu", weights_only=True)
    # The published file carries the auxiliary head, which this feature-only
    # graph does not have.
    sd = {k: v for k, v in sd.items() if not k.startswith("AuxLogits")}
    net.load_state_dict(sd)
    net.fc = nn.Identity()
    net.eval()
    return net.to(device)


def make_preprocess(size: int = 299) -> T.Compose:
    """[-1, 1] images -> resized [-1, 1] batch for the (transform_input=False) net."""
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
    ])


@t.no_grad()
def inception_features(
    net: nn.Module, images: t.Tensor, prep, device: t.device, batch: int, out: np.ndarray, off: int
) -> int:
    """images arrive in the model's own NHWC layout, in [-1, 1]."""
    n = images.shape[0]
    for start in range(0, n, batch):
        chunk = images[start:start + batch].to(device).permute(0, 3, 1, 2).contiguous()
        chunk = prep(chunk).float()
        feats = net(chunk).float().cpu().numpy()
        out[off + start: off + start + chunk.shape[0]] = feats
    return off + n


@t.no_grad()
def generate(model: FLoMAv3, net: nn.Module, n: int, device: t.device, batch: int,
             prep, seed: int, log_every: int = 20) -> np.ndarray:
    feats = np.zeros((n, 2048), dtype=np.float32)
    gen = t.Generator(device=device).manual_seed(seed)
    done = 0
    t0 = time.time()
    while done < n:
        k = min(batch, n - done)
        imgs = model.sample_from_prior(k, device, generator=gen, temperature=1.0)
        imgs = imgs.clamp(-1.0, 1.0)
        done = inception_features(net, imgs, prep, device, batch, feats, done)
        if (done // batch) % log_every == 0 or done == n:
            rate = done / max(1e-6, time.time() - t0)
            print(f"\r  samples {done}/{n} ({rate:.1f} img/s, "
                  f"eta {(n - done) / max(1e-6, rate) / 60:.1f} min)", end="", flush=True)
    print()
    return feats


@t.no_grad()
def real_features(model_root: Path, net: nn.Module, n: int, device: t.device, batch: int,
                  prep) -> np.ndarray:
    ds = data_mod.TinyImageNet(model_root, split="train", image_size=64, max_images=n)
    loader = data_mod.build_loader(ds, batch, shuffle=False, num_workers=8,
                                   pin_memory=True, drop_last=False, seed=None)
    feats = np.zeros((len(ds), 2048), dtype=np.float32)
    done = 0
    t0 = time.time()
    for batch_u8 in loader:
        x = batch_u8.to(device).float() / 127.5 - 1.0  # no dither: the true data grid
        done = inception_features(net, x, prep, device, batch, feats, done)
        print(f"\r  real {done}/{len(ds)} ({done / (time.time() - t0):.0f} img/s)",
              end="", flush=True)
    print()
    return feats


def frechet(mu1: np.ndarray, s1: np.ndarray, mu2: np.ndarray, s2: np.ndarray) -> float:
    diff = mu1 - mu2
    # symmetric square root of s1 via eigh, then the trace term of the
    # Bures metric: tr(s1 + s2 - 2 (s1^{1/2} s2 s1^{1/2})^{1/2})
    w, v = np.linalg.eigh(s1)
    r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = r1 @ s2 @ r1
    m = (m + m.T) * 0.5
    w2 = np.linalg.eigvalsh(m)
    cross = float(np.sqrt(np.clip(w2, 0, None)).sum())
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * cross)


def stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = feats.mean(axis=0)
    cov = np.cov(feats, rowvar=False)
    return mu, cov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", default=[])
    ap.add_argument("--root", default="datasets/tiny-imagenet-200")
    ap.add_argument("--weights", default="weights/inception_v3_google-0cc3c7bd.pth")
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--real-images", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--inc-batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="floma_v3/reports/fid.json")
    ap.add_argument("--dump-features", action="store_true")
    args = ap.parse_args()

    device = t.device(args.device)
    print(f"scan={set_scan_backend('auto')} device={device}", flush=True)
    weights = resolve(args.weights)
    if not weights.exists():
        raise SystemExit(f"missing inception weights: {weights}")
    net = build_inception(weights, device)
    prep = make_preprocess(299)

    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"protocol": {
        "feature_extractor": "torchvision InceptionV3 IMAGENET1K_V1, fc->Identity (2048-d pool3)",
        "resize": "64 -> 299 bilinear antialias=True",
        "range": "images kept in [-1, 1], transform_input=False",
        "real": f"{args.real_images} train images, dequantised without dither",
        "gen": "model.sample_from_prior temperature=1.0, clamped to [-1, 1]",
        "counts_sweep": None,
        "weights_md5_first8": None,
        "torch": t.__version__,
    }}

    report["protocol"]["weights_md5_first8"] = hashlib.md5(weights.read_bytes()).hexdigest()[:8]
    print("computing real statistics ...", flush=True)
    cache_r = out_path.parent / f"fid_real_{args.real_images}.npy"
    if cache_r.exists():
        fr = np.load(cache_r)
        print(f"  loaded {cache_r.name} {fr.shape}")
    else:
        fr = real_features(resolve(args.root), net, args.real_images, device, args.inc_batch, prep)
        np.save(cache_r, fr)
    mu_r, cov_r = stats(fr)
    print(f"  real mu|{np.linalg.norm(mu_r):.2f} cov trace={np.trace(cov_r):.1f}", flush=True)

    ckpts = args.checkpoint or ["floma_v3/checkpoints/floma_v3_50ep/best.pt"]
    for cp in ckpts:
        path = resolve(cp)
        print(f"\n=== {path.name} ===", flush=True)
        ckpt = t.load(path, map_location=device, weights_only=False)
        model = FLoMAv3.from_config(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        print(f"epoch={ckpt.get('epoch')} best_val_bpd={ckpt.get('best_val_bpd')}", flush=True)

        cache_g = out_path.parent / f"fid_gen_{path.stem}_ep{ckpt.get('epoch')}_{args.samples}.npy"
        if cache_g.exists():
            fg = np.load(cache_g)
            print(f"  loaded {cache_g.name} {fg.shape}")
        else:
            t0 = time.time()
            fg = generate(model, net, args.samples, device, args.batch, prep, args.seed)
            print(f"  sampling+features in {(time.time() - t0) / 60:.1f} min", flush=True)
            if args.dump_features:
                np.save(cache_g, fg)
        mu_g, cov_g = stats(fg)
        mu_g2, cov_g2 = stats(fg[:10000]) if fg.shape[0] > 10000 else (mu_g, cov_g)

        sweep = {}
        for k in sorted({min(fg.shape[0], m) for m in (2000, 5000, 10000, fg.shape[0])}):
            sweep[str(k)] = frechet(mu_r, cov_r, *stats(fg[:k]))
        report[path.stem + f"_ep{ckpt.get('epoch')}"] = {
            "checkpoint": str(path),
            "epoch": ckpt.get("epoch"),
            "n_samples": int(fg.shape[0]),
            "n_real": int(fr.shape[0]),
            "fid": sweep[str(fg.shape[0])],
            "fid_sweep_n": sweep,
            "mu_norm_gen": float(np.linalg.norm(mu_g)),
            "cov_trace_gen": float(np.trace(cov_g)),
            "cov_trace_gen_10k": float(np.trace(cov_g2)),
            "real_cov_rank": float(np.linalg.matrix_rank(cov_r)),
            "gen_cov_rank": float(np.linalg.matrix_rank(cov_g)),
        }
        print(f"  FID = {report[path.stem + '_ep' + str(ckpt.get('epoch'))]['fid']:.3f} "
              f"(n={fg.shape[0]})  sweep={sweep}", flush=True)
        del model
        if device.type == "cuda":
            t.cuda.empty_cache()

    report["protocol"]["counts_sweep"] = "fid recomputed on the first n samples of the same pool"
    out_path.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
