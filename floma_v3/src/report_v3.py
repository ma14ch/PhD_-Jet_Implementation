#!/usr/bin/env python3
"""FLoMA-v3 report: both exact BPDs plus a real / recon / sample / denoised grid.

BPD is reported twice because the model is trained on a noise-augmented
objective:

  clean    : t = 0, no noise added -> comparable with v1 / v2 / JET
  smoothed : t = 0.5, sigma = 0.05 -> exact likelihood of the smoothed model

Neither number is approximate; they are the exact likelihoods of two
conditionals of the same network.

Usage:
    python floma_v3/src/report_v3.py \
        --checkpoint floma_v3/checkpoints/floma_v3_50ep/best.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch as t
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma_v3 import FLoMAv3  # noqa: E402
from prior import set_scan_backend  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


@t.no_grad()
def bpd_at(
    model: FLoMAv3,
    loader,
    device: t.device,
    t_level: float | None,
    sigma: float,
    status: str = "",
) -> dict:
    gen = data_mod.make_generator(device, 1234)
    total = 0.0
    prior_total = 0.0
    logdet_total = 0.0
    count = 0
    for batch_u8 in loader:
        x = data_mod.dequantize(batch_u8.to(device), generator=gen)
        level = None
        if t_level is not None:
            level = t.full((x.shape[0],), float(t_level), device=device)
            x = x + sigma * t.randn(x.shape, device=device, generator=gen)
        bpd, terms = model.bits_per_dim(x, prior_chunk=32, t_level=level)
        total += bpd.sum().item()
        prior_total += terms["prior_bpd"].sum().item()
        logdet_total += terms["neg_logdet_bpd"].sum().item()
        count += x.shape[0]
        if status:
            print(f"\r{status}: {count}", end="", flush=True)
    if status:
        print()
    return {
        "bpd": total / max(1, count),
        "prior_bpd": prior_total / max(1, count),
        "neg_logdet_bpd": logdet_total / max(1, count),
        "count": count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="floma_v3/checkpoints/floma_v3_50ep/best.pt")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--eval-images", type=int, default=0, help="0 = full val split")
    parser.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="floma_v3/reports/floma_v3_compare.png")
    parser.add_argument("--skip-bpd", action="store_true")
    args = parser.parse_args()

    device = t.device(args.device)
    print(f"scan={set_scan_backend('auto')}")
    ckpt = t.load(resolve(args.checkpoint), map_location=device, weights_only=False)
    model = FLoMAv3.from_config(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"ckpt epoch={ckpt.get('epoch')} best_val_bpd={ckpt.get('best_val_bpd')}")
    print(f"params={model.param_counts()}")

    if not args.skip_bpd:
        val_ds = data_mod.TinyImageNet(
            resolve("datasets/tiny-imagenet-200"),
            split="val",
            image_size=64,
            max_images=None if args.eval_images <= 0 else args.eval_images,
        )
        val_loader = data_mod.build_loader(
            val_ds, 32, shuffle=False, num_workers=0, pin_memory=False, drop_last=False, seed=None
        )
        clean = bpd_at(model, val_loader, device, None, 0.0, status="clean t=0")
        smooth = bpd_at(model, val_loader, device, 0.5, model.noise_max * 0.5, status="smoothed t=0.5")
        print(
            f"clean    bpd={clean['bpd']:.4f} (prior {clean['prior_bpd']:.4f}, "
            f"neg_logdet {clean['neg_logdet_bpd']:.4f}, n={clean['count']})"
        )
        print(
            f"smoothed bpd={smooth['bpd']:.4f} (prior {smooth['prior_bpd']:.4f}, "
            f"neg_logdet {smooth['neg_logdet_bpd']:.4f}, n={smooth['count']})"
        )

    ds = data_mod.TinyImageNet(
        resolve("datasets/tiny-imagenet-200"), split="val", image_size=64, max_images=args.count
    )
    loader = DataLoader(ds, batch_size=args.count, shuffle=False, num_workers=0)
    batch_u8 = next(iter(loader))
    gen = data_mod.make_generator(device, 1234)
    x = data_mod.dequantize(batch_u8.to(device), generator=gen)

    with t.no_grad():
        z, _ = model.flow(x)
        x_rec, _ = model.flow.inverse(z)
        print(f"reconstruction max|err|={(x_rec - x).abs().max().item():.2e}")

        sample_gen = t.Generator(device=device).manual_seed(0)
        plain = model.sample_from_prior(args.count, device, generator=sample_gen, temperature=1.0)
        sample_gen = t.Generator(device=device).manual_seed(0)
        refined = model.sample_from_prior(
            args.count, device, generator=sample_gen, temperature=1.0, denoise_steps=3
        )
        print(f"sample image std    : plain={plain.std().item():.3f}")
        print(f"validation image std: {(x.std().item()):.3f}  latent z std={z.std().item():.3f}")

    rows = [x, x_rec, plain, refined]
    imgs = t.cat([((r.clamp(-1.0, 1.0) + 1.0) / 2.0).permute(0, 3, 1, 2) for r in rows], dim=0)
    grid = make_grid(imgs, nrow=args.count, padding=2, pad_value=1.0)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, out)
    print(f"wrote {out} shape={tuple(grid.shape)}")


if __name__ == "__main__":
    main()