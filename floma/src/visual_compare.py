#!/usr/bin/env python3
"""Build one comparison grid: real / flow reconstruction / prior samples.

Rows (top to bottom):
  1. real dequantised validation images
  2. flow round-trip reconstructions (the translator alone)
  3. prior samples at temperature 0.5 (blurry / mean-like)
  4. prior samples at temperature 1.0 (calibrated but noisy)

Usage:
    python floma/src/visual_compare.py --checkpoint floma/checkpoints/floma_l_joint_200ep/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch as t
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma import FLoMA  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="floma/checkpoints/floma_l_joint_200ep/best.pt")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="floma/reports/floma_compare.png")
    args = parser.parse_args()

    device = t.device(args.device)
    ckpt = t.load(resolve(args.checkpoint), map_location=device, weights_only=False)
    model = FLoMA.from_config(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"ckpt epoch={ckpt.get('epoch')} best_val_bpd={ckpt.get('best_val_bpd')}")

    ds = data_mod.TinyImageNet(
        resolve("datasets/tiny-imagenet-200"),
        split="val",
        image_size=64,
        max_images=args.count,
    )
    loader = DataLoader(ds, batch_size=args.count, shuffle=False, num_workers=0)
    batch_u8 = next(iter(loader))
    gen = t.Generator(device=device).manual_seed(1234)
    x = data_mod.dequantize(batch_u8.to(device), generator=gen)

    with t.no_grad():
        z, _ = model.flow(x)
        x_rec, _ = model.flow.inverse(z)
        print(f"reconstruction max|err|={(x_rec - x).abs().max().item():.2e}")

        sample_gen = t.Generator(device=device).manual_seed(0)
        s_half = model.sample_from_prior(args.count, device, generator=sample_gen, temperature=0.5)
        sample_gen = t.Generator(device=device).manual_seed(0)
        s_full = model.sample_from_prior(args.count, device, generator=sample_gen, temperature=1.0)

    rows = [x, x_rec, s_half, s_full]
    imgs = t.cat([((r.clamp(-1.0, 1.0) + 1.0) / 2.0).permute(0, 3, 1, 2) for r in rows], dim=0)
    grid = make_grid(imgs, nrow=args.count, padding=2, pad_value=1.0)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, out)
    print(f"wrote {out} shape={tuple(grid.shape)}")


if __name__ == "__main__":
    main()