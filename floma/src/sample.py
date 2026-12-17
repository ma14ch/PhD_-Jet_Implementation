#!/usr/bin/env python3
"""Draw ancestral samples from a trained FLoMA checkpoint.

The prior is autoregressive over the 256 latent tokens; this script uses the
recompute path (one prior forward per token) because it is simple and exact.
A cached-state sampler is a later optimisation.

Usage:
    python floma/src/sample.py --checkpoint floma/checkpoints/floma_l_joint_200ep/best.pt \
        --count 64 --nrow 8 --device cuda:0 --out floma/reports/floma_samples_best.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch as t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from floma import FLoMA  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="floma/checkpoints/floma_l_joint_200ep/best.pt")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--nrow", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--latent-stats", action="store_true")
    parser.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="floma/reports/floma_samples_best.png")
    args = parser.parse_args()

    device = t.device(args.device)
    ckpt_path = resolve(args.checkpoint)
    ckpt = t.load(ckpt_path, map_location=device, weights_only=False)
    model = FLoMA.from_config(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(
        f"ckpt={ckpt_path} epoch={ckpt.get('epoch')} step={ckpt.get('step')} "
        f"best_val_bpd={ckpt.get('best_val_bpd')} count={args.count} T={args.temperature}"
    )

    gen = t.Generator(device=device).manual_seed(int(args.seed))
    z = t.zeros(args.count, 0, model.prior.token_dim, device=device)
    start = time.time()
    with t.no_grad():
        for step in range(model.prior.tokens):
            nxt = model.prior.sample_head(z, generator=gen, temperature=args.temperature)
            z = t.cat([z, nxt.unsqueeze(1)], dim=1)
            if (step + 1) % 32 == 0:
                print(f"sampled {step + 1}/{model.prior.tokens} tokens  ({time.time() - start:.1f}s)")
        images, _ = model.flow.inverse(z)

    print(
        f"z mean={z.mean().item():.4f} std={z.std().item():.4f} "
        f"per_dim_std={z.std(dim=(0, 1)).mean().item():.4f}"
    )
    if args.latent_stats:
        import data as data_mod
        from torch.utils.data import DataLoader

        ds = data_mod.TinyImageNet(
            resolve("datasets/tiny-imagenet-200"),
            split="val",
            image_size=64,
            max_images=256,
        )
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        gen2 = t.Generator(device=device).manual_seed(1234)
        zs = []
        with t.no_grad():
            for batch_u8 in loader:
                xb = data_mod.dequantize(batch_u8.to(device), generator=gen2)
                zb, _ = model.flow(xb)
                zs.append(zb)
        zv = t.cat(zs)
        print(
            f"val z mean={zv.mean().item():.4f} std={zv.std().item():.4f} "
            f"per_dim_std={zv.std(dim=(0, 1)).mean().item():.4f}"
        )

    print(
        f"images shape={tuple(images.shape)} min={images.min().item():.3f} "
        f"max={images.max().item():.3f} secs={time.time() - start:.1f}"
    )

    from torchvision.utils import make_grid, save_image

    imgs = ((images.clamp(-1.0, 1.0) + 1.0) / 2.0).permute(0, 3, 1, 2)
    grid = make_grid(imgs, nrow=args.nrow, padding=2)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()