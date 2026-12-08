"""Bake JET latents for a split: z = flow(dequantize(image)), stored as memmap.

The flow is frozen; the dequantization noise is drawn from one fixed generator
per split, exactly like evaluate.evaluate_model, so the latents are reproducible.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import TinyImageNet, build_loader, dequantize, make_generator
from evaluate import build_model, load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True, help="flow checkpoint (best.pt/last.pt)")
    ap.add_argument("--root", default="datasets/tiny-imagenet-200")
    ap.add_argument("--out", default="datasets/latents_mv_200ep")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = t.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = load_checkpoint(args.flow, device)
    model = build_model(ck["model_config"], device)
    model.load_state_dict(ck["model"])
    model.eval()
    n_patches = int(ck["model_config"]["n_patches"])
    patch_dim = int(ck["model_config"]["patch_dim"])
    print(f"flow={args.flow} epoch={ck.get('epoch')} tokens={n_patches} dim={patch_dim}")

    meta = {
        "flow_checkpoint": str(Path(args.flow).resolve()),
        "flow_epoch": ck.get("epoch"),
        "n_patches": n_patches,
        "patch_dim": patch_dim,
        "seed": args.seed,
        "splits": {},
    }

    for split in args.splits:
        dataset = TinyImageNet(args.root, split=split, image_size=64)
        frame = np.lib.format.open_memmap(
            out_dir / f"{split}.npy", mode="w+", dtype=np.float16,
            shape=(len(dataset), n_patches, patch_dim),
        )
        loader = build_loader(dataset, args.batch_size, shuffle=False, num_workers=args.workers,
                              pin_memory=device.type == "cuda", drop_last=False)
        gen = make_generator(device, args.seed)
        written = 0
        start = time.time()
        with t.no_grad():
            for images_u8 in loader:
                images = dequantize(images_u8.to(device), generator=gen)
                with t.autocast(device_type=device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
                    latent, _ = model(images)
                frame[written:written + latent.shape[0]] = latent.float().cpu().numpy().astype(np.float16)
                written += latent.shape[0]
        frame.flush()
        del frame
        meta["splits"][split] = {"images": written, "seconds": round(time.time() - start, 1)}
        print(f"{split}: {written} latents in {time.time() - start:.1f}s -> {out_dir / f'{split}.npy'}")

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", out_dir / "meta.json")


if __name__ == "__main__":
    main()