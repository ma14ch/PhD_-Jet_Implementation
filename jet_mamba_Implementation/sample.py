"""Generate samples from a trained Jet checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support both `python jet_mamba_Implementation/sample.py` and `python -m jet_mamba_Implementation.sample`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import (
    build_model,
    choose_device,
    load_checkpoint,
    load_run_config,
    resolve_path,
    save_sample_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a Jet checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="samples/jet_samples.png")
    parser.add_argument("--latents-output", default=None, help="optional .pt file for the sampled z")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = load_run_config(checkpoint)
    model = build_model(config["model"], device)
    model.load_state_dict(checkpoint["model"])
    amp = bool(config.get("train", {}).get("amp", True)) and not args.no_amp
    output = save_sample_grid(
        model,
        config["model"],
        args.output,
        count=args.count,
        seed=args.seed,
        device=device,
        amp=amp,
        latent_path=args.latents_output,
    )
    print(f"samples written to {resolve_path(output)}")
    if args.latents_output:
        print(f"latents written to {resolve_path(args.latents_output)}")
    print(f"checkpoint epoch={checkpoint.get('epoch')} step={checkpoint.get('global_step')}")


if __name__ == "__main__":
    main()