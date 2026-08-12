"""Command-line entrypoint for sampling a config-aware Jet checkpoint."""

from __future__ import annotations

import argparse

from .sampling import sample_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a Jet checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/samples.png")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, help="make the generated latent batch repeatable")
    parser.add_argument("--latents-output", help="optional .pt file in which to save the exact latent batch")
    args = parser.parse_args()
    output = sample_checkpoint(
        args.checkpoint,
        args.output,
        args.count,
        args.device,
        args.seed,
        args.latents_output,
    )
    print(f"samples written to {output}")


if __name__ == "__main__":
    main()
