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
    args = parser.parse_args()
    output = sample_checkpoint(args.checkpoint, args.output, args.count, args.device)
    print(f"samples written to {output}")


if __name__ == "__main__":
    main()
