"""Command-line entrypoint for config-driven training."""

from __future__ import annotations

import argparse

from .config import load_config
from .training import train_experiment


def train(config_path: str, checkpoint_path: str | None = None):
    return train_experiment(load_config(config_path), checkpoint_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Jet experiment")
    parser.add_argument("--config", required=True, help="path to a JSON experiment config")
    parser.add_argument("--checkpoint", help="override the checkpoint path in the config")
    args = parser.parse_args()
    checkpoint = train(args.config, args.checkpoint)
    print(f"checkpoint written to {checkpoint}")


if __name__ == "__main__":
    main()
