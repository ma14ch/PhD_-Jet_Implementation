"""Loading and validating experiment configuration files."""

from __future__ import annotations

import json
from pathlib import Path


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    required_sections = {"dataset", "model", "train"}
    missing = required_sections.difference(config)
    if missing:
        raise ValueError(f"missing config section(s): {', '.join(sorted(missing))}")
    return config
