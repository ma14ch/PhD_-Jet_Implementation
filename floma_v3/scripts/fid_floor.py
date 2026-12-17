#!/usr/bin/env python3
"""Calibrate the FID protocol: real-vs-real floor and gen-vs-gen distance.

An FID of ~301 says nothing without the floor of the protocol itself.  This reuses
the feature caches written by src/fid_v3.py, so it costs no GPU time: the floor is
the Frechet distance between two disjoint halves of the real pool, swept over the
same sample counts as the reported FIDs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "src"))
from fid_v3 import frechet, stats  # noqa: E402

REPORTS = HERE.parents[0] / "reports"
SWEEP = (2000, 5000, 10000, 20000, 50000)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else REPORTS
    n_real = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
    real = np.load(root / f"fid_real_{n_real}.npy")
    # The train pool is stored class-ordered, so a contiguous split would compare
    # disjoint class sets and report a huge fake floor.  Shuffle once, deterministically.
    real = real[np.random.default_rng(0).permutation(real.shape[0])]
    halves = {}
    for n in SWEEP:
        if 2 * n > real.shape[0]:
            continue
        a, b = stats(real[:n]), stats(real[n:2 * n])
        halves[str(n)] = frechet(*a, *b)
    # Pool-size control: 50k of real against the whole 100k, i.e. the same asymmetry
    # the reported model FIDs have (n_gen=50k vs n_real=100k) but with no model at all.
    mu_all, cov_all = stats(real)
    out = {
        "real_features": list(real.shape),
        "shuffle_seed": 0,
        "disjoint_halves_of_real": halves,
        "real_50k_vs_real_100k": frechet(*stats(real[:50000]), mu_all, cov_all),
        "note": ("FID(shuffled disjoint halves of real) is the protocol's own noise floor at that n; a model "
                 "FID can only be read against it and against the same n"),
    }
    gens = sorted(root.glob("fid_gen_*.npy"))
    for g in gens:
        f = np.load(g)
        mu, cov = stats(f)
        out.setdefault("gen_pool", {})[g.stem] = {
            "shape": list(f.shape), "mu_norm": float(np.linalg.norm(mu)), "cov_trace": float(np.trace(cov)),
        }
    if len(gens) == 2:
        x, y = (np.load(p) for p in gens)
        m = min(x.shape[0], y.shape[0])
        out["gen_vs_gen"] = {
            "n": int(m),
            "fid_best_vs_last": frechet(*stats(x[:m]), *stats(y[:m])),
            "sweep": {str(n): frechet(*stats(x[:n]), *stats(y[:n])) for n in SWEEP if n <= m},
        }
        # Same-size subsample of the real pool, so every number here shares one n.
        out["fid_at_matched_n"] = {
            gens[0].stem: frechet(*stats(x[:m]), *stats(real[:m])),
            gens[1].stem: frechet(*stats(y[:m]), *stats(real[:m])),
        }
    path = root / "fid_floor.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
