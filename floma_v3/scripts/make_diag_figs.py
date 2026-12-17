#!/usr/bin/env python3
"""Figures for E1 (per-image BPD distribution) and E2 (log-det scale distributions).

Reads floma_v3/reports/diag_full.json plus the per-image .npz dumps written by
src/diagnose_v3.py.  The histogram bin edges are reconstructed by importing
LogHist itself, so the figure can never drift from the collector's grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[0] / "src"
sys.path.insert(0, str(SRC))
from diagnose_v3 import LogHist  # noqa: E402

REPORTS = HERE.parents[0] / "reports"
STRIDE = LogHist().bins // 40
EDGES = np.array([10.0 ** (LogHist().l_lo + i * LogHist().step) for i in range(0, LogHist().bins + 1, STRIDE)])
CENTERS = np.sqrt(EDGES[:-1] * EDGES[1:])

GROUP_NAMES = ["G0 coarse", "G1 horiz.", "G2 vert.", "G3 diag."]
GROUP_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def tags(data: dict) -> list[str]:
    return list(data.keys())


def hist_panel(ax, counts, floor=None, title="", ylabel="count"):
    ax.bar(CENTERS, counts, width=np.diff(EDGES) * 0.86, align="center", color="#3b6ea5")
    ax.set_xscale("log")
    # The collector's grid runs to 1e-8 so that a true collapse is visible as
    # mass at the left edge; trim the empty part of the axis for readability but
    # never hide the underflow bin.
    live = np.nonzero(np.asarray(counts))[0]
    if live.size:
        lo = max(EDGES[live[0]] / 1.6, 1e-9)
        ax.set_xlim(lo, min(EDGES[live[-1] + 1] * 1.6, EDGES[-1]))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("value (log axis)", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if floor:
        ax.axvline(floor, color="crimson", ls="--", lw=1.2)
    ax.grid(alpha=0.25, which="both")
    ax.tick_params(labelsize=7)


def e1(data: dict, out: Path) -> None:
    keys = tags(data)
    fig, axes = plt.subplots(len(keys), 2, figsize=(11.5, 3.3 * len(keys)), squeeze=False)
    for row, key in enumerate(keys):
        for col, arm in enumerate(("clean", "smoothed")):
            ax = axes[row][col]
            s = data[key][arm]
            edges = np.linspace(s["quantiles"]["p0.1"] * 0.98, s["max"] * 1.01, 61)
            counts, edges = np.histogram(
                np.load(out.parent / f"diag_full_per_image_{key}.npz")[
                    "bpd" if arm == "clean" else "bpd_s"], bins=edges)
            ax.bar(edges[:-1], counts, width=np.diff(edges) * 0.9, align="edge", color="#4c72b0")
            ax.axvline(s["median"], color="black", lw=1.4, label=f"median {s['median']:.3f}")
            ax.axvline(s["quantiles"]["p99"], color="crimson", ls="--", lw=1.3,
                       label=f"p99 {s['quantiles']['p99']:.3f}")
            ax.axvline(s["mean"], color="#2ca02c", ls=":", lw=1.6, label=f"mean {s['mean']:.3f}")
            ax.set_title(f"{key} — {arm} BPD/image (n={s['n']:,})", fontsize=9)
            ax.set_xlabel("bits per dim", fontsize=8)
            ax.set_ylabel("images", fontsize=8)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=7)
    fig.suptitle("E1 — per-image BPD distribution (mean vs median vs p99)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def e1_tail(data: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    for key in tags(data):
        d = np.load(out.parent / f"diag_full_per_image_{key}.npz")
        for arm, lbl in (("bpd", "clean"), ("bpd_s", "smoothed")):
            v = np.sort(d[arm])[::-1]
            rank = np.arange(1, v.size + 1)
            name = f"{key} {lbl}"
            axes[0].plot(rank, v, lw=1.3, label=name, alpha=0.9)
            axes[1].plot(rank, v - data[key]["clean" if arm == "bpd" else "smoothed"]["median"],
                         lw=1.3, alpha=0.9)
    axes[0].set_xscale("log")
    axes[0].set_title("sorted per-image BPD (worst image at left)", fontsize=9)
    axes[0].set_xlabel("rank (log)", fontsize=8)
    axes[0].set_ylabel("BPD", fontsize=8)
    axes[0].axhline(6.0, color="grey", ls=":", lw=1)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25, which="both")
    axes[1].set_xscale("log")
    axes[1].set_title("excess over that checkpoint's own median", fontsize=9)
    axes[1].set_xlabel("rank (log)", fontsize=8)
    axes[1].set_ylabel("BPD - median", fontsize=8)
    axes[1].grid(alpha=0.25)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.suptitle("E1 — tail shape: is the mean dragged by a few images?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def e2_diag(data: dict, floor: float, out: Path) -> None:
    keys = tags(data)
    fig, axes = plt.subplots(len(keys), 4, figsize=(13.5, 3.2 * len(keys)), squeeze=False)
    for row, key in enumerate(keys):
        for g in range(4):
            ax = axes[row][g]
            h = data[key]["scales"][f"prior_diag_group{g}"]
            hist_panel(ax, h["hist"], floor,
                       f"{key} · {GROUP_NAMES[g]}\np1={h['quantiles']['p1']:.3f} "
                       f"p50={h['quantiles']['p50']:.3f} p99={h['quantiles']['p99']:.3f}")
            if g == 0:
                ax.set_ylabel("Cholesky diag\ncount", fontsize=8)
    fig.suptitle("E2 — Cholesky diagonal distribution per group "
                 "(dashed line = proposed floor)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def e2_scales(data: dict, floor: float, out: Path) -> None:
    keys = tags(data)
    n_local = len([k for k in data[keys[0]]["scales"] if k.startswith("local_scale")])
    fig, axes = plt.subplots(2, max(n_local, 4), figsize=(3.4 * max(n_local, 4), 6.2), squeeze=False)
    for row, key in enumerate(keys):
        sc = data[key]["scales"]
        for i in range(max(n_local, 4)):
            ax = axes[row][i]
            if i < n_local and f"local_scale_layer{i}" in sc:
                h = sc[f"local_scale_layer{i}"]
                title = f"{key} · local layer {i}"
            else:
                flow_keys = sorted(k for k in sc if k.startswith("flow_scale"))
                h = sc[flow_keys[i % len(flow_keys)]]
                title = f"{key} · part-I {flow_keys[i % len(flow_keys)][-2:]}"
            hist_panel(ax, h["hist"], floor, title)
            if i == 0:
                ax.set_ylabel("scale count\n(log x)", fontsize=8)
    fig.suptitle("E2 — coupling scales: local group flow (rows) and part-I flow (mixed)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    src = REPORTS / (sys.argv[1] if len(sys.argv) > 1 else "diag_full.json")
    floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    data = json.loads(src.read_text())
    e1(data, REPORTS / "e1_bpd_per_image.png")
    e1_tail(data, REPORTS / "e1_bpd_tail.png")
    e2_diag(data, floor, REPORTS / "e2_cholesky_diag.png")
    e2_scales(data, floor, REPORTS / "e2_coupling_scales.png")


if __name__ == "__main__":
    main()
