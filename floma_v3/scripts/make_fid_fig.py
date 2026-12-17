#!/usr/bin/env python3
"""E3 figure: FID vs sample count for both checkpoints, against the protocol's own floor.

Reads floma_v3/reports/fid.json and fid_floor.json (both produced on jet5090 from the
cached Inception features).  The point of the plot is the log-scale gap: the estimator
floor falls to ~1 by n=50k while the model FIDs sit near 300.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"
CK = [("best_ep28", "epoch 28 (best)", "#1f77b4"), ("last_ep125", "epoch 125 (last)", "#d62728")]
LABELS = {
    "fa": {
        "title": "E3 — FID بر حسب تعداد نمونه (محور y لگاریتمی)",
        "x": "تعداد نمونهٔ تولیدشده n",
        "y": "FID (InceptionV3 pool3, 50k→ real 100k)",
        "floor": "کفِ پروتکل: FID بین دو نیمهٔ disjoint دادهٔ واقعی",
        "ctrl": "real 50k vs real 100k",
        "cap": "خط‌چین خاکستری کفِ خودِ پروتکل است؛ فاصلهٔ منحنی‌ها تا آن، شکست مدل است نه سوگیری برآوردگر.",
    },
    "en": {
        "title": "E3 - FID vs sample count (log y)",
        "x": "generated samples n",
        "y": "FID (InceptionV3 pool3, vs 100k real)",
        "floor": "protocol floor: FID between two disjoint real halves",
        "ctrl": "real 50k vs real 100k",
        "cap": "The grey dashed line is the protocol's own floor; the gap down to it is model failure, not estimator bias.",
    },
}


def main() -> None:
    lang = sys_lang()
    lab = LABELS[lang]
    fid = json.loads((REPORTS / "fid.json").read_text())
    floor = json.loads((REPORTS / "fid_floor.json").read_text())
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})

    fs = {int(k): v for k, v in floor["disjoint_halves_of_real"].items()}
    fx, fy = sorted(fs), [fs[k] for k in sorted(fs)]
    ax.plot(fx, fy, "o--", color="grey", lw=1.4, ms=5, label=lab["floor"])
    for key, name, color in CK:
        if key not in fid:
            continue
        sw = {int(k): v for k, v in fid[key]["fid_sweep_n"].items()}
        xs, ys = sorted(sw), [sw[k] for k in sorted(sw)]
        ax.plot(xs, ys, "o-", color=color, lw=1.8, ms=5,
                label=f"{name} — FID {fid[key]['fid']:.2f}")
    ax.axhline(floor["real_50k_vs_real_100k"], color="#2ca02c", ls=":", lw=1.3, label=lab["ctrl"])
    ax.set_yscale("log")
    ax.set_xlabel(lab["x"], fontsize=9)
    ax.set_ylabel(lab["y"], fontsize=9)
    ax.set_title(lab["title"], fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5)
    ax.tick_params(labelsize=8)

    names, vals = [], []
    for key, name, color in CK:
        if key in fid:
            names.append(name.replace(" (best)", "\n(best)").replace(" (last)", "\n(last)"))
            vals.append(fid[key]["fid"])
    bars = ax2.bar(names, vals, width=0.55, color=[c for _, _, c in CK][:len(vals)])
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", fontsize=9)
    gg = floor.get("gen_vs_gen", {}).get("fid_best_vs_last")
    if gg is not None:
        ax2.set_ylim(0, max(vals) * 1.18)
        ax2.axhline(gg, color="black", ls="--", lw=1.2)
        ax2.text(1.42, gg + 3, f"gen-vs-gen {gg:.2f}", fontsize=7.5, ha="right")
    ax2.set_ylabel("FID (n=50000)", fontsize=9)
    ax2.set_title("final FID, and the distance between the two pools", fontsize=9)
    ax2.grid(alpha=0.25, axis="y")
    ax2.tick_params(labelsize=8)
    fig.suptitle(lab["cap"], fontsize=9, y=0.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = REPORTS / "e3_fid.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def sys_lang() -> str:
    import os
    return "fa" if os.environ.get("REPORT_LANG") == "fa" else "en"


if __name__ == "__main__":
    main()
