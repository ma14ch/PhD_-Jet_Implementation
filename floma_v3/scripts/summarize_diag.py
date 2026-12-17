#!/usr/bin/env python3
"""Turn diag_full.json + the per-image npz dumps into the report's E1/E2 tables.

Every number printed here is re-derived from the raw dumps, not copied from a
console log, so the report can be rebuilt after any re-run.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[0] / "reports"


def main() -> None:
    src = REPORTS / (sys.argv[1] if len(sys.argv) > 1 else "diag_full.json")
    floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    data = json.loads(src.read_text())

    rows = []
    detail = {}
    for key, v in data.items():
        d = np.load(REPORTS / f"diag_full_per_image_{key}.npz")
        clean, smooth = d["bpd"], d["bpd_s"]
        arm = {}
        for name, vec in (("clean", clean), ("smoothed", smooth)):
            s = v[name]
            arm[name] = {
                "mean": s["mean"],
                "median": s["median"],
                "mean_minus_median": s["mean"] - s["median"],
                "p90": s["quantiles"]["p90"],
                "p99": s["quantiles"]["p99"],
                "p99_9": s["quantiles"]["p99.9"],
                "max": s["max"],
                "std": s["std"],
                "worst1pct_share": s["share_of_mean_worst_1pct"],
                "worst5pct_share": s["share_of_mean_worst_5pct"],
                "worst10pct_share": s["share_of_mean_worst_10pct"],
                "frac_above": s["frac_above"],
            }
        # Does the clean tail survive in the smoothed arm?  If the same images
        # were bad in both, the defect would be data-side; if not, it is the
        # t = 0 conditional that is broken.
        bad = clean > 10.0
        good = clean <= v["clean"]["median"]
        diag = {k: h for k, h in v["scales"].items() if k.startswith("prior_diag")}
        local = {k: h for k, h in v["scales"].items() if k.startswith("local_scale")}
        flow = {k: h for k, h in v["scales"].items() if k.startswith("flow_scale")}
        entry = {
            "epoch": v["epoch"],
            "images": v["images"],
            "arms": arm,
            "tail_vs_smooth": {
                "n_images_clean_above_10": int(bad.sum()),
                "smoothed_bpd_of_those": float(smooth[bad].mean()) if bad.any() else None,
                "smoothed_bpd_of_below_median": float(smooth[good].mean()),
                "spearman_clean_vs_smooth": v["components"]["corr_clean_vs_smooth"],
                "spearman_bpd_vs_prior": v["components"]["corr_bpd_vs_prior_clean"],
                "frac_images_with_token_below_minus100":
                    v["components"]["frac_images_worst_token_below_minus100"],
                "mean_frac_tokens_below_minus100":
                    v["components"]["mean_frac_tokens_below_minus100"],
            },
            "cholesky_diag": {
                k.split("group")[-1]: {
                    "min": h["min"],
                    "p0.1": h["quantiles"]["p0.1"],
                    "p1": h["quantiles"]["p1"],
                    "p50": h["quantiles"]["p50"],
                    "p99": h["quantiles"]["p99"],
                    "max": h["max"],
                    "frac_below_floor": h["frac_below"][str(floor)] if str(floor) in h["frac_below"]
                    else float(np.nan),
                    "frac_below_0.1": h["frac_below"]["0.1"],
                    "frac_below_0.05": h["frac_below"]["0.05"],
                    "frac_below_0.01": h["frac_below"]["0.01"],
                }
                for k, h in sorted(diag.items())
            },
            "local_scale": {
                "min": min(h["min"] for h in local.values()),
                "p1_min": min(h["quantiles"]["p1"] for h in local.values()),
                "max": max(h["max"] for h in local.values()),
                "frac_below_0.1": max(h["frac_below"]["0.1"] for h in local.values()),
                "frac_below_0.05": max(h["frac_below"]["0.05"] for h in local.values()),
            },
            "flow_scale_part_I": {
                "min": min(h["min"] for h in flow.values()),
                "max": max(h["max"] for h in flow.values()),
                "frac_below_0.1": max(h["frac_below"]["0.1"] for h in flow.values()),
            },
        }
        detail[key] = entry
        rows.append({
            "checkpoint": key,
            "epoch": v["epoch"],
            "clean_mean": arm["clean"]["mean"],
            "clean_median": arm["clean"]["median"],
            "clean_p99": arm["clean"]["p99"],
            "clean_max": arm["clean"]["max"],
            "mean_minus_median": arm["clean"]["mean_minus_median"],
            "worst1pct_share": arm["clean"]["worst1pct_share"],
            "smooth_mean": arm["smoothed"]["mean"],
            "smooth_median": arm["smoothed"]["median"],
            "smooth_p99": arm["smoothed"]["p99"],
            "diag_min": min(g["min"] for g in entry["cholesky_diag"].values()),
            "diag_frac_below_0.1": max(g["frac_below_0.1"] for g in entry["cholesky_diag"].values()),
            "local_scale_min": entry["local_scale"]["min"],
            "flow_scale_min": entry["flow_scale_part_I"]["min"],
        })

    out_json = REPORTS / "e1_e2_summary.json"
    out_json.write_text(json.dumps(detail, indent=1))
    out_csv = REPORTS / "e1_e2_summary.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"wrote {out_json}\nwrote {out_csv}\n")
    for r in rows:
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
