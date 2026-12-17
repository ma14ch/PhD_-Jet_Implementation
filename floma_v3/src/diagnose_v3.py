#!/usr/bin/env python3
"""FLoMA-v3 diagnostics: per-image BPD distribution (E1) and log-det scale
distributions (E2) for one or more checkpoints, in a single validation pass.

E1  Per-image BPD.  ``FLoMAv3.bits_per_dim`` already returns a ``(B,)`` vector,
so no model change is needed; the mean over that vector reproduces the reported
dual-branch numbers exactly (same loader order, same dequant RNG, same
smoothing draw), which doubles as this script's regression gate.  Both arms are
measured: clean (t = 0) and smoothed (t = 0.5, sigma = noise_max / 2).

E2  The two unbounded log-det paths.  The prior's Cholesky diagonal
(``square_plus`` -> ``2 log diag``) and the local flow's coupling scale
(``2 sigmoid``), plus the part-I flow scale for reference: a free sigma
collapse shows up as mass piling up towards zero on a log axis.  Histograms are
accumulated on the GPU, so the pass stays cheap and needs no scipy.

Usage:
    python floma_v3/src/diagnose_v3.py \
        --checkpoint floma_v3/checkpoints/floma_v3_50ep/best.pt \
        --checkpoint floma_v3/checkpoints/floma_v3_50ep/last.pt \
        --out-prefix floma_v3/reports/diag
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch as t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma_v3 import FLoMAv3  # noqa: E402
from prior import set_scan_backend, square_plus  # noqa: E402

THRESHOLDS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5)
QS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


class LogHist:
    """Log-spaced histogram plus exact sub-threshold counts."""

    def __init__(self, lo: float = 1e-8, hi: float = 50.0, bins: int = 1600) -> None:
        self.lo, self.hi, self.bins = float(lo), float(hi), int(bins)
        self.l_lo, self.l_hi = math.log10(self.lo), math.log10(self.hi)
        self.step = (self.l_hi - self.l_lo) / self.bins
        self.counts = np.zeros(self.bins, dtype=np.int64)
        self.under = self.over = self.nonfinite = self.n = 0
        self.s = self.ss = 0.0
        self.vmin = float("inf")
        self.vmax = float("-inf")
        self.below = {th: 0 for th in THRESHOLDS}

    def add(self, v: t.Tensor) -> None:
        if v.numel() == 0:
            return
        v = v.detach().float().reshape(-1)
        finite = t.isfinite(v)
        self.nonfinite += int((~finite).sum().item())
        v = v[finite]
        if v.numel() == 0:
            return
        self.n += v.numel()
        vf = v.cpu().numpy()
        self.s += float(vf.sum())
        self.ss += float((vf * vf).sum())
        self.vmin = min(self.vmin, float(vf.min()))
        self.vmax = max(self.vmax, float(vf.max()))
        for th in THRESHOLDS:
            self.below[th] += int((v < th).sum().item())
        idx = ((t.log10(v) - self.l_lo) / self.step).floor().long()
        self.under += int((idx < 0).sum().item())
        self.over += int((idx >= self.bins).sum().item())
        keep = idx[(idx >= 0) & (idx < self.bins)]
        if keep.numel():
            self.counts += t.bincount(keep, minlength=self.bins).cpu().numpy()

    def quantile(self, q: float) -> float:
        """Interpolated quantile in log space; sub-hist mass reports ``lo``."""
        total = self.n + self.nonfinite
        if total == 0:
            return float("nan")
        target = q * total
        if target <= self.under:
            return self.lo
        cum = self.under + np.cumsum(self.counts)
        hit = int(np.searchsorted(cum, target, side="left"))
        if hit >= self.bins:
            return self.hi
        lower = self.under + (int(self.counts[:hit].sum()) if hit else 0)
        width = max(1, int(self.counts[hit]))
        frac = (target - lower) / width
        return float(10.0 ** (self.l_lo + (hit + frac) * self.step))

    def summary(self) -> dict:
        mean = self.s / self.n if self.n else float("nan")
        var = max(0.0, self.ss / self.n - mean * mean) if self.n else float("nan")
        return {
            "n": self.n,
            "mean": mean,
            "std": math.sqrt(var),
            "min": self.vmin,
            "max": self.vmax,
            "quantiles": {f"p{q * 100:g}": self.quantile(q) for q in QS},
            "frac_below": {str(th): self.below[th] / max(1, self.n) for th in THRESHOLDS},
            "frac_below_hist_lo": self.under / max(1, self.n),
            "frac_above_hist_hi": self.over / max(1, self.n),
            "frac_nonfinite": self.nonfinite / max(1, self.n),
            "hist": self.counts[:: self.bins // 40].tolist(),
        }


@t.no_grad()
def collect(model: FLoMAv3, loader, device: t.device, dist_batches: int, stride: int):
    """One pass: per-image BPD for both arms, plus clean-arm scale histograms."""
    prior = model.prior
    local_factor = prior.local.scale_factor
    flow_factor = model.flow.blocks[0].scale_factor
    hists: dict[str, LogHist] = {}

    def hist(key: str) -> LogHist:
        if key not in hists:
            hists[key] = LogHist()
        return hists[key]

    state = {"arm": "clean", "want": True, "enc": 0}

    def prior_hook(module, args, out):
        if not (state["want"] and state["arm"] == "clean"):
            return
        group = state["enc"] % prior.num_groups
        state["enc"] += 1
        raw = out[..., prior.token_dim :]
        hist(f"prior_diag_group{group}").add(square_plus(raw[..., prior.tri_diag]))

    def local_hook(layer: int):
        def fn(module, args, out):
            # coupling.head is the Linear that emits [bias | raw_scale]; the
            # chunk happens inside LocalCoupling.forward, so do it here too.
            if state["want"] and state["arm"] == "clean":
                raw_scale = out.chunk(2, dim=-1)[1]
                hist(f"local_scale_layer{layer}").add(t.sigmoid(raw_scale) * local_factor)
        return fn

    def flow_hook(block_idx: int):
        def fn(module, args, out):
            if state["want"] and state["arm"] == "clean":
                _, raw_scale = out
                v = (t.sigmoid(raw_scale) * flow_factor).reshape(-1)
                hist(f"flow_scale_layer{block_idx:02d}").add(v[::stride])
        return fn

    handles = [prior.head.register_forward_hook(prior_hook)]
    for layer, coupling in enumerate(prior.local.couplings):
        handles.append(coupling.head.register_forward_hook(local_hook(layer)))
    for idx, block in enumerate(model.flow.blocks):
        handles.append(block.dnn.register_forward_hook(flow_hook(idx)))

    gen = data_mod.make_generator(device, 1234)
    sigma = model.noise_max * 0.5
    keys = ("bpd", "prior", "logdet", "bpd_s", "prior_s", "logdet_s", "zstd",
            "tok_min", "tok_bad", "tok_min_s", "tok_bad_s")
    store = {k: [] for k in keys}
    batches = 0
    images = 0
    for step, batch_u8 in enumerate(loader):
        x = data_mod.dequantize(batch_u8.to(device), generator=gen)
        images += x.shape[0]
        state["want"] = step < dist_batches
        state["arm"] = "clean"

        bpd, terms = model.bits_per_dim(x, prior_chunk=32, t_level=None)
        lp_t = terms["logp_tokens"]
        store["bpd"].append(bpd.cpu().numpy())
        store["prior"].append(terms["prior_bpd"].cpu().numpy())
        store["logdet"].append(terms["neg_logdet_bpd"].cpu().numpy())
        store["zstd"].append(terms["z"].float().std(dim=(1, 2)).cpu().numpy())
        store["tok_min"].append(lp_t.min(dim=-1).values.cpu().numpy())
        store["tok_bad"].append((lp_t < -100.0).float().mean(dim=-1).cpu().numpy())

        state["arm"] = "smooth"
        level = t.full((x.shape[0],), 0.5, device=device)
        xs = x + sigma * t.randn(x.shape, device=device, generator=gen)
        bpd_s, terms_s = model.bits_per_dim(xs, prior_chunk=32, t_level=level)
        lp_s = terms_s["logp_tokens"]
        store["bpd_s"].append(bpd_s.cpu().numpy())
        store["prior_s"].append(terms_s["prior_bpd"].cpu().numpy())
        store["logdet_s"].append(terms_s["neg_logdet_bpd"].cpu().numpy())
        store["tok_min_s"].append(lp_s.min(dim=-1).values.cpu().numpy())
        store["tok_bad_s"].append((lp_s < -100.0).float().mean(dim=-1).cpu().numpy())
        batches = step + 1

    for h in handles:
        h.remove()
    arrays = {k: np.concatenate(v) for k, v in store.items()}
    return arrays, {k: h.summary() for k, h in hists.items()}, batches


def bpd_stats(v: np.ndarray) -> dict:
    s = np.sort(v)
    n = s.size
    total = float(s.sum())
    return {
        "n": int(n),
        "mean": float(s.mean()),
        "median": float(np.median(s)),
        "std": float(s.std()),
        "min": float(s[0]),
        "max": float(s[-1]),
        "quantiles": {f"p{q * 100:g}": float(np.quantile(s, q)) for q in QS},
        "share_of_mean_worst_1pct": float(s[int(0.99 * n):].sum() / total),
        "share_of_mean_worst_5pct": float(s[int(0.95 * n):].sum() / total),
        "share_of_mean_worst_10pct": float(s[int(0.90 * n):].sum() / total),
        "frac_above": {str(th): float((v > th).mean()) for th in (5.0, 6.0, 8.0, 10.0, 20.0)},
        "hist_edges": np.linspace(float(s[0]), float(s[-1]), 61).tolist(),
        "hist_counts": np.histogram(s, bins=60)[0].tolist(),
    }


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", default=[])
    ap.add_argument("--root", default="datasets/tiny-imagenet-200")
    ap.add_argument("--eval-images", type=int, default=0, help="0 = full val split")
    ap.add_argument("--dist-images", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    ap.add_argument("--out-prefix", default="floma_v3/reports/diag")
    ap.add_argument("--image-stride", type=int, default=4, help="subsample part-I flow scales")
    args = ap.parse_args()

    device = t.device(args.device)
    print(f"scan={set_scan_backend('auto')} device={device}", flush=True)
    out_prefix = resolve(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    ckpts = args.checkpoint or ["floma_v3/checkpoints/floma_v3_50ep/best.pt"]
    report: dict[str, dict] = {}
    for cp in ckpts:
        path = resolve(cp)
        print(f"\n=== {path.name} ({path}) ===", flush=True)
        ckpt = t.load(path, map_location=device, weights_only=False)
        model = FLoMAv3.from_config(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        print(f"epoch={ckpt.get('epoch')} best_val_bpd={ckpt.get('best_val_bpd')}", flush=True)

        val_ds = data_mod.TinyImageNet(
            resolve(args.root), split="val", image_size=64,
            max_images=None if args.eval_images <= 0 else args.eval_images,
        )
        loader = data_mod.build_loader(
            val_ds, args.batch, shuffle=False, num_workers=0, pin_memory=False,
            drop_last=False, seed=None,
        )
        dist_batches = max(1, int(math.ceil(args.dist_images / args.batch)))
        arrays, hists, batches = collect(model, loader, device, dist_batches, args.image_stride)
        print(f"images={arrays['bpd'].size} dist_batches={batches}", flush=True)

        clean = bpd_stats(arrays["bpd"])
        smooth = bpd_stats(arrays["bpd_s"])
        gap = arrays["bpd"] - arrays["bpd_s"]
        tag = f"{path.stem}_ep{ckpt.get('epoch')}"
        report[tag] = {
            "checkpoint": str(path),
            "epoch": ckpt.get("epoch"),
            "best_val_bpd": ckpt.get("best_val_bpd"),
            "images": int(arrays["bpd"].size),
            "dist_images": int(dist_batches * args.batch),
            "clean": clean,
            "smoothed": smooth,
            "gap": {
                "mean": float(gap.mean()),
                "median": float(np.median(gap)),
                "quantiles": {f"p{q * 100:g}": float(np.quantile(gap, q)) for q in QS},
                "frac_images_smooth_worse": float((gap < 0).mean()),
            },
            "components": {
                "prior_clean_mean": float(arrays["prior"].mean()),
                "logdet_clean_mean": float(arrays["logdet"].mean()),
                "prior_smooth_mean": float(arrays["prior_s"].mean()),
                "logdet_smooth_mean": float(arrays["logdet_s"].mean()),
                "corr_clean_vs_smooth": rank_corr(arrays["bpd"], arrays["bpd_s"]),
                "corr_bpd_vs_prior_clean": rank_corr(arrays["bpd"], arrays["prior"]),
                "corr_bpd_vs_zstd": rank_corr(arrays["bpd"], arrays["zstd"]),
                "frac_images_worst_token_below_minus100": float((arrays["tok_min"] < -100.0).mean()),
                "mean_frac_tokens_below_minus100": float(arrays["tok_bad"].mean()),
                "worst_image_index_clean": int(np.argmax(arrays["bpd"])),
                "worst_image_bpd": float(arrays["bpd"].max()),
            },
            "scales": hists,
        }
        np.savez_compressed(
            out_prefix.parent / f"{out_prefix.name}_per_image_{tag}.npz", **arrays)
        print(f"clean   mean={clean['mean']:.4f} median={clean['median']:.4f} "
              f"p99={clean['quantiles']['p99']:.4f} max={clean['max']:.4f}", flush=True)
        print(f"smooth  mean={smooth['mean']:.4f} median={smooth['median']:.4f} "
              f"p99={smooth['quantiles']['p99']:.4f} max={smooth['max']:.4f}", flush=True)
        for key in sorted(k for k in hists if not k.startswith("flow_scale")):
            h = hists[key]
            print(f"  {key:22s} n={h['n']:>10d} min={h['min']:.3e} "
                  f"p1={h['quantiles']['p1']:.5f} p50={h['quantiles']['p50']:.5f} "
                  f"p99={h['quantiles']['p99']:.5f} f<.05={h['frac_below']['0.05']:.5f} "
                  f"f<.01={h['frac_below']['0.01']:.5f}", flush=True)
        del model
        if device.type == "cuda":
            t.cuda.empty_cache()

    out_json = out_prefix.parent / f"{out_prefix.name}.json"
    out_json.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
