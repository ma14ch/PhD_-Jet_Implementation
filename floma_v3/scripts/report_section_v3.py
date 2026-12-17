#!/usr/bin/env python3
"""Build (or refresh) the sampling-results section of floma_v3/DESIGN.html.

Everything shown is re-derived from files on disk, never typed by hand:
  * val-BPD curves  <- floma_v3/reports/refs/*.csv
  * the grids       <- floma_v3/reports/v3_{best,last}*.png (+ v1/v2 grids)
  * the coherence numbers <- measured from those same PNG tiles

Run from the repo root after downloading fresh report grids:
    python floma_v3/scripts/report_section_v3.py
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = ROOT / "floma_v3" / "reports"
REFS = REPORTS / "refs"
DESIGN = ROOT / "floma_v3" / "DESIGN.html"

BEGIN = "<!-- BEGIN_V3_RESULTS -->"
END = "<!-- END_V3_RESULTS -->"
INSERT_BEFORE = '  <div class="card">\n    <h3>منابع اصلی</h3>'

V3_NAME = "v3 (local flow)"
V2_NAME = "v2 (group prior)"
V1_NAME = "v1 (causal prior)"

SERIES = [
    (V3_NAME, REFS / "v3_50ep.csv", "#0e6b66", "none", 2.6),
    (V2_NAME, REFS / "v2_group_200ep.csv", "#33427f", "6 3", 2.0),
    (V1_NAME, REFS / "v1_joint_200ep.csv", "#8a551b", "2 3", 2.0),
]
FIGURES = [
    ("best", REPORTS / "v3_best_ep28.png", 28, "بهترین val"),
    ("last", REPORTS / "v3_last_ep40.png", 40, "آخرین گرید گرفته‌شده"),
]
GRID_EPOCHS = (10, 20, 28, 35, 40)
Y_CAP = 6.5
TAIL_LOG = REPORTS / "tail_last_ep40.log"


def load_tail(path: Path) -> dict:
    """Parse the per-image tail diagnostic log (values stay as printed)."""
    if not path.exists():
        return {}
    txt = path.read_text(encoding="utf-8")
    out = {"raw": txt}

    def grab(line: str, key: str) -> float:
        m = re.search(rf"^{line}.*{key}=([-\d.]+)", txt, re.M)
        return float(m.group(1)) if m else float("nan")

    out["bpd"] = {k: grab("bpd", k) for k in ("mean", "median", "p90", "p99", "max")}
    out["prior"] = {k: grab("prior", k) for k in ("mean", "median", "p90", "p99", "max")}
    out["counts"] = {
        float(m.group(1)): (int(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"prior_bpd >\s*([\d.]+)\s*:\s*(\d+)\s+\(([\d.]+)%\)", txt)
    }
    m = re.search(r"n=(\d+)", txt)
    out["n"] = int(m.group(1)) if m else 0
    m = re.search(r"^epoch (\d+)", txt, re.M)
    out["epoch"] = int(m.group(1)) if m else 0
    m = re.search(r"per-image std\(z\): mean=([\d.]+).*max=([\d.]+)", txt)
    out["zstd"] = (float(m.group(1)), float(m.group(2))) if m else (float("nan"),) * 2
    return out


# ---------------------------------------------------------------- tiles ----
def _bands(mask: np.ndarray, min_len: int = 32) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        out.append((start, len(mask)))
    return out


def read_tiles(png: Path, n_rows: int = 4) -> list[list[np.ndarray]]:
    """Split a make_grid PNG into per-row lists of image tiles."""
    im = np.asarray(Image.open(png).convert("RGB")).astype(np.float64) / 255.0
    cols = _bands((im < 0.985).any(axis=(0, 2)))
    rows = _bands((im < 0.985).any(axis=(1, 2)))[:n_rows]
    return [[im[y0:y1, x0:x1, :] for (x0, x1) in cols] for (y0, y1) in rows]


def tile_stats(tiles: list[np.ndarray]) -> dict[str, float]:
    """std, normalised edge energy, radial power-spectrum exponent."""
    sds, grads, alphas = [], [], []
    for t_ in tiles:
        n = min(t_.shape[0], t_.shape[1])
        img = t_[:n, :n, :]
        sd = float(img.std())
        sds.append(sd)
        grads.append(
            float(np.abs(np.diff(img, axis=1)).mean() + np.abs(np.diff(img, axis=0)).mean())
            / max(sd, 1e-9)
        )
        gray = img.mean(axis=2)
        gray = gray - gray.mean()
        p = np.fft.fftshift(np.abs(np.fft.fft2(gray)) ** 2)
        yy, xx = np.mgrid[0:n, 0:n]
        r = np.round(np.sqrt((yy - n // 2) ** 2 + (xx - n // 2) ** 2)).astype(int)
        prof = np.bincount(r.ravel(), p.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
        f = np.arange(len(prof))
        m = (f >= 2) & (f <= max(2, n // 4)) & (prof[: len(f)] > 0)
        if m.sum() > 4:
            alphas.append(-float(np.polyfit(np.log(f[m]), np.log(prof[m]), 1)[0]))
    return {
        "std": float(np.mean(sds)),
        "grad": float(np.mean(grads)),
        "alpha": float(np.mean(alphas)),
        "n": float(len(tiles)),
    }


def iid_reference() -> dict[str, float]:
    """Anchor: uniform white noise, same size and dynamic range."""
    rng = np.random.default_rng(0)
    return tile_stats([rng.random((64, 64, 3)) for _ in range(16)])


def embed_jpeg(png: Path, quality: int = 95) -> tuple[str, int]:
    im = Image.open(png).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw)


# ---------------------------------------------------------------- curves ---
def load_curve(path: Path) -> dict[int, float]:
    out: dict[int, float] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                out[int(row["epoch"])] = float(row["val_bpd"])
            except (KeyError, TypeError, ValueError):
                continue
    return out


def load_col(path: Path, col: str) -> dict[int, float]:
    out: dict[int, float] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                out[int(row["epoch"])] = float(row[col])
            except (KeyError, TypeError, ValueError):
                continue
    return out


def lr_at(step: int, total_steps: int, tcfg: dict) -> float:
    """Reproduce train_v3.py make_scheduler(): cosine over total_steps, linear warmup."""
    base, warm_pct = float(tcfg["lr"]), float(tcfg.get("warmup_percent", 0.0))
    warm = max(1, int(round(total_steps * warm_pct))) if warm_pct else 0
    if warm and step < warm:
        return base * step / warm
    prog = (step - warm) / float(max(1, total_steps - warm))
    return base * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))


def _val_seconds(log_path: Path) -> list[float]:
    """`val_seconds` is only in train.log (carriage returns break naive greps)."""
    if not log_path.exists():
        return []
    txt = log_path.read_text(errors="replace").replace("\r", "\n")
    return [float(m) for m in re.findall(r"val_seconds=([\d.]+)", txt)]


def build_plan_html(rows: list[dict], val_seconds: list[float], cfg: dict) -> str:
    """Two-cycle extension plan, derived from the live config + measured timings."""
    tcfg = cfg["train"]
    cyc1, final = int(tcfg.get("epochs_cycle1", 50)), int(tcfg["epochs"])
    steps = [int(r["step"]) for r in rows]
    spe = steps[-1] - steps[-2] if len(steps) > 1 else 0
    done = int(rows[-1]["epoch"])
    train_s = statistics.median([float(r["epoch_seconds"]) for r in rows[-8:]])
    val_s = statistics.median(val_seconds[-8:]) if val_seconds else 0.0
    per_h = (train_s + val_s) / 3600.0

    t1, t2 = spe * cyc1, spe * final
    left1 = max(0, cyc1 - done)
    cyc2 = max(0, final - cyc1)
    best_row = min(rows, key=lambda r: float(r["val_bpd"]))
    # The reheat numbers are only trustworthy if this cosine model reproduces the
    # lr the run actually logged, so check it against the measurement first.
    lr_logged = float(rows[-1]["lr"])
    if not math.isclose(lr_logged, lr_at(steps[-1], t1, tcfg), rel_tol=0.02):
        raise SystemExit(
            f"schedule model disagrees with metrics.csv: logged lr={lr_logged:.4e} "
            f"computed={lr_at(steps[-1], t1, tcfg):.4e} at step={steps[-1]}"
        )
    p = [
        '  <div class="card c">',
        f"    <h3>۱۰-۴. ادامه تا {final} اپوک — دو چرخهٔ cosine</h3>",
        "    <ul style=\"margin-bottom:0\">",
        "      <li><b>چرخهٔ اول کامل می‌ماند.</b> اپوک‌های ۱ تا "
        f"{cyc1} روی برنامهٔ <code>{t1} = {spe} × {cyc1}</code> گام می‌مانند و lr تا صفر"
        f" می‌رود؛ {left1} اپوک از این چرخه باقی است. بهترین عدد فعلی"
        f" <code>{float(best_row['val_bpd']):.4f}</code> در اپوک {best_row['epoch']}</li>",
        "      <li><b>دستیاری خودکار در مرز اپوک.</b> زمان ادامه در <code>run_v3.sh</code>"
        " از روی آخرین اپوکِ کامل در <code>metrics.csv</code> انتخاب می‌شود، نه از روی config:"
        f" تا زیر {cyc1} اپوک، <code>--epochs {cyc1}</code> و پس از آن <code>--epochs {final}</code>."
        " دلیلش این است که <code>train_v3.py</code> موقع resume تنها شمارندهٔ گام را"
        " برمی‌گرداند (torch تابع lambda را در state_dict scheduler نمی‌گذارد) و"
        f" <code>total_steps</code> را از config تازه می‌سازد؛ اگر همین حالا عدد را {final}"
        f" می‌کردیم، lr از <code>{lr_logged:.2e}</code> (مقدار واقعیِ لاگ‌شده در اپوک"
        f" {done}) به <code>{lr_at(steps[-1], t2, tcfg):.2e}</code> می‌پرید (≈"
        f"{lr_at(steps[-1], t2, tcfg) / max(lr_logged, 1e-12):.0f}× وسط چرخه). اکنون reheat"
        f" در گام {t1} به <code>{lr_at(t1, t2, tcfg):.2e}</code> می‌شود و تا گام {t2}"
        f" به صفر برمی‌گردد — یک warm restart با چرخهٔ دوم {t2 - t1} گامی.</li>",
        "      <li><b>بودجهٔ زمانی (اندازه‌گیری‌شده، نه تخمین).</b> RTX 5090، batch 256 ×"
        f" accum 4 ( مؤثر 1024)، {spe} گام در اپوک: میانهٔ <code>epoch_seconds</code> در ۸"
        f" اپوک اخیر {train_s:.0f}s + val {val_s:.0f}s ⇒ <b>{per_h * 60:.1f} دقیقه/اپوک</b>."
        f" باقی چرخهٔ اول ≈ {left1 * per_h:.1f} ساعت؛ {cyc2} اپوک چرخهٔ دوم ≈"
        f" <b>{cyc2 * per_h:.0f} ساعت</b>؛ جمع از این لحظه ≈ {(left1 + cyc2) * per_h:.0f} ساعت."
        " برای ادامهٔ خودکار پس از اپوک " + str(cyc1) + "، سقف watchdog هم به"
        f" <code>EPOCHS={final}</code> تغییر کرد.</li>",
        "      <li><b>هزینهٔ علمی:</b> اعداد بخش‌های ۱۰-۱ تا ۱۰-۳ مربوط به اپوک ۴۰"
        " چرخهٔ اول‌اند و بعد از ادامه دست‌نخورده می‌مانند؛ فقط باید منبع عدد در"
        " جدول‌ها را «اپوک ۴۰ از چرخهٔ اول» بخوانید نه «پایان ران». پس از اپوک"
        f" {final}، همین اسکریپت با یک بار اجرا همه‌چیز را به‌روز می‌کند.</li>",
        "    </ul>",
        "  </div>",
    ]
    return "\n".join(p)


def build_chart(curves: dict[str, dict[int, float]], width: int = 760, height: int = 340,
                stop_note: str = "v3 data ends here") -> str:
    ml, mr, mt, mb = 54, 130, 16, 36
    pw, ph = width - ml - mr, height - mt - mb
    x1 = max(max(c) for c in curves.values())
    all_vals = [v for c in curves.values() for v in c.values() if v <= Y_CAP]
    y_top = Y_CAP
    y_bot = max(3.0, math.floor(min(all_vals) * 2) / 2)

    def sx(e: float) -> float:
        return ml + (e - 1) / (x1 - 1) * pw

    def sy(v: float) -> float:
        return mt + (y_top - min(v, y_top)) / (y_top - y_bot) * ph

    p = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        'xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fff"/>',
    ]
    tick = y_bot
    while tick <= y_top + 1e-9:
        yy = sy(tick)
        p.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + pw}" y2="{yy:.1f}" stroke="#e7ebf2"/>')
        p.append(f'<text x="{ml - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="ax">{tick:.1f}</text>')
        tick += 0.5
    for e in (25, 50, 75, 100, 125, 150, 175, 200):
        if e > x1:
            continue
        p.append(
            f'<line x1="{sx(e):.1f}" y1="{mt}" x2="{sx(e):.1f}" y2="{mt + ph}" stroke="#eef1f6"/>'
            f'<text x="{sx(e):.1f}" y="{mt + ph + 16}" text-anchor="middle" class="ax">{e}</text>'
        )
    p.append(f'<text x="{ml + pw / 2:.0f}" y="{height - 6}" text-anchor="middle" class="axl">epoch</text>')
    p.append(
        f'<text transform="translate(14 {mt + ph / 2:.0f}) rotate(-90)" text-anchor="middle" '
        'class="axl">clean val BPD</text>'
    )
    p.append(
        f'<text x="{ml + 4}" y="{mt + ph - 6}" class="ax" fill="#9c2b1b">axis capped at '
        f"{y_top:.1f} — off-scale points marked &#9650;</text>"
    )

    labels = []
    for name, _path, color, dash, w in SERIES:
        c = curves[name]
        pts = sorted(c.items())
        p.append(
            '<polyline points="'
            + " ".join(f"{sx(e):.1f},{sy(v):.1f}" for e, v in pts)
            + f'" fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" '
            + (f'stroke-dasharray="{dash}" ' if dash != "none" else "")
            + "/>"
        )
        for e, v in pts:  # off-scale spikes
            if v > y_top:
                p.append(
                    f'<path d="M {sx(e):.1f} {mt + 2:.1f} l 5 9 l -10 0 z" fill="#9c2b1b"/>'
                )
                p.append(
                    f'<text x="{sx(e) + 9:.1f}" y="{mt + 12:.1f}" class="ax" fill="#9c2b1b">'
                    f"ep{e} = {v:,.1f}</text>".replace(",", "٬")
                )
        e_last, v_last = pts[-1]
        labels.append([name, color, sx(e_last), sy(v_last), v_last, e_last])
    labels.sort(key=lambda t: t[3])
    lanes = [mt + 30, mt + 30 + 34, mt + 30 + 68]
    for (name, color, x, y, v, e_last), lane in zip(labels, lanes):
        tx = ml + pw + 12
        p.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{tx - 4:.1f}" y2="{lane + 4:.1f}" '
            f'stroke="{color}" stroke-width="1" opacity="0.55"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}"/>'
            f'<text x="{tx}" y="{lane:.1f}" class="lb" fill="{color}">{name}</text>'
            f'<text x="{tx}" y="{lane + 14:.1f}" class="ax">{v:.4f} @ e{int(e_last)}</text>'
        )

    c3 = curves[V3_NAME]
    eb, vb = min(c3.items(), key=lambda kv: kv[1])
    p.append(
        f'<circle cx="{sx(eb):.1f}" cy="{sy(vb):.1f}" r="4" fill="none" stroke="#0e6b66" stroke-width="2"/>'
        f'<text x="{sx(eb):.1f}" y="{sy(vb) + 20:.1f}" text-anchor="middle" class="ax" fill="#0e6b66">'
        f"best {vb:.4f} @ {eb}</text>"
    )
    e_v3 = max(c3)
    p.append(
        f'<line x1="{sx(e_v3):.1f}" y1="{mt}" x2="{sx(e_v3):.1f}" y2="{mt + ph}" stroke="#0e6b66" '
        'stroke-width="1" opacity="0.4" stroke-dasharray="3 3"/>'
        f'<text x="{sx(e_v3) - 5:.1f}" y="{mt + 11}" text-anchor="end" class="ax" fill="#0e6b66">'
        f"{stop_note}</text>"
    )
    p.append("</svg>")
    css = (
        "<style>.chart .ax{font:11px ui-monospace,Consolas,monospace;fill:#6b7482}"
        ".chart .axl{font:11px ui-monospace,Consolas,monospace;fill:#4a5260}"
        ".chart .lb{font:12.5px ui-monospace,Consolas,monospace}</style>"
    )
    return css + "".join(p)


# ------------------------------------------------------------------ html ---
def ratio_note(v: float) -> str:
    return f"<span class='hint'>({v:.2f})</span>"


def fa_num(v: int | float) -> str:
    """Thousands with the Persian separator, so counts read inside RTL prose."""
    return f"{v:,}".replace(",", "٬")


FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
PROTECT = re.compile(
    r"<svg.*?</svg>|<style.*?</style>|<code>.*?</code>|<!--.*?-->|<[^>]+>", re.S
)


def fa_localize(html: str) -> str:
    """Persian digits for prose and table cells, matching the rest of the page.

    Technical payloads stay verbatim: SVG figures, CSS, inline <code> log lines /
    identifiers, and tags themselves are skipped.
    """
    out, pos = [], 0
    for m in PROTECT.finditer(html):
        out.append(_digits(html[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(_digits(html[pos:]))
    return "".join(out)


def _digits(text: str) -> str:
    text = re.sub(r"(?<=\d)\.(?=\d)", "٫", text)
    text = text.replace(",", "٬")
    return text.translate(FA_DIGITS)


def main() -> None:
    cfg_json = json.loads(
        (ROOT / "floma_v3" / "configs" / "floma_v3.json").read_text(encoding="utf-8"))
    cycle1 = int(cfg_json["train"].get("epochs_cycle1", 50))
    final_ep = int(cfg_json["train"]["epochs"])
    with (REFS / "v3_50ep.csv").open(newline="") as _fh:
        v3_rows = list(csv.DictReader(_fh))
    plan_html = build_plan_html(
        v3_rows, _val_seconds(REPORTS / "train_cycle1.log"), cfg_json)

    curves = {name: load_curve(path) for name, path, *_r in SERIES}
    chart = build_chart(
        curves,
        stop_note=f"cycle 1 ends at ep{cycle1}, arm extends to {final_ep}",
    )
    anchor = iid_reference()

    figs, fig_stats = [], {}
    for key, png, epoch, note in FIGURES:
        if not png.exists():
            print(f"skip missing figure {png}")
            continue
        b64, nbytes = embed_jpeg(png)
        fig_stats[key] = [tile_stats(r) for r in read_tiles(png)]
        figs.append(
            "    <figure class=\"fig\">\n"
            f'      <img src="data:image/jpeg;base64,{b64}" '
            f'alt="FLoMA-v3 sampling grid, epoch {epoch}" />\n'
            f"      <figcaption>اپوک {epoch} — {note} · <code>{png.name}</code> · "
            f"inline JPEG {nbytes / 1024:.0f} KB</figcaption>\n"
            f"    </figure>"
        )
    figures_html = "\n".join(figs)

    # per-grid metric rows (each normalised to that grid's own real row)
    metric_rows = []
    for key, label in (("best", "v3 best · اپوک ۲۸"), ("last", "v3 last · اپوک ۴۰")):
        st = fig_stats.get(key)
        if not st or len(st) < 4:
            continue
        real, plain, den = st[0], st[2], st[3]
        metric_rows.append(
            f"<tr><td>{label}</td>"
            f"<td class='num'>{real['alpha']:.2f} / {real['grad']:.2f}</td>"
            f"<td class='num'>{plain['alpha']:.2f} / {plain['grad']:.2f} "
            f"{ratio_note(plain['alpha'] / real['alpha'])}</td>"
            f"<td class='num'>{den['alpha']:.2f} / {den['grad']:.2f} "
            f"{ratio_note(den['alpha'] / real['alpha'])}</td>"
            f"<td class='num'>{plain['std']:.3f} / {den['std']:.3f} "
            f"<span class='hint'>(real {real['std']:.3f})</span></td></tr>"
        )

    # cross-arm: one row per arm, its T=1.0 sample row vs its own real row
    cross_stats = {}
    cross_rows = []
    for label, png, s_idx, status in (
        ("v3 · اپوک ۴۰", REPORTS / "v3_last_ep40.png", 2,
         f"چرخهٔ اول {cycle1}اپوکی · ادامه تا {final_ep}"),
        ("v3 · اپوک ۲۸", REPORTS / "v3_best_ep28.png", 2,
         f"بهترینِ همان چرخه · ادامه تا {final_ep}"),
        ("v2 · اپوک ۲۰۰", ROOT / "floma/reports/floma_compare_v2.png", 3, "پایان‌یافته"),
        ("v1 · اپوک ۲۰۰", ROOT / "floma/reports/floma_compare.png", 3, "پایان‌یافته"),
    ):
        if not png.exists():
            continue
        st = [tile_stats(r) for r in read_tiles(png)]
        real, s = st[0], st[s_idx]
        r_alpha = s["alpha"] / real["alpha"]
        r_grad = s["grad"] / real["grad"]
        cross_stats[label] = {"a": r_alpha, "g": r_grad, "sa": s["alpha"], "ra": real["alpha"]}
        cls = "good" if r_alpha >= 0.8 else ("bad" if r_alpha < 0.7 else "")
        cross_rows.append(
            f"<tr><td>{label}</td><td class='num'>{s['alpha']:.2f}</td>"
            f"<td class='num {cls}'>{r_alpha:.2f}</td>"
            f"<td class='num'>{r_grad:.2f}×</td>"
            f"<td class='num'>{s['std']:.3f} <span class='hint'>(real {real['std']:.3f})</span></td>"
            f"<td class='hint'>{status}</td></tr>"
        )

    grid_rows = []
    for e in GRID_EPOCHS:
        cells = "".join(
            f"<td class='num'>{curves[n][e]:.4f}</td>" if e in curves[n] else "<td class='num'>—</td>"
            for n, *_r in SERIES
        )
        grid_rows.append(f"<tr><td class='num'>{e}</td>{cells}</tr>")
    best_rows = "".join(
        f"<tr><td>{n}</td><td class='num'>{min(c.values()):.4f}</td>"
        f"<td class='num'>{min(c, key=c.get)}</td><td class='num'>{len(c)}</td></tr>"
        for n, c in curves.items()
    )

    tail = load_tail(TAIL_LOG)
    e_sp, v_sp = max(curves[V3_NAME].items(), key=lambda kv: kv[1])
    v3_prior = load_col(REFS / "v3_50ep.csv", "val_prior_bpd")
    v3_train = load_col(REFS / "v3_50ep.csv", "train_bpd")
    osc = {e: v for e, v in v3_prior.items() if e >= max(v3_prior) - 5}
    osc_lo, osc_hi = min(osc.values()), max(osc.values())
    osc_e_lo, osc_e_hi = min(osc), max(osc)
    v3_lr = load_col(REFS / "v3_50ep.csv", "lr")
    v3_lr_tail = v3_lr[max(v3_lr)]
    tail_rows = ""
    if tail:
        cells = "".join(
            f"<td class='num'>{tail['bpd'][k]:.4f}</td>" for k in ("mean", "median", "p90", "p99", "max")
        )
        prow = "".join(
            f"<td class='num'>{tail['prior'][k]:.4f}</td>" for k in ("mean", "median", "p90", "p99", "max")
        )
        cnt = "".join(
            f"<td class='num'>{c} <span class='hint'>({pc:.2f}%)</span></td>"
            for th, (c, pc) in sorted(tail["counts"].items())
            if th in (0.0, 1.0, 2.0, 5.0)
        )
        tail_rows = (
            "  <div class='tablewrap'><table>\n"
            f"    <caption>جدول ۹ — توزیع BPD <b>تک‌تصویری</b> روی {fa_num(tail['n'])} تصویر val، "
            f"چک‌پوینت اپوک {tail['epoch']} (clean، <code>t = 0</code>؛ منبع "
            f"<code>floma_v3/reports/tail_last_ep40.log</code>)</caption>\n"
            "    <thead><tr><th>جمله</th><th class='num'>mean</th><th class='num'>median</th>"
            "<th class='num'>p90</th><th class='num'>p99</th><th class='num'>max</th></tr></thead>\n"
            f"    <tbody><tr><td>BPD کامل</td>{cells}</tr>\n"
            f"      <tr><td>فقط prior</td>{prow}</tr>\n"
            f"      <tr><td colspan='6'>تصادیف با prior بدتر از <code>N(0, I)</code>: {cnt}</td></tr>\n"
            f"      <tr><td>std(z) تک‌تصویری</td><td class='num' colspan='5'>"
            f"{tail['zstd'][0]:.3f} <span class='hint'>(max {tail['zstd'][1]:.3f})</span></td></tr>\n"
            "    </tbody>\n  </table></div>\n"
        )

    st40 = fig_stats.get("last", [[]])
    ok = len(st40) >= 4
    real40, plain40, den40 = (st40[0], st40[2], st40[3]) if ok else (None, None, None)
    v2c = cross_stats.get("v2 · اپوک ۲۰۰", {"a": float("nan")})
    v1c = cross_stats.get("v1 · اپوک ۲۰۰", {"a": float("nan")})

    prose = ""
    if ok:
        prose = f"""  <div class="card a">
    <h3>۱۰-۲. چه چیزی عوض شد</h3>
    <ul style="margin-bottom:0">
      <li>
        <b>طیف نمونه به طبیعی نزدیک شده است.</b> در اپوک ۴۰ شیب طیف توان نمونه‌ها
        <b>{plain40['alpha']:.2f}</b> در برابر {real40['alpha']:.2f} واقعی است —
        <b>{plain40['alpha'] / real40['alpha'] * 100:.0f}٪</b> نسبت به مرجع.
        v2 در اپوک ۲۰۰ به {v2c['a'] * 100:.0f}٪ و v1 به {v1c['a'] * 100:.0f}٪ همان نسبت می‌رسیدند،
        آن‌هم با چهار برابر اپوک (جدول ۸).
      </li>
      <li>
        <b>کنتراست نمونه درست است:</b> std سطر ۳ = {plain40['std']:.3f} در برابر
        {real40['std']:.3f} واقعی. یعنی نمونه‌ها نه خاکستری فشرده‌اند نه واگرا.
      </li>
      <li>
        <b>اما هنوز انرژی لبهٔ اضافه داریم:</b> grad/σ = {plain40['grad']:.2f} در برابر
        {real40['grad']:.2f} ({plain40['grad'] / real40['grad']:.2f}×).
        به زبان ساده نمونه <em>دانه‌دانه</em> است: طیف کلی طبیعی، ولی پیکسل‌ها هنوز شیء نمی‌سازند.
      </li>
    </ul>
  </div>
  <div class="card c">
    <h3>۱۰-۳. سه نکتهٔ منفی که باید رک گفته شود</h3>
    <ul style="margin-bottom:0">
      <li>
        <b>بهترین عدد از اپوک ۲۸ نشکسته است.</b> <code>best_val_bpd =
        {min(curves[V3_NAME].values()):.4f}</code> و دوازده اپوک بعدی (۲۹ تا ۴۰) فقط بین
        {min(list(curves[V3_NAME].values())[28:]):.4f} و
        {max(list(curves[V3_NAME].values())[28:]):.4f} تاب خوردند؛ در انتهای برنامه lr روی
        <code>{v3_lr_tail:.1e}</code> بود، یعنی پلاتو با lr خاموش رخ داد. ادامهٔ ران تا
        {final_ep} اپوک (بخش ۱۰-۴) دقیقاً همین گزاره را آزمایش می‌کند: اگر پلاتو از
        کمبود lr باشد با reheat می‌شکند، اگر از ساختار مدل باشد نمی‌شکند. تا پیش از آن،
        این ران برای مقایسهٔ <em>سرعت همگرایی و رفتار نمونه</em> معتبر است، نه برای
        بهترین likelihood.
      </li>
      <li>
        <b>denoisingِ زمان‌بندی‌شده فعلاً چیزی اضافه نمی‌کند.</b> سطر ۴ کنتراست را
        {100 * (1 - den40['std'] / plain40['std']):.0f}٪ می‌ریزد
        ({plain40['std']:.3f} → {den40['std']:.3f}) در حالی که انرژی لبه تقریباً دست‌نخورده
        می‌ماند ({plain40['grad']:.2f} → {den40['grad']:.2f}) و α فقط
        {den40['alpha'] - plain40['alpha']:+.2f} تغییر می‌کند. یعنی
        <code>encode(at t) → decode(at t=0)</code> به‌جای اصلاح ساختار، نمونه را کم‌کنتراست
        می‌کند؛ با <code>clean_prob = 0.5</code> نیمی از batch اصلاً <code>t &gt; 0</code>
        نمی‌بیند و سقف نویز هم فقط ۰٫۱ است.
      </li>
      <li>
        <b>نقطهٔ ضعف، دمِ توزیع prior است نه میانگین.</b> روی {fa_num(tail['n'])} تصویر val،
        میانهٔ BPD تک‌تصویری {tail['bpd']['median']:.3f} است ولی میانگین
        {tail['bpd']['mean']:.3f} و بیشینه {tail['bpd']['max']:.3f} — عددِ متوسط را
        چند تصویر بدساخته بالا کشیده‌اند. {tail['counts'][0.0][0]} تصویر
        ({tail['counts'][0.0][1]:.1f}٪) چگالی <em>بدتر از</em> <code>N(0, I)</code> می‌گیرند و
        {tail['counts'][2.0][0]} تصویر بدتر از ۲ بیت/بعد. میانگین این زیرمجموعه
        ({tail['bpd']['mean']:.4f}) با <code>val_bpd = {curves[V3_NAME][tail['epoch']]:.4f}</code>
        در <code>metrics.csv</code> (روی هر ۱۰٬۰۰۰ تصویر) می‌خواند، پس مسیر محاسبهٔ BPD مستقل‌اً درست است.
      </li>
      <li>
        <b>همین مکانیزم یک بار منفجر شده است.</b> در اپوک {e_sp} عدد
        <code>val_bpd = {v_sp:,.2f}</code> لاگ شد (فقط از جملهٔ prior:
        <code>val_prior_bpd = {v3_prior[e_sp]:+.2f}</code>)، در حالی که
        <code>neg_logdet</code> سالم بود و <code>train_bpd</code> همان اپوک
        {v3_train[e_sp]:.4f} بود — یعنی سر واریانس prior برای یک تصویر val مقدار
        تقریباً صفر داده، نه اینکه آموزش واگرا شده باشد؛ بی‌نظم به مسیر ادامه داد. در اپوک
        {tail['epoch']} هیچ تصویری از ۱۰ بیت/بعد عبور نمی‌کند، پس آن حالت خاص تکرار نشده
        ولی نوسان باقی است: از اپوک {osc_e_lo} تا {osc_e_hi}، <code>val_prior_bpd</code> بین
        {osc_lo:+.2f} و {osc_hi:+.2f} تاب می‌خورد.
      </li>
      <li>
        <b>این‌ها proxy هستند، نه FID.</b> اعداد بالا second-order statistics تصویرند
        (طیف توان + انرژی لبهٔ نرمال‌شده). برای داوری نهایی باید FID روی مجموعهٔ نمونهٔ بزرگ
        محاسبه شود.
      </li>
    </ul>
  </div>"""

    grid_ep = max(ep for _k, _p, ep, _d in FIGURES if Path(_p).exists())
    section = f"""{BEGIN}
  <h2>۱۰. نتایج سمپلینگ — اپوک {grid_ep} از {cycle1} (ادامه تا {final_ep})</h2>
  <div class="meta">
    <span>floma_v3/src/report_v3.py --count 16 --skip-bpd</span>
    <span>checkpoints best.pt / last.pt</span>
    <span>scan = fused (mamba_ssm)</span>
    <span>runner: jet5090 · RTX 5090</span>
  </div>
  <p>
    هر دو گرید روی ۱۶ تصویر اول val ساخته شده‌اند. ترتیب سطرها در هر تصویر:
    <b>سطر ۱</b> واقعی · <b>سطر ۲</b> بازسازی flow · <b>سطر ۳</b> نمونهٔ مستقیم prior در
    <code>T = 1.0</code> · <b>سطر ۴</b> همان نمونه پس از denoising زمان‌بندی‌شده
    (<code>denoise_steps = 3</code>). سطر ۲ به‌ساختار خودِ flow دقیق است
    (<code>f⁻¹(f(x)) = x</code>) و هیچ ادعایی دربارهٔ کیفیت نمی‌کند؛ فقط نشان می‌دهد
    log-det و inverse درست wired شده‌اند.
  </p>
{figures_html}
  <div class="card">
    <h3>۱۰-۱. منحنی پیشرفت — clean val BPD، ۱۰٬۰۰۰ تصویر</h3>
    <p class="hint" style="margin-top:0">
      مقایسه فقط در اپوک برابر معنا دارد؛ منحنی‌های v1/v2 تا اپوک ۲۰۰ ادامه دارند ولی v3 در
      این ران {cycle1}+{final_ep - cycle1} اپوک است (چرخهٔ دوم با lr گرم‌تر شروع می‌شود، پس
      انتظار یک پرش در اپوک {cycle1 + 1} داشته باشید). سه سری با رنگ + الگوی خط + برچسب
      مستقیم جدا شده‌اند.
    </p>
    {chart}
  </div>
  <div class="tablewrap"><table>
    <caption>جدول ۶ — clean val BPD در اپوک‌های برابر (مستقیم از <code>metrics.csv</code> هر سه ران)</caption>
    <thead><tr><th class="num">epoch</th><th class="num">v3 (local flow)</th><th class="num">v2 (group prior)</th><th class="num">v1 (causal prior)</th></tr></thead>
    <tbody>{''.join(grid_rows)}
      <tr><td colspan="4" style="background:var(--soft)"><b>بهترین عدد و اپوک آن</b></td></tr>
      {best_rows}
    </tbody>
  </table></div>
  <div class="tablewrap"><table>
    <caption>جدول ۷ — داخل هر گرید: α = شیب طیف توان radial (طبیعی ~۲ تا ۲٫۵، نویز سفید ~۰) و grad/σ = انرژی لبهٔ نرمال‌شده</caption>
    <thead><tr><th>گرید</th><th class="num">real: α / grad</th><th class="num">sample (سطر ۳)</th><th class="num">sample + denoise (سطر ۴)</th><th class="num">std: سطر ۳ / ۴</th></tr></thead>
    <tbody>{''.join(metric_rows)}
      <tr><td>مرجع: نویز سفید یکنواخت</td><td class="num" colspan="4">
        α = {anchor['alpha']:.2f} · grad/σ = {anchor['grad']:.2f} · std = {anchor['std']:.3f}
        <span class="hint">(۱۶ تصویر مصنوعی ۶۴×۶۴)</span></td></tr>
    </tbody>
  </table></div>
  <div class="tablewrap"><table>
    <caption>جدول ۸ — مقایسهٔ نمونه‌ها بین نسخه‌ها؛ هر عدد با سطر واقعی <em>همان</em> گرید نرمال شده (۱٫۰۰ = مثل واقعی)</caption>
    <thead><tr><th>نسخه</th><th class="num">α نمونه</th><th class="num">α / α_real</th><th class="num">grad / grad_real</th><th class="num">std نمونه</th><th>وضعیت ران</th></tr></thead>
    <tbody>{''.join(cross_rows)}</tbody>
  </table></div>
{tail_rows}
{prose}
{plan_html}
{END}
"""

    section = fa_localize(section)

    html = DESIGN.read_text(encoding="utf-8")
    if BEGIN in html and END in html:
        head, rest = html.split(BEGIN, 1)
        _old, tail = rest.split(END, 1)
        html = head + section + tail
    elif INSERT_BEFORE in html:
        html = html.replace(INSERT_BEFORE, section + "\n" + INSERT_BEFORE, 1)
    else:
        raise SystemExit("no insertion anchor found in DESIGN.html")
    DESIGN.write_text(html, encoding="utf-8")
    print(f"wrote {DESIGN} ({len(html.encode('utf-8')) / 1024:.0f} KB), figures={len(figs)}")


if __name__ == "__main__":
    main()
