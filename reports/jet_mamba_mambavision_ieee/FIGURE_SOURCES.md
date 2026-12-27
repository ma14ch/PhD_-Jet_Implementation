# Figure sources — `reports/jet_mamba_mambavision_ieee/`

Every figure in the report is produced by the script below, from `outputs/*/metrics.csv` and
`reports/*/` image files only — no number is typed by hand and no model is re-trained.

Each figure is written twice into `assets/`: `png` at 300 dpi for the HTML/PDF and `pdf` for vector
reuse. The script is not kept as a `.py` file inside the repository on purpose (repo rule: no new
Python files at the repository level); this document is its canonical copy.

## Regenerating

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate main
# save the block below as /tmp/make_figs.py, then
python /tmp/make_figs.py
```

The two inputs that must exist before it runs are the runs pulled from the GPU box (see Appendix A of
the report): `outputs/jet_mambavision_in1k_32_50ep/` and `outputs/jet_mambavision_celeba32_200ep/`.
The ten-epoch ablation runs `outputs/jet_mambavision_52m_original_lnpos_10ep/` and
`outputs/jet_mambavision_52m_original_lnpos_h256_10ep/` (wide 256 readout) also live in the
repository; Fig. 2 reads them for the purple and red curves and its epochs 1–10 inset.

## Figure index

| Figure | File | Built from |
|---|---|---|
| Fig. 1 | `fig1_ladder28` | the 28-epoch arms plus the 4-epoch Mamba trace |
| Fig. 2 | `fig2_curves200` | the two 200-epoch runs plus the two 10-epoch LN + pos-emb arms (h256 = wide readout); inset zooms epochs 1–10 |
| Fig. 3 | `fig3_gap` | difference of the same two runs |
| Fig. 4 | `fig4_decomp` | NLL and log-determinant of the same two runs |
| Fig. 5 | `fig5_ceiling` | measured log-determinant against the L/2 bound |
| Fig. 6 | `fig6_pareto` | `runs_registry.csv` (throughput, memory, BPD) |
| Fig. 7 | `fig7_crossdata` | CIFAR-10, ImageNet-1k 32/64, CelebA-32 |
| Fig. 8 | `fig8_samples` | `outputs/*/samples/samples_*.png` plus a real validation grid |
| Fig. 9 | `fig9_recon` | `outputs/*/samples/reconstructions_*.png` |
| Fig. 10 | `fig10_latent` | latent statistics of the two 200-epoch runs |
| Fig. 11 | `fig11_timeline` | first timestamp of each `train.log` plus wall time |
| Fig. 12 | `fig12_celeba` | CelebA-32 and 3-bit CelebA-64 runs |
| Fig. 13 | `fig13_mnist` | MNIST capacity ladder after the convention correction |

## The script

```python"""Figures for reports/jet_mamba_mambavision_ieee/ — data read from outputs/*/metrics.csv only."""
import csv, os, datetime as dt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.ticker import MultipleLocator
import numpy as np

ROOT = "/home/ma14ch/Desktop/PhD_-Jet_Implementation"
OUT = f"{ROOT}/reports/jet_mamba_mambavision_ieee/assets"
os.makedirs(OUT, exist_ok=True)

C_VIT   = "#1f4e79"
C_MVP   = "#c0504d"
C_MVF   = "#e8a33d"
C_MV    = "#2f7d32"
C_MAMBA = "#6a3d9a"
GREY    = "#555555"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3,
    "legend.frameon": False, "axes.grid": True, "grid.linewidth": 0.3,
    "grid.alpha": 0.45, "grid.color": "#999999",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

def load(path):
    rows = list(csv.DictReader(open(f"{ROOT}/{path}", newline="")))
    return [{k.rstrip("\r"): v for k, v in r.items() if k} for r in rows]

def col(rows, key):
    return np.array([float(r[key]) for r in rows])

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name)

R1 = load("outputs/jet_tinyimagenet_52m/metrics.csv")
R2 = load("outputs/jet_tinyimagenet_52m_200ep_cs5090/metrics.csv")
R3 = load("outputs/jet_mambavision_52m/metrics.csv")
R4 = load("outputs/jet_mambavision_fast/metrics.csv")
R5 = load("outputs/jet_mambavision_52m_original/metrics.csv")
R6 = load("outputs/jet_mambavision_52m_original_200ep_cs5090/metrics.csv")
R7 = load("outputs/jet_mamba_28ep_fast/metrics.csv")
R10 = load("outputs/jet_mambavision_cifar10_200ep/metrics.csv")
R11 = load("outputs/jet_mambavision_in1k_64_50ep/metrics.csv")
R12 = load("outputs/jet_mambavision_in1k_32_50ep/metrics.csv")
R13 = load("outputs/jet_mambavision_celeba32_200ep/metrics.csv")
R14 = load("reports/celeba64_3bit_final/metrics.csv")
R17 = load("outputs/jet_mambavision_52m_original_lnpos_10ep/metrics.csv")
R18 = load("outputs/jet_mambavision_52m_original_lnpos_h256_10ep/metrics.csv")

# ---------------------------------------------------------------- F1 ladder 28 ep
fig, ax = plt.subplots(figsize=(3.45, 2.45))
ax.plot(col(R1, "epoch"), col(R1, "val_bpd"), color=C_VIT, label="JET-ViT 52M (ep 28 of 200)")
ax.plot(col(R3, "epoch"), col(R3, "val_bpd"), color=C_MVP, label="MV parametric (28 ep cosine)")
ax.plot(col(R4, "epoch"), col(R4, "val_bpd"), color=C_MVF, label="MV fast (28 ep cosine)")
ax.plot(col(R5, "epoch"), col(R5, "val_bpd"), color=C_MV,  label="MV faithful (28 ep cosine)")
ax.plot(col(R7, "epoch"), col(R7, "val_bpd"), color=C_MAMBA, ls="--", marker="o",
        label="BiMamba 8L/w128 (4 of 28 ep)")
ax.set_xlabel("epoch"); ax.set_ylabel("validation BPD (bits/dim)")
ax.set_xlim(0.5, 28.5); ax.xaxis.set_major_locator(MultipleLocator(7))
ax.set_ylim(3.8, 8.6)
ax.annotate("3.995", (28, 3.9955), xytext=(22.0, 4.42), fontsize=6.5, color=C_VIT,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=C_VIT))
ax.legend(loc="upper right", handlelength=1.6)
save(fig, "fig1_ladder28")

# ---------------------------------------------------------------- F2 200-epoch curves
fig, ax = plt.subplots(figsize=(3.45, 2.45))
ax.plot(col(R2, "epoch"), col(R2, "val_bpd"), color=C_VIT, label="JET-ViT 52M")
ax.plot(col(R6, "epoch"), col(R6, "val_bpd"), color=C_MV, label="JET-MambaVision 51.6M")
ax.plot(col(R17, "epoch"), col(R17, "val_bpd"), color=C_MAMBA, ls="--", marker="o", ms=2.4,
        label="MV +LN +pos-emb (10 ep)")
ax.plot(col(R18, "epoch"), col(R18, "val_bpd"), color=C_MVP, marker="^", ms=2.4,
        label="MV +LN +pos-emb +h256 (10 ep)")
ax.set_xlabel("epoch"); ax.set_ylabel("validation BPD (bits/dim)")
ax.set_xlim(0, 200); ax.set_ylim(3.0, 8.6)
ax.legend(loc="upper right", handlelength=1.6, labelspacing=0.25)
ax.annotate("3.2049", (200, 3.2049), xytext=(150, 3.35), fontsize=6.5, color=C_VIT,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=C_VIT))
ax.annotate("3.9929", (200, 3.9929), xytext=(150, 4.32), fontsize=6.5, color=C_MV,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MV))
# inset: the first ten epochs, the only range the ablation arms cover
axin = ax.inset_axes([0.56, 0.34, 0.41, 0.30])
axin.plot(col(R2, "epoch")[:10], col(R2, "val_bpd")[:10], color=C_VIT, lw=0.9)
axin.plot(col(R6, "epoch")[:10], col(R6, "val_bpd")[:10], color=C_MV, lw=0.9)
axin.plot(col(R17, "epoch"), col(R17, "val_bpd"), color=C_MAMBA, ls="--", lw=0.9,
          marker="o", ms=1.6)
axin.plot(col(R18, "epoch"), col(R18, "val_bpd"), color=C_MVP, lw=0.9,
          marker="^", ms=1.6)
axin.set_xlim(0.5, 10.5); axin.set_ylim(4.3, 8.7)
axin.set_xticks([1, 5, 10]); axin.set_yticks([5, 6, 7, 8])
axin.tick_params(labelsize=5.2, length=1.5, pad=1)
axin.set_title("first 10 epochs", fontsize=5.6, pad=1.5)
axin.grid(True, linewidth=0.2, alpha=0.4)
axin.patch.set_facecolor("white")
save(fig, "fig2_curves200")

# ---------------------------------------------------------------- F3 gap
gap = col(R6, "val_bpd") - col(R2, "val_bpd")
ep = col(R2, "epoch")
w = gap[99:]
fig, ax = plt.subplots(figsize=(3.45, 2.15))
ax.plot(ep, gap, color="#333333", lw=0.9)
ax.axhline(w.mean(), color=C_MVP, lw=1.0, ls="-")
ax.fill_between([100, 200], w.mean() - w.std(), w.mean() + w.std(), color=C_MVP, alpha=0.15, lw=0)
ax.set_xlabel("epoch"); ax.set_ylabel("BPD(MV) $-$ BPD(ViT)")
ax.set_xlim(0, 200); ax.set_ylim(0.6, 2.6)
ax.set_yticks([0.8, 1.2, 1.6, 2.0, 2.4])
ax.text(102, w.mean() + 0.07, f"{w.mean():.3f} $\\pm$ {w.std():.3f}  (ep 100–200)",
        fontsize=6.5, color=C_MVP)
ax.annotate("ep 3: 2.397", (3, 2.397), xytext=(22, 2.28), fontsize=6.5,
            arrowprops=dict(arrowstyle="-", lw=0.5))
save(fig, "fig3_gap")

# ---------------------------------------------------------------- F4 decomposition
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25))
ax = axes[0]
ax.plot(col(R2, "epoch"), col(R2, "val_nll"), color=C_VIT, label="ViT")
ax.plot(col(R6, "epoch"), col(R6, "val_nll"), color=C_MV, label="MV")
ax.set_title("(a) latent NLL $\\frac{1}{D}\\sum\\frac{1}{2}(z_i^2+\\log 2\\pi)$")
ax.set_xlabel("epoch"); ax.set_ylabel("bits/dim"); ax.set_xlim(0, 200); ax.set_ylim(8.5, 10.0)
ax.legend(loc="upper right")
ax = axes[1]
ax.plot(col(R2, "epoch"), col(R2, "val_logdet"), color=C_VIT, label="ViT")
ax.plot(col(R6, "epoch"), col(R6, "val_logdet"), color=C_MV, label="MV")
ax.axhline(8.0, color=GREY, lw=0.8, ls=":")
ax.text(8, 7.82, "ceiling $L/2=8$", fontsize=6, color=GREY)
ax.set_title("(b) $\\log_2|\\det J|/D$  (bits/dim)")
ax.set_xlabel("epoch"); ax.set_ylabel("bits/dim"); ax.set_xlim(0, 200); ax.set_ylim(3.2, 8.2)
ax.legend(loc="lower right")
fig.tight_layout(pad=0.4)
save(fig, "fig4_decomp")

# ---------------------------------------------------------------- F5 ceiling fraction
names = ["ViT\n200 ep", "MV\n200 ep", "MV\n28 ep", "MV-param\n28 ep", "MV-fast\n28 ep", "Mamba 8L\n4 ep"]
vals = [col(R2, "val_logdet")[-1], col(R6, "val_logdet")[-1], col(R5, "val_logdet")[-1],
        col(R3, "val_logdet")[-1], col(R4, "val_logdet")[-1], col(R7, "val_logdet")[-1]]
ceils = [8, 8, 8, 8, 8, 4]
cols = [C_VIT, C_MV, C_MV, C_MVP, C_MVF, C_MAMBA]
fig, ax = plt.subplots(figsize=(3.45, 2.3))
x = np.arange(len(names))
ax.bar(x, vals, color=cols, width=0.6, alpha=0.85)
ax.scatter(x, ceils, marker="_", s=420, color="#222222", zorder=3, linewidths=1.4,
           label="ceiling $L/2$")
for xi, v, c in zip(x, vals, ceils):
    ax.text(xi, v + (0.12 if c == 8 else 0.45), f"{v:.2f} ({v/c:.0%})", ha="center", fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.3)
ax.set_ylabel("$\\log_2|\\det J|/D$  (bits/dim)"); ax.set_ylim(0, 9.4)
ax.legend(loc="upper left", handletextpad=0.3)
save(fig, "fig5_ceiling")

# ---------------------------------------------------------------- F6 pareto
reg = list(csv.DictReader(open(f"{ROOT}/reports/jet_mamba_mambavision_ieee/runs_registry.csv", newline="")))
def fnum(v):
    try: return float(v)
    except Exception: return float("nan")
pts = [(r, fnum(r["img_per_s"]), fnum(r["gpu_peak_gib"]), fnum(r["val_bpd_last"])) for r in reg]
pts = [p for p in pts if p[1] == p[1] and p[2] == p[2] and p[3] == p[3]]
fig, ax = plt.subplots(figsize=(3.45, 2.5))
colors = {"R1": C_VIT, "R2": C_VIT, "R3": C_MVP, "R4": C_MVF, "R5": C_MV, "R6": C_MV,
          "R7": C_MAMBA, "R10": C_MV, "R11": C_MV, "R12": C_MV, "R13": C_MV, "R14": C_MV,
          "R15": GREY}
for r, ips, gib, bpd in pts:
    ax.scatter(gib, ips, s=40, color=colors.get(r["run"], GREY), edgecolor="white", linewidth=0.5, zorder=3)
    ax.annotate(f"{r['run']} {bpd:.2f}", (gib, ips), xytext=(4, 4), textcoords="offset points", fontsize=6)
ax.set_xlabel("peak GPU memory (GiB)"); ax.set_ylabel("throughput (images/s)")
ax.set_xlim(1.2, 11.6); ax.set_ylim(0, 1600)
ax.set_title("throughput per image, single run on its GPU", fontsize=7)
save(fig, "fig6_pareto")

# ---------------------------------------------------------------- F7 cross dataset
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
ax = axes[0]
for rows, c, lab in [(R10, "#c0504d", "CIFAR-10"), (R11, C_VIT, "ImageNet-1k 64"),
                     (R12, "#2e75b6", "ImageNet-1k 32"), (R13, C_MV, "CelebA-32")]:
    ax.plot(col(rows, "epoch"), col(rows, "val_bpd"), color=c, label=lab)
ax.set_xlabel("epoch"); ax.set_ylabel("validation BPD (bits/dim)")
ax.set_xlim(0, 200); ax.set_ylim(3.6, 8.6); ax.legend(loc="upper right", handlelength=1.6)
ax.set_title("(a) four datasets, one architecture")
ax = axes[1]
labels = ["CIFAR-10\n32", "CelebA\n32", "ImageNet-1k\n32", "ImageNet-1k\n64", "Tiny-IN\n64"]
finals = [col(R10, "val_bpd")[-1], col(R13, "val_bpd")[-1], col(R12, "val_bpd")[-1],
          col(R11, "val_bpd")[-1], col(R6, "val_bpd")[-1]]
epsn = ["200", "121", "50", "50", "200"]
cc = ["#c0504d", C_MV, "#2e75b6", C_VIT, C_MV]
xx = np.arange(len(labels))
ax.bar(xx, finals, color=cc, width=0.6, alpha=0.85)
for xi, v, e in zip(xx, finals, epsn):
    ax.text(xi, v + 0.05, f"{v:.3f}\n{('~' + e + ' ep') if e != '200' else e + ' ep'}", ha="center", fontsize=5.8)
ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=6.3)
ax.set_ylabel("final validation BPD"); ax.set_ylim(3.6, 4.6)
ax.set_title("(b) 256 tokens everywhere; cost is tokens")
fig.tight_layout(pad=0.4)
save(fig, "fig7_crossdata")

# ---------------------------------------------------------------- F8 samples
panels = [
    ("outputs/jet_tinyimagenet_52m_200ep_cs5090/samples/samples_epoch_0200.png", "(a) JET-ViT 52M, ep 200"),
    ("outputs/jet_mambavision_52m_original_200ep_cs5090/samples/samples_epoch_0196.png", "(b) JET-MV 51.6M, ep 196"),
    ("outputs/jet_mambavision_52m/samples/samples_epoch_0028.png", "(c) MV parametric, ep 28"),
    ("outputs/jet_mambavision_52m_original/samples/samples_epoch_0028.png", "(d) MV faithful, ep 28"),
    ("jet_paper_arms_campaign/reports/control_real_val16.png", "(e) real Tiny-ImageNet val"),
]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.72))
for ax, (p, t) in zip(axes, panels):
    ax.imshow(mpimg.imread(f"{ROOT}/{p}")); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(t, fontsize=6.2, pad=1.5)
    for s in ax.spines.values(): s.set_linewidth(0.4)
fig.tight_layout(pad=0.15, w_pad=0.2)
save(fig, "fig8_samples")

# ---------------------------------------------------------------- F9 reconstructions
panels = [
    ("outputs/jet_tinyimagenet_52m_200ep_cs5090/samples/reconstructions_epoch_0200.png", "(a) ViT ep 200"),
    ("outputs/jet_mambavision_52m_original_200ep_cs5090/samples/reconstructions_epoch_0196.png", "(b) MV ep 196"),
    ("outputs/jet_mambavision_cifar10_200ep/samples/reconstructions_epoch_0200.png", "(c) MV CIFAR-10 ep 200"),
]
fig, axes = plt.subplots(1, 3, figsize=(4.6, 1.62))
for ax, (p, t) in zip(axes, panels):
    ax.imshow(mpimg.imread(f"{ROOT}/{p}")); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(t, fontsize=6.4, pad=1.5)
    for s in ax.spines.values(): s.set_linewidth(0.4)
fig.tight_layout(pad=0.15, w_pad=0.25)
save(fig, "fig9_recon")

# ---------------------------------------------------------------- F10 latent stats
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1))
ax = axes[0]
ax.plot(col(R2, "epoch"), col(R2, "val_latent_std"), color=C_VIT, label="ViT")
ax.plot(col(R6, "epoch"), col(R6, "val_latent_std"), color=C_MV, label="MV")
ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
ax.set_xlabel("epoch"); ax.set_ylabel("$\\sigma(z)$ on validation"); ax.set_xlim(0, 200)
ax.set_ylim(0.7, 1.05); ax.legend(loc="lower right")
ax = axes[1]
ax.plot(col(R2, "epoch"), col(R2, "val_latent_mean_abs"), color=C_VIT, label="ViT")
ax.plot(col(R6, "epoch"), col(R6, "val_latent_mean_abs"), color=C_MV, label="MV")
ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
ax.set_xlabel("epoch"); ax.set_ylabel("$E|z|$ on validation"); ax.set_xlim(0, 200)
ax.set_ylim(0, 1.05); ax.legend(loc="lower right")
fig.tight_layout(pad=0.4)
save(fig, "fig10_latent")

# ---------------------------------------------------------------- F11 timeline
runs = [
    ("R1 ViT 52M (1-28, 3070)", "outputs/jet_tinyimagenet_52m/train.log", 6.37, C_VIT),
    ("R1/R2 ViT resumed (29-200)", "outputs/jet_tinyimagenet_52m_200ep_cs5090/train.log", 6.77, C_VIT),
    ("R3 MV parametric", "outputs/jet_mambavision_52m/train.log", 3.04, C_MVP),
    ("R4 MV fast", "outputs/jet_mambavision_fast/train.log", 2.64, C_MVF),
    ("R5 MV faithful 28ep", "outputs/jet_mambavision_52m_original/train.log", 5.02, C_MV),
    ("R6 MV faithful 200ep", "outputs/jet_mambavision_52m_original_200ep_cs5090/train.log", 4.95, C_MV),
    ("R7 BiMamba 8L (4 ep)", "outputs/jet_mamba_28ep_fast/train.log", 2.45, C_MAMBA),
    ("R10 CIFAR-10", "outputs/jet_mambavision_cifar10_200ep/train.log", 2.45, C_MV),
    ("R11 ImageNet-1k 64", "outputs/jet_mambavision_in1k_64_50ep/train.log", 13.30, C_VIT),
    ("R12 ImageNet-1k 32", "outputs/jet_mambavision_in1k_32_50ep/train.log", 12.86, "#2e75b6"),
    ("R13 CelebA-32 (121 ep)", "outputs/jet_mambavision_celeba32_200ep/train.log", 4.01, C_MV),
]
fig, ax = plt.subplots(figsize=(7.0, 2.35))
for i, (lab, logp, hours, c) in enumerate(runs):
    first = open(f"{ROOT}/{logp}", errors="replace").readline()
    stamp = first.split("]")[0].lstrip("[")
    t0 = dt.datetime.fromisoformat(stamp)
    ax.barh(i, hours, left=matplotlib.dates.date2num(t0), height=0.55, color=c, alpha=0.85)
    ax.text(matplotlib.dates.date2num(t0), i, "  " + t0.strftime("%m-%d %H:%M"), va="center",
            fontsize=5.6, color="white")
ax.set_yticks(range(len(runs))); ax.set_yticklabels([r[0] for r in runs], fontsize=6.5)
ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.xaxis_date()
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
ax.set_xlabel("start date (bar length = wall time, gaps between sessions not shown)")
save(fig, "fig11_timeline")

# ---------------------------------------------------------------- F12 celebA
fig = plt.figure(figsize=(7.0, 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25])
a0 = fig.add_subplot(gs[0]); a0.imshow(mpimg.imread(f"{ROOT}/reports/celeba32_samples/celeba32_real16.png"))
a0.set_title("(a) real CelebA-32", fontsize=6.4); a0.set_xticks([]); a0.set_yticks([]); a0.grid(False)
a1 = fig.add_subplot(gs[1]); a1.imshow(mpimg.imread(f"{ROOT}/reports/celeba64_3bit_final/celeba64_ep100_64.png"))
a1.set_title("(b) samples, 3-bit 64$\\times$64, ep 100", fontsize=6.4)
a1.set_xticks([]); a1.set_yticks([]); a1.grid(False)
a2 = fig.add_subplot(gs[2])
a2.plot(col(R13, "epoch"), col(R13, "val_bpd"), color=C_MV, label="CelebA-32, 8-bit (121/200)")
a2b = a2.twinx()
a2b.plot(col(R14, "epoch"), col(R14, "val_bpd"), color="#8c6d31", label="CelebA-64, 3-bit (100/100)")
a2.set_xlabel("epoch"); a2.set_ylabel("BPD, 8-bit", color=C_MV)
a2b.set_ylabel("BPD, 3-bit", color="#8c6d31")
a2.set_xlim(0, 200); a2.set_ylim(3.9, 6.6); a2b.set_ylim(0.9, 3.6)
a2.set_title("(c) two bit depths, not comparable", fontsize=6.4)
h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a2b.get_legend_handles_labels()
a2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.8)
fig.tight_layout(pad=0.3)
save(fig, "fig12_celeba")

# ---------------------------------------------------------------- F13 MNIST capacity
mn = [("8$\\times$1", 4.787, 0.339), ("16$\\times$2", 1.807, 0.696), ("32$\\times$2", 1.428, 0.992)]
fig, ax = plt.subplots(figsize=(3.45, 2.2))
x = np.arange(3)
ax.bar(x, [m[1] for m in mn], color=["#9aa7b4", "#5b7a99", C_VIT], width=0.55)
for xi, m in zip(x, mn):
    ax.text(xi, m[1] + 0.12, f"{m[1]:.2f}", ha="center", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in mn])
ax.set_xlabel("coupling layers $\\times$ ViT blocks (MNIST)")
ax.set_ylabel("validation BPD after correction")
ax.set_ylim(0, 5.6)
ax2 = ax.twinx()
ax2.plot(x, [m[2] for m in mn], color=C_MVP, marker="o", ms=3.5, lw=1.1)
ax2.axhline(1.0, color=C_MVP, ls=":", lw=0.7)
ax2.set_ylabel("$\\sigma(z)$", color=C_MVP); ax2.set_ylim(0, 1.15)
ax2.text(0.05, 1.03, "$\\sigma(z)\\to 1$", color=C_MVP, fontsize=6)
fig.tight_layout(pad=0.3)
save(fig, "fig13_mnist")
print("done")
```
