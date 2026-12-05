# JET + MambaVision — نسخهٔ سریع برای Tiny-ImageNet

پیاده‌سازی **MambaVision** به‌عنوان backbone داخل couplingهای JET، با تمرکز روی
**سرعت آموزش**. این پوشه از `jet_tinyimagenet_52m/` جدا شده، اما شبکهٔ coupling
عوض شده است.

مقاله‌ها:

- JET: *Jet: A Modern Transformer-Based Normalizing Flow*، arXiv:2412.15129
- MambaVision: *MambaVision: A Hybrid Mamba-Transformer Vision Backbone*، arXiv:2407.08083v2

گزارش مقایسهٔ آکادمیک با ViT 52M (شامل BPD، زمان، و نمونه‌های هر دو مدل):
[`reports/jet_vit_vs_mambavision/jet_vit_vs_mambavision_report.pdf`](../reports/jet_vit_vs_mambavision/jet_vit_vs_mambavision_report.pdf).

نسخهٔ انگلیسی با قالب IEEE:
[`reports/jet_vit_vs_mambavision/jet_vit_vs_mambavision_ieee_report.pdf`](../reports/jet_vit_vs_mambavision/jet_vit_vs_mambavision_ieee_report.pdf).

---

## ۱. ایدهٔ معماری

MambaVision اصلی یک classifier سلسله‌مراتبی است:

- stage 1 و 2: بلوک‌های CNN باقی‌مانده (ResBlock) در رزولوشن بالا،
- stage 3 و 4: ترکیب **MambaVision mixer** و **self-attention**،
- downsampling بین stageها و یک سر classifier در انتها.

برای JET به per-patch output نیاز داریم، بنابراین همان macro/micro حفظ شده ولی
یک **U-Net decoder** با skip connection اضافه شده است:

```text
16×16 tokens
  → Conv 3×3 (24→32) + pos emb
  → Stage 1: ResBlock ×1, C=32
  → down → 8×8, C=64, ResBlock ×1
  → down → 4×4, C=128, MambaVision ×1 + Attention ×1
  → down → 2×2, C=256, MambaVision ×1 + Attention ×1
  → up + skip → 4×4 → 8×8 → 16×16
  → 1×1 Conv → bias / raw_scale
```

نکتهٔ سرعت: Mamba و attention فقط روی **۱۶ و ۴ توکن** اجرا می‌شوند؛
رزولوشن‌های بالا با کانولوشن ۳×۳ ارزان پردازش می‌شوند. این همان منطق
«CNN در رزولوشن بالا، Mamba/Transformer در رزولوشن پایین» در MambaVision است.

### MambaVision mixer

هر mixer دو شاخه دارد:

```text
x ── Linear(C→C) ── split ──► conv1d_x → SiLU → Selective SSM ──┐
                              └► conv1d_z → SiLU ────────────────┴─ concat → out_proj
```

- convها **regular** هستند، نه causal؛ طبق §3.2.2 مقاله.
- شاخهٔ بدون SSM برای جبران اطلاعات ازدست‌رفتهٔ ناشی از ترتیب scan است.
- خروجی دو شاخه concat می‌شود، نه multiply.
- `A = -exp(A_log)`، `Δ = softplus(dt_proj(...))`، و `D` skip connection.
- چون `L=16` یا `L=4` است، scan با یک حلقهٔ ساده روی زمان انجام می‌شود؛
  نیازی به triangular solve ۲۵۶توکنی نسخهٔ قبلی نیست.

### Hybrid pattern

در stageهای ۳ و ۴، ابتدا بلوک‌های MambaVision و سپس بلوک‌های self-attention
قرار می‌گیرند. مقاله در Table 5 نشان می‌دهد «آخرین N/2 لایه attention» بهترین
الگو است. در این پیاده‌سازی:

- stage 3: `1 × MambaVision + 1 × Attention`
- stage 4: `1 × MambaVision + 1 × Attention`

چون stage 3 فقط ۱۶ توکن و stage 4 فقط ۴ توکن دارد، attention کامل (full)
استفاده می‌شود؛ window attention مقاله (۱۴ و ۷) برای رزولوشن ۱۴×۱۴/۷×۷ است و
در اینجا لازم نیست.

---

## ۲. چرا سریع است؟

سه عامل اصلی:

1. **توالی کوتاه:** Mamba/attention روی ۱۶ و ۴ توکن، نه ۲۵۶ توکن.
2. **CNN در رزولوشن بالا:** stage 1/2 با ResBlockهای ۳×۳، بدون scan یا attention.
3. **batch بزرگ:** با batch=64، GPU اشباع می‌شود و overhead هر micro-step کم می‌شود.

### اندازه‌گیری واقعی

| کمیت | مقدار |
|---|---|
| پارامترها | **۴۶٬۴۹۷٬۵۳۶** |
| GPU | **RTX 3060 12 GB** (`cuda:1`) |
| micro-batch | **64** |
| grad accumulation | **16** (effective batch 1024) |
| زمان micro-step | **۰٫۲۳۵ s** برای ۶۴ تصویر |
| s/img | **۰٫۰۰۳۷** |
| epoch (extrapolated) | **~۶ دقیقه** |
| ۲۸ epoch (extrapolated) | **~۲٫۸ ساعت** |
| checkpoint | **~۵۳۶ MB** |

این اعداد روی **3060** measured شده‌اند؛ epoch و ۲۸ epoch از micro-step
extrapolated هستند و validation را شامل نمی‌شوند. روی 3070 benchmark گرفته
نشده، ولی با توجه به سرعت بالاتر آن انتظار می‌رود بهتر باشد.

برای مقایسه:

| مدل | GPU | batch | epoch | ۲۸ epoch |
|---|---|---:|---:|---:|
| JET ViT 52M | 3070 | `32×32` | ۱۲٫۸ min (measured) | ۶h22m (measured) |
| JET Mamba 29.4M | 3070 | `4×256` | ۳۰٫۲۹ h | ~۳۵ روز |
| **JET MambaVision 46.5M** | 3060 | `64×16` | **~۶ min** (extrapolated) | **~۲٫۸ h** |

---

## ۳. ساختار پوشه

```text
jet_mambavision_fast/
├── README.md
├── requirements.txt
├── __init__.py
├── mambavision.py       # MambaVision mixer + block + U-Net backbone
├── jet.py               # Jet با MambaVisionDNN در coupling
├── data.py              # Tiny-ImageNet + dequantization + BPD
├── train.py             # آموزش/validation/checkpoint/لاگ
├── evaluate.py          # ارزیابی
├── sample.py            # نمونه‌گیری
└── configs/
    ├── tinyimagenet_mambavision.json
    └── tinyimagenet_mambavision_smoke.json
```

خروجی‌ها:

```text
outputs/jet_mambavision_fast/
├── train.log
├── metrics.jsonl
├── metrics.csv
├── history.json
├── results.json
└── samples/

checkpoints/jet_mambavision_fast/
├── last.pt
├── best.pt
└── epoch_XXXX.pt
```

---

## ۴. اجرا

Smoke (سریع):

```bash
python jet_mambavision_fast/train.py \
  --config jet_mambavision_fast/configs/tinyimagenet_mambavision_smoke.json \
  --device cuda:1
```

آموزش ۲۸ epoch:

```bash
python jet_mambavision_fast/train.py \
  --config jet_mambavision_fast/configs/tinyimagenet_mambavision.json \
  --device cuda:1
```

ارزیابی:

```bash
python jet_mambavision_fast/evaluate.py \
  --checkpoint checkpoints/jet_mambavision_fast/best.pt \
  --split val --device cuda:1
```

نمونه‌گیری:

```bash
python jet_mambavision_fast/sample.py \
  --checkpoint checkpoints/jet_mambavision_fast/best.pt \
  --count 64 --device cuda:1
```

---

## ۵. تأییدهای انجام‌شده

- **identity at init:** `max|z - patchify(x)| = 0.0` و `logdet = 0.0`.
- **round-trip:** `max|x - inverse(forward(x))| = 0.0`.
- smoke: `init gate: val_bpd=8.5266`، آموزش/validation/checkpoint/sample کار
  کردند؛ `reconstruction_mse ≈ 2.8e-17`.
- main config: یک optimizer step کامل با `batch=64 × accum=16` اجرا شد.
- `selective_scan_loop` روی `L=16/4` با Tensor operations انجام می‌شود؛
  نیازی به `mamba_ssm` یا `nvcc` ندارد.

---

## ۶. محدودیت‌ها و نکات

- این یک **adaptation برای dense prediction** است، نه classifier دقیق مقاله:
  سر classifier و global pool حذف شده و U-Net decoder اضافه شده است.
- ابعاد از MambaVision-T (C=640/1280) کوچک‌تر است تا در ۱۶ coupling layer
  پارامتر/زمان قابل‌کنترل بماند. `dims=[32,64,128,256]` و یک بلوک در هر
  stage انتخاب شده‌اند.
- `norm_type="bn"` است؛ با batch=64 پایدار است. برای batch خیلی کوچک
  `gn` بهتر است.
- attention کامل است، نه windowed؛ در ۱۶/۴ توکن هزینهٔ آن ناچیز است.
- BPD همان قرارداد مقاله است: `log(127.5)` به ازای هر عنصر و داخل sum.
- BPD مطلق Tiny-ImageNet را با ImageNet-1k مقاله مقایسه نکنید.
- برای کیفیت بالاتر می‌توان `dims`/`depths` را زیاد کرد؛ اما این پوشه
  عمداً روی **speed** تنظیم شده است.

---

## ۷. Citation

```bibtex
@article{kolesnikov2024jet,
  title={Jet: A Modern Transformer-Based Normalizing Flow},
  author={Kolesnikov, Alexander and Susano Pinto, Andr{\'e} and Tschannen, Michael},
  journal={arXiv preprint arXiv:2412.15129},
  year={2024}
}

@article{hatamizadeh2024mambavision,
  title={MambaVision: A Hybrid Mamba-Transformer Vision Backbone},
  author={Hatamizadeh, Ali and Kautz, Jan},
  journal={arXiv preprint arXiv:2407.08083},
  year={2024}
}
```