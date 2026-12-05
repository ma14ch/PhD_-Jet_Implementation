# JET + MambaVision 52M — parameter-matched variant

این پوشه یک نسخهٔ **دقیقاً parameter-matched** از JET با backbone
MambaVision است: **۵۱٬۹۰۱٬۱۸۴ پارامتر**، یعنی همان بودجهٔ
`jet_tinyimagenet_52m/` (ViT 51.9M).

- JET: arXiv:2412.15129
- MambaVision: arXiv:2407.08083v2

گزارش IEEE (انگلیسی) بر اساس همین اجرای ۵۲M:
[`reports/jet_vit_vs_mambavision_52m/jet_vit_vs_mambavision_52m_ieee_report.pdf`](../reports/jet_vit_vs_mambavision_52m/jet_vit_vs_mambavision_52m_ieee_report.pdf).

> این پوشه با `jet_mambavision_fast/` (۴۶٫۵M) اشتباه نشود. آن نسخه سریع‌تر
> است ولی هم‌پارامتر نیست؛ این نسخه برای **مقایسهٔ کنترل‌شده در بودجهٔ
> پارامتری یکسان** ساخته شده است.

---

## ۱. چرا این ابعاد؟

تعداد پارامترها با جست‌وجوی گسسته روی `dims` و تعداد بلوک‌ها به هدف
`51,901,184 / 16 = 3,243,824` در هر coupling رسیده است. نزدیک‌ترین ترکیب
طبیعی **۳٬۲۴۳٬۸۲۳** پارامتر در هر coupling داشت؛ برای بستن این یک پارامتر
باقی‌مانده، در هر coupling یک **scalar output gate** اضافه شده است:

```text
dims          = [46, 71, 124, 264]
stage1_blocks = 1
stage2_blocks = 3
stage3        = 1 MambaVision + 1 Attention
stage4        = 1 MambaVision + 1 Attention
d_state       = 16
expand        = 2
heads         = 4 (stage3), 8 (stage4)
```

`output_gate` با مقدار صفر initialize می‌شود و خروجی را به‌صورت
`out * (1 + gate)` مقیاس می‌دهد؛ چون `final_proj` نیز zero-init است،
مدل در init دقیقاً identity می‌ماند و gate هیچ اثری در ابتدا ندارد.
این gate فقط برای رسیدن **دقیق** به بودجهٔ پارامتری اضافه شده است، نه یک
جزء اصلی MambaVision.

---

## ۲. نتایج و اندازه‌گیری

اجرای کامل ۲۸ epoch روی **RTX 3070** (`cuda:0`)، `bf16`، با
`batch=64` و `grad_accum=16` (effective batch 1024):

| کمیت | مقدار |
|---|---|
| پارامترها | **۵۱٬۹۰۱٬۱۸۴** |
| پارامتر هر coupling | **۳٬۲۴۳٬۸۲۴** |
| val BPD نهایی | **۴٫۳۷۴۸** (بهترین، epoch 28) |
| train BPD نهایی | **۴٫۴۲۳۱** |
| زمان هر epoch (train) | **۶٫۲۷ دقیقه** |
| کل ۲۸ epoch (شامل eval) | **۳ ساعت و ۲ دقیقه** |
| Throughput میانگین | **۲۶۵٫۴ img/s** |
| اوج حافظهٔ GPU | **۲٫۲۴ GiB** |
| checkpoint | **۵۹۸ MB** |

مقایسه با ViT 52M (پارامترها دقیقاً برابر):

| معیار | ViT 52M | MambaVision 52M |
|---|---:|---:|
| val BPD | ۳٫۹۹۵۵ | ۴٫۳۷۴۸ |
| اختلاف BPD | — | **+۰٫۳۷۹ (۹٫۵٪)** |
| زمان کل ۲۸ epoch | ۶h22m | **۳h02m** |
| اوج GPU | ۵٫۶۵ GiB | **۲٫۲۴ GiB** |

MambaVision با پارامتر برابر، **۲٫۱۰ برابر سریع‌تر** و **۲٫۵۲ برابر
کم‌مصرف‌تر** است، ولی **۰٫۳۷۹ BPD** بدتر است. یک نکتهٔ مهم: ViT در
epoch 28 از schedule ۲۰۰-epoch متوقف شده و `lr≈2.985e-4` دارد؛ MambaVision
schedule ۲۸-epoch خود را کامل کرده و `lr=0` است. بنابراین برتری ViT
احتمالاً دست‌کم‌گرفته‌شده است.

Smoke (۲ لایه، ۳۲ تصویر train / ۱۶ val):

- `init gate: val_bpd=8.5266`
- `val_bpd=8.5034` پس از ۱ epoch
- `max|z - patchify(x)| = 0` و `round-trip = 0`
- `reconstruction_mse ≈ 4.6e-17`
- پارامتر smoke: `6,487,648` (چون فقط ۲ coupling layer دارد)

---

## ۳. اجرا

Smoke:

```bash
python jet_mambavision_52m/train.py \
  --config jet_mambavision_52m/configs/tinyimagenet_mambavision_52m_smoke.json \
  --device cuda:1
```

آموزش ۲۸ epoch:

```bash
python jet_mambavision_52m/train.py \
  --config jet_mambavision_52m/configs/tinyimagenet_mambavision_52m.json \
  --device cuda:1
```

ارزیابی:

```bash
python jet_mambavision_52m/evaluate.py \
  --checkpoint checkpoints/jet_mambavision_52m/best.pt \
  --split val --device cuda:1
```

نمونه‌گیری:

```bash
python jet_mambavision_52m/sample.py \
  --checkpoint checkpoints/jet_mambavision_52m/best.pt \
  --count 64 --device cuda:1
```

`resume` پیش‌فرض `auto` است و از `checkpoints/jet_mambavision_52m/last.pt`
ادامه می‌دهد.

---

## ۴. ساختار

```text
jet_mambavision_52m/
├── README.md
├── requirements.txt
├── __init__.py
├── mambavision.py       # MambaVision mixer + U-Net + output_gate
├── jet.py               # Jet با MambaVisionDNN
├── data.py
├── train.py
├── evaluate.py
├── sample.py
└── configs/
    ├── tinyimagenet_mambavision_52m.json
    └── tinyimagenet_mambavision_52m_smoke.json
```

لاگ‌ها به `outputs/jet_mambavision_52m/` و checkpointها به
`checkpoints/jet_mambavision_52m/` می‌روند.

---

## ۵. محدودیت‌ها

- ابعاد `[46,71,124,264]` برای رسیدن به پارامتر دقیق انتخاب شده‌اند؛
  «طبیعی‌ترین» ابعاد MambaVision نیستند.
- `output_gate` یک ترفند parameter-matching با ۱ پارامتر در هر coupling است.
- ۲۸ epoch کامل روی RTX 3070 اجرا شد: `val_bpd=4.3748`، `train_bpd=4.4231`،
  `3h02m`، `2.24 GiB`، `598 MB`. این اعداد را با نسخهٔ ۴۶٫۵M یا ViT 52M
  قاطی نکنید.
- BPD با همان قرارداد `log(127.5)` به ازای هر عنصر محاسبه می‌شود.
- اجرای کامل روی 3070 با `batch=64` حدود `2.24 GiB` حافظه گرفت.