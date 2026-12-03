# JET 52M روی Tiny-ImageNet — پیشنهاد اصلی ظرفیت

پیاده‌سازی مستقل پیکربندی **`16L × depth4 × width256 × heads4`** برای Tiny-ImageNet.
این مدل **۵۱٬۹۰۱٬۱۸۴ پارامتر** دارد، یعنی **۰٫۲۵ برابر** پیکربندی ۲۰۷M مقاله، و همان
معماری/objective/optimizer مقاله را نگه می‌دارد.

مقالهٔ مرجع:

> Alexander Kolesnikov, André Susano Pinto, Michael Tschannen.
> **Jet: A Modern Transformer-Based Normalizing Flow.** arXiv:2412.15129.
> فایل محلی: `jet_standalone/2412.15129v1.pdf`

این پوشه از `jet_tinyimagenet/` (نسخهٔ ۲۰۷M) جدا شده و فقط پیکربندی مدل و بودجهٔ batch آن
تغییر کرده است. **Checkpointها بین این دو پوشه قابل تبادل نیستند.**

---

## ۱. چرا این اندازه؟

- مقاله §3.1 می‌گوید Jet با ۲۰۷M روی ImageNet-1k (۱٫۲۸M تصویر) **زود overfit** می‌کند.
  Tiny-ImageNet فقط **۱۰۰k** تصویر train دارد؛ یعنی ۱۲٫۸ برابر کمتر.
- مقاله §3.2.2 و Fig. 2b: در compute ثابت، **ViT عمیق‌تر بهتر از لایه‌های زیاد ولی کم‌عمق**
  است. بنابراین `16L × depth4` انتخاب شد، نه `32L × depth2`، با اینکه پارامترشان تقریباً یکی است.
- عرض ۲۵۶ و head=4 کف محدودهٔ تست‌شدهٔ مقاله است (§3.2)؛ پایین‌تر از آن وارد قلمرو تست‌نشده
  می‌شویم.
- ۱۶ لایه هم در grid مقاله (§3.1: `{16,32,64}`) هست.

### مشخصات دقیق

| مؤلفه | مقدار |
|---|---|
| پارامترها | **۵۱٬۹۰۱٬۱۸۴** |
| نسبت به ۲۰۷M | **۰٫۲۵×** |
| coupling layers | ۱۶ |
| ترکیب لایه‌ها | ۱۳ کانالی + ۳ فضایی = **۴٫۳۳:۱** |
| ViT depth | ۴ |
| ViT width | ۲۵۶ |
| heads | ۴ |
| ViT blocks کل | ۶۴ (همان ۶۴ بلوک نسخهٔ ۲۰۷M) |
| tokens | ۲۵۶ توکن ۴۸ بُعدی (۶۴×۶۴، patch 4) |

> ۱۶ بر ۵ بخش‌پذیر نیست، پس چرخهٔ ۴+۱ به ۱۳:۳ تبدیل می‌شود. مقاله §3.2.1 می‌گوید
> `M=2..5` تقریباً یکسان است، بنابراین این تفاوت blocker نیست.

---

## ۲. ساختار پوشه

```text
jet_tinyimagenet_52m/
├── README.md
├── requirements.txt
├── __init__.py
├── jet.py                 # مدل JET
├── data.py                # Tiny-ImageNet + dequantization + BPD
├── train.py               # آموزش، validation، checkpoint، لاگ، نمونه‌گیری
├── evaluate.py            # ارزیابی checkpoint + ابزارهای مشترک
├── sample.py              # نمونه‌گیری از checkpoint
└── configs/
    ├── tinyimagenet_52m.json        # پیکربندی اصلی (۲۰۰ epoch)
    └── tinyimagenet_52m_smoke.json  # اجرای کوچک برای تست pipeline
```

خروجی‌ها بیرون از پوشه:

```text
checkpoints/jet_tinyimagenet_52m/
├── last.pt
├── best.pt
└── epoch_0010.pt

outputs/jet_tinyimagenet_52m/
├── resolved_config.json
├── train.log        # یک خط برای هر optimizer step
├── metrics.jsonl    # همان رکوردها به JSON
├── metrics.csv      # جدول epochها
├── history.json
├── results.json     # خلاصهٔ status/best BPD/elapsed
└── samples/
```

---

## ۳. نصب

```bash
pip install -r jet_tinyimagenet_52m/requirements.txt
```

محیط `main` این ماشین از قبل همهٔ وابستگی‌ها را دارد.

---

## ۴. داده

```text
datasets/tiny-imagenet-200/
├── train/nXXXXXXXX/images/*.JPEG   # 100,000
├── val/images/*.JPEG               # 10,000
├── val/val_annotations.txt
├── test/images/*.JPEG
└── wnids.txt
```

برچسب‌ها برای flow لازم نیستند. مسیر در `data.root` است و نسبت به ریشهٔ پروژه تفسیر می‌شود.

---

## ۵. اجرای سریع (smoke test)

همان معماری ۵۲M، ولی فقط ۲۵۶ تصویر train و ۶۴ تصویر val:

```bash
python jet_tinyimagenet_52m/train.py \
  --config jet_tinyimagenet_52m/configs/tinyimagenet_52m_smoke.json \
  --device cuda:1
```

باید در ابتدا gate را ببینید:

```text
init gate: val_bpd=8.55xx on 64 images
```

مدل آموزش‌ندیده identity است و BPD آن باید از ۸ بیشتر باشد (تئوری ≈۸٫۵۶). اگر کمتر بود،
قرارداد dequantization/BPD اشتباه است و اسکریپت عمداً متوقف می‌شود.

---

## ۶. آموزش کامل

```bash
python jet_tinyimagenet_52m/train.py \
  --config jet_tinyimagenet_52m/configs/tinyimagenet_52m.json \
  --device cuda:1
```

`cuda:1` = RTX 3060، `cuda:0` = RTX 3070.

### هزینهٔ اندازه‌گیری‌شده

روی RTX 3060 12 GB، `bf16` autocast، مدل ۵۱٫۹M:

| micro-batch | زمان هر micro-step | s/img | اوج حافظه |
|---:|---:|---:|---:|
| 8 | 0.113 s | 0.0141 | 2.13 GiB |
| 16 | 0.186 s | 0.0116 | 3.25 GiB |
| **32 (پیش‌فرض)** | **0.332 s** | **0.0104** | **5.64 GiB** |
| 64 | 0.851 s | 0.0133 | 10.41 GiB |

با `micro-batch=32 × grad_accum=32` (effective batch = 1024):

- هر optimizer step: `32 × 0.332 ≈ 10.6 s`
- هر epoch: ۹۷ step ≈ **۱۷ دقیقه** (بدون eval)
- ۲۰۰ epoch: ≈ **۵۷ ساعت ≈ ۲٫۴ روز**
- checkpoint: ≈ **۰٫۶ GB**

اگر ۸ GB دارید، `batch_size=16, grad_accum=64` همان effective batch را با اوج ۳٫۲۵ GiB
می‌دهد:

```bash
python jet_tinyimagenet_52m/train.py \
  --config jet_tinyimagenet_52m/configs/tinyimagenet_52m.json \
  --batch-size 16 --grad-accum 64 --device cuda:0
```

---

## ۷. دیدن گام‌ها و لاگ آموزش

یک progress bar زندهٔ `tqdm` روی micro-batchها نمایش داده می‌شود و postfix آن بعد از هر
optimizer step به‌روز می‌شود:

```text
epoch 1/200: 45%|████████▌ | 4378/9719 [08:12<10:05, bpd=..., lr=2.9e-04, step=34/19400, eta=...]
```

| فایل | محتوا |
|---|---|
| `outputs/jet_tinyimagenet_52m/train.log` | یک خط timestamped برای هر optimizer step + خلاصهٔ epoch، بدون `\r` |
| `outputs/jet_tinyimagenet_52m/metrics.jsonl` | همان رکوردها به JSON |
| `outputs/jet_tinyimagenet_52m/metrics.csv` | یک ردیف برای هر epoch |
| `outputs/jet_tinyimagenet_52m/history.json` | تاریخچهٔ کامل epochها |
| `outputs/jet_tinyimagenet_52m/results.json` | `status`، `best_val_bpd`، `best_epoch`، `elapsed` |

دیدن زنده:

```bash
tail -f outputs/jet_tinyimagenet_52m/train.log
```

۲۰ step آخر:

```bash
grep 'step=' outputs/jet_tinyimagenet_52m/train.log | tail -20
```

خلاصهٔ نتیجه:

```bash
python -c "import json; d=json.load(open('outputs/jet_tinyimagenet_52m/results.json')); print(d['status'], d['best_val_bpd'], d['best_epoch'], d['global_step'])"
```

---

## ۸. Resume

`train.resume` پیش‌فرض `"auto"` است. اگر `checkpoints/jet_tinyimagenet_52m/last.pt` وجود
داشته باشد، از همان `epoch`/`batch` ادامه می‌دهد. دستی:

```bash
python jet_tinyimagenet_52m/train.py \
  --config jet_tinyimagenet_52m/configs/tinyimagenet_52m.json \
  --resume checkpoints/jet_tinyimagenet_52m/last.pt \
  --device cuda:1
```

شروع از صفر:

```bash
python jet_tinyimagenet_52m/train.py \
  --config jet_tinyimagenet_52m/configs/tinyimagenet_52m.json \
  --resume none --device cuda:1
```

هنگام resume مقدار `epochs`، `batch_size` و `grad_accum` را تغییر ندهید؛ cosine schedule بر
اساس `total_steps` ساخته شده و اسکریپت اختلاف را تشخیص می‌دهد. برای توقف کنترل‌شده:

```bash
--max-steps 2000
```

---

## ۹. ارزیابی

```bash
python jet_tinyimagenet_52m/evaluate.py \
  --checkpoint checkpoints/jet_tinyimagenet_52m/best.pt \
  --split val --max-images 10000 --device cuda:1
```

خروجی: `bpd`، `nll`، `logdet`، `latent_mean`، `latent_std`، `latent_energy`،
`latent_mean_abs`، `reconstruction_mse`.

---

## ۱۰. نمونه‌گیری

```bash
python jet_tinyimagenet_52m/sample.py \
  --checkpoint checkpoints/jet_tinyimagenet_52m/best.pt \
  --count 64 --seed 0 \
  --output outputs/jet_tinyimagenet_52m/samples/manual_samples.png \
  --latents-output outputs/jet_tinyimagenet_52m/samples/manual_latents.pt \
  --device cuda:1
```

---

## ۱۱. قرارداد BPD

همان مقاله:

```text
x = I/127.5 - 1 + U(0, 1/127.5)
-log2 p(pixel) = -log2 p(x) + log2(127.5)
```

تصحیح `log(127.5)` **به ازای هر عنصر و داخل sum** اضافه می‌شود. مدل آموزش‌ندیده:
`E[BPD] ≈ [0.5·(1/3 + log 2π) + log 127.5] / log 2 ≈ 8.56`.

---

## ۱۲. اگر نتیجه نداد

این پوشه فقط پلهٔ اول است. با لاگ‌های `train_bpd`/`val_bpd`:

- **Overfit** (val صاف/بالا می‌رود، train پایین): پلهٔ بعدی `16L × d2 × w256` ≈ **۲۶٫۶M**.
- **Underfit** (هر دو بالا و نزدیک): `24L × d4 × w256` ≈ **۷۷٫۹M** یا
  `32L × d2 × w320` ≈ **۸۲٫۳M**.
- اگر val هنوز در حال کاهش است، دست نزنید.

چون مقاله augmentation ندارد، overfitting محتمل‌تر است. برای مقایسهٔ منصفانه با مقاله،
BPD را روی همین معماری و همان تعداد epoch گزارش کنید؛ BPD مطلق Tiny-ImageNet با
ImageNet-1k مقاله قابل مقایسهٔ مستقیم نیست.

---

## ۱۳. Citation

```bibtex
@article{kolesnikov2024jet,
  title={Jet: A Modern Transformer-Based Normalizing Flow},
  author={Kolesnikov, Alexander and Susano Pinto, Andr{\'e} and Tschannen, Michael},
  journal={arXiv preprint arXiv:2412.15129},
  year={2024}
}
```