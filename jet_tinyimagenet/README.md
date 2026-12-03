# JET روی Tiny-ImageNet — نسخهٔ کامل PyTorch

پیاده‌سازی کامل و قابل‌اجرای **JET: A Modern Transformer-Based Normalizing Flow** روی
`datasets/tiny-imagenet-200`، همراه با آموزش از صفر، ارزیابی BPD، ذخیره/ادامهٔ checkpoint و
نمونه‌گیری.

مقالهٔ مرجع:

> Alexander Kolesnikov, André Susano Pinto, Michael Tschannen.
> **Jet: A Modern Transformer-Based Normalizing Flow.** arXiv:2412.15129.
> فایل محلی: `jet_standalone/2412.15129v1.pdf`

این پوشه یک پروژهٔ مستقل PyTorch است و مدل آن از `jet_standalone/jet.py` گرفته شده است. با
`jet_pytorch_tinynet/` که از کد رسمی JAX/`big_vision` استفاده می‌کند اشتباه نشود؛ checkpointها
بین این دو قابل تبادل نیستند.

---

## ۱. چه چیزی از مقاله پیاده شده است؟

| مؤلفه | مقدار در این پروژه | مرجع مقاله |
|---|---|---|
| ورودی | RGB، `64×64`، channels-last `(B,H,W,C)` | §2.1، §3 |
| پچ‌ها | `patch_size=4` ⟹ `K=256` توکن، بُعد `2d=48` | §2.1 + Fig. 1 |
| coupling | affine، `y2=(x2+b(x1))·σ(s(x1))·m`، `m=2` | §2.1 |
| چیدمان لایه‌ها | ۴ لایهٔ کانالی + ۱ فضایی، تکرار تا ۳۲ لایه | §2.5، §3.2.1 + Fig. 4 |
| ViT داخل coupling | عمق ۲، عرض ۵۱۲، ۸ head، بدون patchify داخلی | §2.1، §3، §3.2.2 |
| مقداردهی | `final_proj` صفر ⟹ مدل در init دقیقاً identity | §2.4 |
| بهینه‌ساز | AdamW، `lr=3e-4`، `wd=1e-5`، `β2=0.95` | §3 |
| gradient clip | global norm = `1.0` | `configs/proj/jet/imagenet64.py` |
| برنامهٔ lr | cosine با warmup خطی ۱۰٪ | §3 |
| dequantization | `x = I/127.5 - 1 + U(0, 1/127.5)` در train و eval | §2.2 |
| BPD | `NLL/(D ln2)` با تصحیح `log(127.5)` **به ازای هر عنصر** | §2.2 |
| data augmentation | هیچ | §3 |

### batch بزرگ‌تر از حافظه

مقاله با batch مؤثر **۱۰۲۴** آموزش می‌دهد. این پروژه همان batch مؤثر را با
**micro-batch 8 × gradient accumulation 128** می‌سازد؛ گرادیان‌ها میانگین می‌شوند، پس جهت و
اندازهٔ گرادیان با batch کامل یکی است و `clip_grad_norm(1.0)` دقیقاً مثل مقاله عمل می‌کند.

### نکتهٔ ۴:۱

الگوی پیش‌فرض `channels×4 + spatial×1` است. چون ۳۲ بر ۵ بخش‌پذیر نیست، در عمل
**۲۶ لایهٔ کانالی + ۶ لایهٔ فضایی = ۴٫۳۳:۱** ساخته می‌شود، نه دقیقاً ۴:۱. اگر ۴:۱ دقیق لازم است،
تعداد لایه‌ها را مضرب ۵ بگذارید (مثلاً ۳۰ یا ۳۵). این موضوع روی تعداد پارامترها هم اثر دارد:
پیکربندی ۳۲ لایه در این پورت **۲۰۷,۱۷۷,۲۱۶** پارامتر دارد.

---

## ۲. ساختار پوشه

```text
jet_tinyimagenet/
├── README.md
├── requirements.txt
├── __init__.py
├── jet.py                 # مدل JET (کپی jet_standalone/jet.py)
├── data.py                # Tiny-ImageNet loader، dequantization، BPD
├── train.py               # آموزش، validation، checkpoint، نمونه‌گیری دوره‌ای
├── evaluate.py            # ارزیابی checkpoint + ابزارهای مشترک
├── sample.py              # تولید نمونه از checkpoint
└── configs/
    ├── tinyimagenet_paper.json   # پیکربندی مقاله (۲۰۰ epoch)
    └── tinyimagenet_smoke.json   # اجرای کوچک برای تست pipeline
```

خروجی‌ها به‌صورت پیش‌فرض بیرون از این پوشه ساخته می‌شوند:

```text
checkpoints/jet_tinyimagenet_paper/
├── last.pt         # آخرین وضعیت (هر ۵۰۰ step و پایان هر epoch)
├── best.pt         # بهترین val_bpd
└── epoch_0010.pt   # هر ۱۰ epoch

outputs/jet_tinyimagenet_paper/
├── resolved_config.json
├── train.log        # لاگ متنی تمیز: یک خط برای هر optimizer step + خلاصهٔ epoch
├── metrics.jsonl    # همان رکوردها به شکل JSON، یک خط برای هر step/epoch
├── metrics.csv      # جدول epochها برای Excel/pandas
├── history.json     # تاریخچهٔ کامل epochها
├── results.json     # خلاصهٔ وضعیت run: best BPD، best epoch، elapsed، مسیر فایل‌ها
└── samples/
    ├── samples_epoch_0010.png
    ├── reconstructions_epoch_0010.png
    └── latents_epoch_0010.pt
```

---

## ۳. نصب

محیط `main` این ماشین از قبل `torch`، `torchvision`، `einops`، `numpy`، `Pillow` و `tqdm` دارد. برای
محیط تازه:

```bash
pip install -r jet_tinyimagenet/requirements.txt
```

---

## ۴. داده

ساختار مورد انتظار:

```text
datasets/tiny-imagenet-200/
├── train/nXXXXXXXX/images/*.JPEG   # 100,000 تصویر
├── val/images/*.JPEG               # 10,000 تصویر
├── val/val_annotations.txt
├── test/images/*.JPEG              # 10,000 تصویر
└── wnids.txt
```

برچسب‌ها برای flow استفاده نمی‌شوند. مسیر در `configs/*.json` با کلید `data.root` تعیین می‌شود و
نسبت به ریشهٔ پروژه (`PhD_-Jet_Implementation/`) تفسیر می‌شود. تصاویر Tiny-ImageNet از قبل
`64×64` هستند؛ اگر اندازهٔ دیگری دید، loader با bicubic به `image_size` می‌رساند.

---

## ۵. اجرای سریع (smoke test)

این اجرا فقط ۲۵۶ تصویر train و ۶۴ تصویر val را می‌بیند، مدل را کوچک می‌کند و در چند ثانیه
کل مسیر «آموزش → validation → checkpoint → sample» را تست می‌کند:

```bash
python jet_tinyimagenet/train.py --config jet_tinyimagenet/configs/tinyimagenet_smoke.json --device cuda:1
```

انتظار می‌رود در ابتدا یک gate چاپ شود:

```text
init gate: val_bpd=8.56xx on 64 images
```

مدل آموزش‌ندیده باید identity باشد و BPD آن روی داده ۸ بیتی از ۸ بیشتر باشد (تئوری ≈ ۸٫۵۶).
اگر کمتر بود، قرارداد dequantization/BPD اشتباه است و اسکریپت عمداً متوقف می‌شود.

پس از پایان:

```bash
ls checkpoints/jet_tinyimagenet_smoke outputs/jet_tinyimagenet_smoke outputs/jet_tinyimagenet_smoke/samples
```

---

## ۶. آموزش کامل مطابق مقاله

```bash
python jet_tinyimagenet/train.py \
  --config jet_tinyimagenet/configs/tinyimagenet_paper.json \
  --device cuda:1
```

`--device cuda:1` را به کارت موردنظر تغییر دهید (`cuda:0` = RTX 3070، `cuda:1` = RTX 3060).

### هزینهٔ واقعی اندازه‌گیری‌شده

روی RTX 3060 12 GB، مدل ۲۰۷M پارامتری، `bf16` autocast:

| کمیت | مقدار |
|---|---|
| micro-batch 8 | `0.302 s/step`، اوج حافظه `6.04 GiB` |
| batch مؤثر ۱۰۲۴ (۸×۱۲۸) | `≈ 38.7 s` برای هر optimizer step |
| step در هر epoch | `97` |
| یک epoch | `≈ 1.04 h` |
| ۲۰۰ epoch | `≈ 208 h ≈ 8.7 روز` |

اگر حافظه کم آورد:

```bash
python jet_tinyimagenet/train.py \
  --config jet_tinyimagenet/configs/tinyimagenet_paper.json \
  --batch-size 4 --grad-accum 256 --device cuda:0
```

batch مؤثر همان ۱۰۲۴ می‌ماند، فقط زمان هر step بیشتر می‌شود.

برای یک اجرای کوتاه‌تر (مثلاً ۱۰ epoch):

```bash
python jet_tinyimagenet/train.py \
  --config jet_tinyimagenet/configs/tinyimagenet_paper.json \
  --epochs 10 --device cuda:1
```

---

## ۷. دیدن گام‌ها و لاگ آموزش

هنگام آموزش یک progress bar زندهٔ `tqdm` نمایش داده می‌شود. هر واحد نوار یک **micro-batch**
(۸ تصویر) است و postfix آن بعد از هر **optimizer step** (بعد از ۱۲۸ micro-batch) به‌روز می‌شود:

```text
epoch 1/200: 45%|████████▌     | 4378/9719 [28:12<34:05, bpd=8.123, lr=2.9e-04, step=34/19400, eta=8h12m]
```

خلاصهٔ پایان هر epoch هم چاپ می‌شود:

```text
epoch=1/200 done step=97/19400 train_bpd=... val_bpd=... latent_std=... best_val_bpd=...
```

### فایل‌های ذخیره‌شده

| فایل | محتوا |
|---|---|
| `outputs/<run>/train.log` | لاگ متنی timestamped؛ **یک خط برای هر optimizer step** + شروع/پایان و خلاصهٔ epoch |
| `outputs/<run>/metrics.jsonl` | همان رکوردها به‌صورت JSON، یک خط برای هر step و epoch |
| `outputs/<run>/metrics.csv` | یک ردیف برای هر epoch (برای Excel/pandas) |
| `outputs/<run>/history.json` | تاریخچهٔ کامل epochها |
| `outputs/<run>/results.json` | خلاصهٔ run: `status`، `best_val_bpd`، `best_epoch`، `elapsed`، `global_step` و مسیر فایل‌ها |

`train.log` عمداً بدون `\r` نوشته می‌شود؛ بنابراین `grep` و `tail` روی آن درست کار می‌کنند حتی
وقتی خروجی ترمینال با نوار tqdm شلوغ است.

خط هر step شامل این‌هاست:

```text
epoch=1/200 step=34/19400 train_bpd=8.1234 lr=2.90e-04 step_time=38.7s img/s=26 gpu=6.04GiB elapsed=0h22m eta=8h12m
```

دیدن زندهٔ لاگ در ترمینال دیگر:

```bash
tail -f outputs/jet_tinyimagenet_paper/train.log
```

دیدن ۲۰ step آخر:

```bash
grep 'step=' outputs/jet_tinyimagenet_paper/train.log | tail -20
```

خواندن خلاصهٔ نتیجه:

```bash
python -c "import json; d=json.load(open('outputs/jet_tinyimagenet_paper/results.json')); print(d['status'], d['best_val_bpd'], d['best_epoch'], d['global_step'])"
```

اگر در `nohup` یا بدون ترمینال اجرا کنید، نوار tqdm ممکن است ساده شود، اما `train.log` و
`metrics.jsonl` کامل نوشته می‌شوند.

---

## ۸. ادامهٔ آموزش (resume)

`train.resume` در config پیش‌فرض `"auto"` است: اگر `checkpoints/.../last.pt` وجود داشته باشد،
خودکار از همان `epoch` و `batch` ادامه می‌دهد. برای ادامهٔ دستی:

```bash
python jet_tinyimagenet/train.py \
  --config jet_tinyimagenet/configs/tinyimagenet_paper.json \
  --resume checkpoints/jet_tinyimagenet_paper/last.pt \
  --device cuda:1
```

برای شروع از صفر، یا checkpointها را پاک کنید یا:

```bash
python jet_tinyimagenet/train.py \
  --config jet_tinyimagenet/configs/tinyimagenet_paper.json \
  --resume none --device cuda:1
```

**محدودیت مهم:** هنگام resume، مقدار `epochs`، `batch_size` و `grad_accum` را تغییر ندهید؛
برنامهٔ cosine بر اساس `total_steps` ساخته شده و اسکریپت اگر اختلاف ببیند با خطا متوقف می‌شود.
برای توقف کنترل‌شده و ادامهٔ بعدی از `--max-steps` استفاده کنید:

```bash
python jet_tinyimagenet/train.py \
  --config jet_tinyimagenet/configs/tinyimagenet_paper.json \
  --max-steps 2000 --device cuda:1
```

---

## ۹. ارزیابی checkpoint

```bash
python jet_tinyimagenet/evaluate.py \
  --checkpoint checkpoints/jet_tinyimagenet_paper/best.pt \
  --split val --max-images 10000 --device cuda:1
```

خروجی شامل `bpd`، `nll`، `logdet`، آمار latent (`latent_mean`، `latent_std`،
`latent_energy`، `latent_mean_abs`) و `reconstruction_mse` است. برای split تست:

```bash
python jet_tinyimagenet/evaluate.py \
  --checkpoint checkpoints/jet_tinyimagenet_paper/best.pt \
  --split test --device cuda:1
```

نویز dequantization در ارزیابی از یک seed ثابت می‌آید، بنابراین مقایسهٔ checkpointها روی نویز
یکسان انجام می‌شود. این کمی با eval رسمی مقاله (نویز تازه در هر بار) تفاوت دارد و در README
عمداً شفاف شده است.

---

## ۱۰. نمونه‌گیری

```bash
python jet_tinyimagenet/sample.py \
  --checkpoint checkpoints/jet_tinyimagenet_paper/best.pt \
  --count 64 --seed 0 \
  --output outputs/jet_tinyimagenet_paper/samples/manual_samples.png \
  --latents-output outputs/jet_tinyimagenet_paper/samples/manual_latents.pt \
  --device cuda:1
```

`sample.py` ابتدا `z ~ N(0, I)` با شکل `(count, 256, 48)` می‌سازد و با `model.inverse(z)` تصویر
تولید می‌کند. فایل `.pt` شامل همان latentهاست تا نمونه‌گیری تکرارپذیر بماند.

---

## ۱۱. قرارداد BPD و gate

مدل روی `[-1, 1]` کار می‌کند و نویز `U(0, 1/127.5)` اضافه می‌شود. بنابراین:

```text
pixel discrete  ->  continuous x = I/127.5 - 1 + u/127.5
-log2 p(pixel)  =  -log2 p(x) + log2(127.5)
```

تصحیح `log(127.5)` باید **داخل sum و به ازای هر عنصر** اضافه شود. اگر یک بار بعد از sum اضافه
شود، عامل `D=12288` حذف می‌شود و BPD به‌شدت خوش‌بینانه می‌شود. تابع `data.likelihood_terms`
همین شکل درست را دارد و gate ابتدای آموزش (BPD ≥ 8) این را بررسی می‌کند.

مدل آموزش‌ندیده به‌طور تحلیلی:

```text
E[BPD] ≈ [0.5·(1/3 + log 2π) + log 127.5] / log 2 ≈ 8.56
```

---

## ۱۲. محتوای checkpoint

`torch.save` روی یک dict با این کلیدها:

| کلید | معنا |
|---|---|
| `model` | `state_dict` مدل |
| `optimizer` / `scheduler` | وضعیت AdamW و LambdaLR |
| `epoch` / `batch_in_epoch` | محل دقیق توقف |
| `global_step` | تعداد optimizer step |
| `best_val_bpd` | بهترین BPD validation |
| `total_steps` | بودجهٔ کل step (برای بررسی resume) |
| `history` | تاریخچهٔ epochها |
| `config` | کل config حل‌شده |
| `format` | `jet-tinyimagenet-pytorch-v1` |

نوشتن checkpoint اتمیک است (`.tmp` سپس `os.replace`)، پس قطع برق فایل نیمه‌کاره نمی‌سازد.
برای مدل ۲۰۷M پارامتری، هر checkpoint حدود **۲٫۴ GB** است (model + وضعیت AdamW)؛ در ۲۰۰ epoch
فقط `last.pt` و `best.pt` و چند `epoch_XXXX.pt` نگه داشته می‌شود، نه همهٔ epochها.

---

## ۱۳. تفاوت‌ها و محدودیت‌ها

- این یک پورت PyTorch است، نه کد رسمی JAX. معماری، objective و hyperparameterها مطابق مقاله‌اند،
  اما جزئیات عددی (مثلاً ترتیب عملیات) می‌توانند BPD را کمی متفاوت کنند.
- نتیجهٔ ۳٫۶۶ bpd مقاله روی ImageNet-1k 64×64 با ۶۴ لایه و عمق ViT 5 به‌دست آمده است
  (حدود ۱ میلیارد پارامتر). پیکربندی پیش‌فرض اینجا ۳۲ لایه و عمق ۲ است (۳٫۷۲ bpd در مقاله)،
  چون مدل ۶۴×۵ روی یک GPU 12 GB با AdamW جا نمی‌شود.
- Tiny-ImageNet فقط ۱۰۰ هزار تصویر train دارد (کمتر از ImageNet-1k)، بنابراین بیش‌برازش
  زودتر از مقاله رخ می‌دهد. برای مقایسهٔ منصفانه با مقاله، BPD را روی همان معماری و همان
  تعداد epoch گزارش کنید.
- هیچ augmentation، EMA یا SWA استفاده نشده است؛ مقاله هم ندارد.

---

## ۱۴. Citation

```bibtex
@article{kolesnikov2024jet,
  title={Jet: A Modern Transformer-Based Normalizing Flow},
  author={Kolesnikov, Alexander and Susano Pinto, Andr{\'e} and Tschannen, Michael},
  journal={arXiv preprint arXiv:2412.15129},
  year={2024}
}
```