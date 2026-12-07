# آرشیو دو ران ۲۰۰ اپوکی JET روی cs-5090

این فایل فهرست و توضیح همه‌ی چیزی است که از سیستم مقصد (`cs@172.25.230.64`،
hostname `cs-5090`، RTX 5090 32 GB، درایور 595.84) به این ماشین منتقل شده:
کد هر دو مدل، کانفیگ‌ها، همه‌ی لاگ‌ها، متریک‌ها، نمونه‌ها، اسکریپت‌های اجرا و
همه‌ی چک‌پوینت‌ها.

---

## ۱. کد (بی‌به‌بیت برابر با نسخه‌ی اجراشده روی مقصد)

| مسیر | مدل | پارامتر |
|---|---|---|
| `jet_mambavision_52m_original/` | پورت وفادار NVlabs MambaVision به‌عنوان coupling | 51,597,376 |
| `jet_tinyimagenet_52m/` | ViT coupling (مبنای مرجع) | 51,901,184 |

هر دو پوشه با `md5sum` روی همه‌ی فایل‌ها با نسخه‌ی روی `~/jet_run/` مقایسه و
**یکسان** تأیید شدند. کانفیگ‌های خودِ ران‌ها هم داخل همین پوشه‌ها هستند:

- `jet_mambavision_52m_original/configs/tinyimagenet_mambavision_52m_original_200ep.json`
- `jet_tinyimagenet_52m/configs/tinyimagenet_52m_200ep_cs5090.json`

هر دو: `epochs=200`، `lr=3e-4`، `betas=[0.9,0.95]`، `weight_decay=1e-5`،
`warmup_percent=0.1`، `amp=true`، `seed=0`، `ckpt_every_steps=250`،
`eval_max_images=10000`، `sample_every_epochs=7/10`، effective batch 1024.
تفاوت‌ها: MambaVision با `batch_size=512, grad_accum=2`؛ ViT با
`batch_size=64, grad_accum=16`.

## ۲. خروجی هر ران

| مسیر | محتوا |
|---|---|
| `outputs/jet_mambavision_52m_original_200ep_cs5090/` | `train.log`، `metrics.csv`، `metrics.jsonl`، `history.json`، `results.json`، `resolved_config.json`، `samples/` (۸۱ فایل) |
| `outputs/jet_tinyimagenet_52m_200ep_cs5090/` | همان مجموعه، `samples/` (۵۴ فایل) |

داخل هر کدام:

- `logs/stdout_200ep.log` و `logs/watchdog.log` (ران MambaVision)
- `logs/stdout_vit200.log` و `logs/watchdog_vit.log` (ران ViT)
- `run_scripts/` — `run_*.sh`، `status*.sh`، `watchdog*.sh` و `RUN_NOTES*.md`
  یعنی همان چیزهایی که روی مقصد اجرا می‌شدند، بدون تغییر

`stdout_*.log` خروجی خام tqdm + هر traceback است؛ `train.log` لاگ ساخت‌یافته
هر استپ؛ `watchdog.log` ضربان ۱۰-دقیقه‌ای cron و هر ری‌استارت.

## ۳. چک‌پوینت‌ها

| مسیر | فایل‌ها | حجم |
|---|---|---|
| `checkpoints/jet_mambavision_52m_original_200ep_cs5090/` | `best.pt` (ep 197)، `last.pt` (ep 200)، `epoch_0007…0196.pt` (هر ۷ اپوک، ۲۸ فایل) | **۳۰ فایل، ۱۸٬۷۱۴٬۹۹۸٬۵۴۶ بایت** |
| `checkpoints/jet_tinyimagenet_52m_200ep_cs5090/` | `best.pt` (ep 200)، `last.pt`، `epoch_0030…0200.pt` (هر ۱۰ اپوک، ۱۸ فایل) | **۲۰ فایل، ۱۲٬۴۹۷٬۶۵۶٬۱۹۶ بایت** |

تعداد فایل و مجموع بایت‌ها روی مقصد و این ماشین **دقیقاً** برابرند (پس از
`rsync -a --partial`، هر دو با کد خروج ۰). چکسام SHA-256 همه‌ی ۵۰ فایل در
`outputs/jet_200ep_runs_cs5090_CHECKPOINTS_SHA256SUMS` است؛ چکسام کد و
لاگ‌ها و خروجی‌ها (۱۸۲ فایل) در `outputs/jet_200ep_runs_cs5090_SHA256SUMS`.

هر چک‌پوینت شامل `model`، `optimizer`، `scheduler`، `epoch`، `batch_in_epoch`،
`global_step`، `total_steps=19400`، `history` و `best_val_bpd` است، پس هر کدام
به‌تنهایی قابل resume یا ارزیابی مستقل‌اند.

## ۴. نتیجه‌ی عددی

| | ViT 52M | MV faithful port |
|---|---|---|
| best val BPD | **3.2049** (ep 200) | **3.9908** (ep 197) |
| val BPD پایانی | 3.2049 | 3.9929 |
| val NLL | 9.0163 | 8.9517 |
| val log-det | 5.8114 | 4.9588 |
| پارامتر | 51,901,184 | 51,597,376 |
| زمان | ۶h۴۹m (ادامه) / ۱۳h۰۸m تجمعی | ۴h۵۶m |
| نرخ | ۷۴۰ img/s | ۱۳۸۵ img/s |
| حافظه | ۱۰٫۷ GiB | ۱۰٫۱ GiB |

شکاف ۰٫۷۸۸ BPD در اپوک ۲۰۰؛ مسیر آن ۰٫۹۶۹ (ep 28) → ۱٫۱۹۸ (ep 50) →
۰٫۷۹۸ (ep 100) → ۰٫۷۸۸ (ep 200). تجزیه: NLL پورت ۰٫۰۶۵ بهتر، log-det آن
۰٫۸۵۳ بدتر.

## ۵. رویدادهایی که در لاگ‌ها رد دارند

1. **کرش اپوک ۷ ران MambaVision (2026-12-06 12:35)** — گرید نمونه به
   `torchvision` نیاز داشت که در venv مقصد نبود:
   `ModuleNotFoundError: No module named 'torchvision'` در
   `logs/stdout_200ep.log`. کرون در تیک ۱۲:۴۰ آن را دید، ری‌استارت کرد و ران از
   `step=679` ادامه یافت (`logs/watchdog.log`). بعد از نصب torchvision، اپوک ۱۴
   نمونه‌ها را سالم نوشت.
2. **ری‌استارت کامل ران MambaVision با batch بزرگ‌تر** — ران نخست با ۶۴×۱۶
   (۱۸۷ img/s، کارت ۳۹٪) متوقف و از صفر با ۵۱۲×۲ (۱۳۸۵ img/s) شروع شد. دلیل و
   اندازه‌گیری‌ها در `run_scripts/RUN_NOTES.md`.
3. **اصلاح `best_val_bpd` در ادامه‌ی ViT (2026-12-06 17:41)** — `last.pt` داخل
   حلقه و پیش از eval نوشته می‌شود، پس مقدار best یک اپوک عقب بود (۴٫۰۲۵۷ = اپوک
   ۲۷ به‌جای ۳٫۹۹۵۵ = اپوک ۲۸). `best.pt` اصلی بازگردانده و این دو فیلد در
   `last.pt` بازنویسی شد، سپس ران از اپوک ۳۰ ادامه یافت. جزئیات در
   `run_scripts/RUN_NOTES_VIT.md`.
4. **OOM در بنچمارک‌های ViT** با micro-batch ۲۵۶ و ۵۱۲ (۳۰٫۴ GiB تخصیصی)، که
   انتخاب ۶۴×۱۶ را تعیین کرد.

## ۶. بازتولید

```bash
# روی مقصد، محیط از قبل هست: ~/jet_run/venv (python 3.12.13، torch 2.15.0+cu134)
cd ~/jet_run
./venv/bin/python jet_mambavision_52m_original/train.py \
  --config jet_mambavision_52m_original/configs/tinyimagenet_mambavision_52m_original_200ep.json --device cuda:0
./venv/bin/python jet_tinyimagenet_52m/train.py \
  --config jet_tinyimagenet_52m/configs/tinyimagenet_52m_200ep_cs5090.json --device cuda:0
```

`resume: auto` در کانفیگ‌ها یعنی اجرای دوباره از آخرین چک‌پوینت ادامه می‌دهد،
نه از صفر. برای شروع تازه، پوشه‌ی `checkpoints/<run>` را خالی کنید.

## ۷. آنچه منتقل نشده

- خودِ محیط مجازی مقصد (`~/jet_run/venv`، ۴٫۳ GB): نسخه‌ها در همین فایل و در
  `requirements.txt` هر پروژه آمده‌اند؛ torch همان build محلی است.
- دیتاست: همان `datasets/tiny-imagenet-200` این ماشین است (۱۰۰٬۰۰۰ train و
  ۱۰٬۰۰۰ val JPEG، ۴۸۱ MB) و بایت‌به‌بایت همان چیزی است که روی مقصد کپی شد.