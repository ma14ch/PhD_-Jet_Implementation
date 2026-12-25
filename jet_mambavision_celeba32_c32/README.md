# JET + MambaVision — CelebA @ 32×32 با ۳۲ لایه‌ی coupling

همان arm `jet_mambavision_celeba32/` است با یک تفاوت معماری: `coupling_layers` از
**16 به 32** دوبرابر شده است. پوشه‌ی جدید ساخته شد تا arm 16‌لایه دست‌نخورده و
مقایسه کنترل‌شده بماند. انگیزه‌ی دوبرابر کردن، سقف حجم log-det است: هر coupling
حداکثر `L/2` بیت بر بُعد جابه‌جا می‌کند، پس سقف از ۸ بیت (L=16) به **۱۶ بیت بر بُعد**
(L=32) می‌رسد — و `logdet_frac` بین دو L قابل مقایسه نیست.

## ۱. پارامترها (اندازه‌گیری‌شده، نه از docstring)

`build_model` روی CPU ساخته و شمارش شد:

| جزء | مقدار |
|---|---|
| کل پارامترهای تمرین‌پذیر | **102,997,760** |
| تعداد coupling | 32 |
| پارامتر هر coupling | 3,218,680 (هر ۳۲ تا برابر) |
| ۳۲ × 3,218,680 | 102,997,760 ← دقیقاً دوبرابر arm 16‌لایه (51,498,880) |
| چرخه‌ی coupling | `CCCCS` ×۶ + `CC` → ۲۶ channel + ۶ spatial |
| `spatial_coupling_projs` | هر شش الگو یک‌بار مصرف می‌شوند: `checkerboard`، `checkerboard-inv`، `vstripes`، `vstripes-inv`، `hstripes`، `hstripes-inv` |
| `patch_size` / شبکه‌ی توکن | 2 روی 32×32 → 16×16 = **256 توکن** |
| عرض توکن / `patch_dim` | 12 (= 3·2²) → `D = 3,072` |
| backbone | `dim=26`, `depths=[1,3,4,4]`, `num_heads=[2,4,8,16]`, `in_dim=32` |
| AdamW | lr 3e-4، β=[0.9, 0.95]، wd 1e-5، clip 1.0، warmup 10% + cosine |
| batch | micro 512 × accum 2 = مؤثر **1024** |
| schedule | **200 epoch × 158 گام = 31,600 گام** |

> توجه: در arm 16‌لایه فقط ۳ الگوی temporal از لیست شش‌تایی مصرف می‌شد
> (`checkerboard`, `checkerboard-inv`, `vstripes` چون `spatial_coupling_projs` با
> اندیس مصرف می‌شود و ۳ لایه spatial وجود داشت). در L=32 دقیقاً ۶ لایه spatial داریم
> و هر ۶ الگو — از جمله stripes افقی — یک‌بار می‌آیند. یعنی تفاوت دو arm فقط «تعداد
> لایه» نیست؛ تنوع الگوی spatial هم بیشتر می‌شود و باید در تفسیر مقایسه لحاظ شود.

**بررسی identity-init روی CPU:** روی ورودی تصادفی ۲×32×32×3، `logdet = 0.0` و
`reconstruction MSE = 0.0` — همان مقداردهی همانی مورد انتظار.

## ۲. داده

همان `datasets/celeba-32/` arm مبنا، بدون هیچ تغییری:

```text
train.npy (162770, 32, 32, 3)  val.npy (19867, 32, 32, 3)  test.npy (19962, 32, 32, 3)
sha256(train)[:12]=0d29956b94fb · sha256(val)[:12]=67c008106358 · shuffle_seed=0
crop=160 · resample=BOX · اختلاف با arm مبنا صفر (rsync کامل در 2026-12-25)
```

`test.npy` هنوز در هیچ configی نیامده و دست‌نخورده است. جزئیات ساخت داده در
`jet_mambavision_celeba32/README.md` آمده و تکرار نمی‌شود.

## ۳. diff با `jet_mambavision_celeba32/`

فایل‌های زیر **بایت‌به‌بایت** کپی شده‌اند (`cmp` برابر):
`jet.py` · `mambavision.py` · `data.py` · `evaluate.py` · `sample.py` · `__init__.py` ·
`requirements.txt` · `prepare_data.py` · `fetch_data.sh` · `write_manifest.py` ·
`celeba_manifest.tsv`.

| فایل | تغییر |
|---|---|
| `configs/celeba32_c32_mambavision_200ep.json` | `coupling_layers: 16 → 32` و دو مسیر `output_dir`/`checkpoint_dir` (بقیه‌ی کلیدها با diff JSON یکسان) |
| `configs/celeba32_c32_smoke.json` | همان دو تغییر روی smoke: ۲ epoch، 4096 train / 512 val |
| `train.py` | فقط باگِ resume از `jet_mambavision_celeba64/train.py` منتقل شد: بازسازی `last_validation/last_minitrain/val_at_epoch` از `history` هنگام resume و اختیاری‌شدن بلوک `val_*` در ردیف history. بدون آن، relaunch واچ‌داگ در اپوکِ غیرارزیابی با `AttributeError` می‌مرد (r/w حلقه‌ی آموزش، زیان و مدل هیچ تغییری ندارد) |
| `scripts/watchdog_celeba32_c32.sh`, `scripts/test_watchdog_gates.sh` | نسخه‌ی نام‌گذاری‌شده‌ی arm جدید؛ gate 5 علاوه بر armهای قبلی، `celeba32` و `celeba64` را هم foreign trainer حساب می‌کند |
| `README.md` | همین فایل |

## ۴. اعتبارسنجی روی jet5090 — 2026-12-25

**دود ۲ اپوک** (`outputs/jet_mambavision_celeba32_c32_smoke/`، هم‌گام به local):

```text
params=102,997,760  micro_batch=512 x accum=2 = effective 1024
init gate: val_bpd=8.5547 on 64 images
ep 1  train 8.5650  val 8.4538  val_logdet 0.1143  latent_std 0.584  minitrain 8.4587
ep 2  train 8.4746  val 8.3407  val_logdet 0.2004  latent_std 0.553  minitrain 8.3432
run finished best_val_bpd=8.3407 (wall 0m01s)
```

fast path سالم است (نه black/NaN): گرید نمونه و `latents_epoch_0002.pt` هم در
`outputs/jet_mambavision_celeba32_c32_smoke/samples/` هستند.

**گیت‌های واچ‌داگ:** `scripts/test_watchdog_gates.sh` → **19/19 PASS** روی باکس.

## ۵. اجرای زنده

از 2026-12-25 13:46:27 (وقت باکس) داخل `screen` به نام `celeba32_c32` روی `cuda:0`
وارد اجرا شد (`logs/celeba32_c32.out`). آمار بعد از ~۵۰ گام:

```text
step_time=1.75-1.80 s/step   img/s=568-584   gpu=18.47 GiB (RSS process 20.5 GiB)
ETA ≈ 16h برای 200 epoch (≈ 16.3h + 20 نقطه‌ی eval)
```

این زمان‌ها **با اشتراک کارت** اندازه‌گیری شده‌اند: کاربر دیگرِ باکس (`math`) همان
لحظه چند worker روی همین 5090 داشت (~5–15 GiB، util نزدیک 100٪). arm 16‌لایه در
تنهایی 0.72–0.74 s/step و 1447 img/s داشت؛ دوبرابر شدن لایه‌ها تقریباً دوبرابر
هزینه‌ی گام و تقریباً دوبرابر حافظه‌ی فعال‌سازی می‌خواهد (هر ۳۲ لایه فعال‌سازی
را برای backward نگه می‌دارد): 18.5 GiB فعال در برابر 9.28 GiB arm مبنا. با ~۵ GiB
کاربر دیگر، از 32.6 GiB کارت حدود 6 GiB آزاد می‌ماند؛ اگر آن‌ها بار را بیشتر کنند
ریسک OOM روی اشتراکی وجود دارد. در صورت کشته‌شدن، واچ‌داگ از `last.pt` ادامه می‌دهد.

```bash
ssh jet5090 'tail -1 /home/cs/jet_run/outputs/jet_mambavision_celeba32_c32_200ep/train.log'
ssh jet5090 'screen -ls | grep celeba32_c32'
ssh jet5090 'touch /home/cs/jet_run/logs/celeba32_c32.stop'   # خاموش‌کردن واچ‌داگ
ssh jet5090 'rm    /home/cs/jet_run/logs/celeba32_c32.stop'   # روشن‌کردن دوباره
```

واچ‌داگ در crontab با `*/5` نصب است؛ گیت‌ها همان شش‌تا هستند (flock، فایل توقف،
رسیدن `metrics.csv` به ۲۰۰، ران زنده/screen، تریمر دیگر، ترمز حلقه‌ی کرش).
`epochs` را وسط ران عوض نکنید (گارد `total_steps` در resume آن را رد می‌کند).
