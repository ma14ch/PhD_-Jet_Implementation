# JET + MambaVision — CelebA @ 64×64 ۸بیتی با ۳۲ لایه‌ی coupling

ساخته‌شده 2026-12-26. این arm دو خلأ را هم‌زمان می‌بندد:

- در `jet_mambavision_celeba64/` هم‌زمان با رفتن به ۶۴×۶۴، داده سه‌بیتی هم شده بود؛ اینجا
  داده **۸بیتی** است، پس مقایسه‌ی «۳۲×۳۲ در برابر ۶۴×۶۴» بدون آلایش بیت‌عمق ممکن می‌شود.
- در `jet_mambavision_celeba32_c32/` couplingها ۳۲ تاست؛ اینجا همان ۳۲ coupling و همان
  بودجه‌ی **۳۱٬۶۰۰ گام** (۲۰۰ epoch × ۱۵۸) حفظ شده تا فقط رزولوشن/پچ فرق کند.

کد این پوشه **بایت‌به‌بایت** کپی `jet_mambavision_celeba64/` است (که خودش نسخه‌ی
تعمیم‌یافته‌ی `dequant_scale` و رفع باگ resume را دارد)؛ تفاوت فقط در config و نام
خروجی‌هاست (§۳).

## ۱. پارامترها (اندازه‌گیری‌شده، نه از docstring)

`build_model` روی CPU ساخته و شمارش شد:

| جزء | مقدار |
|---|---|
| کل پارامترهای تمرین‌پذیر | **103,194,752** |
| تعداد coupling | 32 |
| پارامتر هر coupling | 3,224,836 (هر ۳۲ تا برابر) |
| ۳۲ × 3,224,836 | 103,194,752 |
| چرخه‌ی coupling | `CCCCS` ×۶ + `CC` → ۲۶ channel + ۶ spatial |
| `spatial_coupling_projs` | هر شش الگو یک‌بار: `checkerboard`, `checkerboard-inv`, `vstripes`, `vstripes-inv`, `hstripes`, `hstripes-inv` |
| `patch_size` / شبکه‌ی توکن | 4 روی 64×64 → 16×16 = **256 توکن** |
| عرض توکن / `patch_dim` | 48 (= 3·4²) → `D = 12,288` |
| backbone | `dim=26`, `depths=[1,3,4,4]`, `num_heads=[2,4,8,16]`, `in_dim=32` |
| AdamW | lr 3e-4، β=[0.9, 0.95]، wd 1e-5، clip 1.0، warmup 10% + cosine |
| batch | micro 512 × accum 2 = مؤثر **1024** |
| schedule | **200 epoch × 158 گام = 31,600 گام** (هم‌گام با `celeba32_c32`) |

**بررسی identity-init روی CPU:** روی ورودی ۲×64×64×3، `logdet = 0.0` و
`reconstruction MSE = 0.0`.

## ۲. داده — `datasets/celeba-64-8bit/`

از همان `datasets/_raw/celeba` (flwrlabs/celeba، ۲۵ شارد parquet) با همان دستور arm
سه‌بیتی ساخته شد، فقط `--bits 8`:

```bash
python jet_mambavision_celeba64_8bit_c32/prepare_data.py --kind celeba \
    --src datasets/_raw/celeba --out datasets/celeba-64-8bit \
    --expect 64 --crop 160 --bits 8 --shuffle-seed 0 --expect-train 162770
```

```text
train.npy (162770, 64, 64, 3)  mean_rgb=[130.9602, 106.5495, 93.7071]  sha256[:12]=df51297754c9
val.npy   ( 19867, 64, 64, 3)  mean_rgb=[132.0164, 107.3075, 94.3603]  sha256[:12]=ac63a68cbe05
test.npy  ( 19962, 64, 64, 3)  mean_rgb=[129.1839, 104.695,  91.9544]  sha256[:12]=212975c46ea4
build = 132.8 s · crop=160 · resample=BOX · shuffle_seed=0 · quantize_bits=8 (بدون کوانتیزه)
```

`test.npy` در هیچ configی نیامده و دست‌نخورده است. کل ۲٫۴ گیگابایت dataset در
2026-12-26 روی `jet5090:/home/cs/jet_run/datasets/celeba-64-8bit/` هم rsync شد.

## ۳. diff با `jet_mambavision_celeba64/`

فایل‌های کد **بایت‌به‌بایت** یکسان‌اند (`cmp` برابر): `jet.py` · `mambavision.py` ·
`data.py` · `evaluate.py` · `sample.py` · `train.py` · `__init__.py` ·
`requirements.txt` · `prepare_data.py` · `fetch_data.sh` · `write_manifest.py` ·
`celeba_manifest.tsv`.

| فایل | تغییر |
|---|---|
| `configs/celeba64_8bit_c32_mambavision_200ep.json` | `coupling_layers: 16 → 32`، `loss.dequant_scale: 3.5 → 127.5` (۸بیتی)، `data.root → datasets/celeba-64-8bit`، `epochs: 100 → 200`، `output_dir`/`checkpoint_dir` جدید |
| `configs/celeba64_8bit_c32_smoke.json` | همان تغییرات مدل/داده روی smoke: ۲ epoch، 4096 train / 512 val، `num_workers=4` |
| `scripts/watchdog_celeba64_8bit_c32.sh`, `scripts/test_watchdog_gates.sh` | نسخه‌ی نام‌گذاری‌شده؛ gate 5 علاوه بر armهای قبلی `celeba32|celeba64|celeba32_c32` را هم foreign trainer حساب می‌کند؛ TARGET_EPOCHS=200 |
| `README.md` | همین فایل |

## ۴. اعتبارسنجی روی jet5090 — 2026-12-26

**دود ۲ اپوک** (`outputs/jet_mambavision_celeba64_8bit_c32_smoke/`، هم‌گام به local):

```text
init gate: val_bpd=8.5631 on 64 images
params=103,194,752  micro_batch=512 x accum=2 = effective 1024
ep 1  train 8.5726  val 8.4625  val_logdet 0.1052  latent_std 0.583  minitrain 8.4670
ep 2  train 8.4803  val 8.3474  val_logdet 0.1845  latent_std 0.542  minitrain 8.3501
run finished best_val_bpd=8.3474 (wall 0h00m)
```

گرید نمونه و بازسازی epoch 2 سالم است (نه black/NaN) و در
`outputs/jet_mambavision_celeba64_8bit_c32_smoke/samples/` قرار دارد.

**گیت‌های واچ‌داگ:** T2–T6 (روی root ساختگی، بدون GPU) → **17/17 PASS** روی باکس؛
T1 (stand-down روی ران زنده) بعد از اینکه ران واقعاً زنده شد معنا دارد.

## ۵. اجرا (هنوز launch نشده)

کد و داده روی `jet5090:/home/cs/jet_run/` هستند؛ خودِ ران هنوز شروع نشده. فرمان کامل
از صفر:

```bash
ssh jet5090
cd /home/cs/jet_run
mkdir -p logs
screen -dmS celeba64_8bit_c32 bash -lc "cd /home/cs/jet_run && export PYTHONUNBUFFERED=1 && ./venv/bin/python jet_mambavision_celeba64_8bit_c32/train.py --config jet_mambavision_celeba64_8bit_c32/configs/celeba64_8bit_c32_mambavision_200ep.json --device cuda:0 --resume auto >> logs/celeba64_8bit_c32.out 2>&1"
```

واچ‌داگ (اختیاری، مثل armهای قبل):

```bash
ssh jet5090 '(crontab -l 2>/dev/null | grep -v watchdog_celeba64_8bit_c32; echo "*/5 * * * * /home/cs/jet_run/jet_mambavision_celeba64_8bit_c32/scripts/watchdog_celeba64_8bit_c32.sh") | crontab -'
ssh jet5090 'touch /home/cs/jet_run/logs/celeba64_8bit_c32.stop'   # خاموش‌کردن واچ‌داگ
```

- چک پیشرفت: `ssh jet5090 'tail -1 /home/cs/jet_run/outputs/jet_mambavision_celeba64_8bit_c32_200ep/train.log'`
- `epochs` را وسط ران عوض نکنید (گارد `total_steps` در resume رد می‌کند).
- هزینه‌ی گام با ۳۲ coupling روی ۳۲×۳۲ برابر arm `celeba32_c32` است (همان ۲۵۶ توکن؛
  فقط `patch_dim` از ۱۲ به ۴۸ و `D` از ۳۰۷۲ به ۱۲۲۸۸ رفته) — انتظار ~۱۵–۱۶ ساعت برای
  ۲۰۰ epoch، با توجه به اشتراک کارت.
