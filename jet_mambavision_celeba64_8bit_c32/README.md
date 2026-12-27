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

**گیت‌های واچ‌داگ:** پس از زنده‌شدن ران، کل هارنس `scripts/test_watchdog_gates.sh`
(شامل T1 روی ران زنده) → **19/19 PASS** روی باکس.

## ۵. نتیجه‌ی نهایی ران (پایان‌یافته)

ران از 2026-12-26 11:46:02 تا 2026-12-27 02:16:59 (وقت باکس) — **200/200 epoch در 14h25m**،
best **val BPD 3.5638 در epoch 180**، مقدار نهایی epoch 200: `3.5644` (`nll 9.0416`,
`logdet 5.4772`, `latent_std 1.0001`, `recon_mse 1.7e-5`).

مسیر val_bpd نقطه‌های ارزیابی‌شده: ep1 8.3902 → ep10 4.5100 → ep30 3.9739 → ep50 3.7957
→ ep100 3.6460 → ep150 3.5763 → ep180 **3.5638** → ep200 3.5644.

- **واچ‌داگ دو بار ران را بازنشانی کرد** (`relaunched … epoch=32` در 14:00 و `epoch=83` در
  17:45 وقت باکس)؛ در `logs/celeba64_8bit_c32.out` هیچ Traceback نیست، پس کشته‌شدن بیرونی
  بوده (احتمالاً OOM کارت مشترک). هر دو بار resume تمیز کار کرد و ردیف‌های metrics بدون
  پرش ادامه یافتند (epoch 1..200 پیوسته).
- واچ‌داگ در crontab با `*/5` نصب است و پس از رسیدن به 200 خودش stand down کرد.
  ```bash
  ssh jet5090 'tail -1 /home/cs/jet_run/outputs/jet_mambavision_celeba64_8bit_c32_200ep/train.log'
  ssh jet5090 'touch /home/cs/jet_run/logs/celeba64_8bit_c32.stop'
  ```
- مقایسه‌ی هم‌بودجه با `celeba32_c32` (همان ۳۲ coupling، همان ۸بیت، همان ۳۱٬۶۰۰ گام):
  best val BPD از **3.9171 (32×32)** به **3.5638 (64×64)** رسید، ۰٫۳۵۳ بیت بر بُعد بهتر.
- **نمونه‌ها:** بازسازی‌ها تقریباً بی‌نقص‌اند، اما گریدهای بی‌شرط (seed 0) در epoch 180/200
  فقط چهره‌های محو/لکه‌دار نشان می‌دهند — از این نظر ضعیف‌تر از نمونه‌های `celeba32_c32`
  در epoch 200 هستند، هرچند BPD بهتری دارند. گریدهای بزرگ‌شده‌ی ×4 و مقایسه‌ی
  واقعی/نمونه در `outputs/jet_mambavision_celeba64_8bit_c32_200ep/samples/`:
  `upscaled_samples_epoch_0200_x4_{nearest,lanczos}.png` و
  `compare_real_vs_samples_epoch_0200_x4_{nearest,lanczos}.png`.
