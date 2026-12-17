# FLoMA — Flow + Mamba

FLoMA یک مدل دو بخشی با likelihood دقیق است:

- **بخش اول:** همان flow مامبایی موجود (`jet_mambavision_52m_original`)، ۵۱٬۵۹۷٬۳۷۶ پارامتر،
  کوپلینگ ۱۶ لایه، conditioner دوجهتهٔ MambaVision. این بخش دست‌نخورده کپی شده است.
- **بخش دوم:** یک prior مامبای علّی جدید روی ۲۵۶ توکن لاتنت، با سرِ گاوسی تمام‌کوواریانس
  (۴۸ میانگین + ۱۱۷۶ درایهٔ مثلثی = ۱۲۲۴ خروجی). در init دقیقاً `N(0,I)` است.

هر دو بخش با **یک تابع هدف و یک بهینه‌ساز، هم‌زمان** آموزش می‌بینند:

```
BPD = [ -log p2(z) - logdet J1 + D * ln(127.5) ] / (D * ln 2),   D = 256 * 48 = 12288
```

هیچ فریزی، هیچ لاتنت پخته‌شده، هیچ `detach`ی و هیچ آموزش مرحله‌ای وجود ندارد.

## وضعیت

| فاز | وضعیت | نتیجه |
|---|---|---|
| P0 — هشت دروازهٔ صحت | **پاس (۸/۸)** | `reports/p0_gates.json` |
| P1 — smoke ۳۲ استپی | **پاس** | val BPD ۷٫۱۹۴۴ بعد از ۳۲ استپ (فقط sanity) |
| P2 — ران نهایی ۲۰۰ اپوکی | **preflight پاس** | `scan=fused`، peak ۱۷٫۳GB، ۳٫۳s/step → ~۱۸–۲۰h |

### نتیجهٔ P0

```
PASS  1_identity_flow: max|z-patch|=0.0, max|logdet|=0.0
PASS  2_identity_prior: max|mu|=0.0, max|L-I|=0.0
PASS  3_gaussian_nll: max relative error 2.2e-07
PASS  4_init_bpd: 8.5517 on 256 val images (raw-patch floor)
PASS  5_causal_leakage: change at t<=j = 0.0, after j = 0.59
PASS  6_gradients: all params have grads; flow and prior both nonzero
PASS  7_inverse_roundtrip: max error 0.0
PASS  8_random_latent_decode: finite, max|image|=4.43
```

**نکتهٔ مهم دربارهٔ عدد دروازه:** کفِ init در FLoMA **۸٫۵۵** است، نه ۸٫۹۵۱۷. عدد ۸٫۹۵۱۷
کفِ لاتنت stage-1 است (۱٫۹۵۷۶ + ۶٫۹۹۴۱)؛ FLoMA روی پچ خام شروع می‌کند و NLL گاوسی پچ‌ها
۱٫۵۵۷۳ است. اگر در این پروژه عدد ۳٫۹۹ دیدید، یعنی flow از پیش آموزش‌دیده یا لاتنت پخته وارد شده
است. اندازه‌گیری P0: `1.5573 + 6.9941 = 8.5514`.

## اجرای نهایی روی jet5090

کد را روی remote بفرست (اگر از قبل آنجاست، این را رد کن):

```bash
rsync -av --exclude '__pycache__/' --exclude 'checkpoints/' --exclude 'outputs/' \
  floma/ jet5090:~/jet_run/floma/
```

بعد روی remote:

```bash
ssh jet5090
cd ~/jet_run
~/jet_run/venv/bin/python -c "import mamba_ssm; print(mamba_ssm.__version__)"
```

کرنل روی remote نصب شده است: `mamba_ssm 2.2.6.post3` که از سورس با `-std=c++20` ساخته شد و
`__init__` آن به `selective_scan_fn` محدود شد (چون `Mamba3`/tilelang و `transformers`/triton
لازم نیستند). preflight: `scan=fused`، peak `17.3 GB`، `3.3 s/step`.

```bash
screen -dmS floma bash -lc 'PYTHON=$HOME/jet_run/venv/bin/python bash $HOME/jet_run/floma/scripts/run_joint.sh'
screen -ls
```

`resume: auto` یعنی همین فرمان از `last.pt` ادامه می‌دهد؛ الان از epoch 58. برای دیدن/پیوستن:
`screen -r floma`. لاگ با `tee -a` نوشته می‌شود، پس resume لاگ قبلی را پاک نمی‌کند.

برای ری‌استارت خودکار بعد از قطعی:

```bash
crontab -e
# */10 * * * * /home/cs/jet_run/floma/scripts/watchdog.sh >> /home/cs/jet_run/floma_watchdog.log 2>&1
```

اگر venv از نو ساخته شد، kernel را با اسکریپت آفلاین بازسازی کن (نیاز به nvcc و wheelhouse
محلی دارد؛ PyPI روی remote قابل استفاده نیست):

```bash
bash floma/scripts/install_mamba.sh
```

## پیکربندی نهایی (L)

| مؤلفه | مقدار |
|---|---|
| بخش اول | ۵۱٬۵۹۷٬۳۷۶ پارامتر، بدون تغییر |
| بخش دوم | `width=640`, `depth=16`, `d_state=8`, `expand=2` → ۴۲٬۶۰۰٬۰۰۰ پارامتر |
| کل | ~۹۴٫۲M |
| داده | Tiny-ImageNet کامل: ۱۰۰٬۰۰۰ train / ۱۰٬۰۰۰ val، ۶۴×۶۴ |
| batch | 512 × accum 2 = 1024 مؤثر، ۹۷ استپ در اپوک |
| اپوک | ۲۰۰، cosine، warmup 10%، lr 3e-4 |
| prior chunk | 32 + gradient checkpointing (برای حافظه؛ نه فریز) |

preflight با همین تنظیمات: peak `17.3 GB`، `3.3 s/step`. اگر باز هم حافظه تنگ شد،
`batch_size=256, grad_accum=4` (effective batch همان ۱۰۲۴ می‌ماند).

## کرنل — چرا `--scan auto` مهم است

اسکن حلقه‌ای `selective_scan_loop` برای صحت و batch کوچک است، نه برای micro-batch 512.
اندازه‌گیری روی RTX 3060:

| اسکن | batch | s/step | حافظه |
|---|---|---|---|
| `MambaMixer` مثلثی | ۴ | ۰٫۷۰ | ۹٫۷۴ GB |
| همان | ۸–۱۶ | — | OOM |
| حلقهٔ پایتونی | ۱۶ | ۱٫۵۴ | ۳٫۹۸ GB |
| همان | ۳۲ | ۲٫۶۳ | ۷٫۸۳ GB |
| همان | ۶۴ | — | OOM |

اندازه‌گیری preflight روی 5090 (batch 512×2، `prior_chunk=32`، fused scan، 94.2M):
`3.3 s/step`، ۹۷ استپ در اپوک، `peak_gpu_memory=17.3 GB` → **~۱۸–۲۰ ساعت** برای ۲۰۰ اپوک
(به‌همراه eval 10k). این عدد اندازه‌گیری‌شده است، نه تخمین.
بدون kernel فیوزشده، ران ۲۰۰ اپوکی را شروع نکن.

## smoke محلی

```bash
python floma/src/p0_gates.py --config floma/configs/smoke.json \
    --device cuda:1 --images 256 --batch-size 8

python floma/src/train.py --config floma/configs/smoke.json \
    --device cuda:1 --limit-steps 32 --max-train-images 0 \
    --max-val-images 128 --no-resume
```

`smoke.json` و `floma_m.json` فقط برای probe محلی‌اند؛ `floma_final.json` نسخهٔ نهایی است.

## فایل‌ها

```
floma/
  DESIGN.html                 سند معماری
  README.md                   همین فایل
  configs/
    floma_final.json          ران نهایی: flow 51.6M + prior 42.6M = 94.2M
    floma_m.json              probe: flow 51.6M + prior 20.8M = 72.4M
    smoke.json                همان probe، دادهٔ کم، ۱ اپوک
  src/
    jet.py                    کپی بخش اول (بدون تغییر)
    mambavision.py            کپی conditioner (بدون تغییر)
    data.py                   کپی loader + dequantize (فقط PROJECT_ROOT اصلاح شد)
    prior.py                  بخش دوم + dispatch اسکن fused/loop
    floma.py                  wrapper: bits_per_dim + prior_chunk
    train.py                  آموزش مشترک + --scan auto|loop|fused
    p0_gates.py               هشت دروازهٔ صحت
  scripts/
    run_joint.sh              اجرای ران نهایی L
    status.sh                 خلاصهٔ metrics
  checkpoints/  outputs/  reports/
```

## قیدها

- بخش اول عمداً دست‌نخورده است تا تنها متغیر آزمایش، بخش دوم و آموزش مشترک باشد.
- بخش دوم علّی است، ولی **فقط** داخل ماژول جدید؛ MambaVision در بخش اول دوجهته می‌ماند.
- هیچ لاتنتی ذخیره نمی‌شود؛ `z` هر استپ از تصویر ساخته می‌شود.
- `prior_chunk` برای شکستن بُعد batch است، نه برای فریز کردن یا مرحله‌بندی.
- `floma_final.json` هیچ `max_train_images`/`limit_steps` ندارد؛ ران کامل است.