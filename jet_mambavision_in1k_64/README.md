# JET + MambaVision 52M — ImageNet-1k @ 64×64

این پوشه بازتولید **پروتکل مقالهٔ JET** (arXiv:2412.15129) روی ImageNet-1k در
رزولوشن 64×64 است، با conditioner نسخهٔ وفادارِ MambaVision که در
`jet_mambavision_52m_original/` ساخته شد. پوشهٔ مستقل است (کد، config و مسیر
خروجی خودش را دارد) تا اعداد این اجرا با اجرای Tiny-ImageNet قاطی نشود.

| | |
|---|---|
| داده | ImageNet-1k از پیش downsample‌شده، 1,281,167 آموزش / 50,000 اعتبارسنجی |
| رزولوشن | 64×64، بدون resize در زمان آموزش، بدون augmentation |
| ظرفیت | **16 coupling** (تصمیم این اجرا؛ مقاله در Table 3 از 64 استفاده کرده) |
| پارامترها | 51,597,376 |
| رژیم | AdamW، lr 3e-4، β2=0.95، cosine، batch مؤثر 1024، 200 epoch |
| خروجی | `outputs/jet_mambavision_in1k_64_200ep/` |

---

## ۰. اجرایی که الان روی باکس می‌دود: **۵۰ epoch**

به دستور اپراتور (۲۰۲۶-۱۲-۱۷ شب) این arm با config
`configs/imagenet1k_64_mambavision_50ep.json` و خروجی
`outputs/jet_mambavision_in1k_64_50ep/` اجرا می‌شود:

| کلید | ۲۰۰ epoch (پروتکل مقاله) | ۵۰ epoch (اجرای فعلی) |
|---|---|---|
| `train.epochs` | 200 | **50** |
| `eval_every_epochs` | 10 | **5** |
| `ckpt_every_epochs` | 10 | **5** |
| `output_dir` / `checkpoint_dir` | `*_200ep` | `*_50ep` |

`model`، `data` و `loss` **مو‌به‌مو یکی** است (با assert در زمان ساخت config
راستی‌آزمایی شد)، پس تنها چیزِ عوض‌شده طول schedule و چگالی لاگ است.

دو نکته که عدد را قابل‌دفاع نگه می‌دارد:

1. این یک **cosine کامل ۵۰ epoch** است (warmup = ۱۰٪ِ ۵۰، یعنی ۵ epoch) و نه
   بریدهٔ اجرای ۲۰۰ epoch. `train.py` موقع resume با گارد `total_steps`
   مخالفتِ تعداد step را hard-fail می‌کند، پس ترکیب شدنی نیست — و چون این arm
   هیچ checkpoint قبلی ندارد، ۵۰ از صفر شروع می‌شود.
2. عدد val این اجرا **با ردیف ۲۰۰ epoch مقاله قابل‌مقایسه نیست** (آن‌ها
   3.69/3.99). قابل‌مقایسه است با: arm ۵۰ epoch دیگر همین پروژه، و منحنی
   خودش. هر جدولی که این عدد را کنار ستون ۲۰۰ epoch بنشیند، باید ۵۰ بودنش را
   زیر جدول بگوید.

`warmup_percent` عوض نشده (۰٫۱)؛ یعنی شکل منحنی LR همان است، فقط مقیاس زمان
یک‌چهارم شده. تخمین: ~۹۲۰ ثانیه/epoch ⇒ **≈ ۱۲٫۷ ساعت** برای ۵۰ epoch.

---

## ۱. پروتکل، عیناً همان چیزی که مقاله می‌گوید

جملات مربوطه از مقاله و مکان اعمالشان در کد:

> *"For the optimizer we use AdamW … We set second momentum β2 parameter to 0.95
> to stabilize training. We use a cosine learning rate decay schedule."*

→ `configs/imagenet1k_64_mambavision.json`:
`optimizer: adamw`, `lr: 3e-4`, `betas: [0.9, 0.95]`, `weight_decay: 1e-5`,
`grad_clip: 1.0`, `decay: cosine`, `warmup_percent: 0.1`.

> *"To downsample Imagenet-1k images follow the standard protocol
> (Chrabaszcz et al., 2017)"*

→ داده **از قبل** در همان خانوادهٔ پیش‌پردازش‌ها است (بخش ۲). `data.MemmapImages`
هیچ resize‌ای انجام نمی‌دهد؛ اگر اندازهٔ فایل با `image_size` config نخواند،
**خطا می‌دهد** نه resize. این عمداً این‌طور است: resize خاموش، پروتکل را عوض می‌کند.

> *"Importantly, to make sure our results are comparable to the literature,
> we do not perform any data augmentations."*

→ در `data.py` هیچ transformی وجود ندارد. تنها کاری که روی پیکسل می‌شود
`x = I/127.5 − 1 + U(0, 1/127.5)` است (dequantization)، یکسان در آموزش و ارزیابی،
با generator ثابت تا هر تصویر در همهٔ epochها همان نویز را بگیرد و انتخاب
checkpoint تحت‌اللفظی قابل‌تکرار باشد.

> *"we use 200 epochs for ImageNet-1k"*

→ `train.epochs: 200`.

### BPD

`likelihood_terms` در `data.py` مقدار `log(127.5)` را **هر عنصر** اضافه می‌کند
(داخل جمع، قبل از تقسیم بر `D·ln2`) — همان قرارداد `big_vision`. اضافه‌کردن این
جمله بعد از جمع، `D` برابر خطا می‌دهد و عدد را غیرواقعی پایین می‌آورد.

کف مدل هویت‌دار (untrained) که در smoke تأیید شد: **8.51 bpd** — یعنی flow در
init دقیقاً identity است و عدد فقط از prior می‌آید.

---

## ۲. داده از کجا آمده و چطور ساخته شد

منبع: `datasets/ChocolateDave/imagenet-64` روی HuggingFace — build عمومی،
بدون gate، با همان تعداد ردیف ImageNet-1k (`train` = 1,281,167،
`val` = 50,000) و پیکسل‌های 64×64 داخل ستون `image` (auto-parquet). این همان
کلاس داده‌ای است که پروتکل Chrabaszcz تولیدش می‌کند؛ یعنی **ما** هیچ
downsample‌ای انجام نمی‌دهیم، پس هیچ تصمیمی دربارهٔ kernel رزامپلینگ نداریم.

ساخت memmap (روی ایستگاه کاری، چون jet5090 اینترانت است):

```bash
python jet_mambavision_in1k_64/prepare_data.py --kind parquet \
    --src datasets/_raw/imagenet-64 --out datasets/imagenet-1k-64 \
    --expect 64 --expect-train 1281167 --workers 12
```

خروجی: `datasets/imagenet-1k-64/{train,val}.npy` با dtype `uint8` و شکل
`(N, 64, 64, 3)`، کنارش `meta.json` که تعداد، شکل، sha256، مینیمم/ماکزیمم
پیکسل و میانگین هر کانال را روی **کل** آرایه (نه نمونه) ثبت می‌کند:

```text
train  n=1281167  mean_rgb=[122.7709, 116.746, 104.0937]  range=[0,255]  sha=716f93fbe0d8
val    n=  50000  mean_rgb=[120.7058, 114.8888, 102.3836]  range=[0,255]  sha=d63e7301c362
```

نکتهٔ صداقت: فایل‌های parquet خودِ ImageNet-1k **دوباره JPEG-encode** شده‌اند،
پس پیکسل‌های این build با خروجی خام اسکریپت Chrabaszcz مو به مو یکی نیست
(اختلاف در حد سطوح کوانتیزاسیون JPEG). میانگین‌های بالا با مقادیر مرجع
ImageNet-64 این family هم‌خوان است. اگر روزی لازم شد، نسخهٔ TF-AREA روی
`imagenet-1k-224-cache` همین سرور (`/home/cs/ViT-5/data/imagenet-1k-224-cache`،
۱٬۳۳۱٬۱۶۷ فایل) قابل ساخت است؛ آن مسیر عمداً فعلاً نرفته چون ۲۲۴→۶4 با TF
resize یعنی بازتولید خودِ پروتکل، نه استفاده از build آماده.

### چرا memmap

خواندن یک سطر تصادفی از memmap میکروثانیه طول می‌کشد و کل train split در page
cache می‌ماند، پس dataloader در ۱٫۲۸ میلیون تصویر/epoch گلوگاه نمی‌شود. تست شد:
`img/s` اندازهٔ فایل bound نبود (۱٬۳۰۰–۱٬۴۶۰ img/s با GPU خالی).

---

## ۳. مدل و عدد کلیدی: تعداد توکن ثابت است، نه تعداد پیکسل

`Jet` این الزام را دارد: `n_patches = (H/p)·(W/p)` و `patch_dim = 3p²`.
پس `patch_size` را جور انتخاب کرده‌ایم که **در هر دو رزولوشن دقیقاً 256 توکن**
باز شود — همان 16×16 که نسخهٔ Tiny-ImageNet داشت:

```text
image_dims 64×64 -> patch_size 4 -> n_patches 256, patch_dim 48  (D = 12,288)
image_dims 32×32 -> patch_size 2 -> n_patches 256, patch_dim 12  (D = 3,072)
```

نتیجه‌ای که برای مقایسهٔ سرعت Determinant است: هزینهٔ JET = توکن × coupling،
نه پیکسل. arm این پوشه با `jet_mambavision_in1k_32/` تقریباً همان wall-clock را
می‌گیرد. تفاوت پارامتر فقط −0.19% است (51,597,376 در برابر 51,498,880) و از
`patch_embed`/`final_proj` می‌آید، نه از backbone.

پیکربندی conditioner (بدون تغییر از `jet_mambavision_52m_original/`):

```text
couplings      16  (چرخهٔ [channels, channels, channels, channels, spatial] × ۳ + ۱)
backbone       MambaVision U-Net: dim 26, in_dim 32, depths [1,3,4,4],
               num_heads [2,4,8,16], window_size [8,8,14,7], d_state 8
scale          sigmoid(raw)×2.0 (scale_factor 2.0)
params         51,597,376   per coupling 3,224,836
identity@init  logdet = 0.0, inverse round-trip max err = 0.0
```

---

## ۴. اعتبارسنجی — همان کاری که مقاله می‌کند

`train.py` هر `eval_every_epochs` (این‌جا ۱۰) دو عدد می‌گیرد:

1. **mean BPD روی کل split اعتبارسنجی** (50,000 تصویر، `eval_max_images: null`).
2. **BPD روی `train[:4096]`** — همان «minitrain» که در config رسمی مقاله هست.

هر دو در `metrics.csv` با ستون‌های `val_bpd` و `minitrain_bpd` و در
`history.json` می‌نشینند؛ ستون `evaluated` نشان می‌دهد آن epoch واقعاً scored
شده یا مقدار از epoch قبلی carry شده. انتخاب checkpoint با `val_bpd` است.
FID یا Inception Score در مقالهٔ JET **وجود ندارد**؛ شبکه‌های نمونه در
`samples/` فقط بازبینی کیفی‌اند و طبق تجربهٔ این پروژه (تقریب بازگشت
`1×10⁻⁵` روی 20,000 تصویر) گرید بازسازی هیچ چیزی دربارهٔ کیفیت نمونه ثابت
نمی‌کند.

---

## ۵. اجرا

روی `jet5090` (تنها از طریق VPN دانشگاه):

```bash
cd /home/cs/jet_run
venv/bin/python jet_mambavision_in1k_64/train.py \
    --config jet_mambavision_in1k_64/configs/imagenet1k_64_mambavision.json \
    --device cuda:0
```

resume پس از قطع (watchdog همین کار را می‌کند):

```bash
venv/bin/python jet_mambavision_in1k_64/train.py \
    --config jet_mambavision_in1k_64/configs/imagenet1k_64_mambavision.json \
    --resume auto --device cuda:0
```

> هشدار که قبلاً این پروژه را گرفت: `--resume` scheduler را از نو می‌سازد. اگر
> `train.epochs` را عوض کنید، منحنی LR بی‌صدا عوض می‌شود و اجرا دیگر با بقیه
> قابل‌مقایسه نیست. برای ادامه دادن، epochs را دست نزنید.

smoke (۲ epoch، ۴۰۹۶ تصویر، در حد چند ثانیه):

```bash
venv/bin/python jet_mambavision_in1k_64/train.py \
    --config jet_mambavision_in1k_64/configs/imagenet1k_64_mambavision_smoke.json \
    --device cuda:0
```

`run_spec.json` کنار خروجی، همان لحظهٔ شروع، تمام تصمیم‌ها را ثبت می‌کند
(پارامترها، couplingها، `patch_size`، منبع داده، `augmentation: null`،
`dequant_scale: 127.5`، بهینه‌ساز و رژیم). هر عددی که در گزارش می‌آید باید از
همین فایل یا `metrics.csv` بازتولید شود.

---

## ۶. با چه عددی مقایسه می‌شود

این جدول از متن مقاله (`jet_standalone/2412.15129v1.pdf`) استخراج شده:

| منبع | ImageNet-1k 64×64 |
|---|---|
| Flow++ | 3.69 |
| Jet (Table 1، 64 coupling) | **3.656** |
| Jet pretrain‌شده روی I21k (Table 1) | 3.580 |
| بهترین ستون 16-coupling در ablation مقاله | **3.69** (dim 768) |
| 16 coupling، dim 512 | 3.77 |
| anchor داخلی: همین معماری روی Tiny-ImageNet 64×64، 200 ep | 3.9908 |

عدد هدف این اجرا ستون‌های **16 coupling** است، نه 3.656. مقاله برای نتایج اصلی
خودش ۶۴ coupling (و عمق/عرض ViT بیشتر) به کار برده؛ مقایسهٔ مستقیم عدد ما با
Table 1 یعنی مقایسه با مدلی ۴ برابر عمیق‌تر در بخش flow.

### سرعت

مقاله زمان را روی TPU v4 گزارش می‌کند، نه GPU انویدیا. پس:

- **عدد مطلق img/s قابل مقایسه با مقاله نیست.** آنچه مقایسه‌پذیر است:
  (الف) هر سه arm این پروژه روی **همان** RTX 5090، همان batch، همان 200 epoch،
  همان `mamba_ssm` هستند؛ (ب) مقایسه در ازای ظرفیت برابر (16 coupling،
  51.6M پارامتر، 256 توکن) با arm ViT-52M که از قبل روی همین باکس اجرا شده.
- بودجهٔ اندازه‌گیری‌شده از smoke (RTX 5090، micro-batch 512 × accum 2، bf16):
  **0.70 s/step ⇒ ~1,400 img/s ⇒ ~۹۱۵ ثانیه/epoch ⇒ 200 epoch ≈ 53 ساعت.**
  این عدد با اجرای 200-epoch Tiny-ImageNet همین مدل (89 s/epoch) هم‌خوان است.

### سادگی معماری

در برابر conditioner ViT مقاله، arm ما یک U-Net چندمرحله‌ای MambaVision است
که نیمهٔ اسکن خطی (Mamba) و نیمهٔ attention پنجره‌ای را در هر stage تقسیم
می‌کند؛ تعداد coupling، تعداد توکن و `patch_dim` ثابت مانده‌اند، پس هر تفاوت
در BPD یا img/s را می‌توان به conditioner نسبت داد — به شرط اینکه
`effective batch` (۱۰۲۴) و تعداد epoch عوض نشود.

---

## ۷. محدودیت‌هایی که باید در گزارش بیایند

1. **BatchNorm به batch حساس است.** micro-batch 512 برای قابل‌مقایسه ماندن با
   اجرای Tiny-ImageNet دست‌نخورده مانده؛ کوچک‌کردنش سرعت را بالا می‌برد ولی
   عدد BPD را عوض می‌کند.
2. **بدون augmentation، طبق پروتکل.** پس این اعداد را نمی‌توان با اجراهایی که
   augmentation داشته‌اند مقایسه کرد.
3. **منبع داده pre-downsample است** و kernel رزامپلینگِ upstream قابل راستی‌آزمایی
   نیست (بخش ۲).
4. **ظرفیت 16 coupling** — تصمیم صریح این اجراست، نه انتخاب مقاله.
5. **ImageNet-21k از دامنه بیرون است** (با تصمیم کاربر)، پس عدد Jet(I21k) برای
   این اجرا قابل ادعا نیست.
