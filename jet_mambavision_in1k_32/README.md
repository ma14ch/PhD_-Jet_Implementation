# JET + MambaVision 52M — ImageNet-1k @ 32×32

بازتولید پروتکل JET (arXiv:2412.15129) روی ImageNet-1k در 32×32، با همان
conditioner وفادار MambaVision که در `jet_mambavision_in1k_64/` است؛ تنها چیزی
که عوض شده رزولوشن ورودی و `patch_size` است.

| | |
|---|---|
| داده | ImageNet-1k از پیش downsample‌شده روی 32×32، 1,281,167 / 50,000 |
| رزولوشن | 32×32، بدون resize در زمان آموزش، بدون augmentation |
| ظرفیت | **16 coupling** |
| پارامترها | 51,498,880 |
| رژیم | AdamW، lr 3e-4، β2=0.95، cosine، batch مؤثر 1024، 200 epoch |
| خروجی | `outputs/jet_mambavision_in1k_32_200ep/` |

---

## ۰. اجرایی که الان روی باکس می‌دود: **۵۰ epoch**

به دستور اپراتور (۲۰۲۶-۱۲-۱۷ شب) این arm با
`configs/imagenet1k_32_mambavision_50ep.json` و خروجی
`outputs/jet_mambavision_in1k_32_50ep/` اجرا می‌شود. فقط پنج کلیدِ `train`
نسبت به config ۲۰۰ epoch عوض شده (`epochs` 50، `eval_every_epochs` 5،
`ckpt_every_epochs` 5، `output_dir`، `checkpoint_dir`)؛ `model`، `data` و
`loss` مو‌به‌مو یکی‌اند (assert در زمان ساخت).

**هشدار تفسیر:** ۵۰ epoch یعنی یک cosine کامل ۵۰ epoch (warmup = ۱۰٪ِ ۵۰)، نه
بریدهٔ اجرای ۲۰۰ epoch. پس val BPD آن را نمی‌توان کنار ردیف ۲۰۰ epoch مقاله
(3.99 برای ستون 32×32 با 16 coupling) گذاشت؛ مقایسهٔ درست، با arm ۵۰ epoch
دیگرِ همین پروژه و با منحنی خودش است. از آنجا که هزینهٔ این اجرا به تعداد توکن
بستگی دارد نه پیکسل (§۱)، بودجه‌اش هم تقریباً همان ۱۲٫۷ ساعتِ arm 64×64 است —
یعنی ۵۰ epoch روی هر دو رزولوشن با هم ≈ ۲۵ ساعت RTX 5090.

---

## ۱. نکته‌ای که این arm ثابت می‌کند: 32×32 ارزان‌تر نیست

`Jet` الزام دارد `n_patches = (H/p)·(W/p)` و `patch_dim = 3p²`. برای اینکه
تعداد توکن با نسخهٔ مرجع مقاله یکی بماند، `patch_size` را در هر رزولوشن جور
انتخاب کرده‌ایم که **همیشه 256 توکن** (شبکهٔ 16×16) باز شود:

```text
این arm    32×32 -> patch_size 2 -> n_patches 256, patch_dim 12  (D = 3,072)
arm 64×64  64×64 -> patch_size 4 -> n_patches 256, patch_dim 48  (D = 12,288)
```

یعنی backbone در هر دو اجرا روی همان شبکهٔ 16×16 کار می‌کند و تنها چیزی که
کوچک شده ابعاد بردار هر توکن است. زمان اندازه‌گیری‌شده روی RTX 5090
(micro-batch 512 × accum 2، bf16):

```text
0.70 s / optimizer step   ⇒   ~1,400 img/s   ⇒   ~915 s / epoch   ⇒   200 epoch ≈ 53 h
```

که در همان حد اجرای 64×64 است. دلیلش این است که هزینهٔ JET را
**توکن × coupling** تعیین می‌کند، نه تعداد پیکسل. اگر نصف رزولوشن را واقعاً
ارزان‌تر می‌خواستیم باید شبکهٔ توکن را هم نصف می‌کردیم (پس patch_size را ثابت
می‌گذاشتیم و `n_patches` به 64 می‌فتاد) — ولی آن‌وقت ظرفیت و تعداد توکن با
مقاله یکی نمی‌ماند و مقایسه از دست می‌رفت. این trade-off آگاهانه به سود
قابل‌مقایسه‌بودن حل شده است.

اختلاف پارامتر با arm 64×64 فقط **−0.19%** است و از `patch_embed` و
`final_proj` می‌آید، نه از backbone.

---

## ۲. پروتکل

عین بخش ۱ و ۲ٔ `jet_mambavision_in1k_64/README.md` — خلاصهٔ آنچه در config قفل شده:

> AdamW، β2 = 0.95، cosine decay → `optimizer: adamw`, `lr: 3e-4`,
> `betas: [0.9, 0.95]`, `weight_decay: 1e-5`, `grad_clip: 1.0`,
> `warmup_percent: 0.1`, `decay: cosine`.

> follow the standard protocol (Chrabaszcz et al., 2017) → داده از build
> از-پیش-downsample‌شده می‌آید و `data.MemmapImages` در صورت نخواندن اندازه
> **خطا می‌دهد**، resize نمی‌کند.

> we do not perform any data augmentations → هیچ transformی در `data.py` نیست؛
> فقط `x = I/127.5 − 1 + U(0, 1/127.5)`.

> 200 epochs for ImageNet-1k → `train.epochs: 200`.

BPD با `log(127.5)` **به‌ازای هر عنصر** داخل جمع حساب می‌شود (`likelihood_terms`
در `data.py`)، همان قرارداد `big_vision`. کف مدل هویت‌دار ≈ **8.5 bpd** که در
smoke تأیید شده (گام اول `train_bpd = 8.5059`).

## ۳. داده

منبع: `datasets/ChocolateDave/imagenet-32` روی HuggingFace (عمومی، بدون gate،
۷ شارد train + ۱ شارد val، بازشدن روی 32×32 با ردیف‌های
`train` = 1,281,167 و `val` = 50,000 — همان تقسیم‌بندی ImageNet-1k). ساخت
memmap:

```bash
python jet_mambavision_in1k_32/prepare_data.py --kind parquet \
    --src datasets/_raw/imagenet-32 --out datasets/imagenet-1k-32 \
    --expect 32 --expect-train 1281167 --workers 12
```

`datasets/imagenet-1k-32/meta.json`:

```text
train  n=1281167  shape=[1281167, 32, 32, 3]  mean_rgb=[122.68, 116.6553, 104.003]   sha=3966f5fed091
val    n=  50000  shape=[50000, 32, 32, 3]    mean_rgb=[120.608, 114.7912, 102.2858]  sha=6f677a7df0d2
```

میانگین‌ها با build 64×64 در حد ۰٫۱ سطح یکی است — نشانهٔ اینکه دو memmap واقعاً
از همان مجموعهٔ تصویرهای 224 می‌آیند، نه دو dataset متفاوت.

## ۴. اعتبارسنجی

هر ۱۰ epoch: میانگین BPD روی **کل 50,000** تصویر val، به‌علاوهٔ BPD روی
`train[:4096]` (minitrain) در `metrics.csv` با ستون `minitrain_bpd`. نویز
dequantization با generator ثابت (`eval_seed: 1234`) تا انتخاب checkpoint
نیمه‌تصادفی نشود. FID/IS در مقالهٔ JET نیست؛ `samples/` فقط کیفی است.

## ۵. اجرا

```bash
cd /home/cs/jet_run
venv/bin/python jet_mambavision_in1k_32/train.py \
    --config jet_mambavision_in1k_32/configs/imagenet1k_32_mambavision.json --device cuda:0
# resume:
#   --resume auto            (epochs را عوض نکنید: scheduler از نو ساخته می‌شود)
```

## ۶. عدد مرجع

| منبع | ImageNet-1k 32×32 |
|---|---|
| Flow++ | 3.86 |
| Jet (Table 1، 64 coupling) | **3.931** |
| Jet pretrain‌شده روی I21k | 3.857 |
| بهترین ستون 16-coupling مقاله | **≈ 3.99–4.03** |

band واقع‌بینانه برای این اجرا ستون 16 coupling است. توجه کنید که در این
رزولوشن JET مقاله حتی از 64×64 خودش بدتر می‌شود (3.931 در برابر 3.656) چون
D از 48 به 12 می‌افتد و هر توکن اطلاعات کمتری حمل می‌کند؛ پس بالا رفتن عدد
نسبت به arm 64×64 انتظار درست است، نه اشکال.

## ۷. محدودیت‌ها

`patch_size` کوچک یعنی `patch_dim = 12` — اگر روزی بخواهیم دقیقاً مثل Table 5
عرض توکن را ثابت نگه داریم، باید `n_patches` را عوض کنیم و آن‌وقت مقایسه با
«256 توکن» مقاله از بین می‌رود. بقیه محدودیت‌ها (batch norm با micro-batch 512،
بدون augmentation، build pre-downsample، 16 coupling، بدون I21k) مثل arm
64×64 است.
