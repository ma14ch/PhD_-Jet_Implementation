# jet_mamba_imagenet — هر دو بخش مامبا، روی ImageNet

این پوشه **خودبسنده** است: کد، کانفیگ، دیتاست، خروجی، چک‌پوینت و گزارش همه
داخل همین‌جایند و به `outputs/` یا `checkpoints/` ریشه‌ی ریپو دست نمی‌زنند.

---

## ۱. ساختار

```text
 jet_mamba_imagenet/
   src/                     کد (کپی jet_mambavision_52m_original + پوشه‌ی prior)
     jet.py                 patchify، split، coupling، affine، swap
     mambavision.py         بک‌بون MambaVision (بخش اولِ مامبا)
     data.py                دیتالودر بدون برچسب
     evaluate.py            val BPD = NLL - logdet / 12288
     train.py               حلقه‌ی آموزش، AdamW، cosine، bf16
     sample.py              نمونه‌گیری از لاتنت
     prior/                 بخش دومِ مامبا (JetFormer-style prior) — هنوز ساخته نشده
   configs/                 کانفیگ‌ها (src/configs به همین پوشه لینک است)
   datasets/                دیتاست‌ها (فعلاً فقط لینک tiny-imagenet-200)
   outputs/<run>/           train.log، metrics.csv، results.json، samples/
   checkpoints/<run>/       best.pt، last.pt، epoch_XXXX.pt
   reports/                 گزارش‌های این پروژه (HTML/PDF/MD)
   logs/                    لاگ‌های اجرا و watchdog
```

نکته‌ی مسیرها: `data.py` ریشه را `parents[1]` خودش می‌گیرد، یعنی
`jet_mamba_imagenet/`؛ پس `outputs/...` و `checkpoints/...` که در کانفیگ نوشته
می‌شوند **همیشه داخل همین پوشه** ساخته می‌شوند.

---

## ۲. دو بخشی که «هر دو مامبا» می‌شوند

| بخش | نقش | وضعیت |
|---|---|---|
| flow conditioner | ViT ← MambaVision (۴ مرحله، ۵۱٬۵۹۷٬۳۷۶ پارامتر) | ✅ کد آماده و آموزش‌دیده روی Tiny-ImageNet |
| latent prior | causal Transformer ← causal Mamba | ⬜ ساخته نشده (`src/prior/`) |

بخش اول همان نسخه‌ای است که در `jet_mambavision_52m_original/` روی Tiny-ImageNet
تا ۲۰۰ اپوک رفت (BPD ۳٫۹۹۰۸). بخش دوم هنوز وجود ندارد؛ چون prior **علّی** است،
مامبا برایش انتخاب طبیعی‌تری از flow است (بدون ماسک، بدون Jacobian).

---

## ۳. دیتاست: چه ساختاری لازم است

`data.py` دقیقاً این دو الگو را می‌گردد:

```text
   <root>/train/<class>/images/*.JPEG     ← split=train
   <root>/val/images/*.JPEG               ← split=val
```

برای ImageNet، ریشه را `datasets/imagenet-64` بگذارید. اگر ImageNet خام
(`train/n01440764/n01440764_10026.JPEG`) دارید، یک لینک‌گذاری کافی است:

```bash
cd datasets/imagenet-64
for d in train/*/; do mkdir -p "$d/images"; find "$d" -maxdepth 1 -type f \
  \( -iname '*.jpeg' -o -iname '*.jpg' -o -iname '*.png' \) \
  -exec ln -sf {} "$d/images/" \;; done
mkdir -p val/images && find val -maxdepth 1 -type f -iname '*.jpeg' \
  -exec ln -sf "$(pwd)/{}" val/images/ \;   # val تخت است
```

اگر نسخه‌ی از پیش کوچک‌شده (۶۴×۶۴) دارید، همان را بگذارید؛ وگرنه لودر خودش
هر تصویری را با BICUBIC به ۶۴×۶۴ می‌رساند (هزینه‌ی CPU در اولین اپوک).

---

## ۴. اجرا

```bash
cd jet_mamba_imagenet
python src/train.py --config configs/imagenet64_mambavision.json --device cuda:0
```

`train.resume="auto"` است، پس اجرای دوباره از `last.pt` ادامه می‌دهد نه از صفر.
برای شروع تازه، `checkpoints/imagenet64_mambavision/` را خالی کنید.

---

## ۵. تخمین زمان (RTX 5090، ۵۱۲×۲ — از ران Tiny-ImageNet اندازه‌گیری شده)

| کمیت | مقدار |
|---|---|
| نرخ flow (اندازه‌گیری‌شده) | ۱٬۳۵۳ img/s |
| تصویر train در ImageNet-1k | ۱٬۲۸۱٬۱۶۷ |
| استپ در اپوک | ۲۵۰۲ // ۲ = **۱٬۲۵۱** |
| یک اپوک (فقط train) | ۱٬۲۸۱٬۱۶۷ / ۱٬۳۵۳ ≈ **۹۴۷ s ≈ ۱۵٫۸ دقیقه** |
| ۱۰۰ اپوک | ≈ **۲۶ ساعت** |
| ۲۰۰ اپوک | ≈ **۵۳ ساعت** |

هزینه‌ی prior جداگانه است و پس از ساخته‌شدن اندازه‌گیری می‌شود؛ چون روی
لاتنت‌های bake‌شده و با یک forward معلم‌محور آموزش می‌بیند، از flow ارزان‌تر است
ولی اسکن پایتونی در ۲۵۶ گام می‌تواند گلوگاه شود.

---

## ۶. وضعیت و چیزهایی که باید تصمیم گرفته شود

| # | موضوع | وضعیت |
|---|---|---|
| ۱ | منبع ImageNet | ❌ مسدود — `image-net.org` از این هاست پاسخ نمی‌دهد (کد ۰۰۰) و `ILSVRC/imagenet-1k` روی HuggingFace وضعیت `gated:"auto"` دارد، یعنی توکن لازم است و روی این ماشین توکنی نیست |
| ۲ | اندازه‌ی مدل | همان ۵۱٫۶M یا بزرگ‌تر (مقاله ۲۰۰M) |
| ۳ | تعداد اپوک | ۱۰۰ (پیش‌فرض کانفیگ) یا ۲۰۰ |
| ۴ | prior | ساخت از صفر؛ پیشنهاد: اول روی Tiny-ImageNet دروازه‌بندی شود |

هیچ‌کدام از این‌ها بدون تأیید شما اجرا نمی‌شود؛ فقط ساختار پوشه و کد flow آماده است.