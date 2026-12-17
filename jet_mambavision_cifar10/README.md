# JET + MambaVision 52M — CIFAR-10 @ 32×32

بازتولید پروتکل JET (arXiv:2412.15129) روی CIFAR-10 با همان conditioner وفادار
MambaVision. مقاله برای CIFAR می‌گوید:

> *"For CIFAR-10 we use the original dataset resolution."*

پس این arm هیچ downsample‌ای نمی‌بیند: داده در کارخانهٔ خودش 32×32 است و
`data.MemmapImages` هم دقیقاً همان 32×32 را می‌خواهد (نخواندن = خطا).

| | |
|---|---|
| داده | `cifar-10-python.tar.gz` رسمی، 50,000 آموزش / 10,000 test به‌عنوان val |
| رزولوشن | 32×32 بومی، بدون resize، بدون augmentation |
| ظرفیت | **16 coupling** |
| پارامترها | 51,498,880 |
| رژیم | AdamW، lr 3e-4، β2=0.95، cosine، batch مؤثر 1024، 200 epoch |
| بودجه | ≈ 2.1 ساعت روی RTX 5090 (۳۷٫۶ ثانیه/epoch) |
| خروجی | `outputs/jet_mambavision_cifar10_200ep/` |

---

## ۱. داده و یک نکتهٔ مهم دربارهٔ split

ساخت memmap از آرشیو رسمی (منبع: `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`):

```bash
python jet_mambavision_cifar10/prepare_data.py --kind cifar \
    --src datasets/_raw/cifar10/cifar-10-python.tar.gz \
    --out datasets/cifar10-32 --expect 32 --expect-train 50000
```

- آرشیوهای CIFAR-10 **pickle پایتون ۲** هستند؛ `prepare_data.py` با
  `encoding="bytes"` می‌خواند و کلید را در هر دو شکل (`b"data"` و `"data"`) قبول
  می‌کند. آرایهٔ `(n, 3072)` با `reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)`
  به channels-last می‌رود.
- **درست‌بودن آن reshape با میانگین کانالها راستی‌آزمایی می‌شود**:

```text
train  n=50000  shape=[50000, 32, 32, 3]  mean_rgb=[125.3069, 122.9504, 113.8654]  sha=4a5241847d2f
val    n=10000  shape=[10000, 32, 32, 3]  mean_rgb=[126.0246, 123.7085, 114.8543]  sha=b57763d00c64
```

  این با مقادیر مرجع CIFAR-10 (R≈125.3، G≈123.0، B≈113.9) مو به مو یکی است. اگر
  transpose جا افتاده یا ترتیب کانالها عوض بود، عدد عوض می‌شد.

### split held-out = test، نه val

CIFAR-10 split اعتبارسنجی ندارد. **تقسیم `test_batch` رسمی به‌عنوان `val.npy`
به کار رفته** و همین جمله در `meta.json` هم ثبت شده. یعنی:

1. عدد val این اجرا، در واقع BPD روی test مجموعهٔ رسمی است.
2. هیچ tuning روی آن انجام نمی‌شود (نه تغییر epochs، نه lr) — وگرنه test به
   validation تبدیل می‌شود. فقط انتخاب checkpoint بر اساس آن، که در پروتکل JET
   هم همین کار می‌شود.

اگر عدد نهایی قرار است در جدولی کنار اعداد مقاله بنشیند، همین نکته باید زیر
جدول بیاید.

## ۲. پروتکل (قفل‌شده در config)

| جملهٔ مقاله | مقدار در config |
|---|---|
| AdamW، β2 = 0.95، cosine decay | `optimizer: adamw`, `lr: 3e-4`, `betas: [0.9, 0.95]`, `weight_decay: 1e-5`, `decay: cosine`, `warmup_percent: 0.1`, `grad_clip: 1.0` |
| no data augmentations | هیچ transformی در `data.py`؛ فقط `x = I/127.5 − 1 + U(0, 1/127.5)` |
| original dataset resolution | `image_size: 32`، memmap 32×32، resize در زمان آموزش وجود ندارد |
| batch مؤثر 1024 | `batch_size: 512` × `grad_accum: 2` |

BPD: `log(127.5)` **به‌ازای هر عنصر** داخل جمع (`likelihood_terms`)، بعد تقسیم
بر `D·ln2`. در این arm `D = 256 × 12 = 3,072` است — چون patchها تصویر را بدون
هم‌پوشانی می‌پوشانند، همین `3 × 32 × 32` می‌شود.

کف identity-at-init در smoke: گام اول `train_bpd = 8.5059` — همان چیزی که یک
flow هویت‌دار باید بدهد.

### چند تصویر در هر epoch واقعاً دیده می‌شود

`train.py` طول epoch را به عدد کاملی از پنجره‌های accumulation محدود می‌کند
(`micro_limit = steps_per_epoch * grad_accum`)، پس گرادیان معلق بین epochها
منتقل نمی‌شود. برای CIFAR با batch 512 و accum 2:

```text
50,000 // 512 = 97 micro-batch -> 48 optimizer step -> 49,152 تصویر
=> 848 تصویر (۱٫۷٪) در هر epoch دیده نمی‌شود
```

چون shuffle هر epoch فعال است، آن ۸۴۸ تصویر هر بار عوض می‌شوند و هیچ تصویری
سیستماتیک حذف نمی‌شود؛ در ۲۰۰ epoch تقریباً همه دیده می‌شوند. برای
ImageNet-1k این اثر ناچیز است (2502 → 1251 step → 1,281,024 از 1,281,167، یعنی
۰٫۰۱۱٪). اگر روزی خواستیم دقیقاً کل split را ببینیم، باید accum را ۱ و
batch را 1024 بگیریم یا remainder را با accum متغیر ببندیم — هیچ‌کدام با
پیکربندی فعلی مقاله یکی نیست.

## ۳. اعتبارسنجی

هر ۱۰ epoch روی **کل 10,000** تصویر val + `train[:4096]` (minitrain) در
`metrics.csv` (`val_bpd`, `minitrain_bpd`). نویز ارزیابی با generator ثابت
(`eval_seed: 1234`). FID/IS در مقاله نیست.

## ۴. اجرا

```bash
cd /home/cs/jet_run
venv/bin/python jet_mambavision_cifar10/train.py \
    --config jet_mambavision_cifar10/configs/cifar10_32_mambavision.json --device cuda:0
# resume:  --resume auto        (epochs را عوض نکنید)
```

## ۵. عدد مرجع

| منبع | CIFAR-10 32×32 |
|---|---|
| Flow++ (Table 1) | 3.08 |
| **Jet pretrain‌شده روی I21k** (Table 1) | **3.018** |
| Jet بدون pretrain روی 21k | در Table 1 برای CIFAR گزارش نشده |

دو تذکر که عدد را قابل‌دفاع می‌کند:

1. مدل JET در Table 1 **۶۴ coupling** دارد و روی ImageNet-21k pretrain شده، در
   حالی که این arm ۱۶ coupling و از صفر روی خودِ CIFAR-10 است. پس 3.018 سقفی
   است که انتظار رسیدن به آن نداریم؛ مقایسهٔ منصفانه، ستون‌های 16-coupling
   مقاله است که برای CIFAR جداگانه گزارش نشده‌اند.
2. pretrain روی I21k عمداً از دامنه بیرون است (تصمیم کاربر)، پس هیچ‌وقت نباید
   عدد این اجرا را کنار «Jet (I21k)» به‌عنوان برد-باخت خواند.

آنچه این اجرا واقعاً می‌سنجد: همان معماری، همان پروتکل، روی ۵۰٬۰۰۰ تصویر،
در برابر (الف) اجرای Tiny-ImageNet همین مدل (best val BPD 3.9908 با ۱۰۰٬۰۰۰
تصویر 64×64) و (ب) arm ViT-52M روی همان داده.

## ۶. چرا این arm اول اجرا می‌شود

کم‌هزینه‌ترین است (≈ ۲٫۱ ساعت) و کل مسیر کد — memmap، init gate، eval هر ۱۰
epoch، checkpoint، نمونه‌سازی — را روی دادهٔ واقعی قبل از دو اجرای ۵۳ ساعتهٔ
ImageNet تأیید می‌کند.
