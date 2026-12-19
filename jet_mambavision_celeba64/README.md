# JET + MambaVision — CelebA @ 64×64، ۳ بیت (۱۰۰ اپوک)

> **این پوشه از `jet_mambavision_celeba32/` کپی شده و نسبت به آن دو چیز را هم‌زمان عوض می‌کند:**
>
> 1. **رزولوشن/توکن:** تصویر ۶۴×۶۴ با `patch_size=4` → همان **۲۵۶ توکن**، پس هزینه‌ی
>    محاسبه تقریباً برابر آرِموال ۳۲×۳۲ می‌ماند؛ فقط `patch_dim` از ۱۲ به ۴۸ می‌رود
>    (`patch_size² · 3`) و پارامترها از ۵۱٬۴۹۸٬۸۸۰ به **۵۱٬۵۹۷٬۳۷۶** می‌رسد.
> 2. **عمق بیت:** پیکسل‌ها بعد از resize به **۸ سطح** (۳ بیت بر زیرپیکسل) کوانتیزه
>    شده‌اند، پس `loss.dequant_scale = (2³−1)/2 = 3.5` و **سقف BPD = ۳.۰** می‌شود
>    (نه ۸). دروازه‌ی init اندازه‌گیری شده: `bpd = 3.4038` با `logdet = 0.0000`.
>
> **هشدار مقایسه:** دو متغیر با هم عوض شده‌اند، پس هیچ‌کدام از اختلاف‌ها با آرِموال
> ۳۲×۳۲ به تنهایی به رزولوشن یا به عمق بیت نسبت داده نمی‌شود. برای نسبت‌دهی علّی دو
> کنترل لازم است: CelebA-64 با ۸ بیت، و CelebA-32 با ۳ بیت.
>
> بقیه‌ی این سند برای آرِموال ۳۲×۳۲ نوشته شده است؛ هرجا `127.5`، `D = 3,072` یا
> «۳۲×۳۲» دیدید، معادل این آرِموال `3.5`، `D = 64·64·3 = 12,288` و «۶۴×۶۴» است.

آرِموالی که **متغیرش داده است، نه معماری**. مدل، زیان، بهینه‌ساز و حلقه‌ی آموزش
`jet_mambavision_in1k_32/` را بی‌تغییر نگه داشته‌ایم و فقط corpus را عوض کرده‌ایم،
تا پرسش «آیا کمبود کیفیت نمونه‌های ما از خودِ prior می‌آید یا از ساختار داده؟» روی
داده‌ای با آنتروپی خیلی کمتر (چهره، ۸٬۱۹۲ هویت در train) دوباره پاسخ داده شود.

## ۰. زیان و متریک (دقیقاً همان چیزی که بهینه می‌شود)

ورودی `uint8` را با نویز dequantization پیوسته می‌کنیم و BPD را می‌گیریم:

```text
x       = I / 127.5 − 1 + u,          u ~ U(0, 1/127.5)        # per pixel, per channel
z       = f_θ(x)                      # 16 couplings, invertible
logdet  = log|det ∂z/∂x|
BPD(x)  = [ Σ_i ( ½·z_i² + ½·log(2π) + log(127.5) ) ] / (D · log 2) − logdet/(D · log 2)
D       = 32 · 32 · 3 = 3,072
loss    = mean over the batch of BPD(x)
```

`log(127.5)` **به‌ازای هر عنصر داخل جمع** اضافه می‌شود (`data.likelihood_terms`)، همان
قرارداد `big_vision`. اگر بعد از جمع اضافه شود، فاکتور `D` می‌افتد و عدد ~۷
bits/dim خوش‌بینانه‌تر می‌شود — همان باگی که در نسخه‌های قبلی گزارش‌ها بود. این
آرِموال از `data.py` نسخه‌ی اصلاح‌شده را کپی کرده، پس اعدادش مستقیماً کنار سه arm
قبلی خوانده می‌شود.

## ۱. جدول کامل پارامترها (اندازه‌گیری‌شده، نه از docstring)

`build_model` روی CPU ساخته و شمارش شد:

| جزء | مقدار |
|---|---|
| کل پارامترهای تمرین‌پذیر | **51,498,880** |
| تعداد coupling | 16 |
| پارامتر هر coupling | 3,218,680 (هر ۱۶ تا برابر) |
| ۱۶ × 3,218,680 | 51,498,880 ← کل بودجه فقط coupling‌هاست، هیچ هد اضافه‌ای نیست |
| چرخه‌ی coupling | `CCCCSCCCCSCCCCSC` → ۱۳ channel + ۳ spatial |
| `patch_size` / شبکه‌ی توکن | 2 روی 32×32 → 16×16 = **256 توکن** |
| عرض توکن / `patch_dim` | 12 (= 3·2²) → `D = 3,072` |
| backbone | `dim=26`, `depths=[1,3,4,4]`, `num_heads=[2,4,8,16]`, `in_dim=32` |
| AdamW | lr 3e-4، β=[0.9, 0.95]، wd 1e-5، clip 1.0، warmup 10% + cosine |
| batch | micro 512 × accum 2 = مؤثر **1024** |
| schedule | **200 epoch × 158 گام = 31,600 گام** |

این اعداد **مو‌به‌مو** همان `jet_mambavision_in1k_32` است؛ تنها چیزی که عوض شده
`data.root` و دو مسیر خروجی است (§۳).

## ۲. داده

منبع: `flwrlabs/celeba` روی HuggingFace — ungated، بدون توکن، ۲۵ شارد
auto-parquet به‌حجم 11,734,694,689 بایت که همه با شمار API تطبیق کردند
(`ok=25`, `FAIL=0`؛ ردیف‌ها train 162,770 / valid 19,867 / test 19,962 دقیقاً برابر API).

هیچ build از-پیش-downsample‌شده‌ای از CelebA-32 وجود ندارد، و چون `data.py` روی
تطابق اندازه **خطا می‌دهد** (resize در زمان آموزش ممنوع)، نمونه‌برداری باید یک‌بار
در همان ساخت memmap انجام می‌شد:

```text
CelebA frame 218(H) × 178(W)  →  center-crop 160×160 (x0=9, y0=29)
                              →  area-resize به 32×32 با PIL BOX
BOX == tf.image.resize(method="AREA") — همان فیلتری که build‌های Chrabaszcz با آن ساخته شده‌اند
```

crop به 160 (نه 178ِ بزرگ‌ترین مربعِ ممکن) انتخاب آگاهانه‌ی ادبیات چهره است
(DDPM / CelebA-128) تا عدد بعدی با نتایج چاپ‌شده‌ی CelebA قابل‌مقایسه بماند.

### ۲٫۱ چرا ردیف‌ها shuffled هستند (یک نقص واقعی در ترتیب CelebA)

CelebA **گروه‌به‌گروه بر اساس هویت** ذخیره شده (۱۶ تصویر اول split test همه یک نفر
هستند). `train.py` دو ستونش را از برش پیش‌تایی می‌گیرد — `minitrain = train[:4096]`
و در smoke `val[:512]` — پس روی ترتیب منبع آن ستون‌ها چند نفر را می‌سنجیدند، نه
دیتاست را. با `--shuffle-seed 0` اندازه‌گیری شد:

| برش | هویت‌های distinct، ترتیب منبع | پس از جای‌داده |
|---|---|---|
| `train[:512]` | 24 | 496 |
| `train[:4096]` (minitrain) | **185** | **3,118** |
| کل train | 8,192 | 8,192 (بدون تغییر) |

جای‌داده فقط **ترتیب** را عوض می‌کند و محتوا را نه؛ این با یک بازرسی مستقیم تأیید
شد: برای ۸٬۱۹۲ ردیف اول منبع، `train.npy[slot[j]] == source[j]` دقیقاً برقرار است
(`slot` از همان seed بازسازی شده). seed در `datasets/celeba-32/meta.json` ثبت شده.

### ۲٫۲ provenance

```text
datasets/celeba-32/train.npy  (162770, 32, 32, 3)  mean_rgb=[130.7323, 106.3483, 93.519]  sha=0d29956b94fb
datasets/celeba-32/val.npy    ( 19867, 32, 32, 3)  mean_rgb=[131.7875, 107.1058, 94.1714]  sha=67c008106358
datasets/celeba-32/test.npy   ( 19962, 32, 32, 3)  mean_rgb=[128.9535, 104.4919, 91.7639]  sha=116339f58888
pixel range [0, 255] on all three · build = 115.0 s at ~1,890 img/s · crop=160 · resample=BOX · shuffle_seed=0
```

`test.npy` در **هیچ configی** نیامده؛ تا پایان ران دست‌نخورده می‌ماند و اگر بعداً
خواهید، ارزیابی نهایی رویش جدا انجام می‌شود تا انتخاب checkpoint آلوده نشود.

بازسازی کامل:

```bash
bash jet_mambavision_celeba32/fetch_data.sh
python jet_mambavision_celeba32/prepare_data.py --kind celeba \
    --src datasets/_raw/celeba --out datasets/celeba-32 \
    --expect 32 --crop 160 --shuffle-seed 0 --expect-train 162770
```

## ۳. diff با کنترل (`jet_mambavision_in1k_32/`)

هفت فایل با `md5sum` **بی‌به‌بایت یکسان** کپی شده‌اند:
`jet.py` · `mambavision.py` · `data.py` · `evaluate.py` · `sample.py` · `__init__.py` ·
`requirements.txt`. یعنی معماری، مسیر dequantization، تعریف BPD، حلقه‌ی eval و
گرید نمونه‌ها ثابت‌اند.

| فایل | تغییر |
|---|---|
| `train.py` | فقط `DEFAULT_CONFIG` (تا یک اجرای فراموش‌شده به ImageNet نرود) و دو خط هدر docstring؛ **هیچ خطی از منطق آموزش نه** |
| `prepare_data.py` | افزودن `--kind celeba`: `crop`/`size` در `_decode_chunk`، `celeba_shards()`، `--shuffle-seed`، و فیلدهای جدید `meta.json` |
| `configs/celeba32_mambavision_200ep.json` | تولیدشده از config کنترل با assert: تغییری = `data.root`, `train.output_dir`, `train.checkpoint_dir` |
| `configs/celeba32_mambavision_smoke.json` | 2 اپوک، 4096 train / 512 val |
| `fetch_data.sh`, `write_manifest.py`, `celeba_manifest.tsv` | ابزار دانلود قابل‌تکرار (manifest از API بازتولید و با `diff` یکسان تأیید شد) |
| `scripts/watchdog_celeba32.sh`, `scripts/test_watchdog_gates.sh` | واچ‌داگ بازنشانی + هارنس گیت‌هایش (§۵٫۱). هیچ‌کدام در `campaign.sh`/`watchdog.sh` کمپین ظاهر نمی‌شوند |

## ۴. اعتبارسنجی اجراشده روی jet5090 (کارت بیکار بود: ۰٪، ۶۴ MiB)

**دود ۲ اپوک** (`outputs/jet_mambavision_celeba32_smoke/`):

```text
params=51,498,880  micro_batch=512 x accum=2 = effective 1024
train=4096 val=512 steps/epoch=4 total_steps=8
init gate: val_bpd=8.5547 on 64 images          # کف isometry ≈ 8.5 ← درست
ep 1  train 8.5650  val 8.5034  mini 8.5094  val_logdet 0.0587  latent_std 0.574  recon_mse 8.7e-08
ep 2  train 8.5141  val 8.4464  mini 8.4510  val_logdet 0.1005  latent_std 0.558  recon_mse 2.0e-07
```

`recon_mse` در حد ۱۰⁻⁷ و `logdet ≈ 0.06` در اپوک ۱ امضای همان رفتار isometry-at-init
است که در arm مرجع دیدیم؛ پس dequantization و `dim_count` درستند. گرید نمونه‌ی
اپوک ۲ **نویز پرنوسان است نه سیاه/NaN** (دامنه‌ی کامل ۰–۲۵۵، std ۹۳٫۵) — یعنی
مسیر sample سالم است و در ۸ گام هم انتظار دیگری نداریم.

**پروب زمان‌بندی روی memmap کامل** (`outputs/jet_mambavision_celeba32_probe/`، ۲۰ گام،
در پوشه‌ی خروجی جدا تا `last.pt` ران اصلی را آلوده نکند):

```text
train=162770 val=19867 steps/epoch=158 total_steps=31600
avg 0.741 s/step (steady 0.708) · 1,447 img/s · peak 9.28 GiB
⇒ 117.1 s/epoch ⇒ 200 epoch ≈ 6.5 h آموزش، با ۲۰ نقطه‌ی eval ≈ ۷ ساعت کل
```

دو عددی که با `run_spec.json` هر دو ران تطبیق داده شد: `steps_per_epoch=158`,
`total_steps=31600`.

## ۵. اجرا (با شما — همین حالا ران شده)

```bash
ssh jet5090
cd /home/cs/jet_run
mkdir -p logs
screen -L -Logfile logs/celeba32.out -S celeba32 \
  ./venv/bin/python jet_mambavision_celeba32/train.py \
    --config jet_mambavision_celeba32/configs/celeba32_mambavision_200ep.json \
    --device cuda:0 --resume auto
```

`--resume auto` یعنی اگر `checkpoints/jet_mambavision_celeba32_200ep/last.pt` باشد،
از همان‌جا ادامه می‌دهد (نه از صفر) — همان چیزی که §۵٫۱ رویش سوار شده.

کد و داده روی باکس است (`/home/cs/jet_run/jet_mambavision_celeba32/` و
`/home/cs/jet_run/datasets/celeba-32/`؛ md5 کد با این ماشین برابری می‌کند).

## ۵٫۱ پایداری در برابر قطع و کرش

**وضعیت فعلی:** ران از ۲۰۲۶-۱۲-۱۹ ۰۸:۳۲:۴۶ (زمان باکس) داخل
`screen` به نام `celeba32` با hardlog روی `logs/celeba32.out` در حال اجراست.

سه لایه، سه شکست متفاوت:

| شکست | چه اتفاقی می‌افتد |
|---|---|
| قطع SSH / بستن ترمینال | `screen` یتیم می‌ماند و ران ادامه می‌دهد؛ با `screen -r celeba32` (یا `-d -r`) برمی‌گردید |
| مرگ پروسه (OOM، استثنا، ری‌بوت باکس) | کرون هر ۵ دقیقه `scripts/watchdog_celeba32.sh` را می‌زند و همان فرمان را **detached** بازنشانی می‌کند |
| کرش حین یک اپوک | `train.py:798` هر اپوک `last.pt` را اتمیک می‌نویسد و یک اپوک ≈ ۱۱۷ ثانیه است ⇒ بیشترین کار از‌دست‌رفته ~۲ دقیقه |

واچ‌داگ با `--resume auto` ادامه می‌دهد، پس `epochs` را روی این ران عوض **نکنید**:
`train.py` اگر `total_steps` چک‌پوینت با planِ config نخورد resume را رد می‌کند و
کلید warm-start هم ندارد؛ ادامه‌ی همان `last.pt` تنها حالت مجاز است.

گیت‌های واچ‌داگ (به ترتیب، هر کدام خروج زودهنگام است تا ران تمام‌شده هرگز
باززنده نشود): `flock` → فایل توقف → `metrics.csv` به ۲۰۰ اپوک رسیده → رانِ زنده یا
`screen` موجود → **تریمر دیگر روی کارت** (با هم‌خانه‌ی GPU نمی‌جنگد) → ترمز حلقه‌ی
کرش. ترمز یعنی اگر سه تیک پشت‌سرهم هیچ اپوکی جلو نرود، واچ‌داگ با پیام
`STAND DOWN` می‌ایستد تا یک آدم نگاه کند، نه اینکه کارت را روی یک کرش قطعی بسوزاند.

هارنس گیت‌ها `scripts/test_watchdog_gates.sh` است (فایل‌محور، چون `pgrep -f` خطوط
فرمان خودِ پوسته‌ی فراخوان را هم می‌گیرد؛ و مسیر relaunch با یک stub برای `screen`
سنجیده می‌شود تا ران دوم روی GPU ساخته نشود): **۱۹/۱۹ PASS** روی باکس.

```bash
ssh jet5090 'tail -5 /home/cs/jet_run/logs/watchdog_celeba32.log'   # چه کاری کرده
ssh jet5090 'touch /home/cs/jet_run/logs/celeba32.stop'             # واچ‌داگ را خاموش کن
ssh jet5090 'rm    /home/cs/jet_run/logs/celeba32.stop'             # دوباره روشن کن
```

این arm در `jet_paper_arms_campaign/scripts/{campaign,watchdog}.sh` و در
`logs/campaign.queue` **نیامده**، پس واچ‌داگ کمپین کاری با آن ندارد و سه arm
تمام‌شده هم دست‌نخورده‌اند. تنها حلقه‌ای که عمداً آزمایش **نشده** بازنشانی واقعی پس از
کشتن ران زنده است — چون `last.pt` را در پوشه‌ی همان ران آلوده می‌کرد؛ اگر می‌خواهید،
با پذیرش از‌دست‌رفتن یک اپوک و ~۵ دقیقه GPU بیکار، امتحانش می‌کنیم.


## ۶. تفسیر و مرزها

- جدول مرجع داخلی (همه با همین `data.py` اصلاح‌شده): CIFAR-10 200ep **3.9836**،
  ImageNet-1k 32×32 50ep **4.1753**، ImageNet-1k 64×64 50ep **4.1545**.
- CelebA-32 هم `D = 3,072` دارد، پس مثل دو arm 32×32 واحدش BPD است؛ ولی **حجم
  آموزش یکی نیست**: این arm ۳۱٬۶۰۰ گام می‌بیند در برابر ۶۲٬۵۵۰ دو arm ImageNet.
  ادعای ما «همان معماری، داده‌ی دیگر» است، نه «همان حجم آموزش».
- انتظار: چون چهره آنتروپی کمتری دارد، BPD باید محسوساً زیر CIFAR-32 و
  ImageNet-32 بیفتد. اگر **عدد خوبی گرفتیم ولی نمونه‌ها همچنان بی‌ساختار ماندند**،
  این قوی‌ترین شواهد ما علیه فرض «داده مقصر است» و به‌نفع خودِ prior می‌شود؛ اگر
  هم عدد و هم نمونه خوب شد، شکاف به ظرفیت/حجم آموزش برمی‌گردد.
- **هیچ عدد خارجی CelebA را اینجا نقل نمی‌کنم** تا مستقیماً از مقاله‌ی خودش
  استخراج و تأیید شود. مقایسه‌ی اولیه داخلی است.
- ریسک‌های باقی‌مانده همان سه arm است: BatchNorm با micro-batch 512، بدون
  augmentation، و `patch_dim=12` که ظرفیت هر توکن را کوچک نگه می‌دارد.
