# دو ران ۲۰۰ اپوکی JET: معماری، اتصالها و زمانها

این سند برای «فهمیدن» است، نه برای داوری. هر عدد از فایل‌های `metrics.csv` و لاگ‌های
همان دو ران گرفته شده و در `reports/jet_vit_vs_mambavision_200ep/` گزارش رسمی هم موجود است.
هدف: اول ببینیم هر مدل از چه ساخته شده، بعد بفهمیم کدام قطعه به کدام وصل است، و آخرش
بدانیم هر مرحله چقدر طول کشیده.

---

## ۱. مسیر کلی: از تصویر تا عدد

هر دو مدل یک اسکلت دارند و فقط یک قطعه‌شان عوض شده است. آن قطعه با رنگ/برچسب
`CONDITIONER` مشخص شده:

```text
  image 64x64x3
        |
        |  patchify: 4x4 patches, 16x16 grid
        v
  256 tokens x 48 dims
        |
        |  ================================================
        |  16 coupling layers, each:
        |     split 48 -> 24 + 24
        |     x2' = x2 * exp(s(x1)) + t(x1)      <- s,t from CONDITIONER
        |     swap halves / reverse one half (checkerboard, stripes, ...)
        |  ================================================
        v
  latent z: 256 x 48       ~ N(0, 1)
        |
        |  loss = NLL(z) - log2|det J| / 12288
        v
  bits per dimension (BPD)
```

نکته‌ی کلیدی که همه‌ی بحث از آن درمی‌آید:

```text
     BPD   =   NLL(z)        -   log2|det J| / D
               ^               ^
               |               |
        "لاتنت چقدر               "تبدیل چقدر حجم
         به گاوس می‌خورد"          را جمع می‌کند"
```

`CONDITIONER` فقط روی ترم دوم اثر مستقیم دارد: هرچه ورودی را بیشتر و بهتر جابه‌جا کند،
`log2|det J|` بزرگ‌تر می‌شود و BPD کمتر.

---

## ۲. تفاوت اصلی: همان یک قطعه

```text
                       CONDITIONER
                +-------------------------+
   x1 (24 ch)   |                         |   s, t (24 + 24)
   ------------>|   ?????                 |---------------->
                +-------------------------+

   ViT version:                        MambaVision version:
   4 x Transformer block               U-Net, 4 stages, grid shrinks
   on all 256 tokens                  16x16 -> 8x8 -> 4x4 -> 2x2 -> back
```

یعنی هر دو یک «شبکه‌ی عصبی» دارند که از نیمه‌ی ورودی، مقیاس و شیفت نیمه‌ی دیگر را
می‌سازد؛ اختلاف در **شکل این شبکه** است و بس.

---

## ۳. معمار ViT (کاندیشنر بازوی اول)

```text
  256 tokens x 24
        |
        v  init_proj  Linear 24 -> 256
  256 tokens x 256          (+ pos_emb, 256x256 learned)
        |
        +--> [ Block 1 ] --> [ Block 2 ] --> [ Block 3 ] --> [ Block 4 ]
        |        each block:
        |          LayerNorm -> MultiheadAttention (4 heads, d=256)
        |          LayerNorm -> MLP (256 -> 1024 -> 256)
        v
  256 tokens x 256
        |
        v  final_proj  Linear 256 -> 48   (= 24 scale + 24 shift)
```

همه‌ی ۲۵۶ توکن تا آخرین لایه با هم دیده می‌شوند: attention هر توکن را به همه‌ی
توکن‌های دیگر وصل می‌کند.

| مؤلفه (در هر لایه‌ی coupling) | پارامتر | سهم |
|---|---:|---:|
| `init_proj` (۲۴ → ۲۵۶) | ۶٬۴۰۰ | ۰٫۲۰٪ |
| `pos_emb` (۲۵۶×۲۵۶) | ۶۵٬۵۳۶ | ۲٫۰۲٪ |
| ۴ بلوک × ۷۸۹٬۷۶۰ | ۳٬۱۵۹٬۵۵۲ | ۹۷٫۴۰٪ |
| `final_proj` (۲۵۶ → ۴۸) | ۱۲٬۳۳۶ | ۰٫۳۸٪ |
| **جمع هر coupling** | **۳٬۲۴۳٬۸۲۴** | ۱۰۰٪ |
| × ۱۶ لایه | **۵۱٬۹۰۱٬۱۸۴** | |

درون هر بلوک: `mha` ۲۶۳٬۱۶۸ + `mlp` ۵۲۵٬۵۶۸ + دو LayerNorm ۱٬۰۲۴ = ۷۸۹٬۷۶۰.

---

## ۴. معمار MambaVision (کاندیشنر بازوی دوم)

اینجا شبکه هرمی است: تصویرِ توکن‌ها کم‌کم کوچک و کانال‌ها زیاد می‌شود، بعد با
skip connection برمی‌گردد.

```text
  16x16 grid, 24 ch
        |
        v  patch_embed (conv 3x3, BN, ReLU)
  16x16, d=26    stage 1: 1 conv block           24,492
        |
        v  downsample (stride-2 conv)
   8x8, d=52     stage 2: 3 conv blocks         195,624
        |
        v  downsample
   4x4, d=104    stage 3: 2 mixer + 2 attention 679,952   heads 8, head_dim 13
        |
        v  downsample
   2x2, d=208    stage 4: 2 mixer + 2 attention 1,924,832 heads 16, head_dim 13
        |
        +-----------------------------+
        v                             |
   2x2, d=208 --> up3 (concat 4x4) --+--> 4x4, d=104    292,240
        |
        v  up2 (concat 8x8)
   8x8, d=52                                        73,112
        |
        v  up1 (concat 16x16)
  16x16, d=26                                        18,304
        |
        v  final_norm + final_proj  26 -> 48 (24 scale + 24 shift)
```

«mixer» یعنی بلوک Mamba (SSM انتخابی با `d_state=8`, `d_conv=3`, `expand=1`) که با یک
شاخه‌ی کانولوشنی موازی جمع می‌شود؛ «attention» یعنی attention کامل روی همان چند توکن.

| مؤلفه (در هر لایه‌ی coupling) | توکن | پارامتر | سهم |
|---|---:|---:|---:|
| `patch_embed` | ۲۵۶ | ۱۴٬۵۱۶ | ۰٫۴۵٪ |
| stage 1 (conv ×۱, d=26) | ۲۵۶ | ۲۴٬۴۹۲ | ۰٫۷۶٪ |
| stage 2 (conv ×۳, d=52) | ۶۴ | ۱۹۵٬۶۲۴ | ۶٫۰۷٪ |
| stage 3 (۲ mixer + ۲ attn, d=104) | ۱۶ | ۶۷۹٬۹۵۲ | ۲۱٫۰۸٪ |
| stage 4 (۲ mixer + ۲ attn, d=208) | ۴ | ۱٬۹۲۴٬۸۳۲ | ۵۹٫۶۹٪ |
| decoder (up3 + up2 + up1) | ۴→۱۶→۶۴→۲۵۶ | ۳۸۳٬۶۵۶ | ۱۱٫۹۰٪ |
| norm + final_proj | ۴ | ۱٬۷۶۴ | ۰٫۰۵٪ |
| **جمع هر coupling** | | **۳٬۲۲۴٬۸۳۶** | ۱۰۰٪ |
| × ۱۶ لایه | | **۵۱٬۵۹۷٬۳۷۶** | |

و اینجا همان نکته‌ای است که همه‌چیز را توضیح می‌دهد:

```text
  ViT:          97.4% of parameters work on 256 tokens
  MV  port:     80.8% of parameters work on 16 or 4 tokens   <-- this
```

یعنی گران‌ترین بخش شبکه‌ی MambaVision بعد از دو بار کوچک‌کردن شبکه اجرا می‌شود، آنجا که
فقط ۱۶ و ۴ توکن مانده. برای «فهمیدن تصویر» اشکالی ندارد؛ برای «جابه‌جا کردن حجم» که کار
coupling است، دیر است.

---

## ۵. چه به چیه

### ۵.۱. زنجیره‌ی نرم‌افزاری (یک ران)

```text
 config.json
    |
    +--> data.py      TinyImageNet -> batches (64x64, dequantized)
    |
    +--> model        Jet = 16 x coupling(CONDITIONER)
    |                    |
    |                    +--> jet.py         patchify / split / affine / swap
    |                    +--> mambavision.py OR transformer blocks
    |
    +--> evaluate.py  val BPD = NLL - logdet / 12288  (fixed noise, 10k images)
    |
    +--> train.py     AdamW, cosine 200 ep, bf16, grad-clip 1.0
             |
             +--> outputs/...   train.log, metrics.csv, results.json, samples/
             +--> checkpoints/  best.pt, last.pt, epoch_XXXX.pt (every 250 steps / 7 ep)
```

### ۵.۲. زنجیره‌ی علّی (چرا ۰٫۷۹)

```text
   U-Net با ۲ بار downsample
            |
            v
   تمرکز پارامتر روی ۱۶ و ۴ توکن  (۸۰.۸٪)
            |
            v
   توان کمتر برای تغییر ساختار ریزِ ۲۵۶ توکن
            |
            v
   log2|det J| کوچک‌تر:  4.96  در برابر  5.81      (-0.85)
            |
            +--> NLL کمی بهتر:  8.95  در برابر  9.02   (+0.06)
            |
            v
   BPD:  3.99  در برابر  3.20     =>  شکاف +0.79
```

---

## ۶. چقدر طول کشید (همه اندازه‌گیری‌شده، RTX 5090)

### ۶.۱. هزینه‌ی یک تصویر و یک دور

| | ViT 52M، ۶۴×۱۶ | پورت ۵۱٫۶M، ۵۱۲×۲ |
|---|---:|---:|
| زمان هر تصویر | ۱٫۳۶ ms | **۰٫۷۴ ms** |
| نرخ | ۷۳۶ img/s | **۱٬۳۵۳ img/s** |
| ۱۰۰٬۰۰۰ تصویر (فقط train) | ۱۳۵٫۷ ثانیه | **۷۴٫۰ ثانیه** |
| ارزیابی ۱۰٬۰۰۰ تصویر | ~۷٫۷ ثانیه | ~۱۵٫۵ ثانیه |
| **کل یک اپوک** | **۱۴۳ ثانیه** | **۸۹ ثانیه** |
| حافظه‌ی اوج | ۱۰٫۶۷ GiB | ۱۰٫۰۷ GiB |

هر اپوک ۹۹٬۳۲۸ تصویر می‌بیند (۹۷ استپ × ۱۰۲۴)؛ ۶۷۲ تصویر باقی‌مانده با `drop_last` دور
ریخته می‌شود، پس «۱۰۰ هزار» فقط ۰٫۷٪ بیشتر از یک اپوک واقعی است.

### ۶.۲. کل ران

| | ViT 52M | پورت ۵۱٫۶M |
|---|---:|---:|
| اپوک | ۲۰۰ | ۲۰۰ |
| استپ بهینه‌ساز | ۱۹٬۴۰۰ | ۱۹٬۴۰۰ |
| روی 5090 | ۷h۵۷m (معادل) | **۴h۵۶m** |
| واقعیت | ۶h۲۲m روی 3070 (اپوک ۱–۲۸) + ۶h۴۹m روی 5090 (۲۹–۲۰۰) = ۱۳h۰۸m | ۴h۵۶m |
| BPD نهایی | **۳٫۲۰۴۹** | ۳٫۹۹۲۹ |

«زمان یادگیری» در دو معنا یکی شد و در یک معنا نه:

```text
  same:   steps per epoch (97)  ->  same lr at every epoch (verified)
  same:   total steps (19,400)
  NOT:    wall clock (89 s vs 143 s per epoch)
```

### ۶.۳. رویدادنگار هر دو ران

| زمان | ران | چه شد |
|---|---|---|
| ۱۲ دسامبر ۱۲:۲۵ | پورت | شروع از صفر با ۵۱۲×۲ روی 5090 |
| ۱۲:۳۵ | پورت | کرش اپوک ۷: `ModuleNotFoundError: torchvision` هنگام ساخت گرید نمونه |
| ۱۲:۴۰ | پورت | cron دید و ری‌استارت کرد؛ ادامه از `step=679` |
| ۱۷:۲۶ | پورت | پایان ۲۰۰ اپوک، بهترین ۳٫۹۹۰۸ (اپوک ۱۹۷) |
| ۱۷:۳۶ | ViT | ادامه از چک‌پوینت اپوک ۲۸ با ۶۴×۱۶ |
| ۱۷:۴۱ | ViT | اصلاح `best_val_bpd` (۴٫۰۲۵۷ ← ۳٫۹۹۵۵) و ری‌استارت از اپوک ۳۰ |
| ۰۰:۲۵ (۱۳ دسامبر) | ViT | پایان ۲۰۰ اپوک، بهترین ۳٫۲۰۴۹ (اپوک ۲۰۰) |

---

## ۷. چه عددی از کجا آمد

```text
 ep   ViT BPD   port BPD    gap     ViT logdet  port logdet
 28    3.9955    4.9648    +0.969     5.0064      4.0052
 50    3.7028    4.9008    +1.198     5.3221      4.1769
 100   3.3620    4.1597    +0.798     5.6669      4.7785
 150   3.2392    4.0236    +0.784     5.7777      4.9277
 200   3.2049    3.9929    +0.788     5.8114      4.9588
```

خواندنش ساده است: در هر پنج نقطه، ستون `gap` تقریباً همان ستون `logdet` با علامت
برعکس است، به‌اضافه‌ی یک تصحیح کوچک از NLL.

| ادعا | عدد |
|---|---|
| شکاف در اپوک ۲۰۰ | ۰٫۷۸۸ = ۰٫۸۵۳ (log-det) − ۰٫۰۶۵ (NLL به‌نفع پورت) |
| شکاف در پنجره‌ی ۱۰۰–۲۰۰ | ۰٫۷۹۳ ± ۰٫۰۱۱ |
| کمینه | ۰٫۷۵۹ در اپوک ۳۸ |
| حرکت در ۲۵ اپوک آخر | ۰٫۰۰۷ |
| سود پورت از اپوک ۲۹ تا ۲۰۰ | ۰٫۹۷۲ (ViT: ۰٫۷۹۱) |

---

## ۸. اگر بخواهیم این عدد را عوض کنیم

```text
  lever                              effect on log-det        tested?
  ---------------------------------  -----------------------  --------
  keep 8x8 or 16x16 in the mixer     more tokens to reshape   no
  two downsamples instead of three   same                     no
  fused selective scan               none (speed only)        no
  more epochs                        +0.03 in last 50 ep      yes, plateau
  different seed                     ~0.001                   no
```

سه گزینه‌ی اول معماری را عوض می‌کنند و اینجا امتحان نشده‌اند؛ گزینه‌ی چهارم امتحان شد و
جواب نداد — منحنی از اپوک ۱۰۰ به بعد صاف است.

---

## ۹. خلاصه در سه خط

```text
 1. both models are the same flow; only the conditioner differs
 2. the port puts 81% of its parameters on 16 and 4 tokens, the ViT on 256
 3. that shows up as 0.85 bits/dim less log-det, i.e. a volume-change deficit,
    and it does not close with 7x more training
```