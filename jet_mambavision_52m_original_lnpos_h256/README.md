# JET + MambaVision 52M — آرم ابلیشن ۲: LN + pos-emb + سرخوان ۲۵۶-پهنا

> **این پوشه کپی `jet_mambavision_52m_original_lnpos/` است با یک تغییر سوم** (برای آزمون
> فرضیهٔ «پهنای ورودی سر مقیاس عامل شروع کند است»): بین `final_norm` و `final_proj`
> صفر-init، یک `head_proj = Conv2d(26, 256, 1, bias=False)` و `LayerNorm2d(256)` اضافه شده
> تا سر مقیاس به‌جای ۲۶ ویژگی، ۲۵۶ ویژگی در هر توکن ببیند (مثل ViT 52M). دو تغییر قبلی
> (۱۴ `BatchNorm2d` → `LayerNorm2d` و `pos_emb` یادگرفتنی `1×26×16×16`) دست‌نخورده‌اند؛
> هندسهٔ SSM/توجه و دیکودر هم عوض نشده. پارامتر کل: **51,995,200** = ۱۶ × 3,249,700
> (آرم ۱: 51,703,872؛ وفادار: 51,597,376؛ ViT: 51,901,184).
> پیش‌بینی: اگر فرضیه درست باشد، `val_logdet` دورهٔ ۱ باید ~۸–۱۰ برابر آرم ۱ (0.0772)
> شود. **نتیجه (ران ۱۰ دوره‌ای، Tiny-ImageNet، کسینوسی 200 دوره‌ای، batch 512×2، seed 0،
> یک RTX 5090، 0h15m):** `val_logdet` دورهٔ ۱ = **0.7328** (۹.۵× آرم ۱، ۸۲٪ ViT = 0.8918) و
> `val_bpd` دورهٔ ۱ = **7.8742** (آرم ۱: 8.4685؛ ViT: 7.6641). دورهٔ ۱۰: **5.7433**
> (logdet 3.2570، NLL 9.0003) در برابر 6.0863 آرم ۱، 5.9792 وفادار و 4.5161 ViT.
> خروجی: `outputs/jet_mambavision_52m_original_lnpos_h256_10ep/`.
> **ران کامل ۲۰۰ دوره‌ای:** `configs/tinyimagenet_mambavision_52m_original_lnpos_h256_200ep.json`
> (همان hyperparameterها) + `scripts/run_200ep.sh` (screen `h256_200`، لاگ
> `logs/h256_200.out`، خروجی `outputs/jet_mambavision_52m_original_lnpos_h256_200ep/`؛
> `resume: auto`).
> زیر متن اصلیِ آرم ۱ (خودش کپی‌شده از پورت وفادار) را دست‌نخورده نگه داشته‌ایم.

این پوشه یک نسخهٔ **وفادار به پیاده‌سازی مرجع** از backbone
MambaVision داخل JET است. هدف، مقایسهٔ کنترل‌شده نیست؛ هدف این است که
هر جا پیاده‌سازی ما با کد رسمی NVlabs تفاوت داشت، آن تفاوت‌ها برداشته شود
تا بتوان گفت «این عدد، عدد MambaVision است»، نه «عدد MambaVision+اصلاحات ما».

- JET: arXiv:2412.15129
- MambaVision: arXiv:2407.08083v2
- کد مرجع: <https://github.com/NVlabs/MambaVision> (`mambavision/models/mamba_vision.py`)

> این پوشه با `jet_mambavision_52m/` (parameter-matched دقیق، ۵۱٬۹۰۱٬۱۸۴)
> و `jet_mambavision_fast/` (۴۶٫۵M) اشتباه نشود. تفاوت‌ها در بخش ۴ آمده است.

---

## ۱. تعداد پارامترها

طبق تصمیم این اجرا، **هیچ هدف پارامتری دقیقی** دنبال نشده است؛ فقط باید
حدود رانگ ۵۲M بیفتد تا با baseline مقایسه‌پذیر بماند.

```text
dim           = 26          ->  dims = [26, 52, 104, 208]
depths        = [1, 3, 4, 4]
num_heads     = [2, 4, 8, 16]
window_size   = [8, 8, 14, 7]
d_state       = 8
d_conv        = 3
expand        = 1
mlp_ratio     = 4.0

per coupling  = 3,224,836
total         = 16 x 3,224,836 = 51,597,376
vs ViT 52M    = -0.59%
```

`output_gate` (آن پارامتر +۱ که در نسخهٔ parameter-matched برای بستن شکاف
استفاده شده بود) **حذف شده است**، چون این‌جا نیازی به تطبیق دقیق نیست و آن
gate در مقاله وجود ندارد.

---

## ۲. چه چیزهایی عیناً مطابق مرجع است

- نام‌گذاری و ساختار کلاس‌ها: `PatchEmbed`، `Downsample`، `ConvBlock`،
  `MambaVisionMixer`، `Attention`، `Block`، `MambaVisionLayer` — همان‌طور
  که در فایل مرجع هست، تا diff کردن دو فایل ممکن باشد.
- `d_state = 8`، `d_conv = 3`، `expand = 1` — دقیقاً همان مقادیری که در
  `Block.__init__` مرجع hardcode شده است (مقاله در Algorithm 1 عدد ۱۶ را
  نوشته؛ اختلاف مقاله و کد خودشان، بخش ۵).
- `bias = False` روی `in_proj` و `out_proj`، و `bias = conv_bias // 2` روی
  هر دو `conv1d` که در پایتون `True // 2 == 0` می‌شود، یعنی **بدون bias**.
- `_init_weights` واقعی مرجع: `trunc_normal_(std=0.02)` روی وزن همهٔ
  `nn.Linear`ها و صفر کردن همهٔ biasها، که آخرین کار `__init__` است.
- `ConvBlock`: `Conv2d(bias=True)` → `BatchNorm2d(eps=1e-5)` →
  `GELU(approximate="tanh")` → `Conv2d` → `BatchNorm2d` + residual.
- `Attention`: یک `qkv` یکپارچه، QK-norm اختیاری، `F.scaled_dot_product_attention`.
- `Block`: نیمهٔ دوم هر stage attention است و نیمهٔ اول mixer
  (`counter in transformer_blocks`، بخش ۳.۲.۲ مقاله) — شامل قاعدهٔ
  depth فرد که یک mixer اضافه می‌دهد.
- `MambaVisionLayer`: `window_partition` / `window_reverse` واقعی.
- `Downsample`: فقط یک `Conv2d(dim, 2*dim, 3, 2, 1, bias=False)` — بدون
  norm و بدون activation — پس عرض کانال‌ها دقیقاً دو برابر می‌شود.
- عرض stageها به‌صورت `dim * 2**i` از یک عدد `dim`، و `head_dim` ثابت
  (`dim/2`) در stage 3 و 4 — همان الگوی مرجع.
- `BatchNorm2d` روی خروجی آخرین stage قبل از decoder (همان `self.norm` مرجع).

---

## ۳. جاهایی که عمداً یکسان نیست (و چرا)

1. **DropPath حذف شده است.** مقدار پیش‌فرض مرجع `drop_path_rate=0.2` است که
   برای ۳۰۰ epoch روی ImageNet-1K تنظیم شده. این‌جا ۲۸ epoch روی
   Tiny-ImageNet-200 داریم؛ stochastic depth مربوط به رژیمی است که ما در آن
   نیستیم. `layer_scale` نگه داشته شده و پیش‌فرضش `None` است (یعنی gamma = 1،
   همان چیزی که خود MambaVision-T استفاده می‌کند).
2. **استم stride-1 است.** `PatchEmbed` مرجع با دو conv stride-2 ورودی را ۴
   برابر کوچک می‌کند چون RGB خام می‌گیرد. JET از قبل با patchify به نقشهٔ
   ۱۶×۱۶ رسیده (همان H/4). ساختار دو-conv، `BatchNorm2d(eps=1e-4)` و `ReLU`
   حفظ شده‌اند؛ فقط stride حذف شده است.
3. **هیچ positional embedding وجود ندارد.** مرجع هم ندارد. پارامتر
   `pos_emb` در `jet_mambavision_52m/` یک انحراف از مرجع بود و این‌جا
   بازتولید نشده است.
4. **decoder از نوع U-Net.** مرجع classifier است (BN → avgpool → Linear).
   JET به ازای هر patch یک جفت `(bias, raw_scale)` می‌خواهد، پس decoder با
   skip تا ۱۶×۱۶ و `LayerNorm2d` و projection صفر-مقدار ۱×۱ جای head
   دسته‌بندی را می‌گیرد. `final_proj` **بعد از** `_init_weights` صفر می‌شود،
   وگرنه همان تابع مقدار `trunc_normal(0.02)` را رویش می‌گذاشت. این تنها
   جای initialization است که از مرجع فاصله دارد و دلیلش الزام JET به
   identity-at-init است.
5. **window به اندازهٔ نقشهٔ stage بریده می‌شود.** مرجع windowهای
   `[8, 8, 14, 7]` دارد و تا مضرب بعدی pad می‌کند؛ در ورودی ۲۲۴ این کار
   دقیقاً برابر نقشهٔ stage 3 (۱۴×۱۴) و stage 4 (۷×۷) می‌شود، یعنی یک
   window روی کل stage و بدون pad. این‌جا نقشه‌ها ۴×۴ و ۲×۲ هستند، پس
   window=۱۴ به‌طور تحت‌اللفظی نقشهٔ ۴×۴ را تا ۱۴×۱۴ pad می‌کرد و ۱۹۶
   توکن (که بیشترشان صفرند) اسکن می‌شد. بریدن window به اندازهٔ نقشه، همان
   رفتاری را بازتولید می‌کند که مرجع در رزولوشن بومی خودش دارد. برای
   windowing واقعی، `window_size` کوچک‌تر بدهید.
6. **`A_log` و `D` علامت `_no_weight_decay = True` دارند** (مثل مرجع)؛
   trainer یک param group تنها دارد، پس چیزی این علامت را نمی‌خواند و
   صرفاً مستندسازی است.

### یک تفاوت که مرجع «باگ» دارد و ما تکرارش نکردیم

مرجع `dt` را از `self.dt_proj(dt)` می‌گیرد (که bias داخلش هست) و **دوباره**
همان bias را به‌عنوان `delta_bias` به `selective_scan_fn` می‌دهد، پس
عملاً `softplus(Wx + 2b)` حساب می‌شود. این باگ فقط به این دلیل بی‌اثر است
که `_init_weights` قبلاً تمام biasها را صفر کرده (بخش ۵). ما bias را یک بار
اعمال می‌کنیم. اگر روزی checkpoint رسمی لود کردید، اول چک کنید
`dt_proj.bias` صفر است یا نه.

---

## ۴. تفاوت با `jet_mambavision_52m/`

| مورد | `jet_mambavision_52m/` | این پوشه |
|---|---|---|
| `d_state` | 16 | **8** (کد مرجع) |
| `expand` (اسمی) | 2 | **1** (اثر عملی یکی است) |
| `in_proj`/`out_proj`/`conv1d` bias | دارد | **ندارد** |
| init وزن‌ها | xavier | **trunc_normal(0.02)** |
| `dt_proj.bias` در init | `U(0.001, 0.1)` | **0** (اثر `_init_weights`) |
| Δ مؤثر در init | 0.52…0.95 | **~0.693 ثابت** |
| GELU در stage 1/2 | exact | **approximate="tanh"** |
| استم | ۱ conv + BN + GELU | **۲ conv + BN(1e-4) + ReLU** |
| downsample | conv + BN + GELU | **فقط conv stride-2** |
| عرض stageها | `[46, 71, 124, 264]` | **`[26, 52, 104, 208]`** (هندسی) |
| heads در stage 3/4 | 4 / 8 | **8 / 16** |
| head_dim | 31 / 33 | **13 / 13** (ثابت، مثل مرجع) |
| positional embedding | دارد | **ندارد** |
| DropPath | ندارد | ندارد (تنها جزء حذف‌شده از مرجع) |
| `output_gate` | دارد | **ندارد** |
| پارامترها | 51,901,184 (دقیق) | 51,597,376 (−0.59%) |

---

## ۵. تطبیق با مقاله در برابر کد

مقاله در Algorithm 1 (صفحهٔ ۳) می‌نویسد `d_state=16`، ولی کد رسمی در
`Block.__init__` عدد `8` را hardcode کرده است. کد، همان چیزی است که
checkpointهای منتشرشده را ساخته، پس این‌جا `8` انتخاب شده است. برای
همین‌طور: pseudo-code مقاله `bias` را ذکر نکرده (یعنی پیش‌فرض `True`) ولی
کد `bias=False` دارد — این‌جا کد مبنا است، نه pseudo-code.

یک نکتهٔ دیگر: متن مقاله discretization را به شکل ZOH می‌نویسد
(`B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB`) ولی `selective_scan_fn` در عمل تقریب
Euler را به کار می‌برد (`B̄ = Δ·B`). اسکن این پوشه همان Euler است، یعنی
همان چیزی که کد واقعاً اجرا می‌کند.

---

## ۶. اجرا

```bash
python jet_mambavision_52m_original/train.py \
    --config jet_mambavision_52m_original/configs/tinyimagenet_mambavision_52m_original.json \
    --device cuda:0
```

smoke (۳۲ تصویر، یک step):

```bash
python jet_mambavision_52m_original/train.py \
    --config jet_mambavision_52m_original/configs/tinyimagenet_mambavision_52m_original_smoke.json \
    --device cuda:0
```

همان trainer و همان دادهٔ `jet_mambavision_52m/` است (کپی verbatim)؛ فقط
`backbone_kwargs` و مسیرهای output عوض شده‌اند. بودجهٔ آموزشی عیناً یکی است
(۲۸ epoch، lr 3e-4، AdamW، effective batch 1024) تا مقایسه معنا داشته باشد.

---

## ۷. تأییدهای انجام‌شده (۲۰۲۶-۱۲-۰۵)

```text
total params       51,597,376   (16 x 3,224,836، همهٔ couplingها هماندازه)
stage dims         [26, 52, 104, 208]
stage composition  stage0: 1x ConvBlock | stage1: 3x ConvBlock
                   stage2: 2x Mixer + 2x Attention (dim 104, heads 8,  head_dim 13)
                   stage3: 2x Mixer + 2x Attention (dim 208, heads 16, head_dim 13)
mixer              d_state=8  d_conv=3  expand=1  inner=104  dt_rank=7
biases             in_proj/out_proj/conv1d = False/False/False
dt_proj.bias       0.0000..0.0000        (پس از _init_weights، مثل مرجع)
dt_proj.weight std 0.0198                (مرجع: ~0.019)
pos_emb / gate     ندارد / ندارد
window_partition   4x4→(B,16,C) round-trip 0.0 ; 8x8 با window=4 → ۸ window، round-trip 0.0
identity at init   z - patchify = 0.000e+00 ، logdet = 0.000e+00
inverse round-trip 0.000e+00 (در init) ، 3.9e-06 (پس از شکستن تقارن final_proj)
grad               هر ۲۷۵۲ پارامتر گرادیان می‌گیرند
smoke              params 1,463,072 (dim=16، ۲ coupling) → val_bpd 8.5266
```

عدد `val_bpd = 8.5266` همان floor مدل untrained است؛ یعنی مدل در init
دقیقاً identity است و BPD فقط از prior یکنواخت می‌آید.

---

## ۸. گزارش مرتبط

مبنای این پوشه، audit تاریخ ۲۰۲۶-۱۲-۰۵ است که mixer ما را با پورت
verbatim مرجع مقایسه کرد: پس از صفر کردن biasهای اضافه و bias دوگانهٔ
مرجع، خروجی mixer در fp32 **bit-identical** بود (`max|diff| = 0.0`).
یعنی منطق SSM از ابتدا درست بود و تمام تفاوت‌ها در initialization و
سیم‌کشی stageها بودند — همین دو مورد در این پوشه اصلاح شده‌اند.