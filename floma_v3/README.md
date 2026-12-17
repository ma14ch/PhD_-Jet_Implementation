# FLoMA-v3 — LocalFlow

نسخهٔ ۳ از مدل دو‑بخشی FLoMA: همان flow بخش اول (JET + MambaVision) که اکنون به سطح نویز
وابسته است، و یک prior گروهی که **داخل هر گروه** یک flow شرطی دقیق دارد. همه‌چیز از صفر و
مشترک آموزش می‌بیند؛ هیچ attention ای اضافه نشده و likelihood دقیق است.

```
Part I : x --flow(x, t)--> z (256×48)          # MambaVision + time embedding
Part II: z --> 4 گروه درشت‌به‌ریز --> داخل هر گروه یک flow ۴ لایه‌ای --> log p(z | t)
BPD    = [ -log p2(z|t) - logdet J1(x|t) + D ln(127.5) ] / (D ln 2),   D = 12,288
```

## تفاوت با v2 (فقط دو تغییر)

| | v2 | v3 |
|---|---|---|
| بخش اول | flow ثابت | همان flow + `noise augmentation` + `t` embedding (صفر در init) |
| داخل گروه | گاوسی قطری/کامل با استقلال شرطی | یک **local flow** با ۴ لایهٔ coupling روی ۶۴ توکن گروه |
| prior | گروهی، غیرعلّی، corruption | همان + conditioner محلی BiMamba روی بوم ۲۵۶ توکنی |
| نمونه‌گیری | ۴ گام | ۴ گام × ۴ لایه (۱۶ پاس) + denoising اختیاری |

هیچ‌کدام از این‌ها attention نیست: conditionerها `BiMambaBlock` (اسکن دوطرفه با وزن مشترک)
هستند، تبدیل‌ها affine coupling، و سرها Linear.

## اندازه و بودجه

| مؤلفه | پارامتر |
|---|---|
| flow (Part I) | ۵۱٬۵۹۹٬۷۶۸ |
| prior backbone (v2 + time embedding) | ۲۱٬۱۲۱٬۷۳۶ |
| local flow (۴ coupling × BiMamba w256/d4 + time embedding) | ۷٬۱۰۷٬۴۵۶ |
| **کل** | **۷۹٬۸۲۹٬۹۸۴** |

batch 256 × accum 4 (effective 1024)، ۹۷ استپ در اپوک، ۵۰ اپوک در کانفیگ پیش‌فرض.
زمان استپ با `--scan fused` روی 5090 اندازه‌گیری می‌شود؛ با `--scan loop` این arm عملاً
غیرقابل اجراست (چهار local flow در هر استپ).

## اجرا

```bash
# ۱) دروازه‌های صحت (روی هر دستگاهی، CPU هم کافی است)
python floma_v3/src/p0_gates_v3.py --config floma_v3/configs/floma_v3.json --device cuda:0

# ۲) preflight یک‌استپی: پارامتر، حافظه، زمان استپ، BPD اولیه
bash floma_v3/scripts/preflight_v3.sh

# ۳) ران ۵۰ اپوکی از صفر، مشترک (خروجی در floma_v3/outputs/floma_v3_50ep)
screen -dmS floma_v3 bash floma_v3/scripts/run_v3.sh

# ۴) گزارش: BPD تمیز و BPD هموارشده + گرید واقعی/بازسازی/نمونه/denoised
python floma_v3/src/report_v3.py --checkpoint floma_v3/checkpoints/floma_v3_50ep/best.pt
```

`DEVICE=cuda:1` را برای انتخاب GPU و `--epochs 200` را برای ران بلند به اسکریپت بده.

## معنای BPD

مدل روی توزیع نویزی آموزش می‌بیند، پس دو عدد دقیق داریم و هر دو گزارش می‌شوند:

- **clean (t = 0):** بدون نویز؛ با v1/v2/JET قابل مقایسه است.
- **smoothed (t = 0.5، σ = 0.05):** likelihood دقیق مدل هموارشده.

هیچ‌کدام تقریبی نیستند؛ دو شرطی از همان شبکه‌اند. `report_v3.py` هر دو را چاپ می‌کند.

## فایل‌ها

```
floma_v3/
  DESIGN.html                     سند طراحی (قبل از کد نوشته شد)
  src/jet.py                      flow + time embedding + coupling
  src/mambavision.py              همان backbone، به‌علاوهٔ t_emb در patch embedding
  src/prior_v3.py                 GroupFlowPrior + LocalFlow + LocalCoupling
  src/floma_v3.py                 wrapper مشترک، bits_per_dim، sampler
  src/train_v3.py                 trainer مشترک (noise augmentation + clean_prob)
  src/p0_gates_v3.py              ۱۰ دروازهٔ صحت
  src/report_v3.py                BPD دوگانه + گرید تصویری
  configs/floma_v3.json           کانفیگ کامل
  configs/smoke_v3.json           کانفیگ کوچک برای تست سریع
  scripts/preflight_v3.sh         یک استپ واقعی
  scripts/run_v3.sh               ران اصلی
```

## نکته‌های init

- پروجکشن خروجی هر coupling در flow و در local flow صفر است ⇒ در گام صفر
  `local flow = identity` و مدل دقیقاً v2 است (gate 2 و 4).
- `time_mlp`/`time_embed` هم لایهٔ آخرشان صفر است ⇒ `t = 0` در init همان مسیر بدون
  زمان است (gate 8)، ولی گرادیان به لایهٔ اول می‌رسد و مدل وابستگی به `t` را یاد می‌گیرد.
- `init_std = 1.0` (نه 7.93) چون هر دو بخش از صفر شروع می‌کنند؛ BPD گام صفر ≈ 8.56.