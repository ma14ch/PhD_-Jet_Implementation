# JET با Mamba در Coupling — نسخهٔ مرجع PyTorch

جایگزینی شبکهٔ `DNN` (ViT) داخل couplingهای JET با یک **Mamba backbone**.
این پوشه از `jet_tinyimagenet_52m/` (پیکربندی ۵۱٫۹M) جدا شده و فقط شبکهٔ داخل
coupling عوض شده است؛ patchify، affine coupling، log-det، BPD، داده، آموزش و
checkpointها همان ساختار قبلی را دارند.

مقاله‌ها:

- JET: *Jet: A Modern Transformer-Based Normalizing Flow*، arXiv:2412.15129
- Mamba: *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*، arXiv:2312.00752v2

توضیح مفهومی Mamba (فارسی، بدون آزمایش‌ها) در `mamba_explained_fa.md` است.

> **مهم:** این یک پیاده‌سازی مرجع با PyTorch خالص است، نه kernel بهینهٔ CUDA.
> `mamba_ssm` و `causal_conv1d` در این محیط نصب نیستند و `nvcc` هم وجود ندارد.
> بنابراین selective scan با یک حل مثلثی چانک‌شده در PyTorch حساب می‌شود.
> صحت ریاضی تأیید شده است، اما سرعت آموزش برای ۲۰۰ epoch روی این ماشین
> عملاً کافی نیست؛ بخش «محدودیت‌ها» را قبل از اجرای طولانی بخوانید.
>
> توضیح کامل و عددیِ اینکه چرا Mamba از ViT کندتر است:
> [`why_mamba_slower_than_jet.md`](why_mamba_slower_than_jet.md).
>
> گزارش فنی آمادهٔ ارسال به استاد (PDF):
> [`mamba_vs_vit_technical_report_fa.pdf`](mamba_vs_vit_technical_report_fa.pdf).

---

## ۱. چه چیزی عوض شده؟

| بخش | نسخهٔ ۵۲M (ViT) | این نسخه (Mamba) |
|---|---|---|
| شبکهٔ coupling | `DNN` = ViT encoder | `MambaDNN` = bidirectional Mamba |
| ورودی/خروجی | `(B,256,24) → (bias, raw_scale)` | همان |
| hidden width | 256 | 256 |
| depth | 4 ViT blocks | 4 Mamba blocks |
| heads | 4 | ندارد |
| ترتیب/context | self-attention روی ۲۵۶ توکن | اسکن دوطرفه روی ۲۵۶ توکن |
| positional info | learned pos emb | learned pos emb + ترتیب اسکن |
| مقداردهی خروجی | `final_proj` صفر | همان؛ identity در init |
| پارامترها | ۵۱٬۹۰۱٬۱۸۴ | **۲۹٬۴۰۵٬۹۵۲** |
| checkpoint | ~۰٫۶ GB | ~۰٫۳۴ GB |

پارامتر کمتر است چون Mamba mixer از attention + MLP ارزان‌تر است. اگر
پارامتر برابر ۵۲M می‌خواهید، باید width/depth را بزرگ‌تر کنید؛ این کار
سرعت را بدتر می‌کند.

---

## ۲. معماری Mamba داخل coupling

```text
x1: (B, 256, 24)
  → Linear(24 → 256)
  → + learned positional embedding (1, 256, 256)
  → 4 × BiMambaBlock:
        h = LayerNorm(x)
        y_f = MambaMixer(h)                     # forward scan
        y_b = flip(MambaMixer(flip(h)))         # backward scan
        x = x + y_f + y_b
  → LayerNorm
  → Linear(256 → 48)
  → chunk → bias (24), raw_scale (24)
```

و بعد همان coupling مقاله:

\[
y_1=x_1,\qquad y_2=(x_2+\text{bias})\cdot\sigma(\text{raw\_scale})\cdot 2
\]

### MambaMixer

مسیر دقیق:

```text
x → in_proj → split(x_branch, gate)
x_branch → causal Conv1d(k=4) → SiLU
        → x_proj → (delta_raw, B, C)
        → delta = softplus(dt_proj(delta_raw))
        → selective scan → y
y * SiLU(gate) → out_proj
```

- `d_state=16`، `expand=2` یعنی inner dimension = ۵۱۲.
- `A = -exp(A_log)` و `delta > 0`، بنابراین `a_t = exp(delta_t A) ∈ (0,1]`.
- اسکن دقیقاً همان بازگشت \(h_t=a_t h_{t-1}+b_t\) را حل می‌کند.
- خروجی `y_t = <C_t, h_t> + D * x_t`.
- scan در `float32` اجرا می‌شود، حتی وقتی بقیهٔ مدل با `bf16` autocast است.

### چرا bidirectional؟

coupling در JET هم‌زمان برای **همهٔ** پچ‌ها پارامتر پیش‌بینی می‌کند؛ autoregressive
نیست. یک اسکن causal فقط پچ‌های قبلی در ترتیب row-major را می‌بیند. جمع یک اسکن
جلو و یک اسکن عقب (با وزن‌های مشترک) به هر پچ context دوطرفه می‌دهد. این
«Vision Mamba»گونه است، نه Mamba زبانی خالص.

---

## ۳. چرا پیاده‌سازی خالص PyTorch؟

`mamba_ssm` نصب نیست و بدون `nvcc` هم قابل build نیست. `torch.associative_scan`
در torch 2.15 وجود ندارد. بنابراین selective scan به این شکل پیاده شده است:

- دنباله به chunkهای ۸تایی تقسیم می‌شود.
- در هر chunk، بازگشت به دستگاه پایین‌مثلثی
  \(h_t-a_t h_{t-1}=b_t\) تبدیل و با `torch.linalg.solve_triangular` حل می‌شود.
- حالت `h` بین chunkها carry می‌شود.
- gradientها از همان solve عبور می‌کنند؛ هیچ تقریب یا detach ای وجود ندارد.

این روش پایدار است (چون \(a_t\le 1\)) و از یک حلقهٔ Python روی ۲۵۶ توکن
اجتناب می‌کند. اما به اندازهٔ kernelهای fused CUDA سریع نیست.

---

## ۴. ساختار پوشه

```text
jet_mamba_Implementation/
├── README.md
├── mamba_explained_fa.md      # توضیح مفهومی Mamba
├── 2312.00752v2.pdf           # مقاله Mamba
├── requirements.txt
├── __init__.py
├── mamba.py                   # selective_scan + MambaMixer + BiMambaBlock + MambaDNN
├── jet.py                     # Jet با MambaDNN در coupling
├── data.py                    # Tiny-ImageNet + dequantization + BPD
├── train.py                   # آموزش/validation/checkpoint/لاگ
├── evaluate.py                # ارزیابی checkpoint
├── sample.py                  # نمونه‌گیری
└── configs/
    ├── tinyimagenet_mamba.json
    └── tinyimagenet_mamba_smoke.json
```

---

## ۵. اجرای smoke

```bash
python jet_mamba_Implementation/train.py \
  --config jet_mamba_Implementation/configs/tinyimagenet_mamba_smoke.json \
  --device cuda:1
```

این اجرا ۳۲ تصویر train و ۱۶ تصویر val، مدل ۲ لایه با width 64، و یک epoch است.
باید در ابتدا gate را ببینید:

```text
init gate: val_bpd=8.5266 on 16 images
```

مدل آموزش‌ندیده دقیقاً identity است (`bias=0`, `scale=1`)، بنابراین BPD آن
باید بالای ۸ باشد. در اجرای تأییدشده، round-trip و `logdet` در init دقیقاً صفر
بودند و `reconstruction_mse` حدود `1.6e-17` بود.

صحت خودِ `selective_scan` هم جداگانه با یک حلقهٔ naive مقایسه شد:
حداکثر خطای مطلق **`4.8e-7`** در fp32، و گرادیان‌ها finite بودند.

---

## ۶. آموزش کامل

```bash
python jet_mamba_Implementation/train.py \
  --config jet_mamba_Implementation/configs/tinyimagenet_mamba.json \
  --device cuda:1
```

پیکربندی اصلی:

- ۱۶ coupling layer
- ۴ Mamba block در هر coupling
- width 256، `d_state=16`، `expand=2`
- bidirectional
- `mamba_scan_chunk=8`
- `mamba_checkpointing=true`
- `batch_size=4 × grad_accum=256` = effective batch 1024

### سرعت اندازه‌گیری‌شده

روی RTX 3060 12 GB، با checkpointing، مدل ۲۹٫۴M:

| batch | زمان یک step | حافظهٔ اوج | s/img |
|---:|---:|---:|---:|
| 2 | 4.565 s | 0.81 GiB | 2.28 |
| 4 | 5.229 s | 1.18 GiB | 1.31 |

نسبت به ViT 52M (`0.0104 s/img`)، این حدود **۱۲۵ برابر کندتر** است.
با batch=4، هر epoch (۱۰۰k تصویر) حدود **۳۶ ساعت** طول می‌کشد و ۲۰۰ epoch
عملاً چند ماه است. این عدد برای شفافیت است، نه تشویق به اجرا.

اگر واقعاً می‌خواهید این معماری را train کنید:

1. روی ماشینی با `nvcc`، `mamba_ssm` و `causal_conv1d` را نصب کنید و
   `selective_scan` را با kernel رسمی عوض کنید؛
2. یا `mamba_bidirectional=false` و `block_depth`/`block_width` را کم کنید؛
3. یا فقط چند coupling layer را Mamba کنید و بقیه را ViT نگه دارید.

### گزینه‌های ۲۸ epoch روی 3070

همهٔ عددهای این جدول روی **RTX 3070** اندازه‌گیری شده‌اند (micro-step با
`AdamW`، `bf16`، بدون eval). ستون آخر ۲۸ epoch را بدون زمان validation نشان
می‌دهد.

| config | layers / depth / width / direction | params | micro-batch | s/step | epoch | ۲۸ epoch |
|---|---|---:|---:|---:|---:|---:|
| فعلی | 16 / 4 / 256 / bidirectional | 29.4M | 4 | 4.362 | 30.29 h | **~35 روز** |
| میانی | 16 / 2 / 128 / unidirectional | 4.4M | 4 | 1.134 | 7.88 h | ~9.2 روز |
| ۱۶ لایه | 16 / 1 / 128 / unidirectional + ckpt | 2.5M | 16 | 0.962 | 1.67 h | **~47 ساعت** |
| سریع | 8 / 1 / 128 / unidirectional | 1.27M | 16 | 0.348 | 0.60 h | **~17 ساعت** |

دو config آماده:

- `configs/tinyimagenet_mamba_28ep_16l.json` — ۱۶ coupling layer، depth 1،
  width 128، unidirectional، checkpointing. حدود **۴۷ ساعت** برای ۲۸ epoch.
- `configs/tinyimagenet_mamba_28ep_fast.json` — ۸ coupling layer، depth 1،
  width 128، unidirectional. حدود **۱۷ ساعت** برای ۲۸ epoch.

```bash
python jet_mamba_Implementation/train.py \
  --config jet_mamba_Implementation/configs/tinyimagenet_mamba_28ep_fast.json \
  --device cuda:0

python jet_mamba_Implementation/train.py \
  --config jet_mamba_Implementation/configs/tinyimagenet_mamba_28ep_16l.json \
  --device cuda:0
```

**هشدار مقایسه:** هیچ‌کدام از این دو، هم‌ظرفیت ۵۱٫۹M ViT نیستند. `fast`
فقط ۱٫۲۷M پارامتر دارد؛ برای دیدن رفتار Mamba در همین pipeline خوب است، ولی
مقایسهٔ علمی با ۵۲M نیست. برای مقایسهٔ منصفانه باید مدل ۲۹٫۴M را با kernel
کامپایل‌شده train کرد، نه این پیاده‌سازی مرجع.

---

## ۷. لاگ‌ها و checkpoint

مثل نسخهٔ ۵۲M:

```text
outputs/jet_mamba_52m/
├── train.log
├── metrics.jsonl
├── metrics.csv
├── history.json
├── results.json
└── samples/

checkpoints/jet_mamba_52m/
├── last.pt
├── best.pt
└── epoch_XXXX.pt
```

دیدن زنده:

```bash
tail -f outputs/jet_mamba_52m/train.log
```

---

## ۸. ارزیابی و نمونه‌گیری

```bash
python jet_mamba_Implementation/evaluate.py \
  --checkpoint checkpoints/jet_mamba_52m/best.pt \
  --split val --device cuda:1

python jet_mamba_Implementation/sample.py \
  --checkpoint checkpoints/jet_mamba_52m/best.pt \
  --count 64 --device cuda:1
```

---

## ۹. قرارداد BPD

همان مقاله و همان نسخهٔ ۵۲M:

```text
x = I/127.5 - 1 + U(0, 1/127.5)
-log2 p(pixel) = -log2 p(x) + log2(127.5)
```

تصحیح `log(127.5)` **به ازای هر عنصر و داخل sum** اضافه می‌شود. مدل
آموزش‌ندیده باید حدود `8.56` bpd بدهد.

---

## ۱۰. محدودیت‌ها و نکات صادقانه

- **سرعت:** پیاده‌سازی مرجع است؛ برای training در مقیاس مقاله مناسب نیست.
  عددهای بالا با checkpointing و batch کوچک اندازه‌گیری شده‌اند.
- **پارامتر:** ۲۹٫۴M است، نه ۵۱٫۹M. Mamba mixer ارزان‌تر از ViT block است.
  برای iso-parameter باید width/depth را افزایش داد که سرعت را بدتر می‌کند.
- **bidirectional:** برای تصویر مناسب است، ولی Mamba اصلی causal است.
  این یک انطباق آگاهانه برای coupling غیر autoregressive است.
- **checkpointing:** برای batch=4 لازم است؛ بدون آن autograd حافظهٔ زیادی
  می‌خواهد و batch=2 هم OOM می‌شود.
- **بدون `mamba_ssm`:** هیچ وابستگی خارجی جدیدی اضافه نشده است. اگر kernel
  رسمی را نصب کنید، `selective_scan` را می‌توان با آن جایگزین کرد.
- **BPD قابل مقایسه:** BPD مطلق Tiny-ImageNet را با ImageNet-1k مقاله مقایسه
  نکنید؛ فقط روند train/val و تفاوت معماری‌ها را با هم بسنجید.

---

## ۱۱. Citation

```bibtex
@article{kolesnikov2024jet,
  title={Jet: A Modern Transformer-Based Normalizing Flow},
  author={Kolesnikov, Alexander and Susano Pinto, Andr{\'e} and Tschannen, Michael},
  journal={arXiv preprint arXiv:2412.15129},
  year={2024}
}

@article{gu2023mamba,
  title={Mamba: Linear-Time Sequence Modeling with Selective State Spaces},
  author={Gu, Albert and Dao, Tri},
  journal={arXiv preprint arXiv:2312.00752},
  year={2023}
}
```