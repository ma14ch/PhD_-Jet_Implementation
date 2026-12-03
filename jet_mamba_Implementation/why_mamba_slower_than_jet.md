# چرا JET-Mamba از JET-ViT کندتر است؟

این فایل توضیح می‌دهد چرا نسخهٔ Mamba داخل coupling، با اینکه **پارامتر کمتری** دارد،
روی همین ماشین از نسخهٔ ViT کندتر است. تمرکز روی **هزینهٔ محاسبات و پیاده‌سازی** است،
نه کیفیت مدل.

> منظور از «JET» در این متن، نسخهٔ **ViT 52M** در `jet_tinyimagenet_52m/` است
> (۱۶ coupling layer، ViT depth 4، width 256، ۵۱٬۹۰۱٬۱۸۴ پارامتر).
> منظور از «JET-Mamba» نسخهٔ `jet_mamba_Implementation/` است
> (۱۶ coupling layer، ۴ Mamba block، width 256، bidirectional، ۲۹٬۴۰۵٬۹۵۲ پارامتر).

---

## ۱. خلاصهٔ یک‌خطی

Mamba از نظر تئوری \(O(L)\) است و ViT از نظر تئوری \(O(L^2)\)؛ اما در این مسئله
\(L=256\) کوچک است، و پیاده‌سازی Mamba در این پروژه **kernel کامپایل‌شدهٔ fused**
ندارد. بنابراین هزینهٔ عملی تحت تأثیر سه چیز است:

1. **حلقه/اسکن sequential** به‌جای GEMMهای بزرگ و Tensor-Core-friendly،
2. **پیاده‌سازی مرجع PyTorch** با هزاران `solve_triangular` کوچک،
3. **micro-batch کوچک‌تر** و در نتیجه استفادهٔ کمتر از GPU.

به همین دلیل مزیت خطی Mamba در \(L=256\) ظاهر نمی‌شود.

---

## ۲. اعداد اندازه‌گیری‌شده

همهٔ زمان‌های «micro-step» روی **RTX 3070** و با `bf16` اندازه‌گیری شده‌اند.
ستون «epoch» از همان micro-step محاسبه شده و ستون «۲۸ epoch» extrapolated است
(زمان validation لحاظ نشده).

| مدل | GPU | micro-batch | s/micro-step | s/image | epoch | ۲۸ epoch |
|---|---|---:|---:|---:|---:|---:|
| **JET ViT 52M** (16L, d4, w256, h4) | 3070 | 32 | 0.244* | 0.0076 | **12.8 min** (measured) | **6h22m** (measured) |
| **JET-Mamba current** (16L, d4, w256, bi) | 3070 | 4 | 4.362 | 1.09 | 30.29 h | ~35 روز |
| JET-Mamba 16L, d1, w128, uni + ckpt | 3070 | 16 | 0.962 | 0.060 | 1.67 h | ~47 h |
| JET-Mamba 8L, d1, w128, uni | 3070 | 16 | 0.348 | 0.022 | 0.60 h | ~17 h |

\* عدد ViT از لاگ واقعی run است: ۷٫۸ ثانیه برای هر optimizer step با
`grad_accum=32`، یعنی \(\approx 0.244\) ثانیه برای هر micro-step 32تایی.
نسبت سرعت **ViT 52M به Mamba current** حدود **۱۴۰ برابر** در هر تصویر است،
در حالی که Mamba پارامتر کمتری دارد.

---

## ۳. دلیل اول: پیاده‌سازی خالص PyTorch، نه kernel fused

Mamba رسمی سرعتش را مدیون یک **selective scan kernel** است که:

- discretization و scan را در **SRAM** انجام می‌دهد،
- ماتریس بزرگ \((B,L,D,N)\) را در HBM نمی‌نویسد،
- در backward stateها را recompute می‌کند،
- عملیات را در یک یا چند kernel ادغام می‌کند.

در این پروژه:

- `mamba_ssm` و `causal_conv1d` نصب نیستند،
- `nvcc` وجود ندارد، پس کامپایل kernel رسمی ممکن نیست،
- `torch.associative_scan` هم در torch 2.15 موجود نیست.

بنابراین `selective_scan` با یک **حل مثلثی چانک‌شده** پیاده شده است:

\[
h_t = e^{\Delta_t A} h_{t-1} + \Delta_t B_t x_t
\]

برای هر chunk از طول ۸، این بازگشت به دستگاه پایین‌مثلثی
\(h_t-a_t h_{t-1}=b_t\) تبدیل و با `torch.linalg.solve_triangular` حل می‌شود.
این روش از نظر ریاضی درست است (خطای ۴٫۸e-۷ نسبت به حلقهٔ naive)، اما:

- برای هر mixer، ۲۵۶ توکن به **۳۲ chunk** تقسیم می‌شود،
- هر chunk یک solve جداگانه دارد،
- هر `BiMambaBlock` دو جهت را اسکن می‌کند،
- ۱۶ coupling layer × ۴ block × ۲ جهت = **۱۲۸ mixer call** در هر forward،
- یعنی حدود **۴۰۹۶ solve** در هر forward (و به‌همراه backward).

هر solve کوچک است و overhead launch و autograd آن از خود محاسبه بیشتر می‌شود.
این دقیقاً همان چیزی است که kernel fused حذف می‌کند.

---

## ۴. دلیل دوم: GEMM بزرگ در برابر scan حافظه‌محور

ViT داخل coupling از attention و MLP استفاده می‌کند:

- \(QK^\top\) و \(AV\): ماتریس‌های \(256\times256\) با ضرب‌های بزرگ،
- MLP: ماتریس‌های `256 → 1024 → 256`،
- همهٔ این‌ها به **Tensor Cores** و cuBLAS نگاشت می‌شوند و GPU را اشباع می‌کنند.

Mamba:

- در هر گام فقط یک به‌روزرسانی state از مرتبهٔ \(D_{\text{inner}}\times N\) دارد
  (مثلاً \(512\times16\))،
- وابستگی زمانی \(h_t\) به \(h_{t-1}\) دارد، پس موازی‌سازی کامل روی طول دنباله
  ممکن نیست،
- نسبت **arithmetic intensity** پایین است؛ یعنی به ازای هر بار خواندن/نوشتن
  حافظه، محاسبهٔ کمی انجام می‌شود.

در \(L=256\)، attention هنوز خیلی efficient است؛ جریمهٔ \(O(L^2)\) در این طول
کوچک است. مزیت \(O(L)\) Mamba از طول‌های چند هزار به بعد جدی می‌شود.

---

## ۵. دلیل سوم: bidirectional بودن، هزینه را دو برابر می‌کند

coupling در JET برای **همهٔ پچ‌ها هم‌زمان** پارامتر پیش‌بینی می‌کند و autoregressive
نیست. برای اینکه هر پچ هم گذشته و هم آینده را ببیند، `BiMambaBlock` یک اسکن جلو و
یک اسکن عقب انجام می‌دهد و جمع می‌کند.

- این کار context دوطرفه می‌دهد،
- ولی تعداد mixer callها را **دو برابر** می‌کند.

اگر `mamba_bidirectional=false` شود، زمان تقریباً نصف می‌شود؛ ولی context فقط
یک‌طرفه (row-major) می‌شود.

---

## ۶. دلیل چهارم: checkpointing

برای اینکه autograd حافظهٔ همهٔ stateهای میانی scan را نگه ندارد،
`mamba_checkpointing=true` است. در backward، هر `BiMambaBlock` دوباره forward
می‌شود.

- این حافظه را از OOM به ~۱ GiB می‌رساند،
- ولی حدود ۳۰–۵۰٪ زمان اضافه می‌کند.

ViT 52M با batch 32 و بدون checkpointing اجرا می‌شود، چون حافظه‌اش کافی است.
یعنی مقایسه از این نظر هم به نفع ViT است.

---

## ۷. دلیل پنجم: micro-batch کوچک‌تر

برای رسیدن به batch مؤثر ۱۰۲۴:

| مدل | micro-batch | grad_accum | تعداد micro-step در هر optimizer step |
|---|---:|---:|---:|
| ViT 52M | 32 | 32 | 32 |
| Mamba current | 4 | 256 | **256** |
| Mamba fast (8L) | 16 | 64 | 64 |

Mamba فعلی به‌خاطر حافظهٔ scan فقط batch=4 می‌تواند بگیرد. در batch کوچک:

- GPU کمتر اشباع می‌شود،
- overhead هر kernel launch نسبت به کار مفید بیشتر است،
- و ۲۵۶ micro-step در هر optimizer step یعنی ۸ برابر ViT.

`fast` با batch=16 این مشکل را تا حد زیادی کم می‌کند و به ۰٫۳۴۸ ثانیه/step
می‌رسد.

---

## ۸. دلیل ششم: طول دنباله ۲۵۶ برای Mamba کوتاه است

Mamba برای دنباله‌های بلند طراحی شده است. در \(L=256\):

- attention: \(256^2=65{,}536\) تعامل، ولی به شکل GEMM بزرگ و موازی،
- Mamba: ۲۵۶ گام بازگشتی، ولی با overhead و وابستگی sequential.

بنابراین «خطی بودن» Mamba در این طول به معنای «سریع‌تر بودن» نیست. اگر
\(L\) به چند هزار برسد، برتری asymptotical بهتر دیده می‌شود.

---

## ۹. چرا با پارامتر کمتر کندتر است؟

پارامترها معیار **میزان محاسبه** نیستند:

- ViT 52M: پارامتر بیشتر، ولی محاسباتش dense GEMM و Tensor-Core-friendly است.
- Mamba 29.4M: پارامتر کمتر، ولی محاسباتش memory-bound و sequential است و
  در این پیاده‌سازی با هزاران solve کوچک انجام می‌شود.

به همین دلیل «۲۹M < ۵۱M» به معنای «سریع‌تر» نیست. سرعت اینجا بیشتر تابع
**شکل محاسبه و کیفیت kernel** است تا تعداد پارامتر.

---

## ۱۰. چه چیزی می‌تواند سریع‌ترش کند؟

| راه | اثر | وضعیت |
|---|---|---|
| `mamba_ssm` + `causal_conv1d` با kernel fused | بزرگ‌ترین اثر؛ حذف solveهای کوچک و HBM traffic | نیاز به `nvcc` و سازگاری نسخه‌ها؛ اینجا ممکن نیست |
| `mamba_bidirectional=false` | ~۲ برابر | آماده در config |
| `block_depth=1` | ~۴ برابر نسبت به depth 4 | در configهای ۲۸ epoch |
| `block_width=128` | ~۲ برابر نسبت به 256 | در configهای ۲۸ epoch |
| micro-batch 16 به‌جای 4 | GPU utilization بهتر | در configهای ۲۸ epoch |
| کاهش coupling layers از 16 به 8 | ~۲ برابر | `28ep_fast` |
| token pooling (۲۵۶ → ۶۴) | ~۴ برابر در scan | نیاز به تغییر معماری؛ هنوز پیاده نشده |
| `torch.compile` | **کمک نکرد** | measured: ۰٫۶۲ s/step در مقابل ۰٫۳۴۸ eager؛ کامپایل ۱۴۹ s |

---

## ۱۱. نتیجه

- Mamba فعلی **۳۰٫۲۹ ساعت/epoch** روی 3070 است؛ ViT 52M **۱۲٫۸ دقیقه/epoch**.
- این اختلاف از **پیاده‌سازی scan**، **bidirectional بودن**، **checkpointing** و
  **micro-batch کوچک** می‌آید، نه از تعداد پارامتر.
- برای ۲۸ epoch، دو config سبک ساخته شده است:
  - `tinyimagenet_mamba_28ep_fast.json` → ~۱۷ ساعت (۸ لایه، ۱٫۲۷M)
  - `tinyimagenet_mamba_28ep_16l.json` → ~۴۷ ساعت (۱۶ لایه، ۲٫۵M)
- اگر هدف مقایسهٔ منصفانه با ViT 52M است، این دو مدل هم‌ظرفیت نیستند؛
  مقایسهٔ درست نیاز به kernel کامپایل‌شده یا کارت/زمان بیشتر دارد.

---

*همهٔ زمان‌های micro-step روی RTX 3070 و با `bf16` اندازه‌گیری شده‌اند. زمان‌های
epoch و ۲۸ epoch از همان micro-step محاسبه شده‌اند و زمان validation را شامل
نمی‌شوند.*