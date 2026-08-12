# راهنمای اجرا و گزارش فنی پروژه Jet روی MNIST و MNIST-M

**تاریخ گزارش:** ۲۵ ژوئیهٔ ۲۰۲۶  
**دامنه:** کد، پیکربندی‌ها، چک‌پوینت‌ها و خروجی‌های موجود در این workspace؛ به‌علاوهٔ اجرای نوت‌بوک‌های inference افزوده‌شده در این جلسه.

> این سند برای دو نوع خواننده نوشته شده است: اگر فقط می‌خواهید بدانید پروژه چه می‌کند و چطور آن را اجرا کنید، بخش‌های ۱ تا ۳ کافی‌اند. بخش‌های بعدی جزئیات فنی و نتایج قابل‌بررسی را ارائه می‌کنند.

## 1. جمع‌بندی اجرایی

### این پروژه دقیقاً چه کاری انجام می‌دهد؟

این پروژه یاد می‌گیرد که تصاویر رقم‌های دست‌نویس را تولید و بازسازی کند. مدل با دیدن تعداد زیادی رقم، الگوی توزیع آن‌ها را یاد می‌گیرد. سپس می‌توان:

1. یک تصویر رقم را به مدل داد و **کُد عددی داخلی** آن را گرفت.
2. همان کُد را دوباره به مدل داد و تصویر را بازسازی کرد.
3. یک کُد تصادفی به مدل داد و یک رقم جدید تولید کرد.

دو نسخه از مدل وجود دارد:

| نسخه | ورودی/خروجی | کاربرد |
| --- | --- | --- |
| MNIST | تصویر سیاه‌وسفیدِ یک رقم | آزمایش روی ارقام خاکستری استاندارد |
| MNIST-M | تصویر رنگیِ یک رقم | آزمایش روی نسخهٔ رنگی MNIST-M |

### اگر فقط می‌خواهید پروژه را استفاده کنید

1. Jupyter را از ریشهٔ پروژه باز کنید؛ برای نمونه: `jupyter lab`.
2. برای تصویر سیاه‌وسفید، [`notebooks/mnist_image_to_latent.ipynb`](../notebooks/mnist_image_to_latent.ipynb) را باز کنید. برای تصویر رنگی، [`notebooks/mnist_m_color_image_to_latent.ipynb`](../notebooks/mnist_m_color_image_to_latent.ipynb) را باز کنید.
3. در سلول `IMAGE_PATH` مسیر فایل PNG یا JPG خود را قرار دهید.
4. همهٔ سلول‌ها را به‌ترتیب اجرا کنید.
5. نتیجهٔ تصویریِ اصلی را در فایل `decoded_from_latent.png` در پوشهٔ output متناظر ببینید.

برای MNIST، بهتر است رقم سفید روی پس‌زمینهٔ تیره باشد. برای MNIST-M، تصویر باید رنگی باشد و در حالت ایده‌آل به ابعاد ۲۸×۲۸ یا نزدیک به آن باشد.

### کدام فایل را باید ببینم؟

پس از اجرای نوت‌بوک، چند فایل نوشته می‌شود. جدول زیر تفاوتشان را بدون ابهام نشان می‌دهد:

| فایل | معنای ساده | چه زمانی به کار می‌آید؟ |
| --- | --- | --- |
| `decoded_from_latent.png` | تصویری که مدل از کُد داخلی بازسازی کرده است | خروجی اصلی؛ از نظر نوع تصویر شبیه نمونه‌های `samples_epoch_050.png` است |
| `latent.pt` | خودِ کُد عددی دقیق مدل | وقتی می‌خواهید با برنامه‌نویسی دوباره آن را به مدل بدهید |
| `latent_raw_visualization.png` | نمایش رنگی یا خاکستریِ کمیت‌های کُد داخلی | فقط برای بررسی؛ قرار نیست شبیه یک رقم باشد |
| `input_latent_decoded_comparison.png` | ورودی، نمایش کُد داخلی و خروجی بازسازی‌شده کنار هم | مقایسهٔ سریع اجرای مدل |
| `samples_epoch_050.png` | شبکه‌ای از رقم‌های جدید که از کُدهای تصادفی تولید شده‌اند | دیدن توانایی تولید نمونهٔ جدید |

### چند واژهٔ لازم، به زبان ساده

- **مدل:** برنامهٔ یادگیرنده‌ای که از داده‌های آموزشی الگو گرفته است.
- **آموزش (training):** مرحله‌ای که مدل با مشاهدهٔ داده‌ها وزن‌های داخلی خود را تنظیم می‌کند. این مرحله قبلاً انجام شده است.
- **چک‌پوینت (checkpoint):** فایل ذخیره‌شدهٔ وزن‌های مدل پس از آموزش. مانند ذخیرهٔ وضعیت یک بازی در یک مرحله است.
- **لتنت یا کُد داخلی (latent):** مجموعه‌ای از عددها که مدل از تصویر می‌سازد. لتنت در این پروژه فشرده‌تر از تصویر نیست؛ فقط شکل دیگری از همان اطلاعات است.
- **forward:** حرکت از تصویر به لتنت.
- **inverse:** حرکت از لتنت به تصویر. در این پروژه inverse همان بخش تولیدکنندهٔ تصویر است.
- **بازسازی (reconstruction):** `inverse(forward(تصویر))`؛ یعنی مدل تصویر خودِ ورودی را دوباره بسازد.
- **نمونه‌گیری (sampling):** دادن یک لتنت تصادفی به inverse برای ساخت یک تصویر جدید.
- **BPD:** یک عدد برای سنجش میزان انطباق مدل با داده‌ها؛ در این گزارش، کوچک‌تر بودن آن بهتر است.

### چه چیزهایی تا این لحظه واقعاً اجرا شده‌اند؟

دو نوع شواهد در پروژه وجود دارد و نباید با هم اشتباه گرفته شوند:

1. **شواهد آموزش قبلی:** چک‌پوینت‌ها، history و خروجی‌های epoch ۵۰ نشان می‌دهند که آموزش دو مدل قبلاً به پایان رسیده است.
2. **اجرای فعلی:** هر دو نوت‌بوک با چک‌پوینت‌های ذخیره‌شده بارگذاری و روی یک تصویر پیش‌فرض اجرا شدند. forward، inverse و نوشتن فایل‌های خروجی با موفقیت انجام شد.

این پروژه یک پیاده‌سازی PyTorch از **Jet**، یک normalizing flow مبتنی بر Transformer، برای مدل‌سازی تصویر است. دو آزمایش کامل در workspace وجود دارند:

| آزمایش | نوع داده | کانال تصویر | چک‌پوینت | epoch ثبت‌شده | شکل لتنت هر تصویر |
| --- | --- | ---: | --- | ---: | --- |
| MNIST | رقم خاکستری | 1 | `checkpoints/mnist/jet.pt` | 50 | `(196, 4)` |
| MNIST-M | رقم با پس‌زمینه/رنگ | 3 | `checkpoints/mnist_m/jet.pt` | 50 | `(196, 12)` |

چک‌پوینت‌ها و تاریخچهٔ آموزش نشان می‌دهند که هر دو آزمایش تا پایان ۵۰ epoch پیکربندی‌شده پیش رفته‌اند. در این جلسه، آموزش دوباره اجرا نشد؛ بلکه هر دو چک‌پوینت برای **encode کردن تصویر، بازیابی لتنت و decode کردن همان لتنت** بارگذاری و اجرا شدند. نوت‌بوک‌های زیر افزوده و با نمونهٔ پیش‌فرضشان آزموده شدند:

- [`notebooks/mnist_image_to_latent.ipynb`](../notebooks/mnist_image_to_latent.ipynb): مسیر خاکستری MNIST.
- [`notebooks/mnist_m_color_image_to_latent.ipynb`](../notebooks/mnist_m_color_image_to_latent.ipynb): مسیر RGB برای MNIST-M.

از اینجا به بعد، گزارش وارد جزئیات پیاده‌سازی و نتایج عددی می‌شود.

## 2. ساختار پروژه و مسیر اجرای داده

| بخش | فایل‌های اصلی | نقش |
| --- | --- | --- |
| مدل | `jet_pytorch/models/jet.py` | patchify/unpatchify، couplingهای معکوس‌پذیر و Transformerهای conditioner |
| آموزش | `jet_pytorch/training.py` | DataLoader، حلقهٔ train/validation، loss، checkpoint و خروجی‌های دوره‌ای |
| نمونه‌گیری | `jet_pytorch/sampling.py` و `jet_pytorch/sample.py` | نمونه‌برداری از Gaussian latent و ذخیرهٔ grid تصویر |
| داده | `jet_pytorch/data/mnist.py` | خواندن آرشیوهای raw MNIST و MNIST-M |
| تنظیمات | `configs/mnist.json` و `configs/mnist_m.json` | تعریف dataset، مدل، optimizer و evaluation |
| نوت‌بوک‌های inference | `notebooks/` | تبدیل یک تصویر دلخواه به latent و inverse کردن آن با چک‌پوینت متناظر |

روند کلی برای یک تصویر، با قرارداد شکل تنسور، چنین است:

```text
MNIST:    uint8 (B, 1, 28, 28) ── normalize/dequantize ──> float (B, 28, 28, 1)
MNIST-M:  uint8 (B, 3, 28, 28) ── normalize/dequantize ──> float (B, 28, 28, 3)
                                                            │
                                                            ▼
                                                   Jet.forward(x)
                                                            │
                                  MNIST:   z با شکل (B, 196, 4)
                                  MNIST-M: z با شکل (B, 196, 12)
                                                            │
                                                            ▼
                                                   Jet.inverse(z)
                                                            │
                                                            ▼
                                      تصویر بازسازی‌شده با شکل ورودی NHWC
```

مدل یک **flow معکوس‌پذیر** است، نه autoencoder کم‌بعد. بنابراین تعداد مؤلفه‌های پیوسته حفظ می‌شود:

- MNIST: `28 × 28 × 1 = 784` و `196 × 4 = 784`.
- MNIST-M: `28 × 28 × 3 = 2352` و `196 × 12 = 2352`.

به همین دلیل، لتنت به‌تنهایی «تصویر یک‌کاناله» نیست. هر نمایش PNG از مقادیر خام لتنت فقط یک visualization است. تصویری که از نظر ماهیت مانند `samples_epoch_050.png` است، خروجی `model.inverse(z)` است.

## 3. داده‌ها و پیش‌پردازش

### 3.1 MNIST

`MNISTDataset` در `jet_pytorch/data/mnist.py` فایل‌های IDX فشرده را از `datasets/mnist/raw/` می‌خواند و tensor با شکل `(1, 28, 28)` و نوع `uint8` می‌دهد. صادرشده‌های PNG موجود در workspace شامل ۶۰٬۰۰۰ فایل train و ۱۰٬۰۰۰ فایل test هستند.

### 3.2 MNIST-M

`MNISTMDataset` همان فایل `datasets/mnist_m/keras_mnistm.pkl.gz` را می‌خواند و خروجی را از HWC به tensor با شکل `(3, 28, 28)` و نوع `uint8` تبدیل می‌کند. صادرشده‌های PNG موجود نیز ۶۰٬۰۰۰ فایل train و ۱۰٬۰۰۰ فایل test دارند.

### 3.3 تبدیل پیش از ورود به مدل

در حلقهٔ آموزش، مسیر زیر اجرا می‌شود:

1. مقدارهای `uint8` به `float` تبدیل و بر ۲۵۵ تقسیم می‌شوند تا در بازهٔ `[0, 1]` قرار گیرند.
2. `preprocess` آن‌ها را به بازهٔ `[-1, 1]` می‌برد: `x <- 2x - 1`.
3. dequantization یکنواخت با دامنهٔ `[0, 1/127.5)` افزوده می‌شود.
4. layout از NCHW به NHWC تغییر می‌کند تا با `patchify` مدل سازگار باشد.

در زمان نمایش، `postprocess` با `(x + 1) / 2` استفاده می‌شود و تصویر نهایی به بازهٔ قابل‌نمایش `[0, 1]` clip می‌گردد.

## 4. معماری مدل

### 4.1 patchification و شکل لتنت

هر تصویر با `patch_size=2` به شبکهٔ `14 × 14`، یعنی ۱۹۶ patch، تقسیم می‌شود. بعد feature هر patch برابر با تعداد pixelهای آن است:

| مدل | محتوای هر patch | `patch_dim` | tensor پس از `patchify` |
| --- | --- | ---: | --- |
| MNIST | `2 × 2 × 1` | 4 | `(B, 196, 4)` |
| MNIST-M | `2 × 2 × 3` | 12 | `(B, 196, 12)` |

`unpatchify` دقیقاً این عملیات را وارونه می‌کند. ازاین‌رو، این شکل لتنت به‌صورت ذاتی قابل تبدیل به تصویر نیست، مگر آن‌که دوباره به patchهای مکانی بازچینش شود یا از inverse شبکه عبور کند.

### 4.2 لایه‌های coupling

هر دو مدل دارای ۸ بلوک `Coupling` هستند. نوع‌های پیش‌فرض coupling به صورت دوره‌ای از دنبالهٔ زیر گرفته می‌شوند:

```text
channels, channels, channels, channels, spatial, channels, channels, channels
```

در coupling کانالی، featureها ابتدا با یک permutation قطعی که با seed صفر ساخته شده جابه‌جا و سپس به دو نیمه تقسیم می‌شوند. در coupling مکانی، ۱۹۶ patch با projection checkerboard به دو نیمهٔ فضایی تقسیم می‌شوند. در هر دو حالت، نیمهٔ اول (`x1`) شرط‌کنندهٔ نیمهٔ دوم (`x2`) است.

برای هر بلوک:

```text
(bias, raw_scale) = DNN(x1)
scale = sigmoid(raw_scale) × 2.0
y2 = (x2 + bias) × scale                 # forward
x2 = (y2 / scale) - bias                 # inverse
```

log-determinant هر بلوک از جمع `log(sigmoid(raw_scale)) + log(2.0)` روی ابعاد transformed محاسبه می‌شود. در inverse، علامت آن برعکس است. چون `scale` همواره مثبت است، تبدیل affine در این پیاده‌سازی معکوس‌پذیر باقی می‌ماند.

### 4.3 شبکهٔ conditioner در هر coupling

هر `Coupling` یک `DNN` Transformer-based دارد که ساختارش به این صورت است:

- projection اولیه از `patch_dim / 2` به width برابر ۱۲۸؛
- positional embedding قابل‌آموزش با شکل `(1, 196, 128)`؛
- یک Transformer encoder block (`block_depth=1`)؛
- self-attention با ۴ head؛
- MLP با hidden width برابر `4 × 128 = 512` و GELU؛
- LayerNorm نهایی؛
- projection خروجی از ۱۲۸ به `patch_dim` و تقسیم آن به `bias` و `raw_scale`.

وزن و bias لایهٔ `final_proj` در شروع آموزش صفر هستند؛ بنابراین هر coupling ابتدا نزدیک به نگاشت همانی است. این ویژگی برای پایداری شروع آموزش flow اهمیت دارد.

## 5. پیکربندی آموزش

هر دو config از لحاظ optimizer و زمان‌بندی یکسان‌اند و فقط dataset و `patch_dim` تفاوت دارند.

| پارامتر | مقدار |
| --- | ---: |
| epoch | 50 |
| batch size | 128 |
| accumulation steps | 1 |
| AdamW learning rate | `3e-4` |
| Adam betas | `(0.9, 0.95)` |
| weight decay | `1e-5` |
| warmup | ۱۰٪ کل updateها |
| scheduler | cosine؛ حداقل ضریب LR پیش‌فرض `0.01` |
| max gradient norm | 1.0 |
| mixed precision | فعال؛ `bfloat16` فقط روی CUDA |
| `torch.compile` | فعال در config |
| تعداد worker | 4 |

برای validation در هر epoch، `visual_count=16` تصویر برای reconstruction و `sample_count=64` latent تصادفی برای تولید نمونه استفاده می‌شود. visualization در هر epoch فعال است و seed نمونه‌ها برای epoch `e` برابر `sample_seed + e` است؛ در config مقدار پایه `sample_seed=0` است.

### 5.1 تابع هدف و BPD

تابع `bits_per_dim` prior استاندارد Gaussian را روی latent در نظر می‌گیرد. NLL شامل log-probability latent و ثابت dequantization `log(127.5)` است. سپس log-determinant flow از NLL کم می‌شود و نتیجه بر `ln(2) × تعداد مؤلفه‌های تصویر` نرمال می‌شود. در گزارش‌های موجود:

```text
BPD = (NLL - logdet) / (ln(2) × dim_count)
```

بنابراین کاهش BPD نشان‌دهندهٔ بهبود likelihood مدل روی دادهٔ validation است.

## 6. شواهد آموزش موجود در چک‌پوینت‌ها

هر checkpoint دارای `model`, `optimizer`, `scheduler`, `epoch`, configها، validation نهایی و history است. اندازهٔ فایل‌ها:

| فایل | اندازه |
| --- | ---: |
| `checkpoints/mnist/jet.pt` | 21,874,518 bytes |
| `checkpoints/mnist_m/jet.pt` | 22,025,622 bytes |

### 6.1 روند MNIST

| epoch | Train BPD | Validation BPD | Train NLL | Validation NLL | Train logdet | Validation logdet | LR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.567856 | 6.057985 | 8.642308 | 8.514800 | 1.074452 | 2.456815 | `6.0e-5` |
| 50 | 4.809627 | 4.815233 | 8.463237 | 8.463205 | 3.653610 | 3.647972 | `3.0e-6` |

Validation BPD از `6.057985` به `4.815233` کاهش یافته است؛ کاهش مطلق `1.242752` BPD و کاهش نسبی حدود **20.5٪** است. نزدیکی train و validation BPD در epoch آخر (اختلاف حدود `0.0056`) شواهدی از شکاف train/validation کوچک در سنجهٔ ثبت‌شده می‌دهد.

### 6.2 روند MNIST-M

| epoch | Train BPD | Validation BPD | Train NLL | Validation NLL | Train logdet | Validation logdet | LR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.365288 | 5.960483 | 8.521099 | 8.619398 | 1.155811 | 2.658915 | `6.0e-5` |
| 50 | 4.663259 | 4.670373 | 8.567051 | 8.566402 | 3.903793 | 3.896029 | `3.0e-6` |

Validation BPD از `5.960483` به `4.670373` کاهش یافته است؛ کاهش مطلق `1.290111` BPD و کاهش نسبی حدود **21.6٪** است. اختلاف train و validation BPD در پایان حدود `0.0071` است.

### 6.3 برداشت محتاطانه از سنجه‌ها

سنجه‌های BPD و همگرایی train/validation ثبت شده‌اند و نشان می‌دهند likelihood در هر دو آزمایش بهبود یافته است. با این حال، این workspace هیچ سنجش مستقل کیفیت مولد مانند FID، طبقه‌بندی‌پذیری، human evaluation یا آزمایش robustness ثبت نکرده است؛ بنابراین از این اعداد به‌تنهایی نباید نتیجهٔ کیفیت بصری یا برتری نسبت به مدل‌های دیگر گرفت.

## 7. خروجی‌های تولید و بازسازی موجود

آرتیفکت‌های انتهای آموزش برای هر دو مسیر موجودند:

| آزمایش | تولید نمونه در epoch 50 | reconstruction در epoch 50 |
| --- | --- | --- |
| MNIST | `outputs/mnist/samples_epoch_050.png` | `outputs/mnist/reconstructions_epoch_050.png` |
| MNIST-M | `outputs/mnist_m/samples_epoch_050.png` | `outputs/mnist_m/reconstructions_epoch_050.png` |

`samples_epoch_050.png` یک grid از ۶۴ تصویر تولیدی است: ابتدا `z ~ N(0, I)` با شکل `(64, n_patches, patch_dim)` ساخته و سپس `model.inverse(z)` اجرا می‌شود. در مقابل، `reconstructions_epoch_050.png` هر جفت ورودی validation و inverse همان latent را کنار هم نشان می‌دهد. این تمایز مهم است:

```text
نمونه‌گیری:         z تصادفی ── inverse ──> تصویر جدید
بازسازی:            x ── forward ──> z_x ── inverse ──> x̂
نمایش خام لتنت:     z_x ── بازچینی/نرمال‌سازی ──> PNG تشخیصی، نه خروجی مدل
```

## 8. اجرای نوت‌بوک‌های افزوده‌شده در این جلسه

### 8.1 مسیر MNIST خاکستری

نوت‌بوک `mnist_image_to_latent.ipynb` با تصویر پیش‌فرض `datasets/mnist_png/test/08122_label-5.png` اجرا شد. مدل روی CPU بارگذاری شد و موارد زیر با موفقیت انجام شد:

- بارگذاری checkpoint epoch 50؛
- آماده‌سازی تصویر به `(28, 28)` تک‌کاناله؛
- تولید latent با شکل `(196, 4)`؛
- محاسبهٔ `log|det J| = 1970.762` در اجرای CPU؛
- inverse کردن latent و ذخیرهٔ تصویر خروجی ۲۸×۲۸ با mode `L`.

خروجی‌ها در `outputs/mnist/notebook/` قرار دارند:

- [`latent.pt`](../outputs/mnist/notebook/latent.pt): tensor دقیق latent به‌همراه metadata مسیر ورودی، config و checkpoint.
- [`decoded_from_latent.png`](../outputs/mnist/notebook/decoded_from_latent.png): خروجی واقعی flow، mode `L` و ابعاد `28×28`.
- [`latent_raw_visualization.png`](../outputs/mnist/notebook/latent_raw_visualization.png): visualization تک‌کاناله از مقادیر لتنت.
- [`input_latent_decoded_comparison.png`](../outputs/mnist/notebook/input_latent_decoded_comparison.png): مقایسهٔ ورودی، نمایش لتنت و خروجی decode‌شده.

### 8.2 مسیر MNIST-M رنگی

نوت‌بوک `mnist_m_color_image_to_latent.ipynb` با تصویر پیش‌فرض `datasets/mnist_m_png/train/00000_label-5.png` اجرا شد. مدل روی CPU بارگذاری شد و موارد زیر با موفقیت انجام شد:

- بارگذاری checkpoint epoch 50؛
- آماده‌سازی تصویر به RGB با شکل `(28, 28, 3)`؛
- تولید latent با شکل `(196, 12)`؛
- محاسبهٔ `log|det J| = 6336.176` در اجرای CPU؛
- inverse کردن latent و ذخیرهٔ تصویر خروجی RGB با ابعاد `28×28`.

خروجی‌ها در `outputs/mnist_m/notebook/` قرار دارند:

- [`latent.pt`](../outputs/mnist_m/notebook/latent.pt): tensor دقیق latent.
- [`decoded_from_latent.png`](../outputs/mnist_m/notebook/decoded_from_latent.png): خروجی واقعی RGB مدل، mode `RGB` و ابعاد `28×28`.
- [`latent_raw_visualization.png`](../outputs/mnist_m/notebook/latent_raw_visualization.png): visualization RGB از لتنت پس از نرمال‌سازی نمایش.
- [`input_latent_decoded_comparison.png`](../outputs/mnist_m/notebook/input_latent_decoded_comparison.png): مقایسهٔ ورودی، لتنت و خروجی decode‌شده.

مقدار `log|det J|` بین مدل‌های خاکستری و RGB مستقیماً قابل مقایسه نیست، زیرا تعداد مؤلفه‌های pixel و بعد patch متفاوت است.

## 9. روش اعتبارسنجی اجرا و محدودیت‌های آن

تمام سلول‌های کدیِ هر دو نوت‌بوک به‌ترتیب در یک interpreter پایتون اجرا شدند؛ بارگذاری وزن‌ها، forward، inverse و نوشتن فایل‌های خروجی بدون خطای مدل کامل شد. فایل‌های خروجی نیز از نظر وجود، mode و ابعاد بررسی شدند.

اجرای `jupyter nbconvert --execute` در محیط ایزولهٔ فعلی به علت محدودیت ایجاد socket برای kernel متوقف شد. این محدودیت محیط است، نه خطای نوت‌بوک؛ برای جلوگیری از مخلوط شدن این دو موضوع، اعتبارسنجی با اجرای مستقیم کد سلول‌ها انجام شد. در یک محیط عادی Jupyter، نوت‌بوک‌ها باید از ریشهٔ پروژه یا پوشهٔ `notebooks/` باز شوند؛ سلول ابتدایی، ریشهٔ پروژه را در هر دو حالت تشخیص می‌دهد.

همچنین نکات زیر باید در تفسیر نتایج رعایت شوند:

- مدل‌ها برای MNIST و MNIST-M با ورودی `28×28` آموزش دیده‌اند؛ ورودی‌های دلخواه بزرگ‌تر در نوت‌بوک resize می‌شوند و لزوماً در توزیع آموزشی نیستند.
- خروجی `latent_raw_visualization.png` برای تفسیر کیفی دادهٔ latent است و به معنای نمونهٔ مولد یا reconstruction نیست.
- dequantization با بذر ثابت در نوت‌بوک‌ها تکرارپذیری اجرا را هدف می‌گیرد. برای یک تصویر، تغییر بذر می‌تواند latent عددی را اندکی تغییر دهد.
- گزارش حاضر وجود و محتوای metadata آرتیفکت‌ها را بررسی می‌کند، اما آموزش ۵۰ epoch را در این جلسه تکرار نکرده است.

## 10. وضعیت نهایی و گام‌های پیشنهادی

وضعیت فعلی قابل‌استفاده است: هر دو چک‌پوینت قابل بارگذاری‌اند، مسیر encode/decode برای دادهٔ خاکستری و RGB تأیید شده و خروجی‌های دقیق latent و خروجی‌های تصویری decode‌شده ذخیره می‌شوند.

برای تکمیل ارزیابی فنی، گام‌های بعدی مناسب عبارت‌اند از:

1. اجرای جداگانهٔ CLI نمونه‌گیری با seedهای ثابت و ثبت latentهای تولیدی برای هر دو dataset.
2. محاسبهٔ میانگین و واریانس BPD روی test set و ثبت آن در گزارش مستقل.
3. سنجش نرخ خطای بازسازی، مثلاً MAE یا MSE بین `x` و `x̂`، روی کل test set.
4. افزودن تست خودکار برای round-trip: `inverse(forward(x))`، شکل latent، و بارگذاری checkpoint.
5. در صورت نیاز به latent کم‌بعد و قابل‌نمایش شبیه تصویر، افزودن یک encoder/decoder غیرمعکوس‌پذیر مانند VAE؛ این هدف با طراحی dimension-preserving flow فعلی متفاوت است.
