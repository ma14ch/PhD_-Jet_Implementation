# کمپین سه arm — ترتیب اجرا، resume و watchdog

پوشهٔ زیرمجموعهٔ سه arm پروتکل JET روی دادهٔ واقعی است:

```text
jet_mambavision_cifar10     CIFAR-10 32x32   ~2 h
jet_mambavision_in1k_64     ImageNet-1k 64x64 ~53 h
jet_mambavision_in1k_32     ImageNet-1k 32x32 ~53 h
```

هر سه روی **یک** RTX 5090 اجرا می‌شوند، پس هم‌زمان اجرا نمی‌شوند؛ این پوشه فقط
ترتیب، ادامه‌دادن و زنده‌نگه‌داشتن را مدیریت می‌کند و هیچ کد آموزشی ندارد.

## ۱. چرا به این شکل

- **CIFAR اول:** ارزان‌ترین است و کل مسیر (memmap، init gate، eval هر ۱۰ epoch،
  checkpoint، نمونه‌سازی) را روی دادهٔ واقعی قبل از دو اجرای ۵۳ ساعته تأیید می‌کند.
- **sequencer به‌جای سه cron مستقل:** اگر برای هر arm یک watchdog مستقل نصب شود،
  هر سه روی یک GPU بالا می‌آیند و سرعت/حافظه خراب می‌شود. یک صفحهٔ ترتیب را نگه
  می‌دارد و watchdog فقط همان صفحه را بررسی می‌کند.
- **ترتیب هیچ اثری روی اعداد ندارد** (هر اجرا از صفر، seed ثابت)؛ فقط دیوار-زمان
  را عوض می‌کند.

## ۲. اجرا

```bash
# روی jet5090 (از طریق VPN دانشگاه)
ssh jet5090
screen -dmS jetcampaign bash -lc 'bash /home/cs/jet_run/jet_paper_arms_campaign/scripts/campaign.sh'
```

`campaign.sh` برای هر arm:

1. تعداد epoch را از `outputs/<run>/metrics.csv` می‌خواند؛ به یا بالای ۲۰۰ → skip.
2. `venv/bin/python <arm>/train.py --config <arm>/configs/<full>.json --device cuda:0 --resume auto`
   را هم‌زمان (نه در screen جدا) اجرا و stdout را در `logs/<arm>.log` می‌ریزد.
3. خروج غیرصفر → کمپین را متوقف می‌کند (watchdog بعداً همان نقطه را ادامه می‌دهد،
   ولی بی‌صدا یک crash را تکرار نمی‌کند).

## ۳. watchdog

`scripts/watchdog.sh` با cron هر ۵ دقیقه. پنج گارد به همین ترتیب، که هیچ‌کدام
اجرای تمام‌شده را زنده نمی‌کند:

1. `flock -n` روی `logs/watchdog_campaign.lock` — دو tick مسابقه نمی‌دهند.
2. زنده‌بودن `campaign.sh` یا یکی از `train.py`های خودمان (`pgrep -f`).
3. زنده‌بودن screen `jetcampaign`.
4. زنده‌بودن یک مربی **غیره** روی باکس (`floma/src/train.py`، `src/train_v3.py`،
   `train_latent_flow.py`) → کمپین عقب می‌نشیند؛ GPU مشترک است.
5. `metrics.csv` هر سه arm به ۲۰۰ → «all arms at target».

نصب cron (یک‌بار، روی باکس):

```bash
( crontab -l 2>/dev/null | grep -v jet_paper_arms_campaign; \
  echo '*/5 * * * * /home/cs/jet_run/jet_paper_arms_campaign/scripts/watchdog.sh' ) | crontab -
```

نکتهٔ قبلی این پروژه: watchdog cron هیچ PATH/conda ندارد، پس مفسر را **مطلق**
 صدا می‌کند (`/home/cs/jet_run/venv/bin/python`).

## ۴. resume و دام‌ها

`--resume auto` فایل `checkpoints/<run>/last.pt` را می‌خواند (model + optimizer +
scheduler + step) و اگر نبود، از صفر شروع می‌کند. `last.pt` هر epoch نوشته می‌شود،
پس حداکثر زیان یک epoch (≈۱۵ دقیقه برای ImageNet، ≈۴۰ ثانیه برای CIFAR) است.
checkpoint میانهٔ epoch عمداً خاموش است (`ckpt_every_steps: 0`): هر بار ۶۲۲ مگابایت
نوشتن است و `last.pt` انتهای epoch از قبل همان کار را می‌کند.

دو دام که باید یادمان باشد:

- **`train.epochs` را وسط کار عوض نکنید.** scheduler هر بار از config بازسازی
  می‌شود؛ عوض‌کردن epochs، منحنی cosine اجرا‌شده را بی‌صدا تغییر می‌دهد و آن عدد
  دیگر با دو arm دیگر قابل‌مقایسه نیست.
- **`eval_every_epochs` هم بخشی از رژیم است.** عدد «mean val BPD» فقط وقتی با
  مقاله/اجرای Tiny-ImageNet قابل‌مقایسه است که انتخاب checkpoint همان ۲۰ امتیاز
  داشته باشد.

## ۵. پیش‌بینی زمان (اندازه‌گیری‌شده، نه حدس)

از smoke روی همان باکس، همان batch (micro-batch 512 × accum 2، bf16):

```text
0.70 s / optimizer step  =>  ~1,400 img/s  (محدوده 1,289–1,465)
CIFAR-10   : 50,000  / 1,400 ≈   36 s/epoch  × 200 ≈   2.0 h
ImageNet-1k: 1,281,167/1,400 ≈  915 s/epoch  × 200 ≈  51 h   (هر دو رزولوشن)
جمع ≈ 104 h ≈ 4.3 روز
```

دو رزولوشن ImageNet عمداً یک زمان دارند: `patch_size` را جور انتخاب کرده‌ایم که
تعداد توکن در همه‌جا 256 باشد، و هزینهٔ JET را توکن × coupling تعیین می‌کند نه
پیکسل. جزئیات و اعداد مرجع در README هر arm است.

## ۶. وضعیت را چطور بخوانیم

```bash
ssh jet5090 'tail -2 /home/cs/jet_run/logs/campaign.log; \
  for f in /home/cs/jet_run/outputs/jet_mambavision_*_200ep/metrics.csv; do \
    echo "$f: $(tail -1 "$f" | cut -d, -f1-5)"; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
```
