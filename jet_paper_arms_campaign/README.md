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

### ۲.۱ گیت arm (queue + نگه‌داشتن)

`logs/campaign.queue` اگر وجود داشته باشد، `campaign.sh` و `watchdog.sh` هر دو
**فقط** نام‌های داخل آن را جدی می‌گیرند؛ بقیه با stamp
`hold <arm> -- excluded by ...` رد می‌شوند و watchdog هم آن‌ها را pending حساب
نمی‌کند (وگرنه هر ۵ دقیقه یک screen بی‌مصرف می‌ساخت). برای نگه‌داشتن یک arm همین
یک خط کافی است؛ حذف فایل = بازگشت به کلِ `JOBS`.

تاریخچهٔ ۲۰۲۶-۱۲-۱۷: ابتدا اپراتور گفت فقط CIFAR برود، پس دو arm اینگنت با تغییر
نام config کاملشان به `*.json.hold` روی باکس قفل شدند. بعد همان شب دستور رسید
**«run the both imagenet version up to 50 epochs»**، که با config جدید
`imagenet1k_*_mambavision_50ep.json` و خروجی `*_50ep` انجام شد و queue هر سه arm
شد. دو نکته:

1. **نام `*.json.hold` را فعلاً برگردانید نه.** فرآیند `campaign.sh` که از
   ۱۹:۰۳ روی باکس زنده است، بدنهٔ قدیمی را در حافظه دارد و در آن `JOBS` هنوز
   `imagenet1k_*_mambavision.json` (نسخهٔ ۲۰۰ epoch) را می‌خواهد؛ تا وقتی آن
   inode باز است، نبودِ فایل = شاخهٔ `MISSING $arm -- skipping` و یعنی CIFAR که
   تمام شد، sequencer قدیمی چیزی را با ۲۰۰ epoch شروع نمی‌کند. sequencer جدید
   (که cron بعد از تمام‌شدن قبلی بالا می‌آورد) فقط `*_50ep.json` را می‌شناسد.
2. آزادسازی config ۲۰۰ epoch فقط وقتی لازم است که بخواهیم همان اجرای کامل را
   بگذاریم — و آن وقت sequencer قدیمی مرده است:

```bash
ssh jet5090 'cd /home/cs/jet_run && \
  for p in jet_mambavision_in1k_64/configs/imagenet1k_64_mambavision jet_mambavision_in1k_32/configs/imagenet1k_32_mambavision; do mv "$p.json.hold" "$p.json"; done'
```

**هیچ‌وقت `campaign.sh` را با kill متوقف نکنید** تا arm در حال اجرا نگه داشته
شود: python فرزند در همان process group است و با مردن والد SIGHUP می‌گیرد —
دقیقاً همان چیزی که اجرای ۲۰۰ epoch قبلی را در epoch ۵۸ کشت.

## ۳. watchdog

`scripts/watchdog.sh` با cron هر ۵ دقیقه. پنج گارد به همین ترتیب، که هیچ‌کدام
اجرای تمام‌شده را زنده نمی‌کند:

1. `flock -n` روی `logs/watchdog_campaign.lock` — دو tick مسابقه نمی‌دهند.
2. زنده‌بودن `campaign.sh` یا یکی از `train.py`های خودمان (`pgrep -f`).
3. زنده‌بودن screen `jetcampaign`.
4. زنده‌بودن یک مربی **غیره** روی باکس (`floma/src/train.py`، `src/train_v3.py`،
   `train_latent_flow.py`) → کمپین عقب می‌نشیند؛ GPU مشترک است.
5. `metrics.csv` هر arm **که در queue هست** به ۲۰۰ → «all queued arms at target».
   الگوی گارد ۲ روی مفسر لنگر شده (`(bash|sh) .*campaign\.sh`) تا یک `grep`/`vim`
   که فقط نام فایل در دستورشان هست، گارد را خاموش نکند.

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
CIFAR-10   : 50,000  / 1,400 ≈   36 s/epoch  × 200 ≈   2.0 h   (wall 39.4 s/ep = ×1.118)
ImageNet-1k: 1,281,167/1,400 ≈  915 s/epoch  ×  50 ≈  12.7 h   (هر دو رزولوشن، 50ep)
جمع ≈ 2 + 12.7 + 12.7 ≈ 27.4 h ≈ 1.1 روز
```

عقب‌تر اگر ۲۰۰ epoch هم خواستیم، هر arm اینگنت ~۵۱ ساعت دیگر لازم دارد (جمع سه arm
با پروتکل کامل مقاله ≈ ۱۰۴ ساعت).

**هزینهٔ هم‌میزی روی GPU، اندازه‌گیری‌شده ۲۰۲۶-۱۲-۱۷ ۱۹:۳۱:** وقتی `in1k_64` با
`screen -dmS jetin64` کنار CIFAR بالا آمد، `epoch_seconds` سیفار از
۳۵٫۳/۳۵٫۳/۳۵٫۴ (epochs ۲۰/۳۰/۴۰، تنها) به **۴۳٫۱** رسید (+۲۲٪) و سرعت اینگنت از
۰٫۷۰ به ~۰٫۸۸ ثانیه/گام (۲٫۲۷ micro-batch/s، ≈۱۸٫۴ دقیقه/epoch، ETA خودش ۱۵h۰۴m).
حافظه مشکل نداشت (۱۰٫۷ + ۱۱٫۵ = ۲۲٫۲ GiB از ۳۲٫۶) ولی **عدد img/s دیگر تک‌مربی
نیست**؛ پس برای محور سرعت فقط پنجره‌هایی را گزارش کن که در آن‌ها یک اجرا تنها بوده
(CIFAR تا epoch ۴۶، و اینگنت بعد از تمام‌شدن CIFAR). سومین مربی روی این GPU جا نمی‌شود.

دو رزولوشن ImageNet عمداً یک زمان دارند: `patch_size` را جور انتخاب کرده‌ایم که
تعداد توکن در همه‌جا 256 باشد، و هزینهٔ JET را توکن × coupling تعیین می‌کند نه
پیکسل. جزئیات و اعداد مرجع در README هر arm است.

## ۶. وضعیت را چطور بخوانیم

`scripts/status.sh` (فقط‌خواندنی؛ نه چیزی می‌نویسد نه سیگنالی می‌فرستد) پیشرفت
هر سه arm، best val BPD، `s/epoch` اندازه‌گیری‌شده و ETA را چاپ می‌کند و اگر چند
مربی هم‌زمان روی یک GPU باشند صریحاً هشدار می‌دهد:

```bash
ssh jet5090 bash -s < jet_paper_arms_campaign/scripts/status.sh
```

دو دام که داخل همین اسکریپت بسته شده‌اند:

- `metrics.csv` با CRLF نوشته می‌شود، پس نامِ **آخرین** ستون (`epoch_seconds`)
  در lookup برابر `"epoch_seconds\r"` می‌ماند، کلید پیدا نمی‌شود و awk به `$0`
  برمی‌گردد — یعنی «۴۰ ثانیه/epoch» وقتی واقعاً epoch ۴۰ است. اسکریپت
  `sub(/\r$/,"")` می‌زند و نبودِ ستون را hard-fail می‌کند.
- `pgrep -f` هر ۱۲ dataloader worker را جدا می‌شمارد (۲۶ خط برای دو اجرا). آنجا
  مربیها با فیلتر «والدش خودش train.py نیست» و رد کردن wrapperهای `SCREEN`/`bash -lc`
  چاپ می‌شوند.

دستی:

```bash
ssh jet5090 'tail -2 /home/cs/jet_run/logs/campaign.log; \
  for f in /home/cs/jet_run/outputs/jet_mambavision_*_{50,200}ep/metrics.csv; do \
    [ -f "$f" ] || continue; echo "$f: $(tail -1 "$f" | cut -d, -f1-5)"; done; \
  grep -v '^#' /home/cs/jet_run/logs/campaign.queue; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
```
