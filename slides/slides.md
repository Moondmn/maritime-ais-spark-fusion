---
theme: default
title: Piraeus AIS · Does context help predict a ship's next hour?
author: Big Data course project
aspectRatio: 16/9
canvasWidth: 1280
colorSchema: dark
transition: fade
routerMode: hash
duration: 10min
timer: countdown
exportFilename: piraeus-ais
lineNumbers: false
drawings:
  persist: false
fonts:
  provider: none
  sans: Public Sans
  mono: ui-monospace
htmlAttrs:
  lang: en
layout: cover
---

<p class="eyebrow">Big Data course project · Saronic Gulf AIS</p>

# Does context help predict a ship's next hour?

<p class="cover-sub">A Spark data-fusion pipeline and trajectory models on 131.2 million ship position messages.</p>

<p class="cover-answer">Short answer: <em>yes, but only the right context.</em></p>

<div class="cover-meta">
  <span>16m local (131.2M) + 31m Colab (243.7M)</span>
  <span>5 data feeds</span>
  <span>Spark · LightGBM · GRU</span>
</div>
<div style="margin-top: 22px;">
  <a class="link-pill" href="https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb" target="_blank" rel="noopener">↗ Open full_31m Colab Notebook</a>
</div>

::art::

<RouteTrace />

<!--
<div dir="rtl">

**🎙 نفر اول · ⏱ ۰:۰۰ – ۰:۲۵ (۲۵ ثانیه)**

سلام خدمت استاد محترم و همکلاسی‌های عزیز. ارائهٔ ۱۰ دقیقه‌ای ما دو بخش ۵ دقیقه‌ای دارد: در ۵ دقیقهٔ اول من هدف، دیتاست، جریان کار و منطق متدلوژی را توضیح می‌دهم، و در ۵ دقیقهٔ دوم همکارم مدل‌ها، عملکرد پیاده‌سازی و نتایج را ارائه می‌کند.

موضوع ما پیش‌بینی مسیر کشتی‌هاست: اگر به‌جز حرکت خود کشتی، «زمینه» مثل نوع کشتی، ساعت روز، جغرافیا و آب‌وهوا را هم به مدل بدهیم، موقعیت یک ساعت آینده بهتر پیش‌بینی می‌شود؟ جواب کوتاه: **بله، ولی فقط زمینهٔ درست.**

(سمت راست مسیر واقعی یک کشتی از ژانویهٔ ۲۰۱۸ است؛ هر نقطه = ۳ دقیقه.)

</div>
-->

---
layout: deck
section: 01 · Goal
---

# Straight-line forecasts fail within an hour, so we tested whether context fixes that

<div class="body">
<div class="cols cols-wide-right">
  <div class="stats" style="gap: 28px; padding-top: 6px;">
    <div class="point">
      <h3>Safety</h3>
      <p>Large ships need kilometres to stop. Early warning of crossing paths prevents collisions.</p>
    </div>
    <div class="point">
      <h3>Port operations</h3>
      <p>Knowing where ferries and cargo ships will be in an hour helps plan berths and tugs.</p>
    </div>
    <div class="point">
      <h3>The gap</h3>
      <p>Projecting today's speed and heading forward works for minutes. Ships turn, slow down and dock.</p>
    </div>
  </div>
  <div class="question">
    <p class="label">Main question (RQ1)</p>
    <p class="q">Does adding <em>vessel type, time of day, geography and weather</em> improve 15, 30 and 60-minute position forecasts beyond the ship's own motion?</p>
    <p class="measure"><b>Measured by</b> average distance error (km) for <b>moving</b> ships, on unseen 2019 data.<br><b>Also tested:</b> 1–10 min event warnings (RQ2) and Spark vs DuckDB scaling (RQ3).</p>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر اول · ⏱ ۰:۲۵ – ۱:۱۵ (۵۰ ثانیه)**

هر کشتی یک فرستندهٔ رادیویی به نام **AIS** دارد (مثل Waze برای کشتی‌ها) که هر چند ثانیه مکان، سرعت و جهتش را مخابره می‌کند. چرا پیش‌بینی مسیرش مهم است؟
- **ایمنی:** یک کشتی بزرگ چند کیلومتر فضا برای توقف می‌خواهد؛ پیش‌بینی زودهنگام از برخورد جلوگیری می‌کند.
- **عملیات بندر:** بندر پیرئوس یونان از شلوغ‌ترین بنادر مدیترانه است؛ دانستن جای کشتی در یک ساعت آینده، اسکله و یدک‌کش را تنظیم می‌کند.
- **خلأ روش ساده:** ادامهٔ خط مستقیم (Dead Reckoning) فقط چند دقیقه جواب می‌دهد چون کشتی دور جزیره می‌پیچد و نزدیک بندر ترمز می‌گیرد.

پس **سؤال اصلی ما (RQ1)** این است: آیا زمینه (نوع کشتی، ساعت روز، جغرافیا، آب‌وهوا) پیش‌بینی ۱۵، ۳۰ و ۶۰ دقیقه‌ای را بهتر می‌کند؟ معیار: میانگین خطای فاصله (کیلومتر) فقط برای کشتی‌های **در حال حرکت** روی داده‌های دیده‌نشدهٔ ۲۰۱۹. در کنار آن، هشدار رویداد ۱ تا ۱۰ دقیقه‌ای (**RQ2**) و مقیاس‌پذیری Spark در برابر DuckDB (**RQ3**) را هم سنجیدیم.

</div>
-->

---
layout: deck
section: 02 · Dataset
---

# Five public data feeds, 16 months, 131.2 million ship messages

<p class="lead">University of Piraeus AIS dataset (Zenodo 6323416) · Saronic Gulf, Greece · 2018-01 to 2019-10</p>

<div class="body">
<div class="cols cols-wide-left">
  <div>
    <p class="label">What each feed adds</p>
    <table class="tbl tight">
      <tbody>
        <tr><td><span class="tag">A</span>AIS positions</td><td class="dim">position, speed, course · every few seconds</td></tr>
        <tr><td><span class="tag">B</span>Vessel registry</td><td class="dim">ship type and flag · 6,228 vessels</td></tr>
        <tr><td><span class="tag">T</span>Clock</td><td class="dim">local Athens time of day (derived)</td></tr>
        <tr><td><span class="tag">C</span>Geography</td><td class="dim">distance to 21 harbours, 60 islands, the port</td></tr>
        <tr><td><span class="tag">D</span>NOAA weather</td><td class="dim">wind, gusts, rain · 45 points, every 3 hours</td></tr>
        <tr><td><span class="tag plain">ev</span>Event labels</td><td class="dim">12.1M stop / speed-change / slow-motion events</td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <p class="label">What the data audit changed</p>
    <div class="facts">
      <div class="fact"><strong>94%</strong><p>of test rows are <b>parked ships</b>. We score moving ships separately.</p></div>
      <div class="fact"><strong>−93%</strong><p>traffic in <b>June 2019</b> (receiver outage). Month excluded.</p></div>
      <div class="fact"><strong>102 kn</strong><p><b>Impossible speeds</b> from corrupt messages. Capped at 50 kn, keeping 40 kn fast ferries.</p></div>
      <div class="fact"><strong>3.1×</strong><p>more traffic in <b>summer</b> than winter. Test set covers all four seasons.</p></div>
    </div>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر اول · ⏱ ۱:۱۵ – ۲:۱۵ (۶۰ ثانیه)**

دیتاست ما دیتاست عمومی **دانشگاه پیرئوس** روی Zenodo است: خلیج سارونیک یونان، ۱۶ ماه (کل ۲۰۱۸ + ۴ فصل ۲۰۱۹)، مجموعاً **۱۳۱.۲ میلیون** پیام خام AIS.

پنج منبع داده را با هم ادغام (Data Fusion) کردیم - حروف کنارشان در نمودار نتایج برمی‌گردند:
- **A:** حرکت خود کشتی (مکان، سرعت، جهت).
- **B:** نوع کشتی و پرچم از رجیستری ۶,۲۲۸ کشتی.
- **T:** ساعت و روز هفته به وقت محلی آتن (به‌جای UTC، چون برنامه فِری‌ها محلی است).
- **C:** فاصله و جهت نسبی تا ۲۱ بندر، ۶۰ جزیره و پلیگون بندر پیرئوس.
- **D:** هواشناسی NOAA GFS (باد، تندباد، بارش) - فقط ۴۵ نقطه و هر ۳ ساعت.
- **ev:** ۱۲.۱ میلیون برچسب رویداد برای سؤال دوم.

ممیزی اولیه ۴ تصمیم مهم ساخت: **۹۴٪** سطرهای تست پارک‌شده‌اند (پس متحرک‌ها را جدا می‌سنجیم)؛ **ژوئن ۲۰۱۹** قطعی ۹۳٪ داشت (حذف شد)؛ سرعت خراب **۱۰۲.۲ گره** داشتیم (سقف ۵۰ گره گذاشتیم تا فِری‌های تندرو ۴۰ گره‌ای حذف نشوند)؛ و ترافیک تابستان **۳.۱ برابر** زمستان است (پس تست هر ۴ فصل را دارد).

</div>
-->

---
layout: deck
section: 03 · Workflow
---

# A month-at-a-time Spark pipeline feeds every model

<div class="body">
  <p class="lane-label">Big-data ETL · Apache Spark (NIST NBDRA)</p>
  <div class="flow">
    <div class="step"><h3>Ingest</h3><p>Read one monthly archive, verify checksum</p><p class="n">131.2M rows</p></div>
    <div class="step"><h3>Clean</h3><p>Area box, duplicates, speed cap, GPS jumps</p><p class="n">79.1M rows</p></div>
    <div class="step"><h3>Fuse</h3><p>Join vessel, geography and past-only weather</p><p class="n">35 columns</p></div>
    <div class="step"><h3>Resample</h3><p>Fixed 3-minute grid per ship</p><p class="n">15.5M rows</p></div>
    <div class="step"><h3>Store</h3><p>Parquet (ZSTD), partitioned by month</p><p class="n hi">3.3 GB · 8.45×</p></div>
  </div>
  <p class="lane-label" style="margin-top: 34px;">Analytics</p>
  <div class="flow four">
    <div class="step alt"><h3>Build windows</h3><p>Last 30 min → position in 15 / 30 / 60 min</p></div>
    <div class="step alt"><h3>Train</h3><p>Baselines, Spark GBT, LightGBM, GRU</p></div>
    <div class="step alt"><h3>Evaluate</h3><p>Unseen 2019 months, per-vessel bootstrap</p></div>
    <div class="step alt"><h3>Report</h3><p>Frozen JSON results, dashboard, slides</p></div>
  </div>
  <p class="micro push-down" style="padding-bottom: 18px;">Every stage writes its output plus an audit record, so a failed month resumes without redoing the rest.</p>
</div>

<!--
<div dir="rtl">

**🎙 نفر اول · ⏱ ۲:۱۵ – ۳:۱۵ (۶۰ ثانیه)**

جریان کار (Workflow) ما مطابق استاندارد مرجع **NIST** در دو لایه طراحی شده است.

**لایه اول - ETL کلان‌داده با Apache Spark:** داده را **ماه به ماه** پردازش می‌کنیم و هیچ‌وقت کل ۱۳۱ میلیون سطر را در RAM نمی‌ریزیم:
- **Ingest:** باز کردن موقت آرشیو هر ماه و بررسی اصالت MD5.
- **Clean:** حذف نقاط بیرون محدوده، تکراری‌ها، سرعت‌های غیرممکن و پرش‌های تلپورت GPS ← از ۱۳۱.۲M به **۷۹.۱M** سطر.
- **Fuse:** ادغام هم‌زمان با نوع کشتی، جغرافیا و هواشناسی **فقط از گذشته** (به‌علاوهٔ دم ساعت ۲۱ ماه قبل تا ابتدای ماه خالی نماند).
- **Resample:** تبدیل به شبکهٔ ثابت **۳ دقیقه‌ای** برای هر کشتی ← **۱۵.۵M** سطر.
- **Store:** ذخیرهٔ ستونی **Parquet با فشرده‌سازی ZSTD** ← فقط **۳.۳ گیگابایت** (۸.۴۵ برابر کاهش سطر).

**لایه دوم - تحلیل:** ساخت پنجره‌های ۳۰ دقیقه‌ای، آموزش ۴ سطح مدل، ارزیابی روی ۲۰۱۹ با بوت‌استرپ سطح کشتی، و ذخیرهٔ نتایج در JSONهای ثابت. هر ماه هم ممیزی خودکار و قابلیت ادامه (`resume`) دارد.

</div>
-->

---
layout: deck
section: 03 · Workflow · what cleaning does
---

# Cleaning and a fixed 3-minute grid turn noisy pings into learnable tracks

<div class="body">
  <SaronicTransform />
</div>

<!--
<div dir="rtl">

**🎙 نفر اول · ⏱ ۳:۱۵ – ۴:۰۰ (۴۵ ثانیه)**

این نمودار اثر دقیق مرحلهٔ پاک‌سازی را روی یک عبور واقعی کنار بندر پیرئوس نشان می‌دهد.

**سمت چپ (دادهٔ خام):** نقطه‌های خاکستری کشتی‌های پارک‌شده‌اند؛ پیام‌های کشتی متحرک نامنظم‌اند (از ۱۰ ثانیه تا بالای ۵ دقیقه)، وسطش شکاف رادیویی داریم، و یک پرش GPS خراب با سرعت ۱۰۲ گره می‌بینید. مدل دنباله‌ای با این گام‌های نامنظم نمی‌تواند کار کند.

**سمت راست (بعد از پاک‌سازی):** همان مسیر روی گام‌های دقیق **۳ دقیقه‌ای** نشسته است (زاویه‌ها دایره‌ای درون‌یابی شده‌اند تا در مرز ۳۵۹ به ۱ درجه خطا ندهد، و شکاف‌های بالای ۱۰ دقیقه را هرگز پر **نمی‌کنیم**).

حالا به دو خط سمت راست دقت کنید: خط‌چین قرمز تخمین **خط مستقیم** است که از پیچ جا می‌ماند؛ خط آبی کوتاه‌تر **اصلاحیه‌ای** است که مدل ما یاد می‌گیرد.

</div>
-->

---
layout: deck
section: 04 · Methodology and why
---

# Six method choices, each with a reason

<div class="body">
<div class="why">
  <div class="why-row"><h3>Spark, one month per job</h3><p>131M rows don't fit in memory. Monthly jobs keep <b>memory bounded</b> and let a failed month resume.</p></div>
  <div class="why-row"><h3>Fixed 3-minute grid</h3><p>Sequence models need <b>evenly spaced steps</b>. Raw pings arrive every 10–329 s.</p></div>
  <div class="why-row"><h3>Predict the correction to a straight line</h3><p>Straight-line motion is free physics. Models learn only <b>turns and slow-downs</b>, and all share one target.</p></div>
  <div class="why-row"><h3>Train on 2018, test on four 2019 months</h3><p><b>No peeking into the future</b> (and no day-of-year memorization), covering all four seasons.</p></div>
  <div class="why-row"><h3>Score moving ships only (&gt; 0.5 kn)</h3><p>"Stay put" scores 0.36 km on all rows but <b>3.21 km on moving ships</b>. Parked ships hide the difference.</p></div>
  <div class="why-row"><h3>Bootstrap by vessel, 2,000×</h3><p>Pings from one ship are correlated. <b>Resampling whole ships</b> gives honest confidence intervals.</p></div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر اول · ⏱ ۴:۰۰ – ۵:۰۰ (۶۰ ثانیه - پایان بخش اول)**

خلاصهٔ ۶ انتخاب متدلوژیک ما و **دلیل انتخاب هرکدام برای این پروژه**:
۱. **Spark ماه‌به‌ماه:** چون ۱۳۱ میلیون سطر در RAM جا نمی‌شود و با شکست یک ماه، بقیه هدر نمی‌رود.
۲. **شبکهٔ ۳ دقیقه‌ای:** چون پیام خام از ۱۰ تا ۳۲۹ ثانیه نوسان دارد و شبکهٔ بازگشتی گام یکنواخت می‌خواهد.
۳. **پیش‌بینی اصلاحیه (DR-Residual):** حرکت مستقیم را فیزیک مجانی می‌دهد؛ مدل فقط پیچ‌ها و کندشدن‌ها را روی یک هدف یکسان (کیلومتر) یاد می‌گیرد.
۴. **تقسیم زمانی ۲۰۱۸ ← ۴ فصل ۲۰۱۹:** بدون نشت آینده؛ ویژگی `day-of-year` را هم حذف کردیم تا مدل تاریخ حفظ نکند.
۵. **معیار اصلی فقط کشتی‌های در حرکت (`> 0.5 kn`):** مدل تنبل «درجا ماندن» روی کل داده ۰.۳۶ کیلومتر می‌گیرد ولی روی کشتی در حرکت ۳.۲۱ کیلومتر!
۶. **بوت‌استرپ ۲,۰۰۰ بار در سطح کشتی:** پیام‌های یک کشتی مستقل نیستند؛ پس کل کشتی را نمونه‌گیری می‌کنیم تا بازهٔ اطمینان واقعی باشد.

🔄 **تحویل به نفر دوم (دقیقه ۵:۰۰):** «تا اینجا دیدیم داده چطور آماده شد و چرا این طراحی را انتخاب کردیم؛ حالا همکارم ادامه می‌دهد تا مدل‌ها، عملکرد پیاده‌سازی و نتایج نهایی را ارائه دهد.»

</div>
-->

---
layout: deck
section: 04 · Methodology · models
---

# Four model tiers, from physics to deep learning, on the same target

<div class="body">
<div class="tiers">
  <div class="tier">
    <span class="kind">Baselines</span>
    <h3>Stay put · Straight line</h3>
    <p>No learning. Hold position, or project current speed and heading forward.</p>
    <p class="why-line">The floor every model must beat.</p>
  </div>
  <div class="tier">
    <span class="kind">Distributed</span>
    <h3>Spark MLlib GBT</h3>
    <p>Gradient-boosted trees trained inside Spark on 250k rows.</p>
    <p class="why-line">Shows training runs in the big-data engine.</p>
  </div>
  <div class="tier">
    <span class="kind">Tabular</span>
    <h3>LightGBM</h3>
    <p>300 L1 trees per horizon, trains in seconds with native categories.</p>
    <p class="why-line">Fast enough to test every feature combination.</p>
  </div>
  <div class="tier hi">
    <span class="kind">Sequence</span>
    <h3>FusionGRU</h3>
    <p>2-layer GRU over 30 min (10 steps) + context, <code>fp64</code> Haversine loss (+ MLP control).</p>
    <p class="why-line">Ship motion is a sequence; turns need memory.</p>
  </div>
</div>
<p class="micro push-down" style="padding-bottom: 18px;">Every model predicts the exact same DR-residual target (ΔNorth, ΔEast in km) on the untouched 2019 test set.</p>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۵:۰۰ – ۵:۴۰ (۴۰ ثانیه - شروع بخش دوم)**

سلام و مرسی از همکارم. تو ۵ دقیقه دوم می‌ریم سراغ مدل‌ها، فیچرها، پیاده‌سازی و نتایج.

چهار سطح مدل رو همون هدف مشترک (دلتا روی DR) ساختیم:
- **Baselineها:** درجا موندن و خط مستقیم؛ کف مقایسه.
- **Spark MLlib GBT:** رو ۲۵۰ هزار سطر، واسه اثبات آموزش توزیع‌شده تو خود اسپارک.
- **LightGBM (L1):** خیلی سریعه و گذاشت همه ترکیب‌های فیچر رو تست کنیم.
- **FusionGRU:** شبکه بازگشتی ۲ لایه که ۳۰ دقیقه آخر رو با کانتکست ترکیب می‌کنه و مستقیم خطای واقعی رو کره زمین (`fp64 Haversine`) رو کم می‌کنه؛ کنارش یه **MLP بدون حافظه** هم واسه کنترل داریم.

</div>
-->

---
layout: deck
section: 04 · Methodology · feature sets
---

# Seven feature sets isolate what each context group actually adds

<p class="lead">Start from motion only (A), add one group at a time (T, B, C, D), then compare combined sets (E<sub>nowx</sub> and E)</p>

<div class="body">
<div class="cols cols-wide-left" style="gap: 36px; align-items: start;">
  <table class="tbl dense">
    <thead><tr><th>Set</th><th>Added group</th><th class="num">Cols</th><th>What it gives the model</th></tr></thead>
    <tbody>
      <tr><td><span class="tag">A</span></td><td>Motion only</td><td class="num">14</td><td class="dim">position, speed, sin/cos course, deltas, rolling stats</td></tr>
      <tr><td><span class="tag">A<sub>T</sub></span></td><td>+ Local time</td><td class="num">18</td><td class="dim">Athens local hour &amp; day-of-week (sin/cos, DST)</td></tr>
      <tr><td><span class="tag">B</span></td><td>+ Vessel</td><td class="num">16</td><td class="dim">ship type group (ferry, cargo, HSC, tug) &amp; Greek flag</td></tr>
      <tr><td><span class="tag">C</span></td><td>+ Geography</td><td class="num">22</td><td class="dim">distance &amp; relative bearing to 21 harbours, 60 islands, port</td></tr>
      <tr><td><span class="tag">D</span></td><td>+ Weather</td><td class="num">24</td><td class="dim">3-hourly NOAA GFS (wind, gusts, rain, vis) + head/crosswind</td></tr>
      <tr class="best"><td><span class="tag">E<sub>nowx</sub></span></td><td>All − weather</td><td class="num">28</td><td>A + T + B + C (best at every horizon)</td></tr>
      <tr><td><span class="tag">E</span></td><td>All context</td><td class="num">38</td><td class="dim">A + T + B + C + D (full fusion including weather)</td></tr>
    </tbody>
  </table>
  <div class="stats" style="gap: 18px;">
    <div class="panel">
      <p class="label">Ablation design</p>
      <ul class="bullets tight">
        <li><b>1 · Baseline (A):</b> what raw AIS motion alone can predict.</li>
        <li><b>2 · One-by-one (+T, +B, +C, +D):</b> isolate each feed's true gain vs A.</li>
        <li><b>3 · Combined (E<sub>nowx</sub> vs E):</b> check if coarse weather helps or hurts.</li>
      </ul>
    </div>
    <p class="callout">Testing one group at a time shows <b>which</b> context works - instead of throwing everything into a black box.</p>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۵:۴۰ – ۶:۱۵ (۳۵ ثانیه)**

واسه این‌که دقیق بفهمیم کدوم کانتکست واقعاً کمک می‌کنه، فیچرها رو تو ۷ مجموعه جدا تست کردیم:
- از **A** (فقط ۱۴ فیچر حرکتی خود کشتی) شروع کردیم.
- بعد دونه دونه هر گروه رو به A اضافه کردیم: **T** ساعت محلی آتن، **B** نوع کشتی و پرچم، **C** فاصله و جهت تا ۲۱ بندر و ۶۰ جزیره، و **D** هواشناسی ۳ ساعته NOAA به‌علاوه باد مخالف و جانبی.
- آخرش هم دو تا ترکیب کامل رو مقایسه کردیم: **E** (همه ۳۸ فیچر) و **E_nowx** (همه غیر از آب‌وهوا، ۲۸ فیچر).

این طراحی باعث می‌شه به‌جای یه جعبه سیاه شلوغ، دقیق بفهمیم چی سود می‌ده و چی ضرر می‌زنه.

</div>
-->

---
layout: deck
section: 05 · Implementation performance
---

# Spark processes all 16 months in 14.6 minutes, and time grows linearly with data

<div class="body">
<div class="cols cols-chart">
  <div>
    <p class="label">Spark ETL time per month</p>
    <EtlScatter />
  </div>
  <div class="stats">
    <div class="stat hi"><strong>14.6 min</strong><span>full ETL on 131.2M rows · PySpark local[8], 4 GB driver</span></div>
    <div class="stat md"><strong>8 s · 75 s</strong><span>training time: LightGBM (CPU) · FusionGRU (GPU)</span></div>
    <p class="callout">On the finished Parquet tables, <b>DuckDB</b> runs SQL queries 6–7× faster than Spark SQL. We use Spark for heavy ETL and DuckDB for fast interactive queries.</p>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۵:۵۵ – ۶:۴۵ (۵۰ ثانیه)**

عملکرد واقعی پیاده‌سازی روی داده‌ها (**RQ3**):

- کل ETL اسپارک روی ۱۶ ماه و **۱۳۱.۲ میلیون** سطر فقط **۱۴.۶ دقیقه** طول کشید (روی یک ماشین ۸ هسته‌ای با ۴ گیگ رم درایور).
- به نمودار سمت چپ نگاه کنید: هر نقطه یک ماه است (از ۴.۵ میلیون سطر زمستان تا ۱۳.۸ میلیون تابستان). زمان اجرا **خطی** رشد می‌کند - تقریباً **۴ ثانیه** به ازای هر میلیون سطر اضافه.
- آموزش مدل‌ها هم سریع است: LightGBM حدود ۸ ثانیه و FusionGRU حدود ۷۵ ثانیه روی GPU.

یک مقایسهٔ صادقانه هم انجام دادیم: روی فایل‌های Parquet آماده (۱۶.۷ میلیون سطر)، **DuckDB** در کوئری‌های SQL حدود **۶ تا ۷ برابر** سریع‌تر از Spark SQL است چون سربار JVM ندارد. پس هر ابزار را سر جای درستش می‌گذاریم: Spark برای ETL سنگین و مقیاس‌پذیری کلاستر، DuckDB برای کوئری سریع.

</div>
-->

---
layout: deck
section: 06 · Results · accuracy
---

# With context, 60-minute error drops to 1.69 km, 4.7× better than a straight line

<p class="lead">Average error for moving ships on unseen 2019 data (18,406 moving ships at 60 min)</p>

<div class="body">
<div class="cols cols-chart">
  <HorizonChart />
  <div class="stats" style="gap: 18px;">
    <div class="stat hi"><strong>1.69 km</strong><span>local 16m at 60 min (FusionGRU E<sub>nowx</sub> · 4.7× vs DR)</span></div>
    <div class="stat hi"><strong>1.62 km</strong><span>Colab 31m at 60 min (243.7M rows · 4.95× vs DR)</span></div>
    <div class="stat lo"><strong>7.98 km</strong><span>straight-line guess at 60 min (8.03 km on 31m)</span></div>
    <p class="small">Memory wins on both scales: GRU beats LightGBM by 184 m (16m) and 252 m (31m).</p>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۶:۴۵ – ۷:۴۰ (۵۵ ثانیه)**

حالا برسیم به **نتیجهٔ اصلی پژوهش (RQ1)** روی داده‌های دیده‌نشدهٔ ۴ فصل ۲۰۱۹ (۱۸,۴۰۶ پنجرهٔ کشتی در حال حرکت در ۶۰ دقیقه):

- خط قرمز (**خط مستقیم / DR**): در ۱۵ دقیقه بد نیست (۱.۴۸ کیلومتر)، اما در ۶۰ دقیقه به **۷.۹۸ کیلومتر** منفجر می‌شود چون کشتی‌ها یک ساعت مستقیم نمی‌روند!
- خط خاکستری (**درجا ماندن**): ۳.۲۱ کیلومتر در ۶۰ دقیقه.
- خط آبی (**مدل ما، FusionGRU با `E_nowx`**): **۰.۵۸ کیلومتر** در ۱۵ دقیقه، **۱.۱۱ کیلومتر** در ۳۰ دقیقه و **۱.۶۹ کیلومتر** در ۶۰ دقیقه - یعنی **۴.۷ برابر دقیق‌تر** از خط مستقیم!

حافظهٔ توالی هم ثابت شد: GRU حدود **۱۸۴ متر** از LightGBM و **۲۵۷ متر** از MLP بدون حافظه بهتر است.

</div>
-->

---
layout: deck
section: 06 · Results · which context matters
---

# Vessel type and time of day carry the gain; coarse weather makes it worse

<p class="lead">Metres of 60-minute error removed compared with motion only (LightGBM, bars show 95% intervals)</p>

<div class="body">
<div class="cols cols-chart">
  <ContributionChart />
  <div class="stats" style="gap: 22px;">
    <div class="point"><h3><span class="tag">B</span>Vessel type: biggest gain</h3><p>Ferries, tankers and tugs move in very different ways.</p></div>
    <div class="point"><h3><span class="tag">T</span>Time of day: real gain</h3><p>Captures ferry timetables and the port's daily rhythm.</p></div>
    <div class="point"><h3><span class="tag">D</span>Weather: hurts overall</h3><p>45 points every 3 hours is too coarse for a 1-hour forecast. It helps only in strong wind.</p></div>
    <p class="callout">Context helps only when its resolution matches the forecast.</p>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۷:۴۰ – ۸:۳۰ (۵۰ ثانیه)**

اما دقیقاً **کدام زمینه** این بهبود را می‌سازد؟ این نمودار نشان می‌دهد اضافه کردن هر گروه به «فقط حرکت» چند متر از خطای ۶۰ دقیقه‌ای کم می‌کند (خطوط کوچک = بازهٔ اطمینان ۹۵٪):

- **نوع کشتی (`B`) - قهرمان بی‌رقیب (+۱۱۸ متر):** چون قایق تندرو مسافربری، نفت‌کش و یدک‌کش کاملاً الگوی حرکتی متفاوتی دارند.
- **ساعت محلی آتن (`T`) - بهبود واقعی (+۲۹ متر):** برنامهٔ زمانی منظم فِری‌ها و ریتم روزانهٔ بندر را می‌فهمد.
- **جغرافیا (`C`) - در کل خنثی (+۷ متر):** بازه‌اش از صفر رد می‌شود؛ اما نزدیک جزایر (زیر ۱ کیلومتر) **۳.۴٪** کمک می‌کند.
- **آب‌وهوا (`D`) - در کل مضر (−۲۳ متر):** چون شبکهٔ ۴۵ نقطه‌ای و ۳ ساعته برای پیش‌بینی یک‌ساعته بیش‌ازحد درشت است و نویز اضافه می‌کند (فقط در باد شدید بالای ۱۰ m/s حدود ۱.۴٪ مفید است).

به همین دلیل ترکیب همه به‌جز آب‌وهوا (`E_nowx`) با **+۱۳۰ متر** بهترین است. درس کلیدی: **زمینه فقط وقتی کمک می‌کند که وضوحش با مقیاس پیش‌بینی هم‌خوان باشد.**

</div>
-->

---
layout: deck
section: 07 · Supporting findings
---

# Two supporting findings: smarter training data and early event warnings

<div class="body">
<div class="cols cols-2">
  <div>
    <h2>Training on hard moments beats more data</h2>
    <p class="small" style="margin: 8px 0 24px;">60-min error for moving ships, same untouched test set</p>
    <SamplingBars />
    <p class="small" style="margin-top: 22px;">Smart sample keeps every manoeuvre, half of straight cruising and 10% of parked rows, in training only.</p>
  </div>
  <div>
    <h2>Warning 1–10 minutes before an event</h2>
    <p class="small" style="margin: 8px 0 24px;">Stop, speed change and slow motion, predicted from the current state</p>
    <div class="stats">
      <div class="stat hi"><strong>19.9×</strong><span>better than random guessing at spotting rare slow-downs 1–10 min early</span></div>
    </div>
    <p class="small" style="margin-top: 22px;">Slow-downs happen in only ~3% of moments, so catching them early without false alarms is hard.</p>
    <p class="micro" style="margin-top: 14px;">Event labels come from the dataset's algorithm, not human observers.</p>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۸:۳۰ – ۹:۱۵ (۴۵ ثانیه)**

دو یافتهٔ تکمیلی مهم:

**۱. نمونه‌گیری هوشمند در آموزش (سمت چپ):** چون ۹۴٪ داده کشتی پارک‌شده است، در آموزش ۱۰۰٪ لحظه‌های مانور، ۵۰٪ حرکت مستقیم و فقط ۱۰٪ پارک‌شده‌ها را نگه داشتیم (تست کاملاً دست‌نخورده ماند). نتیجه: فقط با **۲۲۳ هزار سطر** (۸ ثانیه)، خطا به **۱.۹۷ کیلومتر** رسید - یعنی **۱۶٪ دقیق‌تر** از نمونهٔ تصادفی هم‌حجم و **۱۱٪ دقیق‌تر** از **۱.۵ میلیون سطر** (۶.۷ برابر داده بیشتر در ۵ برابر زمان کمتر!).

**۲. هشدار زودهنگام رویدادها - RQ2 (سمت راست):** پیش‌بینی می‌کنیم آیا در **۱ تا ۱۰ دقیقهٔ آینده** کشتی می‌ایستد، سرعت عوض می‌کند یا حرکت کند شروع می‌کند. چون حرکت کند خیلی نادر است (فقط حدود ۳٪ لحظه‌ها)، حدس تصادفی تقریباً همیشه غلط درمی‌آید؛ ولی مدل ما **۱۹.۹ برابر بهتر از حدس تصادفی** آن را زودتر تشخیص می‌دهد.

</div>
-->

---
layout: deck
section: 07 · Supporting findings · synopses
---

# Inside the Synopses dataset, and why slow-down warnings beat guessing by 19.9×

<p class="lead">12.1M event annotations from <code>unipi_ais_synopses_*.csv</code> · predicting if an event starts 1–10 min ahead</p>

<div class="body">
<div class="cols cols-wide-left" style="gap: 36px; align-items: start;">
  <div>
    <p class="label">Sample rows from the Synopses feed (Jan 2019)</p>
    <table class="tbl dense">
      <thead><tr><th>Time (UTC)</th><th>Vessel</th><th class="num">Speed</th><th>Annotations</th></tr></thead>
      <tbody>
        <tr><td>00:00:10</td><td class="dim"><code>698b77…</code></td><td class="num">0.0 kn</td><td><code>['STOP_START']</code></td></tr>
        <tr><td>00:00:37</td><td class="dim"><code>436c84…</code></td><td class="num">0.8 kn</td><td><code>['STOP_END', 'CHANGE_IN_SPEED_START']</code></td></tr>
        <tr class="best"><td>00:08:57</td><td class="dim"><code>8be4c1…</code></td><td class="num">4.9 kn</td><td><code>['SLOW_MOTION_START']</code></td></tr>
      </tbody>
    </table>
    <p class="label" style="margin-top: 22px;">How we build the warning label (no leakage)</p>
    <div class="timeline">
      <div>now t</div>
      <div>+1 min gap</div>
      <div class="win">event starts in 1–10 min → label = 1</div>
    </div>
    <p class="small">Skip the first minute so the model never peeks at an event already underway.</p>
  </div>
  <div class="stats" style="gap: 18px;">
    <div class="stat hi"><strong>19.9×</strong><span>better than random guessing at spotting rare slow-downs</span></div>
    <div class="point"><h3>Why random fails</h3><p>Slow-downs happen in only <b>~3%</b> of moments, so guessing barely ever catches one.</p></div>
    <div class="point"><h3>Why our model works</h3><p>Ships telegraph slow-downs minutes ahead via speed drop, deceleration and turning cues - LightGBM picks them up early.</p></div>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · توضیح دیتاست Synopses و دلیل ۱۹.۹×**

- سمت چپ چند ردیف واقعی از دیتاست **Synopses** را می‌بینید: کنار زمان، شناسهٔ کشتی و سرعت، ستون `annotations` برچسب شروع رویدادهایی مثل `STOP_START`، `CHANGE_IN_SPEED_START` و `SLOW_MOTION_START` را دارد.
- برای ساخت برچسب بدون نشت، ۱ دقیقهٔ اول را رد می‌کنیم و فقط اگر رویداد بین **۱ تا ۱۰ دقیقهٔ آینده** شروع شود برچسب ۱ می‌گذاریم.
- **چرا ۱۹.۹ برابر بهتر از حدس تصادفی؟** چون حرکت کند فقط در **۳٪ لحظه‌ها** رخ می‌دهد و حدس تصادفی تقریباً همیشه خطا می‌دهد؛ اما کشتی‌ها چند دقیقه قبل از کم کردن سرعت، با افت سرعت، شتاب منفی و چرخش علامت می‌دهند و مدل **LightGBM** این نشانه‌ها را زودتر می‌گیرد.

</div>
-->

---
layout: deck
section: 08 · Conclusion
---

# Context helps, but only the right context

<div class="body">
<div class="cols cols-wide-left">
  <div class="takeaways">
    <div class="takeaway"><span class="k">01</span><div><h3>1.69 km (16m) → 1.62 km (31m Colab)</h3><p>4.7× to 4.95× better than a straight line. Scaling to 243.7M rows cuts error further across every model.</p></div></div>
    <div class="takeaway"><span class="k">02</span><div><h3>Vessel type and time of day matter</h3><p>Coarse 3-hourly weather hurts overall at 60 min; on 31m, GRU context gain nearly doubles (+27 m → +52 m).</p></div></div>
    <div class="takeaway"><span class="k">03</span><div><h3>The pipeline scales</h3><p>Spark cleans 131.2M rows in 14.6 min locally, and 243.7M rows (31/31 months, 6.64 GB) on Colab.</p></div></div>
  </div>
  <div class="panel">
    <p class="label">Limits</p>
    <ul class="bullets">
      <li><b>Weather</b> is coarse: 45 points, every 3 hours.</li>
      <li><b>Event labels</b> are algorithmic, not human-checked.</li>
      <li><b>One region</b>, and June 2019 excluded after an outage.</li>
      <li><b>Spark ran on one machine</b> (local[8] / Colab local[12]).</li>
    </ul>
    <div style="margin-top: 18px;">
      <a class="link-pill" href="https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb" target="_blank" rel="noopener">↗ View full_31m Colab Notebook</a>
    </div>
  </div>
</div>
</div>

<!--
<div dir="rtl">

**🎙 نفر دوم · ⏱ ۹:۱۵ – ۹:۵۰ (۳۵ ثانیه)**

جمع‌بندی سه پیام کلیدی پروژه:
۱. **دقت:** با زمینهٔ درست، خطای ۱ ساعته به **۱.۶۹ کیلومتر** می‌رسد - ۴.۷ برابر بهتر از خط مستقیم و معنادار در هر سه افق.
۲. **کدام زمینه:** نوع کشتی و ساعت محلی بیشترین اثر را دارند؛ هواشناسی ۳ ساعتهٔ درشت ضرر می‌زند و جغرافیا در کل خنثی است.
۳. **مقیاس‌پذیری:** Spark کل ۱۳۱.۲ میلیون سطر را در ۱۴.۶ دقیقه به‌صورت خطی پردازش کرد (و روی کل ۳۱ ماه هم تست شده).

و ۴ محدودیت را صادقانه اعلام می‌کنیم: هواشناسی درشت است، برچسب رویدادها الگوریتمی است، داده محدود به یک خلیج است (بدون ژوئن ۲۰۱۹)، و Spark در حالت local تک‌ماشینه اجرا شده نه کلاستر.

</div>
-->

---
layout: close
---

<p class="eyebrow">Piraeus AIS · Big Data course project</p>

# Questions?

<p class="close-sub">Backup slides: full 16m vs 31m results, data-quality guards, events &amp; engines.</p>
<div style="margin-top: 28px;">
  <a class="link-pill" href="https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb" target="_blank" rel="noopener">↗ Open full_31m Colab Notebook</a>
</div>

::art::

<RouteTrace />

<!--
<div dir="rtl">

**🎙 نفر دوم (و هر دو برای Q&A) · ⏱ ۹:۵۰ – ۱۰:۰۰ (۱۰ ثانیه)**

خیلی ممنون از توجه استاد و همکلاسی‌های عزیز. هر دو نفر آمادهٔ پاسخ به سؤالات شما هستیم.

اسلایدهای پشتیبان بعد از این صفحه:
- **Backup A:** جدول کامل مدل‌ها و مقایسهٔ local 16m با Colab 31m
- **Backup B:** ۶ مشکل کیفیت داده و حفاظ‌های خودکار
- **Backup C:** جزئیات رویدادهای RQ2 و جدول Spark در برابر DuckDB

</div>
-->

---
layout: deck
dense: true
section: Backup A · Full results
backup: Backup A
---

# Every model, every horizon, and local 16m vs Colab 31m

<div class="body">
<div class="cols cols-2" style="gap: 36px;">
  <table class="tbl dense">
    <thead><tr><th>Model (16m local)</th><th>Set</th><th class="num">15m</th><th class="num">30m</th><th class="num">60m</th><th class="num">31m 60m</th></tr></thead>
    <tbody>
      <tr><td>Stay put</td><td class="dim">-</td><td class="num">2.334</td><td class="num">3.239</td><td class="num">3.208</td><td class="num dim">3.210</td></tr>
      <tr><td>Straight line</td><td class="dim">-</td><td class="num">1.481</td><td class="num">3.517</td><td class="num">7.983</td><td class="num dim">8.033</td></tr>
      <tr><td>Spark GBT</td><td class="dim">E</td><td class="num">1.034</td><td class="num">2.159</td><td class="num">3.552</td><td class="num">3.492</td></tr>
      <tr><td>LightGBM</td><td class="dim">A</td><td class="num">0.720</td><td class="num">1.394</td><td class="num">2.016</td><td class="num">2.015</td></tr>
      <tr><td>LightGBM</td><td class="dim">E nowx</td><td class="num">0.673</td><td class="num">1.299</td><td class="num">1.887</td><td class="num">1.898</td></tr>
      <tr><td>LightGBM</td><td class="dim">E</td><td class="num">0.674</td><td class="num">1.305</td><td class="num">1.899</td><td class="num">1.886</td></tr>
      <tr><td>MLP (no mem)</td><td class="dim">E</td><td class="num">0.647</td><td class="num">1.245</td><td class="num">1.855</td><td class="num">1.770</td></tr>
      <tr><td>FusionGRU</td><td class="dim">A</td><td class="num">0.608</td><td class="num">1.154</td><td class="num">1.742</td><td class="num">1.686</td></tr>
      <tr class="best"><td>FusionGRU</td><td>E nowx</td><td class="num">0.583</td><td class="num">1.111</td><td class="num">1.690</td><td class="num">1.623</td></tr>
      <tr><td>FusionGRU</td><td class="dim">E</td><td class="num">0.592</td><td class="num">1.126</td><td class="num">1.715</td><td class="num">1.634</td></tr>
    </tbody>
  </table>
  <div>
    <table class="tbl dense">
      <thead><tr><th>60 min paired bootstrap</th><th class="num">16m (m)</th><th class="num">31m (m)</th></tr></thead>
      <tbody>
        <tr><td>A → + time T</td><td class="num">+29</td><td class="num">+29</td></tr>
        <tr><td>A → + vessel B</td><td class="num">+118</td><td class="num">+120</td></tr>
        <tr><td>A → + geography C</td><td class="num">+7 (ns)</td><td class="num">+2 (ns)</td></tr>
        <tr><td>A → + weather D</td><td class="num">−23</td><td class="num">−21</td></tr>
        <tr><td>A → E (LightGBM)</td><td class="num">+117</td><td class="num">+129</td></tr>
        <tr><td>GRU A → GRU E</td><td class="num">+27</td><td class="num">+52</td></tr>
        <tr><td>LightGBM E → GRU E</td><td class="num">+184</td><td class="num">+252</td></tr>
        <tr><td>MLP A → GRU A</td><td class="num">+257</td><td class="num">+265</td></tr>
      </tbody>
    </table>
    <ul class="bullets tight" style="margin-top: 14px;">
      <li><b>Colab 31m scale:</b> 243.7M raw → 31.1M grid rows (6.64 GB), 56,871 moving test windows (3.1× 16m).</li>
      <li><b>3-seed GRU E (60m):</b> 1.715/1.707/1.723 (16m) → <b>1.634/1.640/1.637 km</b> (31m).</li>
    </ul>
  </div>
</div>
</div>

<!--
<div dir="rtl">

جدول چپ: میانگین خطای کشتی‌های متحرک به کیلومتر (کمتر بهتر است). جدول راست: بهبود ۶۰ دقیقه‌ای به متر با بازهٔ اطمینان ۹۵٪ بوت‌استرپ در سطح کشتی؛ اگر بازه صفر را شامل شود (مثل جغرافیا) یعنی معنادار نیست.

نکته: Spark GBT ضعیف‌تر است چون عمق ۵ و ۴۰ تکرار روی نمونهٔ ۲۵۰ هزار ردیفی است؛ هدفش اثبات آموزش توزیع‌شده بود، نه بهترین دقت.

</div>
-->

---
layout: deck
dense: true
section: Backup B · Data quality
backup: Backup B
---

# Data problems we hit, and the guard now in place

<div class="body">
<table class="tbl dense" style="font-size: 16.5px;">
  <thead><tr><th>Problem</th><th>What went wrong</th><th>Guard</th></tr></thead>
  <tbody>
    <tr><td>Corrupt speeds</td><td class="dim">Empty speeds and a 102.2 kn value on a ship that moved 14 m in 56 s</td><td class="dim">Reject null, negative and &gt; 50 kn; test keeps real 40 kn fast craft</td></tr>
    <tr><td>GPS jumps</td><td class="dim">Consecutive positions imply teleporting</td><td class="dim">Jump filter; split track when the gap exceeds 30 min</td></tr>
    <tr><td>Weather at midnight</td><td class="dim">3-hourly weather has no value at the month boundary</td><td class="dim">Load the previous month's tail; join weather backward in time only</td></tr>
    <tr><td>Invented positions</td><td class="dim">Interpolating across long gaps creates points the ship never visited</td><td class="dim">Never fill gaps longer than 10 min; drop them from history</td></tr>
    <tr><td>Precision floor</td><td class="dim">A standard distance clamp kills gradients below 4 km</td><td class="dim">Double-precision Haversine loss: 1.3 m floor, exact gradients</td></tr>
    <tr><td>Event leakage</td><td class="dim">An event at the current moment leaks the answer into the input</td><td class="dim">Label only events strictly 60–600 s in the future</td></tr>
  </tbody>
</table>
<p class="small" style="margin-top: 18px;">Result: 16/16 monthly audits pass, weather coverage 99.5–100%, 19/19 unit and contract tests pass.</p>
</div>

<!--
<div dir="rtl">

برای سؤال‌های کیفیت داده: چرا ۵۰ گره، چرا شکاف‌ها را پر نمی‌کنیم، چرا آب‌وهوا فقط از گذشته، چرا Haversine با دقت double، و چرا برچسب رویداد فقط از آیندهٔ اکید.

</div>
-->

---
layout: deck
dense: true
section: Backup C · Events and engines
backup: Backup C
---

# Event warnings in detail, and Spark vs DuckDB

<div class="body">
<div class="cols cols-2" style="gap: 40px;">
  <div>
    <p class="label">Label window</p>
    <div class="timeline">
      <div>now t</div>
      <div>+60 s gap</div>
      <div class="win">event must start in (t + 60 s, t + 600 s]</div>
    </div>
    <table class="tbl dense">
      <thead><tr><th>Event</th><th class="num">Base rate</th><th class="num">PR-AUC</th><th class="num">× random</th><th class="num">F1</th></tr></thead>
      <tbody>
        <tr><td>STOP</td><td class="num">13.6%</td><td class="num">0.524</td><td class="num">3.8×</td><td class="num">0.543</td></tr>
        <tr><td>CHANGE_IN_SPEED</td><td class="num">15.9%</td><td class="num">0.577</td><td class="num">3.6×</td><td class="num">0.580</td></tr>
        <tr class="best"><td>SLOW_MOTION</td><td class="num">3.2%</td><td class="num">0.642</td><td class="num">19.9×</td><td class="num">0.629</td></tr>
      </tbody>
    </table>
    <p class="small" style="margin-top: 14px;"><b>16m</b> Macro-F1 (A→E): LogReg 0.345→0.397 · RF 0.523→0.536 · LGBM 0.573→0.582.<br><b>31m Colab</b> (1M train / 300k test): SLOW_MOTION PR-AUC <b>0.674 (21.2×)</b>, LGBM Macro-F1 0.588→<b>0.595</b>.</p>
  </div>
  <div>
    <p class="label">Same Parquet tables, 16.73M rows, median of 3</p>
    <table class="tbl dense">
      <thead><tr><th>Query</th><th class="num">DuckDB</th><th class="num">Spark SQL</th><th class="num">DuckDB faster</th></tr></thead>
      <tbody>
        <tr><td>count</td><td class="num">0.012 s</td><td class="num">0.074 s</td><td class="num">6.3×</td></tr>
        <tr><td>filter</td><td class="num">0.037 s</td><td class="num">0.238 s</td><td class="num">6.4×</td></tr>
        <tr><td>group by</td><td class="num">0.072 s</td><td class="num">0.531 s</td><td class="num">7.3×</td></tr>
      </tbody>
    </table>
    <ul class="bullets tight" style="margin-top: 16px;">
      <li><b>31m Colab (31.1M resampled rows, 12 cores):</b> DuckDB is 2.6×–3.8× faster (0.08 s / 0.20 s / 0.39 s vs 0.22 s / 0.76 s / 1.27 s).</li>
      <li><b>Spark</b> wins where data exceeds memory: ETL, per-ship resampling, joins, MLlib training.</li>
      <li><b>DuckDB</b> wins for interactive scans on finished tables: no JVM start-up or task scheduling.</li>
    </ul>
  </div>
</div>
</div>

<!--
<div dir="rtl">

برای سؤال‌های رویداد: پنجرهٔ برچسب از ۶۰ تا ۶۰۰ ثانیه بعد است و لحظهٔ فعلی عمداً حذف شده تا نشت اطلاعات نداشته باشیم. در اجرای ۳۱ ماهه (Colab) دقت SLOW_MOTION به ۲۱.۲ برابر تصادفی (PR-AUC 0.674) رسید.

برای Spark در برابر DuckDB: مقایسه روی همان فایل‌های Parquet است. DuckDB روی یک ماشین سریع‌تر است؛ Spark برای دادهٔ بزرگ‌تر از حافظه و اجرای توزیع‌شده است.

</div>
-->
