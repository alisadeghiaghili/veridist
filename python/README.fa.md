<div lang="fa" dir="rtl" align="right">

# Veridist

[English](https://github.com/alisadeghiaghili/veridist/blob/main/python/README.md) | [فارسی](https://github.com/alisadeghiaghili/veridist/blob/main/python/README.fa.md) | [Deutsch](https://github.com/alisadeghiaghili/veridist/blob/main/python/README.de.md)

[![PyPI](https://img.shields.io/pypi/v/veridist.svg)](https://pypi.org/project/veridist/)
[![Python 3.11–3.14](https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB)](https://github.com/alisadeghiaghili/veridist/blob/main/docs/capability-guide.fa.md)
[![CI](https://img.shields.io/github/actions/workflow/status/alisadeghiaghili/veridist/v1-ci.yml?branch=main&label=CI)](https://github.com/alisadeghiaghili/veridist/actions/workflows/v1-ci.yml)
[![Coverage ≥95%](https://img.shields.io/badge/coverage%20requirement-%E2%89%A595%25-blue)](https://github.com/alisadeghiaghili/veridist/blob/main/docs/capability-guide.fa.md)
[![License](https://img.shields.io/badge/license-BUSL--1.1-purple)](https://github.com/alisadeghiaghili/veridist/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23269843.svg)](https://doi.org/10.5281/zenodo.23269843)

**از داده‌های طول عمر، به شناختی روشن‌تر از رفتار و قابلیت اطمینان برسید.**

<h2 dir="rtl" align="right"><bdi dir="ltr">Veridist</bdi> چیست؟</h2>

<p dir="rtl" align="right"><bdi dir="ltr">Veridist</bdi> کتابخانه‌ای پایتونی برای تحلیل داده‌های طول عمر و قابلیت اطمینان است. مشاهدات خرابی و بقا را به برآوردهایی تبدیل می‌کند که فرض‌ها، شمار مشاهده‌ها و اطلاعات اجرای آن‌ها قابل بررسی‌اند.</p>

<p dir="rtl" align="right"><bdi dir="ltr">Veridist</bdi> ترکیبی از <bdi dir="ltr"><em>verified</em></bdi> و <bdi dir="ltr"><em>distribution</em></bdi> است: «برازش توزیع با قابلیت راستی‌آزمایی». اجرای موفقِ محاسبه به‌معنای درست‌بودن مدل نیست؛ نتیجه باید با فرض‌هایش خوانده شود.</p>

اکنون می‌توانید:

- مدل‌های نمایی، وایبول، لگ‌نرمال، گاما، نرمال یا گامبل راست را برازش دهید؛
- مشاهده‌های **سانسورشده از راست**<sup id="fnref-right-censoring"><a href="#fn-right-censoring">۱</a></sup> را در تحلیل نگه دارید؛
- برای مدل برازش‌شده خطای معیار، فاصلهٔ اطمینان و عمر B را گزارش کنید؛ و
- محاسبهٔ درست‌نمایی<sup id="fnref-likelihood"><a href="#fn-likelihood">۲</a></sup> را در مسیرهای پشتیبانی‌شده به‌صورت مرحله‌ای و محلی ادامه دهید.

مسیر فایل فعلی عمداً محدود است: CSV سخت‌گیرانهٔ UTF-8 فقط مدل نماییِ نرخ‌محور را برازش می‌دهد. هر شش خانواده مشاهدات نوع‌دار موجود در حافظه را هم برازش می‌دهند. [راهنمای قابلیت‌ها](https://github.com/alisadeghiaghili/veridist/blob/main/docs/capability-guide.fa.md) مرز دقیق نسخه را ثبت می‌کند.

<h2 dir="rtl" align="right">با یک پرسش طول عمر شروع کنید</h2>

فرض کنید عمر تعدادی پمپ را بررسی می‌کنید. برای هر پمپ می‌دانید چه مدت زیر نظر بوده و آیا خراب شده است.

| وضعیت پمپ | چیزی که می‌دانیم |
| --- | --- |
| در طول مطالعه خراب شده است | زمان خرابی مشخص است. |
| در پایان مطالعه هنوز کار می‌کند | عمر واقعی آن از زمان مشاهده‌شده بیشتر است. |

نوع دوم **مشاهدهٔ سانسورشده از راست** است: مطالعه پیش از دیدن خرابی پایان یافته است. این مشاهدات هم اطلاعات دارند.

مدل آماری توصیفی ساده‌شده از الگوی زمان‌هاست. Veridist مدل را برازش می‌دهد؛ بررسی سازگاری فرض‌های آن با رفتار واقعی سیستم بخشی از تحلیل شماست.

<h2 dir="rtl" align="right">اولین تحلیل شما</h2>

با یک مدل نمایی شروع می‌کنیم که نرخ خرابی را در طول زمان ثابت فرض می‌کند؛ مثال ساده‌ای برای یادگیری است، اما لزوماً برای تجهیزات فرسوده‌شونده مناسب نیست.

### نصب

به Python 3.11 تا 3.14 نیاز دارید:

</div>

```console
python -m pip install veridist
```

<div lang="fa" dir="rtl" align="right">

### شناخت داده

| زمان | وقوع رویداد | معنی |
| --- | --- | --- |
| ۱ | ۱ | خرابی در زمان ۱ مشاهده شده است. |
| ۱ | ۰ | پمپ تا زمان ۱ سالم مانده است. |

یک واحد زمان مانند ساعت یا ماه انتخاب کنید و در همهٔ ردیف‌ها به کار ببرید. این دو مشاهده برای توضیح محاسبه‌اند و شواهد کافی برای تصمیم واقعی دربارهٔ قابلیت اطمینان نیستند.

### برازش مدل

کد زیر فایل نمونه را خودش ایجاد می‌کند و پس از نصب قابل اجراست.

</div>

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from veridist import (
    CsvLifetimeLimits,
    CsvLifetimeSchema,
    PublicSourceId,
    fit_exponential_csv,
)
from veridist.families import ExponentialFitSuccess

with TemporaryDirectory() as directory:
    path = Path(directory) / "lifetimes.csv"
    path.write_text("time,event_observed\n1,1\n1,0\n", encoding="utf-8")
    fit = fit_exponential_csv(
        path,
        schema=CsvLifetimeSchema("time", "event_observed"),
        source_id=PublicSourceId("src_0123456789abcdef0123456789abcdef"),
        limits=CsvLifetimeLimits(32768, 32768),
    ).fit
assert isinstance(fit, ExponentialFitSuccess)
assert fit.rate == 0.5
assert fit.inference == "not_provided"
assert fit.censoring_assumption == "independent_right_censoring"
low, high = fit.uncertainty().confidence_intervals()["rate"]
assert low < fit.rate < high
print(f"rate={fit.rate}; events={fit.event_count}; censored={fit.censored_count}")
```

```text
rate=0.5; events=1; censored=1
```

<div lang="fa" dir="rtl" align="right">

### تفسیر نتیجه

یک خرابی در مجموع دو واحد زمان مشاهده داریم؛ نرخ برآوردشده برابر ۰٫۵ است. اگر زمان‌ها برحسب ماه باشند، این مقدار ۰٫۵ خرابی به‌ازای هر پمپ‌ماه مشاهده است. این عدد احتمال خرابی ۵۰٪ در یک ماه نیست؛ نرخ و احتمال متفاوت‌اند.

پمپ سالم هم یک واحد زمان بدون خرابی به اطلاعات اضافه کرده است. تحلیل فرض می‌کند پایان مشاهده مستقل از زمان خرابی پنهان پمپ است؛ اگر پمپ‌های مشکوک به خرابی زودتر از مطالعه خارج شده باشند، این فرض نیاز به بررسی دارد.

اجرای موفق، درستی انتخاب مدل را اثبات نمی‌کند. [آموزش برازش نمایی و سانسورشدگی](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/source/exponential-right-censoring.md) را برای تفسیر دقیق‌تر دنبال کنید.

<h2 dir="rtl" align="right">چرا توزیع احتمال را مدل کنیم؟</h2>

داده‌ها الگو، پراکندگی و رخدادهای نادر دارند. **برازش**<sup id="fnref-distribution-fitting"><a href="#fn-distribution-fitting">۳</a></sup> یک توزیع احتمال، توصیفی فشرده از این رفتار می‌دهد، محاسبهٔ احتمال را ممکن می‌کند و عدم‌قطعیت را آشکار نگه می‌دارد.

وقتی دادهٔ کافی برای آموزش و ارزیابی قابل‌اتکای مدل‌های پیچیده، مانند شبکه‌های عصبی عمیق، نداریم، مدل‌های آماری با پارامترهای کمتر می‌توانند مناسب باشند؛ اگر فرض‌هایشان با مسئله سازگار باشد. حجم داده تنها معیار انتخاب روش نیست: هدف تحلیل، ساختار داده و نیاز به توضیح‌پذیری نیز اهمیت دارند. مدل‌کردن توزیع روی داده‌های بزرگ هم کاربرد دارد.

توزیع مرجع می‌تواند برای **تشخیص ناهنجاری**<sup id="fnref-anomaly-detection"><a href="#fn-anomaly-detection">۴</a></sup> و **پایش تغییر توزیع داده‌ها**<sup id="fnref-distribution-drift"><a href="#fn-distribution-drift">۵</a></sup> مفید باشد؛ اما این کاربردها به اعتبارسنجی، آستانهٔ تصمیم و کنترل هشدارهای کاذب نیاز دارند. پارامترها، صدک‌ها و احتمال عبور از آستانه نیز می‌توانند بعدها ویژگیِ مدل‌های یادگیری عمیق باشند، به شرطی که بدون نشت اطلاعات آینده یا مجموعهٔ آزمون برآورد شوند.

<h2 dir="rtl" align="right">این روش‌ها در چه حوزه‌هایی کاربرد دارند؟</h2>

<p dir="rtl" align="right">در آمار، «طول عمر» فقط عمر یک دستگاه نیست؛ می‌تواند زمان تا وقوع هر رویداد مشخصی باشد. پیش از برازش باید خود رویداد، واحد زمان، جامعهٔ مورد بررسی و دلیل پایان مشاهده را روشن کنید.</p>

<div dir="rtl" align="right">

| حوزه | نمونهٔ پرسش | کمک فعلی <bdi dir="ltr">Veridist</bdi> |
| --- | --- | --- |
| قابلیت اطمینان و تولید | یک پمپ، یاتاقان، باتری یا قطعه چه زمانی خراب می‌شود؟ | مدل‌های طول عمر پشتیبانی‌شده را برازش می‌دهد و دستگاه‌هایی را که تا پایان بررسی هنوز کار می‌کردند از تحلیل حذف نمی‌کند. |
| سلامت و پژوهش بقا | تا عود بیماری، بستری دوباره یا یک رخداد ثبت‌شده چقدر زمان باقی است؟ | زمان‌های دقیق و سانسورشدهٔ مستقل از راست را با مدل‌های فعلی تحلیل می‌کند؛ تفسیر بالینی و بررسی اثر متغیرهای دیگر هنوز بر عهدهٔ پژوهشگر است. |
| اعتبار و بیمه | تا نکول، تسویهٔ زودهنگام یا نخستین خسارت چقدر زمان می‌گذرد؟ | مشتریانی را که تا پایان دوره رخدادی برایشان ثبت نشده به‌صورت سانسورشده از راست نگه می‌دارد و یک مدل زمان تا رخداد پشتیبانی‌شده را برازش می‌دهد. |
| کشف تقلب و امنیت سایبری | آیا مبلغ تراکنش، فاصلهٔ زمانی تراکنش‌ها یا زمان پاسخ ورود با الگوی مرجع سازگار نیست؟ | لگاریتم چگالی، احتمال دنباله یا صدک را به‌عنوان یکی از نشانه‌های یک سامانهٔ جداگانه و اعتبارسنجی‌شده محاسبه می‌کند؛ خودش سامانهٔ کامل تشخیص تقلب نیست. |
| عملیات و زنجیرهٔ تأمین | زمان تحویل، تعمیر، انتظار یا خدمت معمولاً چقدر است؟ | مدت‌های مثبت را با مدل پشتیبانی‌شده توصیف می‌کند و در صورت وجود خانواده و پارامترهای لازم، احتمال یا صدک می‌دهد. |
| محصول دیجیتال و تحلیل مشتری | تا ریزش مشتری، تبدیل یا یک رخداد محصول چقدر زمان می‌گذرد؟ | کاربرانی را که تا پایان بازه هنوز فعال‌اند سانسورشده از راست در نظر می‌گیرد، به شرط آنکه فرض سانسور مستقل قابل‌دفاع باشد. |

</div>

<p dir="rtl" align="right">این مثال‌ها ساختار آماری مشترک دارند، اما معنای کسب‌وکاری آن‌ها یکسان نیست. اعتبارسنجی تخصصی، شیوهٔ نمونه‌گیری، هزینهٔ خطا، آستانهٔ تصمیم و الزامات قانونی یا ایمنی باید در همان حوزه تعیین شوند.</p>

<h2 dir="rtl" align="right">وقتی توزیع داده را نمی‌دانیم</h2>

برازش توزیع می‌تواند چند مدل نامزد را برازش دهد، پارامترهایشان را برآورد کند و سازگاری آن‌ها با داده را مقایسه کند. بهترین گزینهٔ رتبه‌بندی‌شده الزاماً توزیع واقعی داده نیست و ممکن است هیچ نامزدی کافی نباشد.

رتبه‌بندی خودکار بین خانواده‌های فعلی Veridist از برنامه‌های آینده است. استنباط و انتخابِ مبتنی بر کفایت فعلی هر شش خانواده را برای نمونه‌های متناهیِ در حافظه پوشش می‌دهند، از جمله مشاهدات سانسور راستِ طول عمر برای خانواده‌های طول عمر؛ خانواده‌ای که از بررسی کفایت بگذرد رد نشده است، و این به معنای مدل درست‌بودن آن نیست. [راهنمای قابلیت‌ها](https://github.com/alisadeghiaghili/veridist/blob/main/docs/capability-guide.fa.md) قرارداد دقیق را ثبت می‌کند.

<h2 dir="rtl" align="right">با دادهٔ خودتان کار کنید</h2>

مسیر فایل CSV خود را به تابع بدهید. ورودی CSV فعلی فقط مسیر نمایی را ارائه می‌کند و باید فایل طول عمر با قالب سخت‌گیرانهٔ UTF-8 باشد.

| تنظیم | کاربرد |
| --- | --- |
| <bdi dir="ltr">CsvLifetimeSchema</bdi> | نام ستون زمان و ستون وقوع رویداد |
| <bdi dir="ltr">PublicSourceId</bdi> | شناسهٔ عمومی و غیرمحرمانهٔ منبع در اطلاعات اجرا |
| <bdi dir="ltr">CsvLifetimeLimits</bdi> | محدودیت‌های اندازهٔ ورودی برحسب بایت |

[مرجع API](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/source/api.fa.md) ورودی، نوع نتیجه و خطاها را توضیح می‌دهد.

<h2 dir="rtl" align="right">مدل‌ها و ابزارهای در دسترس</h2>

### برازش

| مدل | رفتار قابل توصیف |
| --- | --- |
| نمایی | نرخ خرابی ثابت |
| وایبول | نرخ خرابی کاهشی، ثابت یا افزایشی، بسته به پارامتر شکل |
| لگ‌نرمال | زمان‌های مثبت که لگاریتم آن‌ها با توزیع نرمال مدل می‌شود |
| گاما | زمان‌های مثبت با شکلی انعطاف‌پذیر و چوله به راست |
| نرمال | اندازه‌گیری‌های حقیقی پیرامون یک میانگین |
| گامبل راست | بیشینه‌ها و دیگر اندازه‌گیری‌های حدیِ حقیقی |

خانواده‌های طول عمر (نمایی، وایبول، لگ‌نرمال و گاما) پارامتر مکان را ثابت صفر نگه می‌دارند و زمان‌های دقیق و سانسورشدهٔ مستقل از راست را می‌پذیرند؛ نرمال و گامبل راست مقدارهای حقیقیِ دقیق و سانسورشده از راست را می‌پذیرند. <bdi dir="ltr">fit(family, observations)</bdi> به خانوادهٔ موردنظر ارجاع می‌دهد و هر خانواده تابع مخصوص خود را هم دارد، مانند <bdi dir="ltr">fit_weibull</bdi>. مثال CSV بالا فقط نمایی را برازش می‌دهد. هر برازش موفق متد <bdi dir="ltr">uncertainty()</bdi> دارد که خطاهای معیار، فاصله‌های اطمینان و کمیت‌های مشتق‌شده مانند میانگین، عمر B یا احتمال بقا را برمی‌گرداند.

### محاسبات توزیع احتمال

<bdi dir="ltr">logpdf</bdi>، <bdi dir="ltr">cdf</bdi>، <bdi dir="ltr">sf</bdi>، <bdi dir="ltr">ppf</bdi> و <bdi dir="ltr">sample</bdi> خانواده را اول و پارامترها را به‌صورت کلیدواژه می‌گیرند. هر شش خانواده را پوشش می‌دهند و ورودی اسکالر و آرایهٔ numpy می‌پذیرند؛ <bdi dir="ltr">lifetimes_from_arrays</bdi> و <bdi dir="ltr">values_from_arrays</bdi> از ستون‌ها مشاهده می‌سازند. [راهنمای توزیع‌ها و درست‌نمایی](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/source/families-log-density-likelihood.md) را ببینید و برای ارتقا از نسخهٔ ۱٫۰ [راهنمای مهاجرت](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/migration-2.0.md) را بخوانید.

### ارزیابی مدل
<details>
<summary>نام ابزارها و جزئیات محاسبه برای برنامه‌نویسان</summary>

<bdi dir="ltr">FAMILY_REGISTRY</bdi> خانواده‌های <bdi dir="ltr">normal, gamma, weibull_min, lognormal, gumbel_right</bdi> را معرفی می‌کند. <bdi dir="ltr">evaluate_log_density</bdi> برای محاسبهٔ اسکالر است و <bdi dir="ltr">reduce_log_likelihood_chunks</bdi> جمله‌های چگالیِ لگاریتمی binary64 موفق را با مجموع صحیحِ دقیق و یک گردکردن نهایی کاهش می‌دهد.

</details>


برای نمونه‌های متناهی، آزمون‌های Monte Carlo با برازش مجدد KS/AD/CvM برای هر شش خانواده (`refit_monte_carlo_gof`) و معیارهای AIC/BIC همراه با انتخاب مشروط به کفایت میان خانواده‌ها (`assess_families`) با مولد تصادفی کاربر وجود دارند. خانواده‌های طول عمر همچنین مشاهدات سانسور راستِ طول عمر را می‌پذیرند؛ سانسور چپ و فاصله‌ای در استنباط پشتیبانی نمی‌شوند؛ [راهنمای قابلیت‌ها](https://github.com/alisadeghiaghili/veridist/blob/main/docs/capability-guide.fa.md) جزئیات را ثبت می‌کند.

<h2 dir="rtl" align="right">وقتی داده بیشتر می‌شود</h2>

ابزارهای درست‌نمایی روی بخش‌های داده محاسبه می‌کنند، با سانسور راست یا بدون آن (<bdi dir="ltr">reduce_lifetime_log_likelihood_chunks</bdi> و <bdi dir="ltr">reduce_value_log_likelihood_chunks</bdi>)؛ برنامهٔ شما تقسیم و تحویل بخش‌ها را مدیریت می‌کند.

<bdi dir="ltr">SQLiteCheckpointStore</bdi> وضعیت محلی را برای کاهش‌های نمایی سازگار، از جمله مسیر CSV، نگه می‌دارد. نسخهٔ منبع باید ثابت بماند. [مثال ذخیرهٔ وضعیت و ادامهٔ اجرا](https://github.com/alisadeghiaghili/veridist/blob/main/python/examples/checkpoint_resume.py) را دنبال کنید.

برای مشاهدات دقیق که در حافظه جا نمی‌شوند، `veridist.scale` هر یک از شش خانواده را از فایل‌های Parquet، داده‌های Arrow، قاب‌های Polars، پرس‌وجوهای DuckDB یا آرایه‌های numpy در دسته‌های محدود برازش می‌دهد؛ با نخ‌ها یا فرایندها، اسپول محلی برای منبع‌هایی که فقط یک بار خوانده می‌شوند، نقطهٔ بازرسی در سطح افراز، ازسرگیری و برازش افزایشی، بازه‌های درست‌نمایی نمایه‌ای و گزارش مناسب‌بودن مدل برای n بزرگ بدون p-value. منبع‌های موردنیاز را با `pip install "veridist[arrow]"`، `pip install "veridist[polars]"` یا `pip install "veridist[duckdb]"` نصب کنید. در یک محیط عددی، نتایج به اندازهٔ دسته، چیدمان افرازها، اجراکننده و نقطهٔ ازسرگیری بستگی ندارند و بیت‌به‌بیت یکسان‌اند. سانسور راست مستقلِ نمایی در مقیاس بزرگ از طریق ستون وضعیّت منبع پشتیبانی می‌شود (0 = سانسور راست مستقل، 1 = رویداد دقیق؛ از نسخهٔ 2.4.0)؛ سانسور چپ و فاصله‌ای، وزن و برش هنوز پشتیبانی نمی‌شوند. [راهنمای داده‌های بزرگ](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/source/large-data.md) را ببینید.

شواهد مقیاسِ نگه‌داشته‌شده برای مسیر سخت‌گیرانهٔ CSV/نمایی، ۱۰ هزار، ۱۰۰ هزار و یک میلیون ردیف را با حد قطعهٔ ۳۲، ۶۴ و ۱۲۸ KiB پوشش می‌دهد. این شواهد از یک اجرا روی هر یک از اجراکننده‌های لینوکس و ویندوز به دست آمده است (کامیت کاندید `e316d12`، ۲۰۲۶-۱۰-۲۱، CPython 3.11): پردازش یک میلیون ردیف ۱۴ تا ۲۱ ثانیه طول کشید و اوج حافظهٔ فرایند حدود ۴۰ تا ۴۴ MiB بود. این اعداد فقط همان اجراها را توصیف می‌کنند و برای ماشین‌ها یا دادهٔ دیگر تضمین سرعت یا حافظه نیستند. اندازه‌گیری‌های نگه‌داشته‌شدهٔ `veridist.scale` تا یک میلیارد ردیف در همان راهنما آمده است. بازیابی فعلی روی یک ماشین و فایل‌سیستم محلی اجرا می‌شود.

<h2 dir="rtl" align="right">کیفیت چگونه بررسی می‌شود؟</h2>

| بررسی | نقش آن |
| --- | --- |
| تست‌های مرجع آماری و قرارداد API | بررسی نتایج، شرایط مرزی و رفتار خطاها |
| حداقل پوشش ۹۵٪ | الزام پوشش خطوط و شاخه‌ها؛ ماژول‌های عددی آستانهٔ سخت‌گیرانه‌تری دارند |
| تست جهش هستهٔ آماری | سنجش تشخیص تغییرات معیوب کد توسط تست‌ها |
| ساخت و نصب بسته | بررسی ساخت و نصب خروجی انتشار |
| مثال‌ها و مستندات چندزبانه | بررسی اجرای مثال‌ها و ساخت مستندات |

بج <bdi dir="ltr">Coverage ≥95%</bdi> حداقل الزام پروژه را نشان می‌دهد، نه درصد اندازه‌گیری‌شدهٔ آخرین اجرا. بج CI وضعیت گردش‌کار اصلی است.

<h2 dir="rtl" align="right">پیش از استفاده در پروژهٔ واقعی</h2>

سازگاری فرض‌ها با جمع‌آوری داده، وجود مسیر برازش و استنباط موردنیاز و تناسب امکانات پردازش و بازیابی محلی با کارتان را بررسی کنید.

[محدودیت‌های شناخته‌شده](https://github.com/alisadeghiaghili/veridist/blob/main/python/KNOWN_LIMITS.fa.md) مواردی مانند سانسورشدگی چپ و بازه‌ای، متغیرهای توضیحی و اجرای توزیع‌شده را توضیح می‌دهد. کد تاریخی distfit_pro بخشی از Veridist نیست و تعهدی برای سازگاری اجرایی با آن وجود ندارد.

<h2 dir="rtl" align="right">برنامه‌های آینده</h2>

مسیر توسعه بر گسترش مدل‌ها، ساده‌ترکردن تحلیل و حفظ دقت آماری متمرکز است:

- **انتقال تدریجی مجموعهٔ ۲۵ توزیع قدیمی:** بررسی و انتقال ۲۰ توزیع پیوسته و ۵ توزیع گسسته، همراه با تست‌های عددی، مستندات و دامنهٔ پشتیبانی مشخص.
- **برازش و مقایسهٔ چندمدلی:** ارائهٔ نامزدهای رتبه‌بندی‌شده با پارامترها، معیارهای مقایسه و وضعیت کفایت؛ با امکان اعلام اینکه هیچ گزینه‌ای مناسب نیست.
- **گسترش ارزیابی آماری:** توسعهٔ سنجش برازش برای داده‌های سانسور چپ و فاصله‌ای و شرایط داده‌ای بیشتر.
- **پردازش کارآمدتر داده‌های بزرگ:** ارزیابی و بهینه‌سازی زمان اجرا و حافظه با آزمایش‌های قابل‌بازتولید، همراه با توسعهٔ پردازش مرحله‌ای.
- **آموزش‌های کاربردی بیشتر:** vignetteهایی از شناخت مسئله و داده تا تفسیر نتیجه؛ سپس نمونه‌های ویژگی‌های توزیعی برای تشخیص ناهنجاری، پایش drift و یادگیری ماشین.

این موارد جهت توسعه‌اند، نه قابلیت فعلی یا تعهد به تاریخ انتشار. امکانات منتشرشده در [راهنمای قابلیت‌ها](https://github.com/alisadeghiaghili/veridist/blob/main/docs/capability-guide.fa.md) و تغییرات تحویل‌شده در [تاریخچهٔ تغییرات](https://github.com/alisadeghiaghili/veridist/blob/main/python/CHANGELOG.md) ثبت می‌شوند.

<h2 dir="rtl" align="right">راهنما و مشارکت</h2>

| هدف | مسیر |
| --- | --- |
| راهنمای مستقل بسته | [README بسته](https://github.com/alisadeghiaghili/veridist/blob/main/python/README.fa.md) |
| یادگیری مثال سانسورشدگی | [آموزش نمایی](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/source/exponential-right-censoring.md) |
| بررسی ورودی و خروجی | [مرجع API](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/source/api.fa.md) |
| ارتقا از نسخهٔ ۱٫۰ | [راهنمای مهاجرت](https://github.com/alisadeghiaghili/veridist/blob/main/python/docs/migration-2.0.md) |
| گزارش مشکل قابل‌بازتولید | [GitHub Issues](https://github.com/alisadeghiaghili/veridist/issues) |
| مشارکت | [راهنمای مشارکت](https://github.com/alisadeghiaghili/veridist/blob/main/CONTRIBUTING.md) |
| گزارش آسیب‌پذیری | [سیاست امنیت](https://github.com/alisadeghiaghili/veridist/blob/main/SECURITY.md) |
| پیگیری نسخه‌ها | [تاریخچهٔ تغییرات](https://github.com/alisadeghiaghili/veridist/blob/main/python/CHANGELOG.md) |

<h2 dir="rtl" align="right">استناد به <bdi dir="ltr">Veridist</bdi></h2>

به همان نسخه‌ای استناد کنید که نتیجه با آن تولید شده است. [راهنمای استناد](https://github.com/alisadeghiaghili/veridist/blob/main/docs/citing-veridist.md) قالب‌های IEEE، APA 7، Chicago، MLA 9، Harvard، Vancouver، BibTeX، RIS، EndNote XML و CSL-JSON را ارائه می‌کند. [CITATION.cff](https://github.com/alisadeghiaghili/veridist/blob/main/CITATION.cff) مرجع ماشین‌خوان است. هر نسخه در Zenodo بایگانی می‌شود. شناسهٔ <bdi dir="ltr">DOI</bdi> به‌صورت [10.5281/zenodo.23269843](https://doi.org/10.5281/zenodo.23269843) همیشه به آخرین نسخه می‌رسد و <bdi dir="ltr">Veridist 2.2.1</bdi> شناسهٔ <bdi dir="ltr">DOI</bdi> خودش را دارد: [10.5281/zenodo.23638718](https://doi.org/10.5281/zenodo.23638718).

<h2 dir="rtl" align="right">نویسنده و پروفایل‌های پژوهشی</h2>

<p dir="rtl" align="right"><bdi dir="ltr">Veridist</bdi> را <a href="https://zil.ink/thedatascientist">سید علی صادقی عقیلی</a> نگهداری می‌کند.</p>

[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=BDD_JUIAAAAJ&hl=en&authuser=1)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Seyed-Ali-Sadeghi-Aghili)
[![PeerJ](https://img.shields.io/badge/PeerJ-00A4A6?logo=peerj&logoColor=white)](https://peerj.com/AliSadeghiAghili/)
[![ORCID](https://img.shields.io/badge/ORCID-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-5938-3291)

<h2 dir="rtl" align="right">یادداشت اصطلاحات</h2>

در نخستین کاربرد هر اصطلاح، اندیس بالانویس به تعریف آن و معادل انگلیسی ارجاع می‌دهد.

<p id="fn-right-censoring" dir="rtl" align="right"><strong>۱.</strong> <bdi dir="ltr">Right Censoring</bdi> — مشاهده‌ای که در آن زمان وقوع رویداد تا پایان بازهٔ مشاهده دیده نشده است. <a href="#fnref-right-censoring">↩</a></p>
<p id="fn-likelihood" dir="rtl" align="right"><strong>۲.</strong> <bdi dir="ltr">Likelihood</bdi> — معیاری برای سنجش سازگاری یک مدل و پارامترهایش با مشاهدات ثبت‌شده. <a href="#fnref-likelihood">↩</a></p>
<p id="fn-distribution-fitting" dir="rtl" align="right"><strong>۳.</strong> <bdi dir="ltr">Distribution Fitting</bdi> — انتخاب یک یا چند توزیع نامزد، برآورد پارامترهای آن‌ها و سنجش سازگاری‌شان با داده. <a href="#fnref-distribution-fitting">↩</a></p>
<p id="fn-anomaly-detection" dir="rtl" align="right"><strong>۴.</strong> <bdi dir="ltr">Anomaly Detection</bdi> — شناسایی مشاهده‌هایی که با الگوی مرجع داده سازگاری کمی دارند. <a href="#fnref-anomaly-detection">↩</a></p>
<p id="fn-distribution-drift" dir="rtl" align="right"><strong>۵.</strong> <bdi dir="ltr">Distribution Drift</bdi> — تغییر معنادار در توزیع دادهٔ جدید نسبت به توزیع مرجع یا دادهٔ گذشته. <a href="#fnref-distribution-drift">↩</a></p>

<h2 dir="rtl" align="right">مجوز</h2>

<p dir="rtl" align="right"><bdi dir="ltr">Veridist</bdi> تحت <strong><bdi dir="ltr">Business Source License 1.1 — BUSL-1.1</bdi></strong> عرضه می‌شود. کد منبع در دسترس است، اما این نرم‌افزار متن‌باز نیست. <a href="https://github.com/alisadeghiaghili/veridist/blob/main/LICENSE"><bdi dir="ltr">LICENSE</bdi></a> استفادهٔ عملیاتی را فقط برای مقاصد غیرتجاری مجاز می‌کند: استفادهٔ شخصی، پژوهش و تدریس دانشگاهی، و استفادهٔ سازمان‌های غیرانتفاعی در فعالیت‌های غیرتجاری خودشان. هر استفادهٔ عملیاتی دیگر، از جمله استفاده توسط یا به نمایندگی از یک نهاد انتفاعی و استفادهٔ داخلی کسب‌وکار، به مجوز تجاری از دارندهٔ مجوز (<bdi dir="ltr">alisadeghiaghili@gmail.com</bdi>) نیاز دارد. در تاریخ تغییر مجوز، <bdi dir="ltr">2030-09-05</bdi>، یا در چهارمین سالگرد نخستین انتشار عمومی یک نسخه اگر زودتر فرا برسد، مجوز به <bdi dir="ltr">Apache License, Version 2.0</bdi> تغییر می‌کند. بج <bdi dir="ltr">BUSL-1.1</bdi> به معنای آن نیست که عرضهٔ فعلی هم‌اکنون تحت <bdi dir="ltr">Apache-2.0</bdi> مجوز دارد.</p>

</div>
