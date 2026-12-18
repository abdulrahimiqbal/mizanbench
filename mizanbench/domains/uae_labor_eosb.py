"""UAE Labor Law End-of-Service Gratuity (Federal Decree-Law No. 33 of 2021, Article 51).

Deterministic, zero-float (fractions.Fraction) Arabic procedural verifier covering 5 statutory regimes:
  0. Less than 1 full year of continuous service -> strictly 0 AED (both direct < 12 months and
     calendar > 1 year reduced below 365 days by Art. 51(4) unpaid leave exclusion).
  1. 1 to 5 years of continuous service with exact pro-rata months (21 days of basic wage per year,
     daily basic wage = basic_monthly / 30, excluding housing/transport allowances, and full payout upon
     voluntary resignation with no penalty under Decree-Law No. 33 of 2021).
  2. Over 5 years with exact pro-rata months (21 days/yr for first 5 years + 30 days/yr thereafter),
     requiring extraction of basic wage from total monthly package minus allowances.
  3. Day-level unpaid leave exclusion (Art. 51(4), 365-day year convention explicitly stated), including
     cases where unpaid leave pushes net service below the 5-year threshold.
  4. High-tenure strict 2-year basic-wage statutory cap (Art. 51(5): max 24 * basic_monthly), mixing both
     capped (> 25.5 years) and uncapped (20 .. 25 years) tenures with allowance distractors.
"""

from __future__ import annotations

import random
from fractions import Fraction

from mizanbench.domains._common import (
    UAE_EMIRATES,
    UAE_EMPLOYEES,
    Episode,
    fmt_ar_days,
    fmt_ar_duration,
    fmt_ar_months,
    fmt_ar_years,
    fmt_num,
    fmt_rational,
    seed_band,
)

DOMAIN_NAME = "uae_labor_eosb"


def generate_uae_labor_eosb(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic, zero-float UAE Labor Law Art. 51 EOSB episode."""
    ar_dig = rng.random() < 0.45

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band(seed)
    variant = seed % 5
    name, is_female = rng.choice(UAE_EMPLOYEES)
    emirate = rng.choice(UAE_EMIRATES)
    worked = "عملت الموظفة الوافدة" if is_female else "عمل الموظف الوافد"
    resigned = "قدّمت الموظفة الوافدة" if is_female else "قدّم الموظف الوافد"
    resign_noun = "استقالتها" if is_female else "استقالته"
    wage_pron = "أجرها" if is_female else "أجره"
    sal_pron = "راتبها" if is_female else "راتبه"
    took_leave = "وحصلت" if is_female else "وحصل"
    emp_noun = "الموظفة الوافدة" if is_female else "الموظف الوافد"

    if variant == 0:
        # < 1 full year continuous service -> strictly 0 AED
        unpaid_trap = ((seed // 5) % 2) == 1
        basic = (3 * rng.randint(18, 70) + band) * 300  # divisible by 300, band-disjoint
        housing = rng.randint(20, 65) * 100
        transport = rng.randint(8, 25) * 100
        ans = Fraction(0)
        ans_str = fmt_rational(ans)

        if not unpaid_trap:
            months = rng.randint(6, 11)
            meta = {
                "variant": variant,
                "regime": "under_one_year_direct",
                "months": months,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق المادة ٥١ من المرسوم بقانون اتحادي رقم ٣٣ لسنة ٢٠٢١ بشأن تنظيم علاقات العمل في دولة الإمارات: "
                f"يستحق العامل الأجنبي بدوام كامل في القطاع الخاص مكافأة نهاية الخدمة عند إتمامه سنة واحدة فأكثر من الخدمة المستمرة "
                f"(ولا يستحق أي مكافأة إذا قلت مدة خدمته المستمرة عن سنة كاملة)، وتُحسب المكافأة على الأجر الأساسي الأخير فقط "
                f"(الأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠، دون البدلات). "
                f"{worked} {name} في شركة في {emirate} بدوام كامل لمدة {fmt_ar_months(months, ar_dig)} متصلة بأجر أساسي شهري قدره {fn(basic)} درهماً، "
                f"إضافة إلى بدل سكن شهري قدره {fn(housing)} درهماً وبدل مواصلات {fn(transport)} درهماً. "
                f"احسب قيمة مكافأة نهاية الخدمة المستحقة بدقة بالدرهم الإماراتي. "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )
        else:
            extra_days = rng.randint(11, 55)
            cal_days = 365 + extra_days
            unpaid_days = rng.randint(extra_days + 10, extra_days + 55)
            net_days = cal_days - unpaid_days
            assert net_days < 365
            meta = {
                "variant": variant,
                "regime": "under_one_year_via_unpaid_leave",
                "calendar_days": cal_days,
                "unpaid_days": unpaid_days,
                "net_days": net_days,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق المادة ٥١ من المرسوم بقانون اتحادي رقم ٣٣ لسنة ٢٠٢١ بشأن تنظيم علاقات العمل في دولة الإمارات: "
                f"يُشترط لاستحقاق مكافأة نهاية الخدمة إتمام سنة كاملة على الأقل ({fn(365)} يوماً) من الخدمة الفعلية المستمرة، "
                f"وتُستبعد أيام الإجازة بدون أجر من حساب مدة الخدمة الفعلية وفق الفقرة (٤) من المادة ٥١، "
                f"كما يُحسب الأجر الأساسي اليومي بقسمة الأجر الأساسي الشهري على ٣٠ (دون البدلات). "
                f"بلغت المدة التقويمية لعمل {emp_noun} {name} في شركة في {emirate} سنة واحدة و{fmt_ar_days(extra_days, ar_dig)} ({fn(cal_days)} يوماً)، "
                f"تخللتها إجازة بدون أجر مدتها {fmt_ar_days(unpaid_days, ar_dig)}. "
                f"إذا كان {wage_pron} الأساسي الشهري {fn(basic)} درهماً وبدل السكن {fn(housing)} درهماً وبدل المواصلات {fn(transport)} درهماً، "
                f"فاحسب قيمة مكافأة نهاية الخدمة المستحقة بدقة بالدرهم الإماراتي. "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )

    elif variant == 1:
        # 1 to 5 years pro-rata months + voluntary resignation (100% under Decree-Law 33) + allowance distractors
        basic = (3 * rng.randint(18, 75) + band) * 300
        housing = rng.randint(25, 75) * 100
        transport = rng.randint(8, 25) * 100
        years = rng.randint(1, 4)
        exact_frac_months = ((seed // 5) % 3) == 2
        if exact_frac_months:
            months = rng.choice((1, 5, 7, 11))
        else:
            months = rng.choice((2, 4, 6, 8, 10))
        total_years = Fraction(years) + Fraction(months, 12)
        gratuity = Fraction(21) * Fraction(basic, 30) * total_years
        ans_str = fmt_rational(gratuity)
        dur_txt = fmt_ar_duration(years, months, ar_dig)
        meta = {
            "variant": variant,
            "regime": "one_to_five_years_resignation",
            "years": years,
            "months": months,
            "is_fraction": gratuity.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادة ٥١ من المرسوم بقانون اتحادي رقم ٣٣ لسنة ٢٠٢١ بشأن تنظيم علاقات العمل في دولة الإمارات: "
            f"يستحق العامل بدوام كامل عند إتمام سنة إلى ٥ سنوات من الخدمة المستمرة مكافأة نهاية خدمة بواقع أجر {fn(21)} يوماً من الأجر الأساسي "
            f"عن كل سنة خدمة (ويُحسب كسر السنة بالتناسب: عدد الأشهر ÷ ١٢، والأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠، مع استبعاد جميع البدلات)، "
            f"ولا يفرض القانون الحالي أي خصم على المكافأة بسبب الاستقالة الطوعية بعد إتمام سنة خدمة. "
            f"{resigned} {name} {resign_noun} الطوعية في شركة في {emirate} بعد خدمة متصلة مدتها {dur_txt}، "
            f"بأجر أساسي شهري قدره {fn(basic)} درهماً، وبدل سكن شهري {fn(housing)} درهماً، وبدل مواصلات {fn(transport)} درهماً. "
            f"احسب قيمة مكافأة نهاية الخدمة المستحقة بدقة بالدرهم الإماراتي (كعدد صحيح دقيق أو كسر مبسط `p/q` دون تقريب). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 2:
        # Over 5 years (6..17 yrs + months) + reverse-extract basic wage from total monthly package
        basic = (3 * rng.randint(20, 80) + band) * 300
        housing = rng.randint(30, 85) * 100
        transport = rng.randint(10, 30) * 100
        other_allow = rng.randint(5, 20) * 100
        total_salary = basic + housing + transport + other_allow
        years = rng.randint(6, 17)
        months = rng.choice((2, 3, 4, 6, 8, 9, 10))
        total_years = Fraction(years) + Fraction(months, 12)
        days_earned = Fraction(5 * 21) + (total_years - Fraction(5)) * Fraction(30)
        gratuity = days_earned * Fraction(basic, 30)
        assert gratuity < Fraction(24 * basic)
        ans_str = fmt_rational(gratuity)
        dur_txt = fmt_ar_duration(years, months, ar_dig)
        meta = {
            "variant": variant,
            "regime": "over_five_years_package_extract",
            "years": years,
            "months": months,
            "basic_wage": basic,
            "is_fraction": gratuity.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادة ٥١ من المرسوم بقانون اتحادي رقم ٣٣ لسنة ٢٠٢١ في دولة الإمارات: "
            f"تُحسب مكافأة نهاية الخدمة على الأجر الأساسي الأخير فقط (دون أي بدلات، وبمعدل الأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠) "
            f"بواقع أجر {fn(21)} يوماً عن كل سنة من السنوات الخمس الأولى، وأجر {fn(30)} يوماً عن كل سنة تليها "
            f"(مع حساب كسر السنة بالتناسب: عدد الأشهر ÷ ١٢، وبحد أقصى أجر سنتين من الأجر الأساسي). "
            f"انتهت خدمة {emp_noun} {name} في شركة في {emirate} بعد {dur_txt} من الخدمة المستمرة، "
            f"وكان {sal_pron} الشهري الإجمالي {fn(total_salary)} درهماً، يتضمن بدل سكن قدره {fn(housing)} درهماً، "
            f"وبدل مواصلات {fn(transport)} درهماً، وبدل هاتف واتصالات {fn(other_allow)} درهماً (والباقي هو الأجر الأساسي الشهري). "
            f"احسب قيمة مكافأة نهاية الخدمة الدقيقة بالدرهم الإماراتي (كعدد صحيح دقيق أو كسر مبسط `p/q` دون تقريب). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 3:
        # Day-level unpaid leave exclusion (Art. 51(4), 365-day year), including crossing the 5-year tier boundary
        basic = (3 * rng.randint(20, 70) + band) * 300
        housing = rng.randint(25, 70) * 100
        cross_five = ((seed // 5) % 2) == 0
        clean_73 = ((seed // 5) % 3) != 2

        if cross_five:
            gross_years = 5
            gross_extra = rng.randint(12, 42)
            unpaid_days = rng.randint(gross_extra + 18, gross_extra + 85)
            gross_days = gross_years * 365 + gross_extra
            net_days = gross_days - unpaid_days
            if clean_73:
                rem = net_days % 73
                if rem != 0:
                    unpaid_days += rem
                    net_days = gross_days - unpaid_days
            elif net_days % 73 == 0:
                unpaid_days += 1
                net_days = gross_days - unpaid_days
            assert 365 < net_days < 5 * 365
        else:
            gross_years = rng.randint(7, 15)
            gross_extra = rng.randint(45, 240)
            unpaid_days = rng.randint(18, 92)
            gross_days = gross_years * 365 + gross_extra
            net_days = gross_days - unpaid_days
            if clean_73:
                rem = net_days % 73
                if rem != 0:
                    gross_extra += 73 - rem
                    gross_days = gross_years * 365 + gross_extra
                    net_days = gross_days - unpaid_days
            elif net_days % 73 == 0:
                unpaid_days += 1
                net_days = gross_days - unpaid_days
            assert net_days > 5 * 365

        net_years = Fraction(net_days, 365)
        first5 = min(net_years, Fraction(5))
        after5 = max(net_years - Fraction(5), Fraction(0))
        days_earned = first5 * Fraction(21) + after5 * Fraction(30)
        gratuity = min(days_earned * Fraction(basic, 30), Fraction(24 * basic))
        ans_str = fmt_rational(gratuity)
        meta = {
            "variant": variant,
            "regime": "unpaid_leave_days_365",
            "crossed_below_five_years": cross_five,
            "net_days": net_days,
            "is_fraction": gratuity.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادة ٥١ من المرسوم بقانون اتحادي رقم ٣٣ لسنة ٢٠٢١ في دولة الإمارات: "
            f"تُستبعد أيام الإجازة بدون أجر من مدة الخدمة الفعلية (المادة ٥١/٤)، وتُحسب المكافأة على الأجر الأساسي الأخير فقط "
            f"(الأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠، والسنة = {fn(365)} يوماً) بواقع {fn(21)} يوماً عن كل سنة من السنوات الخمس الأولى "
            f"و{fn(30)} يوماً عن كل سنة تزيد على خمس سنوات، مع احتساب كسور السنة بالتناسب الدقيق (صافي أيام الخدمة ÷ ٣٦٥). "
            f"{worked} {name} في شركة في {emirate} مدة إجمالية قدرها {fmt_ar_years(gross_years, ar_dig)} و{fmt_ar_days(gross_extra, ar_dig)} "
            f"(إجمالي {fn(gross_days)} يوماً تقويمياً)، {took_leave} خلالها على {fmt_ar_days(unpaid_days, ar_dig)} إجازة بدون أجر. "
            f"إذا كان {wage_pron} الأساسي الشهري {fn(basic)} درهماً وبدل السكن الشهري {fn(housing)} درهماً، "
            f"فاحسب قيمة مكافأة نهاية الخدمة المستحقة بدقة بالدرهم (كعدد صحيح دقيق أو كسر مبسط `p/q` دون تقريب عشري). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    else:
        # High-tenure statutory 2-year basic-wage cap trap (Art. 51(5): max 24 * basic_monthly)
        basic = (3 * rng.randint(18, 65) + band) * 300
        housing = rng.randint(35, 95) * 100
        transport = rng.randint(12, 30) * 100
        capped = ((seed // 5) % 2) == 0
        if capped:
            years = rng.randint(27, 36)
            months = rng.choice((0, 3, 6, 9))
        else:
            years = rng.randint(20, 24)
            months = rng.choice((0, 3, 6, 9))

        total_years = Fraction(years) + Fraction(months, 12)
        raw = (Fraction(5 * 21) + (total_years - Fraction(5)) * Fraction(30)) * Fraction(basic, 30)
        cap = Fraction(24 * basic)
        gratuity = min(raw, cap)
        assert (raw > cap) == capped
        ans_str = fmt_rational(gratuity)
        dur_txt = fmt_ar_duration(years, months, ar_dig)
        meta = {
            "variant": variant,
            "regime": "two_year_statutory_cap",
            "cap_triggered": capped,
            "years": years,
            "months": months,
            "is_fraction": gratuity.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادة ٥١ من المرسوم بقانون اتحادي رقم ٣٣ لسنة ٢٠٢١ في دولة الإمارات: "
            f"تُحسب مكافأة نهاية الخدمة على الأجر الأساسي الأخير فقط (الأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠، دون البدلات) "
            f"بواقع {fn(21)} يوماً عن كل سنة من السنوات الخمس الأولى و{fn(30)} يوماً عن كل سنة تليها "
            f"(وكسر السنة بالتناسب: عدد الأشهر ÷ ١٢)، على ألا تتجاوز المكافأة الإجمالية في جميع الأحوال سقف أجر سنتين "
            f"من الأجر الأساسي ({fn(24)} شهراً من الأجر الأساسي وفق المادة ٥١/٥). "
            f"انتهت خدمة {emp_noun} {name} في شركة في {emirate} بعد خدمة متصلة مدتها {dur_txt}، "
            f"بأجر أساسي شهري قدره {fn(basic)} درهماً، وبدل سكن شهري {fn(housing)} درهماً، وبدل مواصلات {fn(transport)} درهماً. "
            f"احسب قيمة مكافأة نهاية الخدمة النهائية المستحقة بدقة بالدرهم الإماراتي (كعدد صحيح دقيق أو كسر مبسط `p/q`). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    return Episode(
        id=f"UL_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=ans_str,
        verifier_type="exact",
        meta=meta,
    )
