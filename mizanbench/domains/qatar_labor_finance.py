"""Qatar Labor Law No. 14 of 2004 (Article 54) & Qatar / QFC Commercial Tax Finance.

Deterministic, zero-float (fractions.Fraction) Arabic procedural verifier covering 5 statutory regimes:
  0. Qatar Labor Law No. 14 Art. 54 EOSB: < 1 year continuous service -> strictly 0 QAR vs. >= 1 year
     -> flat 3 weeks (21 days) of basic wage per year across all years (no 30-day tier jump after 5 yrs),
     excluding housing/transport allowances (daily_basic = basic_monthly / 30).
  1. Contractual vs. Statutory Floor trap (Art. 4 & Art. 54): contract specifying 2 weeks (14 days)/yr is
     void below the 3-week (21-day) statutory minimum -> override to 21 days/yr; contract specifying 4 weeks
     (28 days)/yr exceeds the statutory minimum -> apply contractual 28 days/yr, with exact pro-rata months.
  2. Qatar Income Tax Law No. 24 of 2018 (10% Corporate Tax on Non-GCC Foreign-Owned Profit Share):
     Qatari and resident GCC national shares exempt (0%), non-GCC foreign partner share taxed at 10%,
     with non-deductible fine distractor.
  3. Qatar Financial Centre (QFC) 10% Corporate Tax on locally-sourced profits only (foreign-sourced
     profits exempt at 0%), with proportional shared-overhead allocation by revenue share.
  4. Multi-step QAR commercial procurement: 5% Withholding Tax (Art. 9(2) of Law No. 24 of 2018) on
     gross non-resident service fees + exempt imported equipment supply + performance retention & release.
"""

from __future__ import annotations

import random
from fractions import Fraction

from mizanbench.domains._common import (
    QATAR_CITIES,
    QATAR_EMPLOYEES,
    Episode,
    fmt_ar_duration,
    fmt_ar_months,
    fmt_ar_weeks,
    fmt_num,
    fmt_rational,
    seed_band,
)

DOMAIN_NAME = "qatar_labor_finance"


def generate_qatar_labor_finance(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic, zero-float Qatar Labor Law / QFC / WHT episode."""
    ar_dig = rng.random() < 0.45

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band(seed)
    variant = seed % 5
    name, is_female = rng.choice(QATAR_EMPLOYEES)
    city = rng.choice(QATAR_CITIES)
    worked = "عملت الموظفة الوافدة" if is_female else "عمل الموظف الوافد"
    emp_noun = "الموظفة الوافدة" if is_female else "الموظف الوافد"
    service_ended = "انتهت خدمتها" if is_female else "انتهت خدمته"

    if variant == 0:
        # Qatar Law No. 14 Art. 54: < 1 yr -> 0 QAR vs >= 1 yr -> flat 3 weeks (21 days)/yr (even > 5 yrs!)
        under_one_year = ((seed // 5) % 2) == 0
        basic = (3 * rng.randint(18, 75) + band) * 300  # divisible by 300, band-disjoint
        housing = rng.randint(25, 75) * 100
        transport = rng.randint(10, 30) * 100

        if under_one_year:
            months = rng.randint(5, 11)
            ans = Fraction(0)
            dur_txt = f"{fmt_ar_months(months, ar_dig)} متصلة"
            meta = {
                "variant": variant,
                "regime": "qatar_eosb_under_one_year",
                "months": months,
                "arabic_digits": ar_dig,
            }
        else:
            # Deliberately >= 6 years so models that wrongly apply UAE/Saudi 30-day tier after 5 yrs are caught!
            years = rng.randint(6, 14)
            months = rng.choice((0, 2, 3, 4, 6, 8, 9, 10))
            total_years = Fraction(years) + Fraction(months, 12)
            ans = Fraction(21) * Fraction(basic, 30) * total_years
            dur_txt = fmt_ar_duration(years, months, ar_dig)
            meta = {
                "variant": variant,
                "regime": "qatar_eosb_flat_3_weeks",
                "years": years,
                "months": months,
                "is_fraction": ans.denominator != 1,
                "arabic_digits": ar_dig,
            }

        ans_str = fmt_rational(ans)
        prompt = (
            f"وفق المادة ٥٤ من قانون العمل القطري رقم ١٤ لسنة ٢٠٠٤: "
            f"يستحق العامل مكافأة نهاية خدمة إذا أتم سنة واحدة فأكثر من الخدمة المستمرة (وتكون صفراً إذا قلت مدة الخدمة عن سنة كاملة)، "
            f"بالحد الأدنى النظامي البالغ أجر ثلاثة أسابيع ({fn(21)} يوماً) من الأجر الأساسي الأخير عن كل سنة خدمة "
            f"(بمعدل ثابت لجميع سنوات الخدمة مع حساب كسر السنة بالتناسب: عدد الأشهر ÷ ١٢، والأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠، "
            f"مع استبعاد بدل السكن وبدل المواصلات). "
            f"{worked} {name} في شركة في {city} لمدة {dur_txt} بعقد يطبق الحد الأدنى النظامي، "
            f"بأجر أساسي شهري قدره {fn(basic)} ريالاً قطرياً، وبدل سكن {fn(housing)} ريالاً، وبدل مواصلات {fn(transport)} ريالاً. "
            f"احسب قيمة مكافأة نهاية الخدمة الدقيقة بالريال القطري (كعدد صحيح دقيق أو كسر مبسط `p/q`). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 1:
        # Contractual vs. Statutory Floor trap (Art. 4 & Art. 54): 2 weeks (invalid -> 21d) vs 4 weeks (valid -> 28d)
        below_floor = ((seed // 5) % 2) == 0
        basic = (3 * rng.randint(20, 75) + band) * 300
        housing = rng.randint(30, 80) * 100
        transport = rng.randint(10, 25) * 100
        years = rng.randint(3, 12)
        months = rng.choice((0, 2, 3, 4, 6, 8, 9))
        total_years = Fraction(years) + Fraction(months, 12)

        if below_floor:
            contract_weeks = 2
            contract_days = 14
            effective_days = 21  # Statutory minimum floor overrides invalid contractual term
        else:
            contract_weeks = 4
            contract_days = 28
            effective_days = 28  # Valid contractual rate above statutory minimum applies

        ans = Fraction(effective_days) * Fraction(basic, 30) * total_years
        ans_str = fmt_rational(ans)
        dur_txt = fmt_ar_duration(years, months, ar_dig)
        meta = {
            "variant": variant,
            "regime": "qatar_contract_vs_statutory_floor",
            "contract_weeks": contract_weeks,
            "effective_days_per_year": effective_days,
            "statutory_override": below_floor,
            "is_fraction": ans.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادتين ٤ و٥٤ من قانون العمل القطري رقم ١٤ لسنة ٢٠٠٤: "
            f"الحد الأدنى النظامي لمكافأة نهاية الخدمة هو أجر ٣ أسابيع ({fn(21)} يوماً) من الأجر الأساسي عن كل سنة خدمة "
            f"(الأجر الأساسي اليومي = الأجر الأساسي الشهري ÷ ٣٠، مع استبعاد البدلات وحساب كسر السنة بالتناسب: عدد الأشهر ÷ ١٢)؛ "
            f"ويقع باطلاً أي شرط تعاقدي يقل عن الحد الأدنى النظامي ليُطبّق الحد الأدنى النظامي ({fn(21)} يوماً)، "
            f"بينما يُعتمد الشرط التعاقدي إذا كان أكثر فائدة للعامل. "
            f"ينص عقد عمل {emp_noun} {name} في شركة بمدينة {city} على مكافأة نهاية خدمة بواقع أجر {fmt_ar_weeks(contract_weeks, ar_dig)} ({fn(contract_days)} يوماً) "
            f"من الأجر الأساسي عن كل سنة خدمة. {service_ended} بعد {dur_txt}، بأجر أساسي شهري {fn(basic)} ريالاً قطرياً، "
            f"وبدل سكن {fn(housing)} ريالاً، وبدل مواصلات {fn(transport)} ريالاً. "
            f"احسب قيمة مكافأة نهاية الخدمة الواجبة قانوناً بدقة بالريال القطري (كعدد صحيح دقيق أو كسر مبسط `p/q`). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 2:
        # Qatar Income Tax Law No. 24 of 2018: 10% tax on non-GCC foreign share (Qatari + GCC resident shares exempt)
        q_pct = rng.choice((30, 35, 40, 45, 51))
        gcc_pct = rng.choice((10, 15, 20))
        for_pct = 100 - q_pct - gcc_pct
        assert for_pct > 0

        taxable_target = (3 * rng.randint(300, 1500) + band) * 1000  # band-disjoint, multiple of 1,000
        opex = rng.randint(300, 900) * 3000  # multiple of 3,000 -> rev % 3000 == band * 1000
        fine = rng.randint(15, 85) * 1000  # non-deductible penalty distractor
        rev = taxable_target + opex

        net_taxable = Fraction(rev - opex)
        foreign_share = net_taxable * Fraction(for_pct, 100)
        tax = Fraction(10, 100) * foreign_share
        assert tax.denominator == 1
        ans_str = fmt_rational(tax)
        meta = {
            "variant": variant,
            "regime": "qatar_10pct_foreign_share_tax",
            "qatari_pct": q_pct,
            "gcc_pct": gcc_pct,
            "foreign_pct": for_pct,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق قانون ضريبة الدخل القطري رقم ٢٤ لسنة ٢٠١٨: "
            f"تُعفى حصة الأرباح العائدة للشركاء القطريين ومواطني دول مجلس التعاون الخليجي المقيمين في قطر من ضريبة الدخل (٠٪)، "
            f"بينما تخضع حصة الشريك الأجنبي (غير الخليجي) لضريبة دخل بنسبة ١٠٪ من صافي الربح الخاضع للضريبة "
            f"(ولا تُخصم الغرامات الإدارية والجزائية من الوعاء الضريبي). "
            f"تعمل شركة ذات مسؤولية محدودة في {city} بملكية موزعة كالتالي: {fn(q_pct)}٪ لشريك قطري، و{fn(gcc_pct)}٪ لشريك خليجي مقيم في قطر، "
            f"و{fn(for_pct)}٪ لشريك أجنبي غير خليجي. "
            f"حققت الشركة إيرادات محلية قدرها {fn(rev)} ريالاً قطرياً، وتكبدت مصروفات تشغيلية قابلة للخصم قدرها {fn(opex)} ريالاً، "
            f"ودفعت غرامة إدارية غير قابلة للخصم قدرها {fn(fine)} ريالاً. "
            f"احسب ضريبة الدخل المستحقة بدقة بالريال القطري. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 3:
        # QFC 10% Corporate Tax on locally-sourced profits with proportional shared-overhead allocation
        w_local = rng.choice((2, 3, 4, 5))
        w_foreign = rng.choice((1, 2, 3, 4))
        unit = (3 * rng.randint(120, 420) + band) * 1000
        local_rev = w_local * unit
        foreign_rev = w_foreign * unit
        # Explicitly stamp band onto local_direct so prompt disjointness holds even if w_local == 3
        local_direct = (3 * rng.randint(30, 75) + band) * 1000
        foreign_direct = rng.randint(8, 28) * 10_000

        clean_div = ((seed // 5) % 3) != 2
        if clean_div:
            shared_overhead = rng.randint(10, 32) * (w_local + w_foreign) * 1000
        else:
            # Ensure non-divisible overhead when denominator has factor 3 or 7 to exercise exact Fraction
            shared_overhead = rng.randint(18, 45) * 10_000

        rev_ratio = Fraction(local_rev, local_rev + foreign_rev)
        local_overhead = Fraction(shared_overhead) * rev_ratio
        local_taxable = Fraction(local_rev) - Fraction(local_direct) - local_overhead
        assert local_taxable > 0
        qfc_tax = Fraction(10, 100) * local_taxable
        ans_str = fmt_rational(qfc_tax)
        meta = {
            "variant": variant,
            "regime": "qfc_local_source_tax",
            "local_rev": local_rev,
            "foreign_rev": foreign_rev,
            "is_fraction": qfc_tax.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق اللوائح الضريبية لمركز قطر للمال (QFC): تخضع الشركة المرخصة في المركز لضريبة شركات بنسبة ١٠٪ "
            f"على صافي الأرباح الخاضعة للضريبة ذات المصدر المحلي في قطر فقط، بينما تُعفى الأرباح ذات المصدر الأجنبي (٠٪)، "
            f"وتُوزّع المصروفات الإدارية المشتركة بين النشاطين بنسبة الإيرادات المحلية إلى إجمالي الإيرادات. "
            f"حققت شركة مرخصة في مركز قطر للمال بالدوحة إيرادات محلية قدرها {fn(local_rev)} ريالاً قطرياً "
            f"(تكاليفها المباشرة {fn(local_direct)} ريالاً)، وإيرادات أجنبية المصدر قدرها {fn(foreign_rev)} ريالاً "
            f"(تكاليفها المباشرة {fn(foreign_direct)} ريالاً)، كما تكبدت مصروفات إدارية مشتركة قدرها {fn(shared_overhead)} ريالاً. "
            f"احسب ضريبة الشركات المستحقة لمركز قطر للمال بدقة بالريال القطري (كعدد صحيح دقيق أو كسر مبسط `p/q` دون تقريب عشري). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    else:
        # Multi-step QAR procurement: 5% WHT on non-resident services + exempt hardware + retention & release
        svc_gross = (3 * rng.randint(140, 620) + band) * 1000  # band-disjoint, multiple of 1,000
        goods_gross = rng.randint(90, 450) * 1000
        ret_pct = rng.choice((5, 10, 15))
        after_release = ((seed // 5) % 2) == 1

        total_contract = Fraction(svc_gross + goods_gross)
        wht = Fraction(5, 100) * Fraction(svc_gross)  # 5% WHT strictly on gross service fee ONLY
        retention = Fraction(ret_pct, 100) * total_contract

        if not after_release:
            ans = total_contract - wht - retention
            assert ans.denominator == 1
            ans_str = fmt_rational(ans)
            meta = {
                "variant": variant,
                "regime": "qatar_wht_initial_settlement",
                "ret_pct": ret_pct,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق المادة ٩(٢) من قانون ضريبة الدخل القطري رقم ٢٤ لسنة ٢٠١٨: "
                f"تُفرض ضريبة استقطاع بنسبة ٥٪ على كامل المبلغ الإجمالي المدفوع لجهة غير مقيمة (دون منشأة دائمة في قطر) "
                f"مقابل خدمات تقنية واستشارية مستفاد منها في قطر (تُحسب الضريبة على إجمالي قيمة الخدمات قبل أي استقطاعات تعاقدية)، "
                f"بينما لا تخضع قيمة توريد المعدات المادية المستوردة لضريبة الاستقطاع. "
                f"أبرمت شركة في {city} عقداً مع شركة أجنبية غير مقيمة يشمل خدمات استشارية وتقنية بقيمة {fn(svc_gross)} ريالاً قطرياً، "
                f"وتوريد معدات مادية مستوردة بقيمة {fn(goods_gross)} ريالاً قطرياً. "
                f"ينص العقد على احتجاز ضمان حسن تنفيذ بنسبة {fn(ret_pct)}٪ من إجمالي قيمة العقد (الخدمات + المعدات) عند السداد الأولي، "
                f"إضافة إلى استقطاع ضريبة الاستقطاع النظامية (٥٪) على الخدمات وتوريدها للهيئة العامة للضرائب. "
                f"احسب صافي المبلغ النقدي الدقيق المحوّل للشركة الأجنبية عند السداد الأولي بالريال القطري. "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )
        else:
            release_pct = rng.choice((50, 60, 80, 100))
            released = Fraction(release_pct, 100) * retention
            ans = total_contract - wht - retention + released
            assert ans.denominator == 1
            ans_str = fmt_rational(ans)
            meta = {
                "variant": variant,
                "regime": "qatar_wht_after_retention_release",
                "ret_pct": ret_pct,
                "release_pct": release_pct,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق المادة ٩(٢) من قانون ضريبة الدخل القطري رقم ٢٤ لسنة ٢٠١٨: "
                f"تُفرض ضريبة استقطاع بنسبة ٥٪ مرة واحدة على كامل القيمة الإجمالية للخدمات التقنية والاستشارية المقدمة من جهة غير مقيمة "
                f"(قبل احتجاز ضمان حسن التنفيذ)، بينما لا تخضع قيمة توريد المعدات المادية المستوردة لضريبة الاستقطاع. "
                f"نفّذت شركة أجنبية غير مقيمة عقداً لصالح شركة في {city} يشمل خدمات استشارية بقيمة {fn(svc_gross)} ريالاً قطرياً، "
                f"وتوريد معدات مادية مستوردة بقيمة {fn(goods_gross)} ريالاً قطرياً. "
                f"احتجزت الشركة القطرية ضمان حسن تنفيذ بنسبة {fn(ret_pct)}٪ من إجمالي قيمة العقد واستقطعت ضريبة الاستقطاع النظامية (٥٪) "
                f"على قيمة الخدمات فقط عند السداد الأولي؛ وبعد انتهاء فترة الضمان أفرجت عن {fn(release_pct)}٪ من مبلغ الضمان المحتجز لصالح المورد. "
                f"احسب إجمالي صافي المبالغ النقدية التراكمية التي استلمتها الشركة الأجنبية (السداد الأولي + المبلغ المفرج عنه من الضمان) بالريال القطري. "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )

    return Episode(
        id=f"QL_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=ans_str,
        verifier_type="exact",
        meta=meta,
    )
