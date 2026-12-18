"""UAE Corporate Tax (Federal Decree-Law No. 47 of 2022) & 5% VAT (Federal Decree-Law No. 8 of 2017).

Deterministic, zero-float (fractions.Fraction) Arabic procedural verifier covering 5 statutory regimes:
  0. Standard Corporate Tax (0% up to AED 375,000; 9% above AED 375,000) with Art. 32 50% entertainment
     deductibility cap and Art. 33 non-deductible administrative fine trap.
  1. Small Business Relief (Art. 21, Ministerial Decision No. 73 of 2023): Revenue <= AED 3,000,000
     electing SBR -> 0 AED tax vs. Revenue > AED 3,000,000 -> standard 0%/9% regime (even if profit < 3M).
  2. Qualifying Free Zone Person (QFZP, Art. 3(2) & Art. 18, Cabinet Decision No. 116): 0% on Qualifying
     Income + 9% from the first dirham on Mainland Domestic PE Non-Qualifying Taxable Income (no 375k band).
  3. QFZP De Minimis threshold (Ministerial Decision No. 265 of 2023): cap = min(5% * Total Revenue,
     AED 5,000,000) — pass retains 0% QFZP status; breach triggers standard 0%/9% Corporate Tax on all income.
  4. UAE 5% VAT (Federal Decree-Law No. 8 of 2017): inverse VAT extraction from 5%-VAT-inclusive invoice,
     post-invoice credit-note trade discount, VAT-exclusive second line, recoverable vs. blocked input VAT.
"""

from __future__ import annotations

import random
from fractions import Fraction

from mizanbench.domains._common import (
    UAE_EMIRATES,
    UAE_FREE_ZONES,
    Episode,
    fmt_num,
    fmt_rational,
    seed_band,
)

DOMAIN_NAME = "uae_corporate_tax_vat"

CT_THRESHOLD = Fraction(375_000)
SBR_REVENUE_CAP = Fraction(3_000_000)
DE_MINIMIS_ABS_CAP = Fraction(5_000_000)


def generate_uae_corporate_tax_vat(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic, zero-float UAE Corporate Tax / 5% VAT episode."""
    ar_dig = rng.random() < 0.45

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band(seed)
    variant = seed % 5
    emirate = rng.choice(UAE_EMIRATES)

    if variant == 0:
        # Standard UAE CT: 0% <= 375k, 9% > 375k + Art. 32 (50% entertainment) + Art. 33 (non-deductible fine)
        # Revenue is always strictly > AED 3,000,000 so Small Business Relief cannot apply.
        sub = (seed // 5) % 4
        opex = rng.randint(1050, 1800) * 3000  # 3,150,000 .. 5,400,000 (multiple of 3,000)
        if sub == 0:
            # Taxable income <= 375,000 -> strictly 0 AED Corporate Tax
            taxable_target = (3 * rng.randint(65, 124) + band) * 1000  # 195,000 .. 374,000
            ent = rng.randint(12, 35) * 6000
            fine = rng.randint(15, 75) * 1000
        elif sub == 1:
            # Boundary-straddling trap: deducting 100% of ent + fine would falsely push income <= 375,000
            excess = (3 * rng.randint(6, 22) + band) * 1000  # 18,000 .. 68,000
            taxable_target = 375_000 + excess
            ent = rng.randint(14, 30) * 6000  # ent // 2 = 42,000 .. 90,000
            fine = rng.randint(25, 65) * 1000
        else:
            excess = (3 * rng.randint(45, 550) + band) * 1000
            taxable_target = 375_000 + excess
            ent = rng.randint(10, 40) * 6000
            fine = rng.randint(20, 110) * 1000

        rev = taxable_target + opex + ent // 2
        taxable = Fraction(rev) - Fraction(opex) - Fraction(ent, 2)
        assert taxable == Fraction(taxable_target)
        ct = Fraction(0) if taxable <= CT_THRESHOLD else Fraction(9, 100) * (taxable - CT_THRESHOLD)
        assert ct.denominator == 1
        ans_str = fmt_rational(ct)
        meta = {
            "variant": variant,
            "regime": "standard_ct_deductibility",
            "below_or_equal_375k": taxable <= CT_THRESHOLD,
            "taxable_income": int(taxable),
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المرسوم بقانون اتحادي رقم ٤٧ لسنة ٢٠٢٢ بشأن ضريبة الشركات والأعمال في دولة الإمارات العربية المتحدة "
            f"(تُفرض الضريبة بنسبة ٠٪ على أول {fn(375000)} درهم من الدخل الخاضع للضريبة وبنسبة ٩٪ على ما يزيد عن {fn(375000)} درهم؛ "
            f"وتُخصم نفقات الترفيه والضيافة للعملاء بنسبة ٥٠٪ فقط وفق المادة ٣٢، بينما لا تُخصم الغرامات الإدارية نهائياً وفق المادة ٣٣): "
            f"حققت شركة مسجلة في إمارة {emirate} (خاضعة للنظام القياسي لضريبة الشركات) إيرادات سنوية قدرها {fn(rev)} درهماً، "
            f"وتكبدت مصروفات تشغيلية قابلة للخصم بالكامل قدرها {fn(opex)} درهماً، "
            f"ونفقات ضيافة وترفيه للعملاء قدرها {fn(ent)} درهماً، وغرامة إدارية قدرها {fn(fine)} درهماً. "
            f"احسب قيمة ضريبة الشركات المستحقة بدقة بالدرهم الإماراتي. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 1:
        # Small Business Relief (Art. 21, Ministerial Decision No. 73 of 2023): Revenue <= 3M vs > 3M
        eligible = ((seed // 5) % 2) == 0
        fine = rng.randint(15, 70) * 1000
        if eligible:
            # Include exact AED 3,000,000 boundary case periodically while keeping opex band-disjoint
            exact_boundary = ((seed // 10) % 4) == 0
            if exact_boundary:
                rev = 3_000_000
                opex = (3 * rng.randint(380, 620) + band) * 1000
            else:
                rev = (3 * rng.randint(620, 995) + band) * 1000  # 1,860,000 .. 2,987,000
                opex = (3 * rng.randint(350, 500) + band) * 1000
                if rev - opex <= 450_000:
                    opex = ((rev - 540_000) // 3000 * 3 + band) * 1000
            assert Fraction(rev) <= SBR_REVENUE_CAP
            assert rev - opex > 375_000
            ct = Fraction(0)
        else:
            # Revenue > 3,000,000 while net profit is well below 3,000,000 (traps models comparing profit to 3M!)
            rev = (3 * rng.randint(1005, 1580) + band) * 1000  # 3,015,000 .. 4,742,000
            opex = (3 * rng.randint(650, 820) + band) * 1000  # 1,950,000 .. 2,462,000
            taxable = Fraction(rev) - Fraction(opex)
            assert Fraction(rev) > SBR_REVENUE_CAP
            assert taxable > CT_THRESHOLD
            ct = Fraction(9, 100) * (taxable - CT_THRESHOLD)
        assert ct.denominator == 1
        ans_str = fmt_rational(ct)
        meta = {
            "variant": variant,
            "regime": "small_business_relief",
            "sbr_eligible": eligible,
            "revenue": rev,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادة ٢١ من المرسوم بقانون اتحادي رقم ٤٧ لسنة ٢٠٢٢ والقرار الوزاري رقم ٧٣ لسنة ٢٠٢٣ بشأن الإعفاء للأعمال الصغيرة في الإمارات: "
            f"يجوز للشخص المقيم اختيار الإعفاء للأعمال الصغيرة لتصبح ضريبة الشركات صفراً ({fn(0)} درهم) إذا لم يتجاوز إجمالي إيراداته "
            f"{fn(3000000)} درهم (المعيار هو إجمالي الإيرادات وليس صافي الربح) مع استيفاء شرط الفترات الضريبية السابقة؛ "
            f"أما إذا تجاوزت الإيرادات {fn(3000000)} درهم فلا ينطبق الإعفاء وتُفرض الضريبة بالنظام القياسي "
            f"(٠٪ على أول {fn(375000)} درهم من الدخل الخاضع للضريبة و٩٪ على ما زاد عنها، دون خصم الغرامات الإدارية). "
            f"ترغب شركة مقيمة في {emirate} (مستوفية لشروط الفترات السابقة) في اختيار الإعفاء للأعمال الصغيرة، وقد بلغت إيراداتها السنوية {fn(rev)} درهماً، "
            f"ومصروفاتها التشغيلية القابلة للخصم بالكامل {fn(opex)} درهماً، ودفعت غرامة إدارية غير قابلة للخصم قدرها {fn(fine)} درهماً. "
            f"احسب قيمة ضريبة الشركات المستحقة بدقة بالدرهم الإماراتي. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 2:
        # QFZP Qualifying Income (0%) vs Mainland Domestic PE Non-Qualifying Taxable Income (9% from first dirham)
        fz = rng.choice(UAE_FREE_ZONES)
        below_375k = ((seed // 5) % 2) == 0
        qual_net = (3 * rng.randint(450, 2000) + band) * 1000
        if below_375k:
            pe_taxable_target = rng.randint(140, 360) * 1000
        else:
            pe_taxable_target = rng.randint(420, 1250) * 1000
        pe_opex = rng.randint(140, 480) * 1000
        pe_ent = rng.randint(10, 40) * 2000
        pe_rev = pe_taxable_target + pe_opex + pe_ent // 2

        pe_taxable = Fraction(pe_rev) - Fraction(pe_opex) - Fraction(pe_ent, 2)
        assert pe_taxable == Fraction(pe_taxable_target)
        # Critical statutory rule: NO AED 375,000 0%-band on a QFZP's Non-Qualifying Taxable Income!
        ct = Fraction(9, 100) * pe_taxable
        assert ct.denominator == 1
        ans_str = fmt_rational(ct)
        meta = {
            "variant": variant,
            "regime": "free_zone_qualifying_split",
            "pe_below_375k": below_375k,
            "qualifying_income": qual_net,
            "pe_taxable_income": int(pe_taxable),
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادتين ٣(٢) و١٨ من المرسوم بقانون اتحادي رقم ٤٧ لسنة ٢٠٢٢ وقرار مجلس الوزراء رقم ١١٦ لسنة ٢٠٢٢ بشأن أشخاص المناطق الحرة المؤهلين: "
            f"يخضع الدخل المؤهل لشخص المنطقة الحرة المؤهل لضريبة الشركات بنسبة ٠٪، بينما يخضع الدخل غير المؤهل المنسوب إلى منشأة دائمة محلية في البر الرئيسي "
            f"لضريبة الشركات بنسبة ٩٪ اعتباراً من الدرهم الأول دون تطبيق شريحة الصفر البالغة {fn(375000)} درهم، مع قصر خصم نفقات ضيافة العملاء على ٥٠٪ فقط. "
            f"حققت شركة مؤهلة في «{fz}» (مستوفية لجميع شروط شخص المنطقة الحرة المؤهل) دخلاً مؤهلاً صافياً قدره {fn(qual_net)} درهماً، "
            f"وبشكل منفصل حققت عبر منشأتها الدائمة المحلية في البر الرئيسي إيرادات قدرها {fn(pe_rev)} درهماً، "
            f"ومصروفات تشغيلية قابلة للخصم بالكامل قدرها {fn(pe_opex)} درهماً، ونفقات ضيافة عملاء قدرها {fn(pe_ent)} درهماً. "
            f"احسب إجمالي ضريبة الشركات المستحقة بدقة بالدرهم الإماراتي. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 3:
        # QFZP De Minimis Cap: min(5% * Total Revenue, AED 5,000,000)
        fz = rng.choice(UAE_FREE_ZONES)
        regime_idx = (seed // 5) % 3
        if regime_idx == 0:
            # Passes de minimis -> retains QFZP -> 0 AED tax
            if rng.choice((True, False)):
                total_rev = (3 * rng.randint(12, 28) + band) * 1_000_000  # 36M .. 86M (5% cap < 5M)
                cap_val = int(Fraction(5, 100) * total_rev)
                nq_rev = (cap_val // 10_000 - rng.randint(10, 45)) * 10_000
            else:
                total_rev = (3 * rng.randint(36, 62) + band) * 1_000_000  # 108M .. 188M (5M cap < 5%)
                nq_rev = rng.randint(320, 490) * 10_000
            total_taxable = rng.randint(3_500, 12_500) * 1000
            sub_label = "pass_de_minimis"
        elif regime_idx == 1:
            # Breaches 5% cap while nq_rev < 5M -> loses QFZP -> standard 0%/9% above 375k
            total_rev = (3 * rng.randint(10, 25) + band) * 1_000_000  # 30M .. 77M
            cap_val = int(Fraction(5, 100) * total_rev)
            nq_rev = cap_val + rng.randint(15, 70) * 10_000
            assert nq_rev < 5_000_000
            total_taxable = rng.randint(2_500, 9_500) * 1000
            sub_label = "breach_5pct_cap"
        else:
            # Breaches AED 5M absolute cap while nq_rev < 5% of total revenue!
            total_rev = (3 * rng.randint(42, 75) + band) * 1_000_000  # 126M .. 227M (5% >= 6.3M)
            nq_rev = rng.randint(510, 595) * 10_000  # 5.10M .. 5.95M (< 5% yet > 5M!)
            total_taxable = rng.randint(8_000, 22_000) * 1000
            sub_label = "breach_5m_abs_cap"

        de_minimis_limit = min(Fraction(5, 100) * Fraction(total_rev), DE_MINIMIS_ABS_CAP)
        passes_de_minimis = Fraction(nq_rev) <= de_minimis_limit
        assert passes_de_minimis == (regime_idx == 0)
        if passes_de_minimis:
            ct = Fraction(0)
        else:
            ct = Fraction(9, 100) * (Fraction(total_taxable) - CT_THRESHOLD)
        assert ct.denominator == 1
        ans_str = fmt_rational(ct)
        meta = {
            "variant": variant,
            "regime": "free_zone_de_minimis",
            "de_minimis_case": sub_label,
            "passes_de_minimis": passes_de_minimis,
            "total_revenue": total_rev,
            "non_qualifying_revenue": nq_rev,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق القرار الوزاري الإماراتي رقم ٢٦٥ لسنة ٢٠٢٣ بشأن شرط الحد الأدنى (De Minimis) لشخص المنطقة الحرة المؤهل: "
            f"يحتفظ الشخص بصفته المؤهلة وتخضع أرباحه لضريبة الشركات بنسبة ٠٪ (دون وجود منشأة دائمة محلية) إذا لم تتجاوز إيراداته غير المؤهلة "
            f"الحد الأقل من بين: ٥٪ من إجمالي الإيرادات أو {fn(5000000)} درهم (أيهما أقل). "
            f"أما إذا تجاوزت الإيرادات غير المؤهلة هذا الحد، فيفقد صفة شخص المنطقة الحرة المؤهل ويخضع كامل دخله الخاضع للضريبة للنظام القياسي "
            f"(٠٪ على أول {fn(375000)} درهم و٩٪ على ما يزيد عن {fn(375000)} درهم). "
            f"حققت شركة في «{fz}» إجمالي إيرادات قدره {fn(total_rev)} درهماً، منها إيرادات غير مؤهلة قدرها {fn(nq_rev)} درهماً، "
            f"وبلغ إجمالي دخلها الصافي الخاضع للضريبة {fn(total_taxable)} درهماً. "
            f"احسب ضريبة الشركات المستحقة بدقة بالدرهم الإماراتي. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    else:
        # UAE 5% VAT (Decree-Law No. 8 of 2017): inverse VAT extraction + credit note + Line 2 + recoverable vs blocked input VAT
        exact_frac_mode = ((seed // 5) % 3) == 2
        disc_pct = rng.choice((10, 20))
        net2 = rng.randint(15, 75) * 200
        blocked_gross = rng.randint(5, 25) * 210

        if not exact_frac_mode:
            # Clean exact integer VAT payable
            base1 = (3 * rng.randint(25, 130) + band) * 200  # multiple of 200, band-disjoint
            gross1 = base1 * 21 // 20
            max_input_units = min(65, (base1 * (100 - disc_pct) // 100 + net2) // 200 - 10)
            input_base = rng.randint(10, max(12, max_input_units)) * 200
            gross_input = input_base * 21 // 20
        else:
            # Exact reduced Fraction VAT payable (tests zero-float precision on /21 inverse extraction)
            mult = 3 * rng.randint(90, 320) + band
            while mult % 7 == 0:
                mult += 3  # keeps mult % 3 == band and guarantees factor 7 does not cancel
            gross1 = mult * 100
            gross_input = rng.randint(10, 32) * 210

        pre_vat_1 = Fraction(gross1 * 20, 21)
        adj_base_1 = pre_vat_1 * Fraction(100 - disc_pct, 100)
        output_vat = Fraction(5, 100) * (adj_base_1 + Fraction(net2))
        recoverable_input_vat = Fraction(gross_input, 21)
        net_vat = output_vat - recoverable_input_vat
        assert net_vat > 0
        if exact_frac_mode:
            assert net_vat.denominator != 1
        else:
            assert net_vat.denominator == 1
        ans_str = fmt_rational(net_vat)
        meta = {
            "variant": variant,
            "regime": "uae_vat_inverse_credit_net",
            "is_fraction": net_vat.denominator != 1,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المرسوم بقانون اتحادي رقم ٨ لسنة ٢٠١٧ بشأن ضريبة القيمة المضافة في دولة الإمارات (بنسبة ٥٪) "
            f"والمادة ٥٣ من اللائحة التنفيذية (التي تمنع استرداد ضريبة المدخلات على نفقات الضيافة والترفيه): "
            f"سجّلت شركة خاضعة للضريبة في {emirate} المعاملات التالية خلال الفترة الضريبية:\n"
            f"١) فاتورة مبيعات أولى بمبلغ {fn(gross1)} درهماً شاملةً ضريبة القيمة المضافة (٥٪)، ثم أصدرت الشركة إشعاراً دائناً "
            f"بخصم تجاري بنسبة {fn(disc_pct)}٪ يُطبّق على القيمة الأساسية قبل الضريبة لهذه الفاتورة (فتنخفض ضريبة مخرجاتها بالتناسب).\n"
            f"٢) فاتورة مبيعات ثانية بمبلغ {fn(net2)} درهماً غير شاملة للضريبة، وتخضع لنسبة ٥٪.\n"
            f"٣) مشتريات تشغيلية قابلة للاسترداد بمبلغ {fn(gross_input)} درهماً شاملةً ضريبة القيمة المضافة (٥٪).\n"
            f"٤) نفقات ضيافة وترفيه غير قابلة للاسترداد ضريبياً بمبلغ {fn(blocked_gross)} درهماً شاملةً الضريبة (٥٪).\n"
            f"احسب صافي ضريبة القيمة المضافة المستحقة للهيئة الاتحادية للضرائب (ضريبة المخرجات − ضريبة المدخلات القابلة للاسترداد) بدقة بالدرهم. "
            f"اكتب الناتج كعدد صحيح دقيق أو كسر مبسط `p/q` دون تقريب عشري، واختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    return Episode(
        id=f"UT_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=ans_str,
        verifier_type="exact",
        meta=meta,
    )
