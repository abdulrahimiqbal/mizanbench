"""Kuwait, Bahrain & Oman Sovereign GCC Statutory Module (MizanBench v2.0).

Completes full 6-nation GCC statutory coverage alongside Saudi Arabia, UAE, and Qatar
using 100% deterministic, zero-float (`fractions.Fraction`) Arabic procedural verifiers:

  0. Kuwait Labor Law No. 6 of 2010 (Art. 51 & Art. 53) EOSB:
     - 15 days/yr for first 5 years + 1 full month/yr thereafter (daily wage = monthly / 26 per Art. 51).
     - Strict 18-month (1.5-year) total remuneration cap.
     - Art. 53 voluntary resignation schedule: 0% (<3 yrs), 1/2 (3 to <5 yrs), 2/3 (5 to <10 yrs),
       100% (>=10 yrs); employer termination receives 100%.
  1. Kuwait Corporate Tax (15% Foreign Entity Tax, Law No. 2/2008) vs. Kuwaiti Shareholding
     Zakat (1%) + NLST (2.5%) + KFAS (1% after 10% statutory reserve deduction).
  2. Bahrain Labor Law No. 36 of 2012 (Art. 116) EOSB:
     - 1/2 month per year for first 3 years + 1 full month per year after 3 years (distinct 3-year
       threshold catching models trained only on Saudi/UAE 5-year tiers!), pro-rata on basic wage.
  3. Bahrain 10% Standard VAT (Decree-Law No. 48 of 2018, as amended):
     - Inverse extraction from 10%-VAT-inclusive invoice, zero-rated healthcare/basic-food line (0%),
       VAT-exclusive line, credit-note discount, and recoverable vs. blocked entertainment input VAT.
  4. Oman Royal Decree No. 53/2023 Labor Law EOSB (flat 1 full month basic wage per year of service)
     & Oman Corporate Income Tax (15% standard vs. 3% SME regime when revenue <= 100,000 OMR &
     registered capital <= 50,000 OMR) + 5% Oman VAT.
"""

from __future__ import annotations

import random
from fractions import Fraction

from mizanbench.domains._common import (
    BAHRAIN_CITIES,
    GCC_EMPLOYEES,
    KUWAIT_CITIES,
    OMAN_CITIES,
    Episode,
    fmt_ar_duration,
    fmt_num,
    fmt_rational,
    seed_band_v2,
)

DOMAIN_NAME = "gcc_kuwait_bahrain_oman"


def generate_gcc_kuwait_bahrain_oman(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic, zero-float Kuwait / Bahrain / Oman statutory episode."""
    ar_dig = rng.random() < 0.45

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band_v2(seed)
    variant = seed % 5
    name, is_female = rng.choice(GCC_EMPLOYEES)
    worked = "عملت الموظفة" if is_female else "عمل الموظف"
    resigned = "استقالت الموظفة طوعياً" if is_female else "استقال الموظف طوعياً"
    ended_by_emp = "أنهت الشركة عقدها" if is_female else "أنهت الشركة عقده"

    if variant == 0:
        # Kuwait Labor Law No. 6 of 2010 Art. 51 & 53 EOSB (26-day divisor, 18-month cap, resignation tiers)
        city = rng.choice(KUWAIT_CITIES)
        sub = (seed // 5) % 4
        # Choose monthly wage divisible by 26 * 6 = 156 (with band residue) so rational steps stay clean
        monthly = (4 * rng.randint(5, 22) + band) * 156  # 3,120 .. 14,196 KWD (wait: realistic KWD is 520..3120)
        # Keep realistic KWD salaries: multiple of 26 * 3 = 78 -> ~624 .. 2,886 KWD
        monthly = (4 * rng.randint(2, 9) + band) * 78  # 624 .. 3,042 KWD
        if monthly < 400:
            monthly += 312

        if sub == 0:
            # Resignation < 3 years -> strictly 0 KWD (Art. 53 trap!)
            years = rng.choice((1, 2))
            months = rng.choice((0, 4, 6, 8))
            resignation = True
        elif sub == 1:
            # Resignation 3 to <5 years -> 1/2 of (15/26 * total_years * monthly)
            years = rng.choice((3, 4))
            months = rng.choice((0, 3, 6, 9))
            resignation = True
        elif sub == 2:
            # Resignation 5 to <10 years -> 2/3 of (5 * 15/26 + (total_years - 5) * 1) * monthly
            years = rng.randint(6, 9)
            months = rng.choice((0, 3, 6, 9))
            resignation = True
        else:
            # Long tenure testing strict 18-month (1.5-year) statutory cap (Art. 51)
            years = rng.choice((21, 22, 24))
            months = 0
            resignation = False

        total_years = Fraction(years) + Fraction(months, 12)
        first5 = min(total_years, Fraction(5))
        after5 = max(total_years - Fraction(5), Fraction(0))
        raw_months_equiv = first5 * Fraction(15, 26) + after5 * Fraction(1)
        capped_months_equiv = min(raw_months_equiv, Fraction(18))
        full_eosb = capped_months_equiv * Fraction(monthly)

        if not resignation:
            mult = Fraction(1)
            end_txt = f"ثم {ended_by_emp} دون خطأ تأديبي (مكافأة كاملة وفق المادة ٥١)"
        else:
            end_txt = f"ثم {resigned} (وفق جدول الاستقالة في المادة ٥٣)"
            if total_years < 3:
                mult = Fraction(0)
            elif total_years < 5:
                mult = Fraction(1, 2)
            elif total_years < 10:
                mult = Fraction(2, 3)
            else:
                mult = Fraction(1)

        award = full_eosb * mult
        ans_str = fmt_rational(award)
        dur_txt = fmt_ar_duration(years, months, ar_dig)
        meta = {
            "variant": variant,
            "country": "kuwait",
            "regime": "kuwait_labor_eosb_art51_53",
            "resignation": resignation,
            "cap_triggered": raw_months_equiv > Fraction(18),
            "years": years,
            "months": months,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق قانون العمل الكويتي في القطاع الأهلي رقم ٦ لسنة ٢٠١٠ (المادتان ٥١ و٥٣): "
            f"يستحق العامل بأجر شهري مكافأة نهاية خدمة بواقع أجر ١٥ يوماً عن كل سنة من السنوات الخمس الأولى "
            f"(حيث الأجر اليومي = الأجر الشهري ÷ ٢٦ وفق المادة ٥١) وأجر شهر كامل عن كل سنة تليها، وبسقف أقصى لا يتجاوز أجر ١٨ شهراً (سنة ونصف). "
            f"وعند الاستقالة الطوعية (المادة ٥٣): لا يستحق شيئاً إذا قلت الخدمة عن ٣ سنوات، ويستحق نصف المكافأة للخدمة من ٣ إلى أقل من ٥ سنوات، "
            f"وثلثي المكافأة للخدمة من ٥ إلى أقل من ١٠ سنوات، وكامل المكافأة عند ١٠ سنوات فأكثر. "
            f"{worked} {name} في شركة في {city} بأجر شهري قدره {fn(monthly)} ديناراً كويتياً لمدة {dur_txt} متصلة، {end_txt}. "
            f"احسب قيمة مكافأة نهاية الخدمة الدقيقة بالدينار الكويتي (عدداً صحيحاً أو كسراً مبسطاً p/q دون تقريب). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 1:
        # Kuwait Corporate Tax (15% Foreign) vs Kuwaiti Shareholding Zakat (1%) + NLST (2.5%) + KFAS (1% after 10% reserve)
        city = rng.choice(KUWAIT_CITIES)
        sub = (seed // 5) % 2
        if sub == 0:
            # Foreign corporate entity subject to 15% Kuwait Corporate Tax with 1.5% head-office cap & non-deductible fine
            rev = (4 * rng.randint(150, 420) + band) * 1000  # 600,000 .. 1,683,000 KWD
            local_opex = rng.randint(35, 55) * (rev // 100)
            # Round local_opex cleanly to nearest 200
            local_opex = (local_opex // 200) * 200
            # Head-office allocation claimed > 1.5% cap -> strictly capped at 1.5% of revenue!
            ho_cap = Fraction(15, 1000) * Fraction(rev)
            ho_claimed = int(ho_cap) + rng.randint(10, 45) * 1000
            fine = rng.randint(5, 30) * 1000
            taxable = Fraction(rev) - Fraction(local_opex) - ho_cap
            tax = Fraction(15, 100) * taxable
            ans_str = fmt_rational(tax)
            meta = {
                "variant": variant,
                "country": "kuwait",
                "regime": "kuwait_foreign_corporate_tax_15pct",
                "ho_cap_applied": True,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق قانون ضريبة الدخل الكويتي رقم ٢ لسنة ٢٠٠٨ وتطبيقاته: تخضع الشركات الأجنبية العاملة في الكويت لضريبة دخل بنسبة ١٥٪ على صافي الربح الضريبي، "
                f"ويُسمح بخصم مصروفات المكتب الرئيسي بالخارج بحد أقصى ١٫٥٪ من إجمالي الإيرادات فقط (ولا يُخصم ما زاد عن هذا السقف)، ولا تُخصم الغرامات الإدارية نهائياً. "
                f"حققت شركة أجنبية في {city} إيرادات سنوية قدرها {fn(rev)} ديناراً كويتياً، ومصروفات تشغيلية محلية قابلة للخصم بالكامل قدرها {fn(local_opex)} ديناراً، "
                f"وطالبت بخصم مصروفات مكتب رئيسي قدرها {fn(ho_claimed)} ديناراً، كما دفعت غرامات إدارية قدرها {fn(fine)} ديناراً. "
                f"احسب قيمة ضريبة الدخل الكويتية المستحقة بدقة بالدينار الكويتي (عدداً صحيحاً أو كسراً مبسطاً p/q). "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
            )
        else:
            # Kuwaiti listed shareholding company: Zakat (1%) + NLST (2.5%) on net profit + KFAS (1% after 10% statutory reserve)
            net_profit = (4 * rng.randint(100, 450) + band) * 1000
            zakat = Fraction(1, 100) * net_profit
            nlst = Fraction(25, 1000) * net_profit
            kfas_base = Fraction(90, 100) * net_profit  # after 10% statutory reserve deduction
            kfas = Fraction(1, 100) * kfas_base
            total_levies = zakat + nlst + kfas
            ans_str = fmt_rational(total_levies)
            meta = {
                "variant": variant,
                "country": "kuwait",
                "regime": "kuwait_listed_zakat_nlst_kfas",
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"تخضع شركة مساهمة كويتية مدرجة في بورصة الكويت ({city}) لثلاثة استقطاعات نظامية من صافي أرباحها السنوية: "
                f"١) الزكاة بنسبة ١٪ من صافي الربح، "
                f"٢) ضريبة دعم العمالة الوطنية (NLST) بنسبة ٢٫٥٪ من صافي الربح، "
                f"٣) حصة مؤسسة الكويت للتقدم العلمي (KFAS) بنسبة ١٪ من صافي الربح بعد استقطاع الاحتياطي القانوني الإلزامي البالغ ١٠٪ من صافي الربح. "
                f"إذا بلغ صافي ربح الشركة السنوي {fn(net_profit)} ديناراً كويتياً، فاحسب إجمالي الاستقطاعات النظامية الثلاثة معاً بدقة بالدينار الكويتي (عدداً صحيحاً أو كسراً مبسطاً p/q). "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
            )

    elif variant == 2:
        # Bahrain Labor Law No. 36 of 2012 Art. 116 EOSB: 1/2 month/yr for yrs 1..3, 1 full month/yr AFTER 3 yrs!
        city = rng.choice(BAHRAIN_CITIES)
        sub = (seed // 5) % 3
        basic = (4 * rng.randint(25, 95) + band) * 12  # 1,200 .. 4,596 BHD (cleanly divisible by 12 & 24)
        housing = rng.randint(150, 500)
        transport = rng.randint(50, 180)
        total_pkg = basic + housing + transport

        if sub == 0:
            # 1..3 years (under the 3-year threshold)
            years = rng.choice((1, 2))
            months = rng.choice((3, 6, 9))
        elif sub == 1:
            # 3..5 years (CRITICAL TRAP: exceeds Bahrain's 3-year tier, while Saudi/UAE stay on tier 1 until 5 yrs!)
            years = rng.choice((3, 4))
            months = rng.choice((4, 6, 8, 9))
        else:
            # > 5 years with package-extraction distractor
            years = rng.randint(6, 12)
            months = rng.choice((0, 3, 6, 9))

        total_years = Fraction(years) + Fraction(months, 12)
        first3 = min(total_years, Fraction(3))
        after3 = max(total_years - Fraction(3), Fraction(0))
        eosb = (first3 * Fraction(1, 2) + after3 * Fraction(1)) * Fraction(basic)
        ans_str = fmt_rational(eosb)
        dur_txt = fmt_ar_duration(years, months, ar_dig)
        meta = {
            "variant": variant,
            "country": "bahrain",
            "regime": "bahrain_labor_art116_eosb",
            "years": years,
            "months": months,
            "between_3_and_5_trap": 3 < float(total_years) < 5,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق المادة ١١٦ من قانون العمل البحريني في القطاع الأهلي رقم ٣٦ لسنة ٢٠١٢: "
            f"يستحق العامل غير الخاضع للتأمين الاجتماعي مكافأة نهاية خدمة بواقع نصف أجر شهر عن كل سنة من السنوات الثلاث الأولى (١ إلى ٣ سنوات)، "
            f"وأجر شهر كامل عن كل سنة تلي السنوات الثلاث الأولى (بحساب نسبي لكسور السنة)، وتُحتسب على الأجر الأساسي الأخير فقط دون البدلات. "
            f"{worked} {name} في شركة في {city} بمملكة البحرين لمدة {dur_txt} متصلة بإجمالي راتب شهري قدره {fn(total_pkg)} ديناراً بحرينياً، "
            f"يتضمن بدل سكن قدره {fn(housing)} ديناراً وبدل مواصلات قدره {fn(transport)} ديناراً. "
            f"احسب قيمة مكافأة نهاية الخدمة الدقيقة بالدينار البحريني (عدداً صحيحاً أو كسراً مبسطاً p/q). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 3:
        # Bahrain 10% Standard VAT (Decree-Law No. 48/2018 as amended): inverse 10% + zero-rated + exclusive + input VAT
        city = rng.choice(BAHRAIN_CITIES)
        # Line 1: 10% VAT-inclusive invoice (may produce non-terminating /11 rational!)
        sub = (seed // 5) % 2
        if sub == 0:
            # Clean multiple of 11 -> integer VAT
            base1 = (4 * rng.randint(40, 180) + band) * 100
            inc1 = base1 * 11 // 10
        else:
            # Not divisible by 11 -> tests exact rational arithmetic (no float rounding!)
            inc1 = (4 * rng.randint(80, 260) + band) * 50 + 30
            while inc1 % 11 == 0:
                inc1 += 10
        out_vat1 = Fraction(inc1) * Fraction(10, 110)

        zero_rated_supply = rng.randint(15, 60) * 100  # 0% VAT distractor
        excl2 = (4 * rng.randint(30, 120) + band) * 50
        disc_pct = rng.choice((5, 10, 20))
        net_excl2 = Fraction(excl2 * (100 - disc_pct), 100)
        out_vat2 = net_excl2 * Fraction(10, 100)

        recov_in_base = rng.randint(20, 70) * 50
        recov_in_vat = Fraction(recov_in_base) * Fraction(10, 100)
        blocked_ent_base = rng.randint(10, 40) * 50  # entertainment input VAT is blocked!

        net_vat = out_vat1 + out_vat2 - recov_in_vat
        assert net_vat > 0
        ans_str = fmt_rational(net_vat)
        meta = {
            "variant": variant,
            "country": "bahrain",
            "regime": "bahrain_10pct_vat_net_return",
            "exact_fraction": "/" in ans_str,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"وفق نظام ضريبة القيمة المضافة في مملكة البحرين (النسبة القياسية ١٠٪، والسلع الغذائية الأساسية خاضعة لنسبة الصفر ٠٪، "
            f"وضريبة المدخلات على نفقات الترفيه والضيافة غير قابلة للاسترداد): أصدرت شركة مسجلة في {city} خلال الفترة الضريبية ما يلي:\n"
            f"١) فاتورة مبيعات قياسية شاملة ضريبة القيمة المضافة (١٠٪) بإجمالي {fn(inc1)} ديناراً بحرينياً.\n"
            f"٢) توريدات غذائية أساسية خاضعة لنسبة الصفر (٠٪) بقيمة {fn(zero_rated_supply)} ديناراً.\n"
            f"٣) فاتورة خدمات استشارية غير شاملة الضريبة بقيمة {fn(excl2)} ديناراً مُنح عليها خصم تجاري فوري بنسبة {fn(disc_pct)}٪ قبل احتساب الضريبة (١٠٪).\n"
            f"كما تكبدت الشركة مشتريات تشغيلية خاضعة للضريبة بقيمة {fn(recov_in_base)} ديناراً (قبل الضريبة، ضريبتها قابلة للاسترداد) "
            f"ونفقات ضيافة وترفيه بقيمة {fn(blocked_ent_base)} ديناراً (قبل الضريبة، ضريبتها غير قابلة للاسترداد).\n"
            f"احسب صافي ضريبة القيمة المضافة المستحقة للدفع للجهاز الوطني للإيرادات بدقة بالدينار البحريني (عدداً صحيحاً أو كسراً مبسطاً p/q دون تقريب). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    else:
        # Oman Royal Decree 53/2023 Labor Law EOSB (flat 1 month/yr) OR Oman 15% vs 3% SME Corporate Tax + 5% VAT
        city = rng.choice(OMAN_CITIES)
        sub = (seed // 5) % 3
        if sub == 0:
            # Oman RD 53/2023 Art. 61 EOSB: flat 1 FULL month of basic salary per year of service (even yrs 1..5!)
            basic = (4 * rng.randint(30, 110) + band) * 12  # divisible by 12
            housing = rng.randint(150, 450)
            years = rng.randint(2, 9)
            months = rng.choice((0, 3, 4, 6, 8, 9))
            total_years = Fraction(years) + Fraction(months, 12)
            eosb = total_years * Fraction(basic)
            ans_str = fmt_rational(eosb)
            dur_txt = fmt_ar_duration(years, months, ar_dig)
            meta = {
                "variant": variant,
                "country": "oman",
                "regime": "oman_rd53_2023_labor_eosb",
                "years": years,
                "months": months,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق المادة ٦١ من قانون العمل العُماني الصادر بالمرسوم السلطاني رقم ٥٣/٢٠٢٣: "
                f"يستحق العامل غير العُماني مكافأة نهاية خدمة بواقع أجر شهر أساسي كامل عن كل سنة من سنوات خدمته (دون تخفيض للسنوات الأولى، وبحساب نسبي لكسور السنة)، "
                f"وتُحتسب على الأجر الأساسي الأخير فقط دون البدلات. "
                f"{worked} {name} في شركة في {city} بسلطنة عُمان لمدة {dur_txt} متصلة بأجر أساسي شهري قدره {fn(basic)} ريالاً عُمانياً "
                f"وبدل سكن شهري قدره {fn(housing)} ريالاً عُمانياً. "
                f"احسب قيمة مكافأة نهاية الخدمة الدقيقة بالريال العُماني (عدداً صحيحاً أو كسراً مبسطاً p/q). "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
            )
        else:
            # Oman Corporate Tax: 3% SME rate (revenue <= 100,000 OMR AND capital <= 50,000 OMR) vs 15% standard rate
            is_sme = sub == 1
            if is_sme:
                rev = (4 * rng.randint(14, 24) + band) * 1000  # 56,000 .. 99,000 <= 100,000
                cap = rng.choice((20_000, 30_000, 45_000, 50_000))
                opex = rng.randint(25, 45) * 1000
                rate = Fraction(3, 100)
            else:
                # Capital trap: revenue <= 100,000 OR revenue > 100,000 -> standard 15%!
                capital_breach = ((seed // 15) % 2) == 0
                if capital_breach:
                    rev = (4 * rng.randint(15, 24) + band) * 1000
                    cap = rng.choice((60_000, 75_000, 80_000))  # exceeds 50,000 SME capital limit!
                else:
                    rev = (4 * rng.randint(28, 80) + band) * 1000  # > 100,000 OMR
                    cap = rng.choice((25_000, 40_000))
                opex = rng.randint(30, 50) * 1000
                rate = Fraction(15, 100)
            fine = rng.randint(2, 12) * 500
            taxable = Fraction(rev - opex)
            assert taxable > 0
            tax = rate * taxable
            ans_str = fmt_rational(tax)
            meta = {
                "variant": variant,
                "country": "oman",
                "regime": "oman_corporate_tax_sme_vs_standard",
                "sme_eligible": is_sme,
                "arabic_digits": ar_dig,
            }
            prompt = (
                f"وفق قانون ضريبة الدخل في سلطنة عُمان: تُفرض ضريبة الدخل على الشركات بنسبة قياسية ١٥٪ على الدخل الخاضع للضريبة، "
                f"بينما تستفيد المؤسسات الصغيرة والمتوسطة المؤهلة من نسبة مخفضة قدرها ٣٪ بشرط تحقق الشرطين معاً: "
                f"ألا يتجاوز رأس المال المسجل {fn(50000)} ريال عُماني وألا تتجاوز الإيرادات السنوية {fn(100000)} ريال عُماني (ولا تُخصم الغرامات الإدارية). "
                f"شركة مسجلة في {city} برأس مال مسجل قدره {fn(cap)} ريالاً عُمانياً حققت إيرادات سنوية قدرها {fn(rev)} ريالاً عُمانياً، "
                f"ومصروفات تشغيلية قابلة للخصم قدرها {fn(opex)} ريالاً عُمانياً، ودفعت غرامات إدارية قدرها {fn(fine)} ريالاً عُمانياً. "
                f"احسب قيمة ضريبة الدخل العُمانية المستحقة بدقة بالريال العُماني (عدداً صحيحاً أو كسراً مبسطاً p/q). "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
            )

    return Episode(
        id=f"GK_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=ans_str,
        verifier_type="exact",
        meta=meta,
    )
