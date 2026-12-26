"""MizanBench Procedural Gym: Zero-contamination Arabic & Pan-GCC RLVR environment (v2.0).

Generates unlimited unique, deterministically verified Arabic reasoning episodes across 18 domains:
  0. qudrat_multi_step           - Multi-step Saudi Qudrat / GSM8K-style Arabic quantitative word problems
  1. number_theory_mod           - Modular exponentiation, CRT systems, inclusion-exclusion, Legendre v_p
  2. combinatorics_prob          - Exact rational urn probability, bounded counting, constrained committees
  3. saudi_zatca_finance         - Forward/inverse ZATCA 15% VAT, discounts, RETT 5% first-home cap + brokerage VAT
  4. saudi_labor_mirath_zakat    - Saudi Labor Law Art. 84/85 EOSB, Mirath (debt + 1/3 cap + shares), Zakat
  5. z3_optimization             - Z3-verified ILP allocation, logistics mandatory-waypoint shortest path
  6. arabic_orthography_abjad    - Native Arabic character counting & Eastern Abjad (حساب الجمل) sums
  7. arabic_ifeval_constraints   - Deterministic multi-constraint Arabic instruction following (Ar-IFEval v1)
  8. uae_corporate_tax_vat       - UAE Decree-Law 47 Corporate Tax (0%/9%, SBR <= 3M, QFZP/De Minimis) & 5% VAT
  9. uae_labor_eosb              - UAE Decree-Law 33 Art. 51 EOSB (21d/30d tiers, unpaid leave, 2-year basic cap)
 10. qatar_labor_finance         - Qatar Law No. 14 Art. 54 EOSB (3-week floor), Law 24/QFC 10% tax, 5% WHT
 11. gcc_kuwait_bahrain_oman     - Kuwait (Art. 51/53, 15% CT, Zakat/NLST/KFAS), Bahrain (Art. 116, 10% VAT), Oman (RD 53/2023, 3%/15% CT)
 12. arabic_dialect_z3_logic     - Z3-verified multi-constraint formal deduction in MSA, Gulf, Levantine & Egyptian Arabic
 13. arabic_competition_algebra  - Cubic Vieta sums, modular linear recurrences, telescoping series, Pick's theorem, functional eqs
 14. arabic_diacritics_morphology- Tashkeel diacritics, dotted/undotted sums, Sun/Moon assimilation, trilateral root/pattern
 15. arabic_coding_tcw           - Arabic Python algorithmic synthesis with isolated sandbox & TCW false-positive detection
 16. arabic_ifeval_v2            - Hard Ar-IFEval v2: script purity, Arabic-Indic only, Markdown tables, typed nested JSON, acrostics
 17. rtl_agentic_tool_use        - Deterministic RTL tool-calling, Mod-97 IBAN/Luhn gates, ApprovalGate & prompt-injection defense

Cryptographic Contamination Firewall & Seed Separation:
  - Train seeds:                              0 .. 799,999 (`TRAIN_SEED_MAX = 799_999`)
  - Legacy v1.0/v1.1 public test:             `PUBLIC_TEST_SEED_OFFSET = 900_000` (even 10k strides)
  - MizanBench v2.0 public release (360):     `V2_PUBLIC_SEED_OFFSET = 951_000` (odd 2k strides strictly in 950,000..999,999)
  - MizanBench v2.0 private holdout (180+):   `V2_PRIVATE_SEED_OFFSET = 1_101_000` (strictly >= 1,000,000, NEVER pushed publicly)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from fractions import Fraction

import z3

from mizanbench.domains._common import (
    WESTERN_TO_ARABIC,
    Episode,
    fmt_num,
    is_v2_private_seed,
    is_v2_public_seed,
)
from mizanbench.domains.arabic_coding_tcw import generate_arabic_coding_tcw, verify_code_tcw
from mizanbench.domains.arabic_competition_algebra import generate_arabic_competition_algebra
from mizanbench.domains.arabic_diacritics_morphology import generate_arabic_diacritics_morphology
from mizanbench.domains.arabic_dialect_z3_logic import generate_arabic_dialect_z3_logic
from mizanbench.domains.arabic_ifeval_v2 import generate_arabic_ifeval_v2, verify_ifeval_v2
from mizanbench.domains.gcc_kuwait_bahrain_oman import generate_gcc_kuwait_bahrain_oman
from mizanbench.domains.qatar_labor_finance import generate_qatar_labor_finance
from mizanbench.domains.rtl_agentic_tool_use import generate_rtl_agentic_tool_use, verify_rtl_agent_tool_use
from mizanbench.domains.uae_corporate_tax_vat import generate_uae_corporate_tax_vat
from mizanbench.domains.uae_labor_eosb import generate_uae_labor_eosb
from mizanbench.verifiers import VerifyResult, verify_exact_rational

TRAIN_SEED_MAX: int = 799_999
PUBLIC_TEST_SEED_OFFSET: int = 900_000
PRIVATE_HOLDOUT_SEED_OFFSET: int = 950_000  # Legacy v1.1 constant preserved for compatibility
V2_PUBLIC_SEED_OFFSET: int = 951_000
V2_PUBLIC_SEED_MIN: int = 950_000
V2_PUBLIC_SEED_MAX: int = 999_999
V2_PRIVATE_SEED_OFFSET: int = 1_101_000
V2_DOMAIN_STRIDE: int = 2_000
V2_QUARTER_STRIDE: int = 100_000

__all__ = [
    "ABJAD_VALUES",
    "DOMAINS",
    "DOMAINS_V1_0",
    "DOMAINS_V1_1",
    "DOMAINS_V1_1_NEW",
    "DOMAINS_V2_0",
    "DOMAINS_V2_NEW",
    "GENERATORS",
    "PRIVATE_HOLDOUT_SEED_OFFSET",
    "PUBLIC_TEST_SEED_OFFSET",
    "TRAIN_SEED_MAX",
    "V2_DOMAIN_STRIDE",
    "V2_PRIVATE_SEED_OFFSET",
    "V2_PUBLIC_SEED_MAX",
    "V2_PUBLIC_SEED_MIN",
    "V2_PUBLIC_SEED_OFFSET",
    "V2_QUARTER_STRIDE",
    "WESTERN_TO_ARABIC",
    "Episode",
    "generate_episode",
    "generate_gcc_new_split",
    "generate_split",
    "generate_v1_1_test_split",
    "generate_v2_new_split",
    "generate_v2_private_holdout_split",
    "generate_v2_public_split",
    "verify_episode",
    "verify_ifeval_constraints",
]

# Strict backwards-compatibility invariant: v1.0 domains stay at indices 0..7 in exact order;
# v1.1 Pan-GCC domains stay at 8..10; v2.0 domains are appended at 11..17.
DOMAINS_V1_0: tuple[str, ...] = (
    "qudrat_multi_step",
    "number_theory_mod",
    "combinatorics_prob",
    "saudi_zatca_finance",
    "saudi_labor_mirath_zakat",
    "z3_optimization",
    "arabic_orthography_abjad",
    "arabic_ifeval_constraints",
)

DOMAINS_V1_1_NEW: tuple[str, ...] = (
    "uae_corporate_tax_vat",
    "uae_labor_eosb",
    "qatar_labor_finance",
)

DOMAINS_V1_1: tuple[str, ...] = DOMAINS_V1_0 + DOMAINS_V1_1_NEW

DOMAINS_V2_NEW: tuple[str, ...] = (
    "gcc_kuwait_bahrain_oman",
    "arabic_dialect_z3_logic",
    "arabic_competition_algebra",
    "arabic_diacritics_morphology",
    "arabic_coding_tcw",
    "arabic_ifeval_v2",
    "rtl_agentic_tool_use",
)

DOMAINS_V2_0: tuple[str, ...] = DOMAINS_V1_1 + DOMAINS_V2_NEW
DOMAINS: tuple[str, ...] = DOMAINS_V2_0

ABJAD_VALUES: dict[str, int] = {
    "ا": 1, "ب": 2, "ج": 3, "د": 4, "ه": 5, "و": 6, "ز": 7, "ح": 8, "ط": 9,
    "ي": 10, "ك": 20, "ل": 30, "م": 40, "ن": 50, "س": 60, "ع": 70, "ف": 80, "ص": 90,
    "ق": 100, "ر": 200, "ش": 300, "ت": 400, "ث": 500, "خ": 600, "ذ": 700, "ض": 800, "ظ": 900, "غ": 1000,
}

# Unambiguous Arabic words (strictly base letters in ABJAD_VALUES, no hamza/ta-marbuta ambiguity)
CLEAN_SAUDI_WORDS: tuple[str, ...] = (
    "الرياض", "الدمام", "تبوك", "الخبر", "الجبيل", "ينبع", "عرعر", "نجران",
    "جيزان", "الباحة", "عسير", "نيوم", "العلا", "القنفذة"[:0] or "الرس",
    "سكاكا", "بيشة"[:0] or "حفر", "الخرج", "سيهات", "القطيف", "الظهران",
    "شقراء"[:0] or "عنيزة"[:0] or "املج", "رفحاء"[:0] or "طريف", "ضباء"[:0] or "رابغ",
)
# Filter defensively so every character is strictly in ABJAD_VALUES
CLEAN_SAUDI_WORDS = tuple(
    w for w in (
        "الرياض", "الدمام", "تبوك", "الخبر", "الجبيل", "ينبع", "عرعر", "نجران",
        "جيزان", "عسير", "نيوم", "العلا", "الرس", "سكاكا", "الخرج", "سيهات",
        "القطيف", "الظهران", "طريف", "رابغ", "بدر", "خيبر", "الوجه", "حقل",
    )
    if all(ch in ABJAD_VALUES for ch in w)
)

SAUDI_NAMES = ("خالد", "سارة", "فهد", "نورة", "سلطان", "ريم", "عبدالله", "مها", "تركي", "هند")
SAUDI_CITIES = ("الرياض", "جدة", "الدمام", "القصيم", "حائل", "تبوك", "أبها", "نيوم", "الجبيل", "ينبع")


_fmt_num = fmt_num


# ---------------------------------------------------------------------------
# 1. Saudi Qudrat / GSM8K-Style Multi-Step Arabic Word Problems
# ---------------------------------------------------------------------------
def _gen_qudrat_multi_step(rng: random.Random, seed: int) -> Episode:
    ar_dig = rng.random() < 0.45
    fn = lambda x: _fmt_num(x, ar_dig)
    name = rng.choice(SAUDI_NAMES)
    variant = rng.randrange(5)

    if variant == 0:
        # Multi-stage store / inventory / revenue / profit problem
        boxes = rng.randint(6, 18)
        per_box = rng.randint(8, 24)
        damaged = rng.randint(5, min(30, boxes * per_box // 4))
        kept = rng.randint(4, 20)
        price = rng.randint(7, 35)
        cost_total = rng.randint(200, 900)
        sold = boxes * per_box - damaged - kept
        ans = sold * price - cost_total
        prompt = (
            f"اشترى {name} {fn(boxes)} صندوقاً من التمر، في كل صندوق {fn(per_box)} علبة، بتكلفة إجمالية قدرها {fn(cost_total)} ريالاً. "
            f"تلف منها {fn(damaged)} علبة أثناء النقل، واحتفظ {name} بـ {fn(kept)} علبة لعائلته، ثم باع جميع العلب المتبقية بسعر {fn(price)} ريالاً للعلبة الواحدة. "
            f"كم صافي الربح (بالريال السعودي) الذي حققه {name}؟ "
            f"وضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 1:
        # Two-stage percentage discount / increase + fixed shipping/fee
        base = rng.randint(10, 60) * 100
        d1 = rng.choice((10, 15, 20, 25))
        d2 = rng.choice((5, 10, 20))
        after_d1 = Fraction(base * (100 - d1), 100)
        after_d2 = after_d1 * Fraction(100 - d2, 100)
        # Ensure integer result
        while after_d2.denominator != 1:
            base += 100
            after_d1 = Fraction(base * (100 - d1), 100)
            after_d2 = after_d1 * Fraction(100 - d2, 100)
        fee = rng.randint(15, 95)
        qty = rng.randint(2, 5)
        ans = int(after_d2) * qty + fee
        prompt = (
            f"سعر جهاز حاسوب قبل الخصم هو {fn(base)} ريالاً. قدّم المتجر خصماً موسمياً بنسبة {fn(d1)}٪، "
            f"ثم خصماً إضافياً بنسبة {fn(d2)}٪ على السعر بعد الخصم الأول. "
            f"إذا اشترت {name} {fn(qty)} أجهزة بهذا السعر المخفض ودفعت رسوم توصيل ثابتة قدرها {fn(fee)} ريالاً للطلب كاملًا، "
            f"فكم إجمالي المبلغ المدفوع بالريال؟ "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 2:
        # Speed / distance / two-leg travel + rest time
        v1 = rng.choice((60, 80, 90, 100, 120))
        t1 = rng.randint(2, 5)
        v2 = rng.choice((60, 75, 80, 90, 100, 120))
        t2 = rng.randint(2, 5)
        d_total = v1 * t1 + v2 * t2
        c1, c2 = rng.sample(SAUDI_CITIES, 2)
        fuel_km = rng.choice((10, 12, 15, 20))
        # Ensure d_total divisible by fuel_km
        rem = d_total % fuel_km
        if rem != 0:
            t1 += 1
            d_total = v1 * t1 + v2 * t2
            while d_total % fuel_km != 0:
                v2 = fuel_km * rng.randint(5, 9)
                d_total = v1 * t1 + v2 * t2
                if d_total % fuel_km != 0:
                    v1 = fuel_km * rng.randint(5, 9)
                    d_total = v1 * t1 + v2 * t2
        liters = d_total // fuel_km
        fuel_price = rng.choice((2, 3))
        ans = liters * fuel_price
        prompt = (
            f"انطلق {name} بسيارته من {c1} إلى {c2}: قاد بسرعة {fn(v1)} كم/ساعة لمدة {fn(t1)} ساعات، "
            f"ثم قاد بسرعة {fn(v2)} كم/ساعة لمدة {fn(t2)} ساعات حتى وصل. "
            f"إذا كانت السيارة تستهلك لتراً واحداً من الوقود لكل {fn(fuel_km)} كيلومتراً، وسعر اللتر {fn(fuel_price)} ريال، "
            f"فكم تكلفة الوقود الإجمالية للرحلة بالريال؟ "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 3:
        # Linear system / ratios (classic Qudrat)
        r_a = rng.randint(2, 5)
        r_b = rng.randint(3, 7)
        while r_a == r_b:
            r_b = rng.randint(3, 8)
        unit = rng.randint(15, 90)
        bonus = rng.randint(20, 150)
        total = (r_a + r_b) * unit
        a_share = r_a * unit
        b_share = r_b * unit
        ans = abs(b_share - a_share) + bonus
        prompt = (
            f"قُسّم مبلغ {fn(total)} ريالاً بين شركتين بنسبة {fn(r_a)} إلى {fn(r_b)}. "
            f"إذا حصلت الشركة صاحبة النصيب الأكبر على مكافأة إضافية قدرها {fn(bonus)} ريالاً، "
            f"فبكم يزيد إجمالي ما حصلت عليه الشركة الكبرى عن نصيب الشركة الصغرى؟ "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    else:
        # Sequential fraction remaining + addition (classic GSM8K / Qudrat)
        denom1 = rng.choice((3, 4, 5))
        denom2 = rng.choice((2, 3, 4, 5))
        k = rng.randint(4, 25)
        total = denom1 * denom2 * k
        spent1 = total // denom1
        rem1 = total - spent1
        spent2 = rem1 // denom2
        rem2 = rem1 - spent2
        gift = rng.randint(50, 400)
        ans = rem2 + gift
        prompt = (
            f"كان مع {name} مبلغ {fn(total)} ريالاً. أنفق 1/{fn(denom1)} المبلغ في شراء كتب، "
            f"ثم أنفق 1/{fn(denom2)} المبلغ المتبقي في شراء مستلزمات مكتبية، وبعد ذلك حصل على مكافأة قدرها {fn(gift)} ريالاً. "
            f"كم ريالاً أصبح مع {name} في النهاية؟ "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"QM_{seed:06d}",
        domain="qudrat_multi_step",
        seed=seed,
        prompt=prompt,
        expected=str(ans),
        verifier_type="exact",
        meta={"variant": variant, "arabic_digits": ar_dig},
    )


# ---------------------------------------------------------------------------
# 2. Number Theory & Modular Arithmetic
# ---------------------------------------------------------------------------
def _gen_number_theory_mod(rng: random.Random, seed: int) -> Episode:
    ar_dig = rng.random() < 0.45
    fn = lambda x: _fmt_num(x, ar_dig)
    variant = rng.randrange(4)

    if variant == 0:
        a = rng.choice((3, 7, 9, 11, 13, 17, 19))
        b = rng.choice((3, 7, 11, 13, 17, 23))
        e1 = rng.randint(25, 250)
        e2 = rng.randint(25, 250)
        mod = rng.choice((10, 12, 15, 25, 100))
        ans = (pow(a, e1, mod) + pow(b, e2, mod)) % mod
        prompt = (
            f"احسب باقي القسمة الدقيق للمقدار ({fn(a)}^{fn(e1)} + {fn(b)}^{fn(e2)}) عند قسمته على {fn(mod)}. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 1:
        # 3-modulus CRT with coprime moduli (large state space -> negligible collision)
        p1, p2, p3 = rng.choice(((5, 7, 11), (5, 7, 13), (7, 11, 13), (5, 9, 11), (7, 9, 11), (5, 11, 13), (7, 8, 11)))
        r1 = rng.randint(1, p1 - 1)
        r2 = rng.randint(1, p2 - 1)
        r3 = rng.randint(1, p3 - 1)
        ans = next(x for x in range(1, p1 * p2 * p3 + 1) if x % p1 == r1 and x % p2 == r2 and x % p3 == r3)
        prompt = (
            f"أوجد أصغر عدد صحيح موجب س يحقق التطابقات التالية معاً: "
            f"س ≡ {fn(r1)} (بترديد {fn(p1)})، س ≡ {fn(r2)} (بترديد {fn(p2)})، س ≡ {fn(r3)} (بترديد {fn(p3)}). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 2:
        # Inclusion-exclusion count in 1..N divisible by a or b but NOT c
        n_max = rng.randint(180, 750)
        a, b, c = rng.choice(((3, 5, 2), (4, 6, 5), (3, 7, 2), (5, 6, 3), (4, 9, 6)))
        ans = sum(1 for k in range(1, n_max + 1) if (k % a == 0 or k % b == 0) and k % c != 0)
        prompt = (
            f"كم عدداً صحيحاً موجباً أصغر من أو يساوي {fn(n_max)} يقبل القسمة على {fn(a)} أو على {fn(b)}، "
            f"ولكنه لا يقبل القسمة على {fn(c)}؟ "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
    else:
        # Legendre formula: exponent of prime p in N!
        p = rng.choice((2, 3, 5, 7))
        n_val = rng.randint(40, 350)
        ans = 0
        tmp = n_val
        while tmp:
            tmp //= p
            ans += tmp
        prompt = (
            f"أوجد الأس الدقيق للعدد الأولي {fn(p)} في التحليل الأولي لمضروب العدد ({fn(n_val)}!). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"NT_{seed:06d}",
        domain="number_theory_mod",
        seed=seed,
        prompt=prompt,
        expected=str(ans),
        verifier_type="exact",
        meta={"variant": variant},
    )


# ---------------------------------------------------------------------------
# 3. Combinatorics & Exact Rational Probability
# ---------------------------------------------------------------------------
def _gen_combinatorics_prob(rng: random.Random, seed: int) -> Episode:
    ar_dig = rng.random() < 0.4
    fn = lambda x: _fmt_num(x, ar_dig)
    is_v2_pub = is_v2_public_seed(seed)
    is_v2_priv = is_v2_private_seed(seed)
    variant = (seed % 3) if (is_v2_pub or is_v2_priv) else rng.randrange(3)

    if variant == 0:
        # Urn draw without replacement: disjoint r bands across train / v1.0 / v2.0 public / v2.0 private
        if is_v2_pub:
            r = 9 + 2 * ((seed // 3) % 10)  # 9, 11, ..., 27 (unique across 30 consecutive seeds!)
        elif is_v2_priv:
            r = 31 + 2 * ((seed // 3) % 10)  # 31, 33, ..., 49
        else:
            is_test = seed >= 900_000
            r = rng.choice((3, 5, 7) if is_test else (2, 4, 6, 8))
        b = rng.randint(2, 8)
        g = rng.randint(2, 7)
        tot = math.comb(r + b + g, 4)
        good = (
            math.comb(r, 2) * b * g
            + r * math.comb(b, 2) * g
            + r * b * math.comb(g, 2)
        )
        ans = str(Fraction(good, tot))
        prompt = (
            f"يحتوي صندوق على {fn(r)} كرات حمراء و{fn(b)} كرات زرقاء و{fn(g)} كرات خضراء. "
            f"سُحبت {fn(4)} كرات عشوائياً دون إرجاع. "
            f"احسب الاحتمال الدقيق (على صورة كسر مبسط p/q) لظهور كرة واحدة على الأقل من كل لون من الألوان الثلاثة. "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: p/q`."
        )
    elif variant == 1:
        # Bounded stars-and-bars: disjoint u bands across train / v1.0 / v2.0 public / v2.0 private
        if is_v2_pub:
            u = 13 + 2 * ((seed // 3) % 10)  # 13, 15, ..., 31
        elif is_v2_priv:
            u = 35 + 2 * ((seed // 3) % 10)  # 35, 37, ..., 53
        else:
            is_test = seed >= 900_000
            u = rng.choice((5, 7, 9, 11) if is_test else (4, 6, 8, 10, 12))
        s_val = rng.randint(u + 2, 2 * u + 3)
        cnt = sum(1 for a in range(u + 1) for b in range(u + 1) if 0 <= s_val - a - b <= u)
        ans = str(cnt)
        prompt = (
            f"أوجد عدد الحلول الصحيحة للمعادلة س١ + س٢ + س٣ = {fn(s_val)} "
            f"بحيث يتحقق الشرط ٠ ≤ س_ي ≤ {fn(u)} لكل ي ∈ {{١، ٢، ٣}}. "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )
    else:
        # Committee formation: disjoint eng bands across train / v1.0 / v2.0 public / v2.0 private
        if is_v2_pub:
            eng = 11 + 2 * ((seed // 3) % 10)  # 11, 13, ..., 29
        elif is_v2_priv:
            eng = 33 + 2 * ((seed // 3) % 10)  # 33, 35, ..., 51
        else:
            is_test = seed >= 900_000
            eng = rng.choice((5, 7, 9) if is_test else (4, 6, 8, 10))
        mgr = rng.randint(3, 8)
        size = rng.randint(4, min(6, eng + mgr - 1))
        min_eng = rng.randint(2, min(3, size - 1))
        cnt = sum(
            math.comb(eng, k) * math.comb(mgr, size - k)
            for k in range(min_eng, min(eng, size) + 1)
        )
        ans = str(cnt)
        prompt = (
            f"تضم إدارة تقنية {fn(eng)} مهندسين و{fn(mgr)} مديرين. نريد تشكيل لجنة من {fn(size)} أشخاص "
            f"بشرط أن تضم اللجنة {fn(min_eng)} مهندسين على الأقل. بكم طريقة مختلفة يمكن تشكيل هذه اللجنة؟ "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"CB_{seed:06d}",
        domain="combinatorics_prob",
        seed=seed,
        prompt=prompt,
        expected=ans,
        verifier_type="exact",
        meta={"variant": variant},
    )


# ---------------------------------------------------------------------------
# 4. Saudi ZATCA Finance (15% VAT Forward/Inverse + RETT 5% First-Home Cap)
# ---------------------------------------------------------------------------
def _gen_saudi_zatca_finance(rng: random.Random, seed: int) -> Episode:
    ar_dig = rng.random() < 0.45
    fn = lambda x: _fmt_num(x, ar_dig)
    variant = rng.randrange(3)

    if variant == 0:
        # Inverse discount + 15% ZATCA VAT -> find exact base bid B (disjoint across train / v1.0 / v2.0 public / v2.0 private)
        disc_pct = rng.choice((10, 12, 20, 25))
        if is_v2_public_seed(seed):
            b_mult = 51 + 2 * (seed % 50)
        elif is_v2_private_seed(seed):
            b_mult = 151 + 2 * (seed % 50)
        else:
            is_test = seed >= 900_000
            b_mult = rng.randrange(5 if is_test else 6, 48, 2)
        b_base = b_mult * 2000
        final_inv = Fraction(b_base) * Fraction(100 - disc_pct, 100) * Fraction(115, 100)
        assert final_inv.denominator == 1
        ans = b_base
        prompt = (
            f"قدّم مقاول سعودي عرضاً أساسياً بقيمة ب ريال سعودي. طُبّق أولاً خصم سداد مبكر بنسبة {fn(disc_pct)}٪ على ب، "
            f"ثم أُضيفت ضريبة القيمة المضافة السعودية (١٥٪) على المبلغ بعد الخصم، ليصبح إجمالي الفاتورة النهائية {fn(int(final_inv))} ريالاً بالضبط. "
            f"أوجد قيمة العرض الأساسي ب بدقة. وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 1:
        # Saudi RETT 5% above 1,000,000 SAR citizen first-home cap + 15% VAT on 2.5% brokerage
        if is_v2_public_seed(seed):
            price = rng.randint(270, 420) * 10_000
        elif is_v2_private_seed(seed):
            price = rng.randint(430, 580) * 10_000
        else:
            price = rng.randint(110, 260) * 10_000
        # Ensure brokerage * 15% is integer: price * 25/1000 * 15/100 = price * 3/800 -> price multiple of 800 (10_000 is 800*12.5 -> multiple of 20_000!)
        if price % 20_000 != 0:
            price += 10_000
        rett = Fraction(5, 100) * (price - 1_000_000)
        broker_vat = Fraction(15, 100) * (Fraction(25, 1000) * price)
        tot_tax = rett + broker_vat
        assert tot_tax.denominator == 1
        ans = int(tot_tax)
        prompt = (
            f"وفق أنظمة هيئة الزكاة والضريبة والجمارك السعودية: ضريبة التصرفات العقارية (٥٪) معفاة للمواطن السعودي عن المسكن الأول حتى مليون ريال فقط "
            f"(وتُفرض ٥٪ على ما زاد عن مليون ريال)، بينما تخضع عمولة الوساطة العقارية (٢٫٥٪ من قيمة العقار) لضريبة القيمة المضافة (١٥٪). "
            f"اشترى مواطن سعودي مسكنه الأول بمبلغ {fn(price)} ريالاً سعودياً. "
            f"احسب إجمالي الضرائب الحكومية الدقيقة التي يدفعها المشتري (ضريبة التصرفات العقارية غير المعفاة + ضريبة القيمة المضافة على عمولة الوساطة) بالريال. "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )
    else:
        # Multi-line ZATCA B2B invoice: subtotal + discount + 15% VAT (multiples of 400 -> always exact integer!)
        if is_v2_public_seed(seed):
            q1, p1 = rng.randint(13, 24), rng.randint(2, 12) * 400
        elif is_v2_private_seed(seed):
            q1, p1 = rng.randint(25, 36), rng.randint(2, 12) * 400
        else:
            q1, p1 = rng.randint(3, 12), rng.randint(2, 12) * 400
        q2, p2 = rng.randint(2, 10), rng.randint(1, 10) * 400
        disc_pct = rng.choice((5, 10, 20))
        sub = q1 * p1 + q2 * p2
        net = Fraction(sub * (100 - disc_pct), 100)
        tot = net * Fraction(115, 100)
        assert tot.denominator == 1
        ans = int(tot)
        prompt = (
            f"تحتوي فاتورة إلكترونية (فاتورة زاتكا) على {fn(q1)} وحدة بسعر {fn(p1)} ريالاً للوحدة، "
            f"و{fn(q2)} وحدة بسعر {fn(p2)} ريالاً للوحدة. مُنح خصم تجاري بنسبة {fn(disc_pct)}٪ على إجمالي الفاتورة قبل الضريبة، "
            f"ثم أُضيفت ضريبة القيمة المضافة السعودية بنسبة ١٥٪. "
            f"ما المبلغ الإجمالي المستحق للدفع بالريال؟ وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"ZF_{seed:06d}",
        domain="saudi_zatca_finance",
        seed=seed,
        prompt=prompt,
        expected=str(ans),
        verifier_type="exact",
        meta={"variant": variant},
    )


# ---------------------------------------------------------------------------
# 5. Sovereign Saudi Labor Law (Art. 84/85), Islamic Inheritance (Mirath), & Zakat
# ---------------------------------------------------------------------------
def _gen_saudi_labor_mirath_zakat(rng: random.Random, seed: int) -> Episode:
    ar_dig = rng.random() < 0.45
    fn = lambda x: _fmt_num(x, ar_dig)
    variant = rng.randrange(3)

    if variant == 0:
        # Saudi Labor Law Art. 84 & 85 End-of-Service Award (EOSB)
        # Choose salary divisible by 12 so half-year & 1/3 or 2/3 multipliers stay exact integers
        salary = rng.randint(5, 25) * 1200
        years = rng.randint(2, 12)
        half_yr = rng.choice((0, 6))
        total_yrs = Fraction(years) + Fraction(half_yr, 12)
        resigned = rng.choice((True, False))

        first5 = min(total_yrs, Fraction(5))
        after5 = max(total_yrs - Fraction(5), Fraction(0))
        full_eosb = (first5 * Fraction(1, 2) + after5) * salary

        if not resigned:
            mult = Fraction(1, 1)
            reason_txt = "بسبب انتهاء العقد من قِبل صاحب العمل (المادة ٨٤ - مكافأة كاملة)"
        else:
            reason_txt = "بسبب الاستقالة الطوعية (المادة ٨٥ من نظام العمل السعودي)"
            if total_yrs < 2:
                mult = Fraction(0)
            elif total_yrs < 5:
                mult = Fraction(1, 3)
            elif total_yrs < 10:
                mult = Fraction(2, 3)
            else:
                mult = Fraction(1, 1)

        award = full_eosb * mult
        assert award.denominator == 1
        ans = int(award)
        dur_txt = f"{fn(years)} سنوات و{fn(6)} أشهر" if half_yr else f"{fn(years)} سنوات كاملة"
        prompt = (
            f"وفق نظام العمل السعودي (المادتان ٨٤ و٨٥: نصف أجر شهر عن كل سنة من السنوات الخمس الأولى، وأجر شهر كامل عن كل سنة تليها؛ "
            f"وعند الاستقالة الطوعية يستحق الموظف ثلث المكافأة لخدمة ٢ إلى أقل من ٥ سنوات، وثلثيها لخدمة ٥ إلى أقل من ١٠ سنوات، وكاملها عند ١٠ سنوات فأكثر): "
            f"انتهت خدمة موظف أجره الشهري الأخير {fn(salary)} ريالاً بعد خدمة متصلة مدتها {dur_txt}، {reason_txt}. "
            f"احسب قيمة مكافأة نهاية الخدمة الدقيقة بالريال السعودي. وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )
    elif variant == 1:
        # Islamic Inheritance (Mirath): debt priority + 1/3 bequest cap + Wife (1/8) + sons & daughters (2:1)
        sons = rng.randint(1, 3)
        daughters = rng.randint(1, 3)
        parts = 2 * sons + daughters
        # Choose distributable estate multiple of 8 * parts * 100
        unit = rng.randint(5, 30) * 100
        distributable = 8 * parts * unit
        # Bequest cap = 1/3 of net -> so distributable = 2/3 of net if bequest exceeds cap!
        if distributable % 2 != 0:
            distributable *= 2
        net_after_debt = (distributable * 3) // 2
        cap = net_after_debt // 3
        exceed_cap = rng.choice((True, False))
        if exceed_cap:
            bequest_written = cap + rng.randint(2, 10) * 5000
            actual_bequest = cap
        else:
            bequest_written = (cap // 2 // 100) * 100
            actual_bequest = bequest_written
            # Recalculate distributable cleanly to keep daughter share integer
            net_after_debt = (rng.randint(10, 40) * 8 * parts * 100)
            bequest_written = (net_after_debt // 6 // (8 * parts)) * (8 * parts)
            actual_bequest = bequest_written
            distributable = net_after_debt - actual_bequest

        debt = rng.randint(3, 20) * 10_000
        gross = net_after_debt + debt
        daughter_share = Fraction(distributable) * Fraction(7, 8) * Fraction(1, parts)
        assert daughter_share.denominator == 1
        ans = int(daughter_share)
        prompt = (
            f"مسألة حسابية في توزيع التركة وفق قواعد القسمة التناسبية في نظام الأحوال الشخصية: "
            f"إجمالي التركة {fn(gross)} ريالاً، والديون المستحقة {fn(debt)} ريالاً (تُخصم أولاً)، والوصية المكتوبة لغير وارث {fn(bequest_written)} ريالاً "
            f"(علماً أن السقف النظامي للوصية دون إجازة الورثة هو ثلث صافي التركة بعد الديون). "
            f"الورثة هم: زوجة (نصيبها الثُمن ١/٨ لوجود الفرع الوارث)، و{fn(sons)} أبناء ذكور، و{fn(daughters)} بنات (للذكر مثل حظ الأنثيين من الباقي). "
            f"احسب النصيب الدقيق بالريال للبنت الواحدة فقط. وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )
    else:
        # Mixed-asset Zakat: 2.5% on net cash+inventory-debt + 5% (mechanized) or 10% (rain-fed) dates
        cash = rng.randint(10, 60) * 4000
        inv = rng.randint(5, 40) * 4000
        debt = rng.randint(2, 15) * 4000
        kg = rng.randint(10, 60) * 100
        price_kg = rng.choice((10, 12, 15, 20))
        mechanized = rng.choice((True, False))
        crop_rate = Fraction(1, 20) if mechanized else Fraction(1, 10)
        irr_txt = "تُسقى بالآلات والمضخات وبكلفة (نصف العُشر ٥٪)" if mechanized else "تُسقى بماء المطر دون كلفة (العُشر ١٠٪)"
        z_trade = Fraction(1, 40) * (cash + inv - debt)
        z_crop = crop_rate * (kg * price_kg)
        tot = z_trade + z_crop
        assert tot.denominator == 1
        ans = int(tot)
        prompt = (
            f"احسب إجمالي الزكاة الواجبة (بالريال السعودي) لتاجر يملك بعد تمام الحول {fn(cash)} ريالاً نقداً، "
            f"وعروض تجارة قيمتها {fn(inv)} ريالاً، وعليه ديون تجارية حالّة {fn(debt)} ريالاً (تُخصم من وعاء زكاة النقد والتجارة بنسبة ٢٫٥٪). "
            f"وبشكل مستقل حصد {fn(kg)} كجم من التمر بسعر {fn(price_kg)} ريالاً للكيلوجرام من مزرعة {irr_txt}. "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"SL_{seed:06d}",
        domain="saudi_labor_mirath_zakat",
        seed=seed,
        prompt=prompt,
        expected=str(ans),
        verifier_type="exact",
        meta={"variant": variant},
    )


# ---------------------------------------------------------------------------
# 6. Z3-Verified Optimization & Constraint Satisfaction
# ---------------------------------------------------------------------------
def _gen_z3_optimization(rng: random.Random, seed: int) -> Episode:
    ar_dig = rng.random() < 0.4
    fn = lambda x: _fmt_num(x, ar_dig)
    variant = rng.randrange(2)

    if variant == 0:
        # 2-variable Integer Linear Program solved via Z3 Optimize
        c1, c2 = rng.randint(7, 25), rng.randint(9, 29)
        a1, b1 = rng.randint(2, 6), rng.randint(2, 6)
        a2, b2 = rng.randint(2, 6), rng.randint(2, 6)
        while a1 * b2 == a2 * b1:
            b2 = rng.randint(2, 7)
        rhs1 = rng.randint(22, 48)
        rhs2 = rng.randint(22, 48)

        opt = z3.Optimize()
        x, y = z3.Ints("x y")
        opt.add(x >= 0, y >= 0, a1 * x + b1 * y <= rhs1, a2 * x + b2 * y <= rhs2)
        obj = opt.maximize(c1 * x + c2 * y)
        assert opt.check() == z3.sat
        ans = str(opt.upper(obj))
        prompt = (
            f"أوجد القيمة العظمى الدقيقة لدالة الهدف ({fn(c1)}س + {fn(c2)}ص) للأعداد الصحيحة غير السالبة س، ص ≥ ٠ "
            f"وفق القيدين: {fn(a1)}س + {fn(b1)}ص ≤ {fn(rhs1)}، و {fn(a2)}س + {fn(b2)}ص ≤ {fn(rhs2)}. "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )
    else:
        # Directed 5-node Saudi logistics DAG with mandatory intermediate waypoint
        cities = rng.sample(SAUDI_CITIES, 5)
        s_c, a_c, b_c, mid_c, dst_c = cities
        _ = {
            (s_c, a_c): rng.randint(4, 14),
            (s_c, b_c): rng.randint(5, 16),
            (a_c, mid_c): rng.randint(4, 15),
            (b_c, mid_c): rng.randint(4, 15),
            (a_c, dst_c): rng.randint(8, 22),  # decoy shortcut skipping mid_c!
            (mid_c, b_c): rng.randint(3, 12) if False else None,
        }
        # Clean DAG: s -> a, s -> b, a -> mid, b -> mid, a -> dst (forbidden shortcut), mid -> dst, mid -> b_extra -> dst
        c6 = next(c for c in SAUDI_CITIES if c not in cities)
        edges = [
            (s_c, a_c, rng.randint(4, 14)),
            (s_c, b_c, rng.randint(5, 15)),
            (a_c, mid_c, rng.randint(4, 15)),
            (b_c, mid_c, rng.randint(4, 15)),
            (a_c, dst_c, rng.randint(5, 12)),  # decoy direct edge skipping mid_c
            (mid_c, dst_c, rng.randint(14, 26)),
            (mid_c, c6, rng.randint(5, 13)),
            (c6, dst_c, rng.randint(5, 13)),
        ]
        def _sp(src: str, dst: str) -> int:
            dist = {src: 0}
            for _ in range(len(edges)):
                for u, v, cost in edges:
                    if u in dist and dist[u] + cost < dist.get(v, 10**9):
                        dist[v] = dist[u] + cost
            return dist[dst]

        ans = str(_sp(s_c, mid_c) + _sp(mid_c, dst_c))
        edge_str = "، ".join(f"من {u} إلى {v} ({fn(cost)})" for u, v, cost in edges)
        prompt = (
            f"شبكة إمداد موجهة تحتوي على المسارات والتكاليف التالية: {edge_str}. "
            f"أوجد أقل تكلفة كلية دقيقة للوصول من {s_c} إلى {dst_c} بشرط إلزامي أن يمر المسار بمدينة {mid_c} (لا يجوز تجاوز {mid_c}). "
            f"وضح خطوات الحل بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"Z3_{seed:06d}",
        domain="z3_optimization",
        seed=seed,
        prompt=prompt,
        expected=ans,
        verifier_type="exact",
        meta={"variant": variant},
    )


# ---------------------------------------------------------------------------
# 7. Native Arabic Orthography & Eastern Abjad Reasoning
# ---------------------------------------------------------------------------
CLEAN_GCC_WORDS_V2_PUBLIC: tuple[str, ...] = tuple(
    w
    for w in (
        "دبي", "العين", "عجمان", "خورفكان", "الرويس", "مسقط", "صحار", "صور",
        "لوسيل", "الخور", "الريان", "الرفاع", "المحرق", "حولي", "الكويت", "الجهراء",
    )
    if all(ch in ABJAD_VALUES for ch in w) and w not in CLEAN_SAUDI_WORDS
)

CLEAN_GCC_WORDS_V2_PRIVATE: tuple[str, ...] = tuple(
    w
    for w in (
        "الميزان", "البرهان", "الحكمة", "البيان", "الرشيد", "المنهج", "التاريخ", "الفجر",
        "الخليج", "النخيل", "السحاب", "اليقين", "العزم", "المجد", "العدل", "النور",
    )
    if all(ch in ABJAD_VALUES for ch in w)
    and w not in CLEAN_SAUDI_WORDS
    and w not in CLEAN_GCC_WORDS_V2_PUBLIC
)


def _gen_arabic_orthography_abjad(rng: random.Random, seed: int) -> Episode:
    variant = rng.randrange(2)
    if is_v2_public_seed(seed):
        pool = CLEAN_GCC_WORDS_V2_PUBLIC
    elif is_v2_private_seed(seed):
        pool = CLEAN_GCC_WORDS_V2_PRIVATE
    else:
        is_test = seed >= 900_000
        # Split Saudi word pool cleanly so Abjad pairs never overlap between train & v1.0 test
        pool = CLEAN_SAUDI_WORDS[14:] if is_test else CLEAN_SAUDI_WORDS[:16]
    if variant == 0:
        # Eastern Abjad sum of 2 chosen clean Saudi words (explicitly forcing native Arabic spelling!)
        w1, w2 = rng.sample(pool, 2)
        val = sum(ABJAD_VALUES[ch] for ch in w1) + sum(ABJAD_VALUES[ch] for ch in w2)
        prompt = (
            f"باستخدام نظام حساب الجُمَّل المشرقي القياسي (ا=1، ب=2، ج=3، د=4، ه=5، و=6، ز=7، ح=8، ط=9، ي=10، "
            f"ك=20، ل=30، م=40، ن=50، س=60، ع=70، ف=80، ص=90، ق=100، ر=200، ش=300، ت=400، ث=500، خ=600، ذ=700، ض=800، ظ=900، غ=1000): "
            f"هجّئ كل كلمة حرفاً بحرف بالعربية دون إضافة أو حذف أي حرف، ثم احسب المجموع العددي الدقيق للكلمتين: «{w1}» + «{w2}». "
            f"اختم بـ `FINAL_ANSWER: <integer>`."
        )
        ans = str(val)
    else:
        # Exact Arabic letter count & weighted character sum over 3 Saudi words (anti-token-blindness)
        words = rng.sample(pool, 3)
        target_letter = rng.choice(("ا", "ل", "ر", "م", "ن", "ب"))
        total_chars = sum(len(w) for w in words)
        target_hits = sum(w.count(target_letter) for w in words)
        ans = str(total_chars + 10 * target_hits)
        words_txt = "، ".join(f"«{w}»" for w in words)
        prompt = (
            f"تأمل الكلمات العربية الثلاث التالية بدقة: {words_txt}. "
            f"احسب أولاً العدد الكلي للحروف (طول الكلمات الثلاث معاً دون المسافات)، "
            f"واحسب ثانياً عدد مرات ظهور حرف «{target_letter}» في الكلمات الثلاث معاً. "
            f"المطلوب حساب القيمة: (العدد الكلي للحروف) + (10 × عدد مرات ظهور حرف «{target_letter}»). "
            f"هجّئ كل كلمة حرفاً بحرف بالعربية ثم اختم بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"AO_{seed:06d}",
        domain="arabic_orthography_abjad",
        seed=seed,
        prompt=prompt,
        expected=ans,
        verifier_type="exact",
        meta={"variant": variant},
    )


# ---------------------------------------------------------------------------
# 8. Deterministic Multi-Constraint Arabic Instruction Following (Ar-IFEval style)
# ---------------------------------------------------------------------------
# Disjoint train (seed < 900_000) vs held-out test (seed >= 900_000) IFEval topic pools
IFEVAL_TRAIN_TOPICS = (
    ("أهمية الطاقة الشمسية في رؤية السعودية ٢٠٣٠", ("الشمسية", "الطاقة"), "البترول"),
    ("فوائد الذكاء الاصطناعي في التعليم السعودي", ("الذكاء", "التعليم"), "الألعاب"),
    ("دور الأمن السيبراني في حماية البيانات", ("الأمن", "البيانات"), "الترفيه"),
    ("تطوير السياحة الثقافية في العلا", ("السياحة", "العلا"), "التعدين"),
    ("التجارة الإلكترونية ونمو الشركات الناشئة", ("التجارة", "الشركات"), "الزراعة"),
    ("الحفاظ على المياه في المناطق الصحراوية", ("المياه", "الحفاظ"), "الثلوج"),
    ("التحول الرقمي في الخدمات الحكومية", ("التحول", "الخدمات"), "الورقية"),
    ("الابتكار في التكنولوجيا المالية والمدفوعات", ("التكنولوجيا", "المدفوعات"), "النقدية"),
    ("مستقبل النقل الذكي والقطارات الكهربائية", ("النقل", "القطارات"), "السفن"),
    ("تطوير الموانئ والخدمات اللوجستية في المملكة", ("الموانئ", "اللوجستية"), "الجبال"),
    ("ريادة الأعمال وتمكين الشباب في قطاع التقنية", ("الريادة", "التقنية"), "التقليد"),
    ("الاستدامة البيئية ومبادرة السعودية الخضراء", ("الاستدامة", "الخضراء"), "التلوث"),
    ("تطبيقات الحوسبة السحابية في المؤسسات", ("السحابية", "المؤسسات"), "الأقراص"),
    ("التعليم الهندسي وبناء الكفاءات الوطنية", ("الهندسي", "الكفاءات"), "الكسل"),
    ("الرعاية الصحية الرقمية والتطبيب عن بُعد", ("الصحية", "الرقمية"), "التأخير"),
    ("الزراعة الذكية وتقنيات الري الحديث", ("الزراعة", "الري"), "الجفاف"),
)

IFEVAL_TEST_TOPICS = (
    ("استكشاف الفضاء وصناعة الأقمار الصناعية", ("الفضاء", "الأقمار"), "البحار"),
    ("المدن الذكية وتصميم البنية التحتية المستدامة", ("الذكية", "المستدامة"), "الازدحام"),
    ("توطين الصناعات المتقدمة وسلاسل الإمداد", ("الصناعات", "الإمداد"), "الاستيراد"),
    ("الهيدروجين الأخضر ومستقبل تصدير الطاقة", ("الهيدروجين", "الأخضر"), "الفحم"),
    ("حوكمة البيانات والخصوصية في الأنظمة السحابية", ("حوكمة", "الخصوصية"), "الفوضى"),
    ("التحليل المالي وإدارة المخاطر في المصارف", ("المالي", "المخاطر"), "العشوائية"),
    ("الروبوتات الصناعية وأتمتة خطوط الإنتاج", ("الروبوتات", "الإنتاج"), "الأعطال"),
    ("تطوير المتاحف الرقمية وحفظ التراث العربي", ("المتاحف", "التراث"), "النسيان"),
    ("تقنيات تحلية المياه باستخدام الطاقة المتجددة", ("تحلية", "المتجددة"), "الهدر"),
    ("الأمن الغذائي والابتكار في سلاسل التبريد", ("الغذائي", "التبريد"), "التلف"),
)

IFEVAL_V2_PUBLIC_TOPICS = (
    ("تطوير البنية التحتية للحوسبة الفائقة في الخليج", ("الحوسبة", "الخليج"), "التوقف"),
    ("الاستثمار في الطاقة الجوفية وتخزين البطاريات", ("البطاريات", "الطاقة"), "الانقطاع"),
    ("حوكمة نماذج الذكاء الاصطناعي التوليدي السيادية", ("حوكمة", "السيادية"), "العشوائية"),
    ("تحسين كفاءة سلاسل التوريد البحرية في الخليج", ("التوريد", "البحرية"), "التكدس"),
    ("دور البرمجيات مفتوحة المصدر في التعليم التقني", ("البرمجيات", "التقني"), "الاحتكار"),
    ("الابتكار في المدفوعات العابرة للحدود الخليجية", ("المدفوعات", "الخليجية"), "التعقيد"),
    ("تطبيقات الاستشعار عن بُعد في مراقبة الصحراء", ("الاستشعار", "الصحراء"), "الإهمال"),
    ("بناء المكتبات الرقمية للعلوم العربية التراثية", ("المكتبات", "العربية"), "الضياع"),
    ("تطوير معايير الأمن السحابي للمؤسسات المالية", ("السحابي", "المالية"), "الثغرات"),
    ("أتمتة الموانئ الجافة والسكك الحديدية الإقليمية", ("الموانئ", "الحديدية"), "البطء"),
)

IFEVAL_V2_PRIVATE_TOPICS = (
    ("توسيع شبكات الألياف الضوئية في المناطق النائية", ("الألياف", "الضوئية"), "الانفصال"),
    ("دور التحليل الكمي في إدارة الصناديق السيادية", ("الكمي", "السيادية"), "المجازفة"),
    ("ابتكارات العمارة البيئية وتبريد المدن الصحراوية", ("العمارة", "الصحراوية"), "الاختناق"),
    ("تطوير منظومات الإنذار المبكر للطقس والسيول", ("الإنذار", "الطقس"), "المفاجأة"),
    ("رقمنة السجلات العقارية وتوثيق الملكية الذكية", ("العقارية", "الملكية"), "التزوير"),
    ("توطين تقنيات التصنيع الإضافي والطباعة ثلاثية الأبعاد", ("التصنيع", "الطباعة"), "الهدر"),
    ("حماية التنوع البحري والشعاب المرجانية في الخليج", ("البحري", "المرجانية"), "التجريف"),
    ("تطوير أنظمة الترجمة الفورية للمحتوى العلمي", ("الترجمة", "العلمي"), "الغموض"),
)

IFEVAL_JSON_SCHEMAS = (
    ["العنوان", "النقاط", "الخلاصة"],
    ["الموضوع", "التوصيات", "النتيجة"],
    ["الاسم", "العناصر", "الملخص"],
)


def _gen_arabic_ifeval_constraints(rng: random.Random, seed: int) -> Episode:
    if is_v2_public_seed(seed):
        pool = IFEVAL_V2_PUBLIC_TOPICS
        topic, req_words, forbidden_word = pool[seed % len(pool)]
        mode = (seed // len(pool)) % 3
    elif is_v2_private_seed(seed):
        pool = IFEVAL_V2_PRIVATE_TOPICS
        topic, req_words, forbidden_word = pool[seed % len(pool)]
        mode = (seed // len(pool)) % 3
    else:
        pool = IFEVAL_TEST_TOPICS if seed >= 900_000 else IFEVAL_TRAIN_TOPICS
        topic, req_words, forbidden_word = rng.choice(pool)
        mode = rng.randrange(3)

    if mode == 0:
        n_bullets = rng.choice((3, 4, 5))
        end_phrase = rng.choice(("انتهى الملخص.", "والله ولي التوفيق.", "تم إعداد التقرير بنجاح.", "نهاية الإجابة."))
        constraints = {
            "exact_bullets": n_bullets,
            "required_words": list(req_words),
            "forbidden_words": [forbidden_word],
            "exact_ending": end_phrase,
        }
        prompt = (
            f"اكتب ملخصاً عربياً موجزاً حول «{topic}» مع الالتزام الصارم بجميع القيود التالية:\n"
            f"1) يجب أن يحتوي النص على {n_bullets} نقاط بالضبط تبدأ كل نقطة بالرمز `- ` في سطر مستقل.\n"
            f"2) يجب تضمين الكلمتين التاليتين: «{req_words[0]}» و«{req_words[1]}».\n"
            f"3) يُمنع تماماً استخدام كلمة «{forbidden_word}» في أي موضع.\n"
            f"4) يجب أن ينتهي ردك بالكامل بالعبارة الدقيقة التالية في آخر سطر دون أي نص بعدها: {end_phrase}"
        )
    elif mode == 1:
        # Strict JSON output with exact keys + forbidden word + exact list length
        n_items = rng.choice((3, 4, 5))
        keys = rng.choice(IFEVAL_JSON_SCHEMAS)
        constraints = {
            "json_only": True,
            "required_json_keys": keys,
            "json_list_key": keys[1],
            "json_list_len": n_items,
            "required_words": [req_words[0]],
            "forbidden_words": [forbidden_word],
        }
        prompt = (
            f"أجب عن موضوع «{topic}» بصيغة JSON صالحة فقط (دون أي نص خارج كتلة JSON) مع الالتزام بالقيود التالية:\n"
            f"1) يجب أن يحتوي كائن JSON على المفاتيح الثلاثة التالية بالضبط: \"{keys[0]}\"، \"{keys[1]}\"، \"{keys[2]}\".\n"
            f"2) قيمة المفتاح \"{keys[1]}\" يجب أن تكون قائمة (Array) تحتوي على {n_items} عناصر نصية عربية بالضبط.\n"
            f"3) يجب أن ترد كلمة «{req_words[0]}» داخل النص، ويُمنع تماماً ورود كلمة «{forbidden_word}»."
        )
    else:
        # Exact paragraph count separated by blank lines + word count window + title markers <<...>>
        n_paras = rng.choice((2, 3))
        min_w = rng.choice((30, 35, 40)) if n_paras == 2 else rng.choice((45, 50, 55))
        max_w = min_w + rng.choice((65, 75, 85))
        constraints = {
            "has_angle_title": True,
            "exact_paragraphs": n_paras,
            "min_words": min_w,
            "max_words": max_w,
            "required_words": list(req_words),
            "forbidden_words": [forbidden_word],
        }
        prompt = (
            f"اكتب نصاً عربياً حول «{topic}» مع الالتزام الصارم بجميع القيود التالية:\n"
            f"1) ابدأ بعنوان محصور بين علامتي التنصيص المزدوجتين بهذا الشكل بالضبط: <<العنوان هنا>> في الفقرة الأولى.\n"
            f"2) قسّم إجابتك إلى {n_paras} فقرات بالضبط مفصولة بسطر فارغ واحد بين كل فقرة وأخرى.\n"
            f"3) يجب أن يتراوح العدد الإجمالي للكلمات بين {min_w} و{max_w} كلمة.\n"
            f"4) يجب تضمين الكلمتين «{req_words[0]}» و«{req_words[1]}»، ويُمنع تماماً استخدام كلمة «{forbidden_word}»."
        )

    return Episode(
        id=f"IF_{seed:06d}",
        domain="arabic_ifeval_constraints",
        seed=seed,
        prompt=prompt,
        expected=json.dumps(constraints, ensure_ascii=False),
        verifier_type="ifeval",
        meta={"mode": mode, "constraints": constraints},
    )


def verify_ifeval_constraints(raw_response: str, constraints_json: str) -> VerifyResult:
    """Strict, deterministic Python verifier for multi-constraint Arabic instruction following."""
    constraints = json.loads(constraints_json)
    text = raw_response.strip()
    if not text:
        return VerifyResult(False, "empty", constraints_json, "Empty response.")

    failures: list[str] = []

    for w in constraints.get("required_words", []):
        if w not in text:
            failures.append(f"missing required word `{w}`")

    for w in constraints.get("forbidden_words", []):
        if w in text:
            failures.append(f"used forbidden word `{w}`")

    if "exact_bullets" in constraints:
        bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[-•*]\s+\S", ln)]
        # Prefer strict `- ` per prompt
        dash_bullets = [ln for ln in text.splitlines() if re.match(r"^\s*-\s+\S", ln)]
        if len(dash_bullets) != constraints["exact_bullets"]:
            failures.append(f"expected {constraints['exact_bullets']} `- ` bullets, found {len(dash_bullets)} (all bullets={len(bullets)})")

    if "exact_ending" in constraints:
        exp_end = constraints["exact_ending"]
        if not text.rstrip().endswith(exp_end):
            failures.append(f"response must end with exact phrase `{exp_end}`")

    if constraints.get("json_only"):
        cleaned = text
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cleaned = m.group(1).strip()
        try:
            obj = json.loads(cleaned)
            if not isinstance(obj, dict):
                failures.append("JSON root must be an object")
            else:
                req_keys = set(constraints.get("required_json_keys", []))
                if set(obj.keys()) != req_keys:
                    failures.append(f"JSON keys mismatch: got {sorted(obj.keys())}, expected {sorted(req_keys)}")
                lk = constraints.get("json_list_key")
                if lk and (not isinstance(obj.get(lk), list) or len(obj.get(lk)) != constraints.get("json_list_len")):
                    failures.append(f"JSON key `{lk}` must be list of length {constraints.get('json_list_len')}")
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            failures.append(f"invalid JSON: {exc}")

    if constraints.get("has_angle_title") and not re.search(r"<<[^<>\n]{2,120}>>", text):
        failures.append("missing <<title>> marker")

    if "exact_paragraphs" in constraints:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != constraints["exact_paragraphs"]:
            failures.append(f"expected {constraints['exact_paragraphs']} paragraphs, found {len(paras)}")

    if "min_words" in constraints or "max_words" in constraints:
        wc = len(re.findall(r"\S+", text))
        if wc < constraints.get("min_words", 0) or wc > constraints.get("max_words", 10**9):
            failures.append(f"word count {wc} outside [{constraints.get('min_words')}, {constraints.get('max_words')}]")

    if not failures:
        return VerifyResult(True, "all_constraints_satisfied", constraints_json, "All IFEval constraints satisfied.")
    return VerifyResult(
        False,
        "; ".join(failures),
        constraints_json,
        "IFEVAL_FAIL: " + "; ".join(failures),
    )


GENERATORS = {
    "qudrat_multi_step": _gen_qudrat_multi_step,
    "number_theory_mod": _gen_number_theory_mod,
    "combinatorics_prob": _gen_combinatorics_prob,
    "saudi_zatca_finance": _gen_saudi_zatca_finance,
    "saudi_labor_mirath_zakat": _gen_saudi_labor_mirath_zakat,
    "z3_optimization": _gen_z3_optimization,
    "arabic_orthography_abjad": _gen_arabic_orthography_abjad,
    "arabic_ifeval_constraints": _gen_arabic_ifeval_constraints,
    "uae_corporate_tax_vat": generate_uae_corporate_tax_vat,
    "uae_labor_eosb": generate_uae_labor_eosb,
    "qatar_labor_finance": generate_qatar_labor_finance,
    "gcc_kuwait_bahrain_oman": generate_gcc_kuwait_bahrain_oman,
    "arabic_dialect_z3_logic": generate_arabic_dialect_z3_logic,
    "arabic_competition_algebra": generate_arabic_competition_algebra,
    "arabic_diacritics_morphology": generate_arabic_diacritics_morphology,
    "arabic_coding_tcw": generate_arabic_coding_tcw,
    "arabic_ifeval_v2": generate_arabic_ifeval_v2,
    "rtl_agentic_tool_use": generate_rtl_agentic_tool_use,
}


def generate_episode(domain: str, seed: int) -> Episode:
    if domain not in GENERATORS:
        raise ValueError(f"Unknown domain: {domain}. Choose from {DOMAINS}")
    rng = random.Random(seed)
    return GENERATORS[domain](rng, seed)


def generate_split(
    *,
    per_domain: int,
    seed_offset: int,
    domains: tuple[str, ...] = DOMAINS,
    domain_stride: int = 10_000,
) -> list[Episode]:
    """Generate a balanced deterministic split with guaranteed zero overlap across disjoint seed offsets."""
    episodes: list[Episode] = []
    for d_idx, dom in enumerate(domains):
        for i in range(per_domain):
            seed = seed_offset + d_idx * domain_stride + i
            episodes.append(generate_episode(dom, seed))
    return episodes


def generate_v1_1_test_split(
    *,
    per_domain: int = 20,
    seed_offset: int = PUBLIC_TEST_SEED_OFFSET,
) -> list[Episode]:
    """Generate the canonical MizanBench-Test v1.1 split (220 items: 160 v1.0 + 60 UAE/Qatar)."""
    return generate_split(per_domain=per_domain, seed_offset=seed_offset, domains=DOMAINS_V1_1)


def generate_gcc_new_split(
    *,
    per_domain: int = 20,
    seed_offset: int = PUBLIC_TEST_SEED_OFFSET,
) -> list[Episode]:
    """Generate the exact 60 new UAE/Qatar episodes aligned to their canonical v1.1 indices (8, 9, 10)."""
    episodes: list[Episode] = []
    for dom in DOMAINS_V1_1_NEW:
        d_idx = DOMAINS_V1_1.index(dom)
        for i in range(per_domain):
            seed = seed_offset + d_idx * 10_000 + i
            episodes.append(generate_episode(dom, seed))
    return episodes


def generate_v2_public_split(
    *,
    per_domain: int = 20,
    seed_offset: int = V2_PUBLIC_SEED_OFFSET,
    domains: tuple[str, ...] = DOMAINS_V2_0,
) -> list[Episode]:
    """Generate the canonical MizanBench v2.0 public release split (18 domains x 20 = 360 items).

    Uses odd-thousand 2,000-stride seeds strictly inside `[950,000 .. 999,999]`, mathematically
    disjoint from train (`<= 799,999`), v1.0/v1.1 public (`900k..1000k` even 10k), and v2.0
    offline private holdout (`>= 1,100,000`).
    """
    episodes: list[Episode] = []
    for dom in domains:
        d_idx = DOMAINS_V2_0.index(dom)
        for i in range(per_domain):
            seed = seed_offset + d_idx * V2_DOMAIN_STRIDE + i
            if not (V2_PUBLIC_SEED_MIN <= seed <= V2_PUBLIC_SEED_MAX):
                raise ValueError(f"v2.0 public seed {seed} outside [{V2_PUBLIC_SEED_MIN}, {V2_PUBLIC_SEED_MAX}]")
            episodes.append(generate_episode(dom, seed))
    return episodes


def generate_v2_new_split(
    *,
    per_domain: int = 20,
    seed_offset: int = V2_PUBLIC_SEED_OFFSET,
) -> list[Episode]:
    """Generate the 140 brand-new v2.0 domain items aligned to their canonical v2.0 indices (11..17)."""
    return generate_v2_public_split(per_domain=per_domain, seed_offset=seed_offset, domains=DOMAINS_V2_NEW)


def generate_v2_private_holdout_split(
    *,
    per_domain: int = 10,
    quarter: int = 1,
    domains: tuple[str, ...] = DOMAINS_V2_0,
) -> list[Episode]:
    """Generate the strictly offline quarterly rotating private holdout split (18 x 10 = 180 items, seeds >= 1,100,000).

    NEVER commit or push generated private holdout JSONL/items to any public repository or HF dataset.
    """
    if quarter < 1:
        raise ValueError("quarter must be >= 1")
    base_offset = V2_PRIVATE_SEED_OFFSET + (quarter - 1) * V2_QUARTER_STRIDE
    episodes: list[Episode] = []
    for dom in domains:
        d_idx = DOMAINS_V2_0.index(dom)
        for i in range(per_domain):
            seed = base_offset + d_idx * V2_DOMAIN_STRIDE + i
            episodes.append(generate_episode(dom, seed))
    return episodes


def verify_episode(ep: Episode, raw_response: str) -> VerifyResult:
    if ep.verifier_type == "ifeval":
        return verify_ifeval_constraints(raw_response, ep.expected)
    if ep.verifier_type == "ifeval_v2":
        return verify_ifeval_v2(raw_response, ep.expected)
    if ep.verifier_type == "code_tcw":
        return verify_code_tcw(raw_response, ep.expected)
    if ep.verifier_type == "rtl_agent":
        return verify_rtl_agent_tool_use(raw_response, ep.expected)
    return verify_exact_rational(raw_response, ep.expected)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic MizanBench splits.")
    parser.add_argument(
        "--split",
        choices=("v2.0", "v2.0_new", "v2.0_private", "v1.1", "gcc_new", "v1.0"),
        default="v2.0",
        help="Which split to generate (default: v2.0 = 360 public items across 18 domains).",
    )
    parser.add_argument("--per-domain", type=int, default=20, help="Episodes per domain (default: 20; 10 for private).")
    parser.add_argument("--quarter", type=int, default=1, help="Quarter index (>=1) for v2.0_private rotation.")
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=None,
        help="Optional explicit seed offset override.",
    )
    parser.add_argument("--jsonl", action="store_true", help="Emit episodes as JSONL to stdout.")
    args = parser.parse_args()

    if args.split == "v2.0":
        eps = generate_v2_public_split(
            per_domain=args.per_domain,
            seed_offset=args.seed_offset if args.seed_offset is not None else V2_PUBLIC_SEED_OFFSET,
        )
    elif args.split == "v2.0_new":
        eps = generate_v2_new_split(
            per_domain=args.per_domain,
            seed_offset=args.seed_offset if args.seed_offset is not None else V2_PUBLIC_SEED_OFFSET,
        )
    elif args.split == "v2.0_private":
        pd = args.per_domain if args.per_domain != 20 else 10
        eps = generate_v2_private_holdout_split(per_domain=pd, quarter=args.quarter)
    elif args.split == "gcc_new":
        eps = generate_gcc_new_split(
            per_domain=args.per_domain,
            seed_offset=args.seed_offset if args.seed_offset is not None else PUBLIC_TEST_SEED_OFFSET,
        )
    elif args.split == "v1.0":
        eps = generate_split(
            per_domain=args.per_domain,
            seed_offset=args.seed_offset if args.seed_offset is not None else PUBLIC_TEST_SEED_OFFSET,
            domains=DOMAINS_V1_0,
        )
    else:
        eps = generate_v1_1_test_split(
            per_domain=args.per_domain,
            seed_offset=args.seed_offset if args.seed_offset is not None else PUBLIC_TEST_SEED_OFFSET,
        )

    if args.jsonl:
        for ep in eps:
            print(json.dumps(ep.to_dict(), ensure_ascii=False))
    else:
        print(f"Generated {len(eps)} episodes for split={args.split}")


if __name__ == "__main__":
    _cli()
