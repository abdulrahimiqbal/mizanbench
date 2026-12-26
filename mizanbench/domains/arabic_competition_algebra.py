"""Arabic Competition Mathematics & Exact Symbolic Algebra (MizanBench v2.0).

Designed specifically to challenge frontier reasoning LLMs beyond v1.1 saturation with
zero-float (`fractions.Fraction`) competition-grade algebra, recurrences, telescoping series,
lattice polygon geometry (Shoelace + Pick's Theorem), and functional equations:

  0. Cubic Vieta Power Sums & Reciprocal Root Squares (exact Fraction).
  1. Large-N Modular Linear Recurrence (`a_N mod M` for N in 500..40,000 via matrix exponentiation).
  2. Telescoping Rational Series (exact reduced Fraction `p/q`).
  3. Convex Lattice Polygon Geometry: exact `2 * Area + InteriorLatticePoints` via Shoelace & Pick's Theorem.
  4. Functional Involution System `c1*f(x) + c2*f(k - x) = p*x^2 + q*x + r` -> exact rational `f(x0)`.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

from mizanbench.domains._common import Episode, fmt_num, fmt_rational, seed_band_v2

DOMAIN_NAME = "arabic_competition_algebra"


def _mat_mul_mod(a: list[list[int]], b: list[list[int]], mod: int) -> list[list[int]]:
    return [
        [
            (a[0][0] * b[0][0] + a[0][1] * b[1][0]) % mod,
            (a[0][0] * b[0][1] + a[0][1] * b[1][1]) % mod,
        ],
        [
            (a[1][0] * b[0][0] + a[1][1] * b[1][0]) % mod,
            (a[1][0] * b[0][1] + a[1][1] * b[1][1]) % mod,
        ],
    ]


def _mat_pow_mod(mat: list[list[int]], exp: int, mod: int) -> list[list[int]]:
    res = [[1, 0], [0, 1]]
    base = [[mat[0][0] % mod, mat[0][1] % mod], [mat[1][0] % mod, mat[1][1] % mod]]
    e = exp
    while e > 0:
        if e & 1:
            res = _mat_mul_mod(res, base, mod)
        base = _mat_mul_mod(base, base, mod)
        e >>= 1
    return res


def _recurrence_mod(a0: int, a1: int, p: int, q: int, n: int, mod: int) -> int:
    if n == 0:
        return a0 % mod
    if n == 1:
        return a1 % mod
    m = _mat_pow_mod([[p, q], [1, 0]], n - 1, mod)
    return (m[0][0] * a1 + m[0][1] * a0) % mod


def _fmt_signed_term(coeff: int, var_str: str, ar_dig: bool) -> str:
    sign = "+" if coeff >= 0 else "-"
    mag = abs(coeff)
    mag_str = "" if (mag == 1 and var_str) else fmt_num(mag, ar_dig)
    return f" {sign} {mag_str}{var_str}"


def generate_arabic_competition_algebra(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic, zero-float Arabic competition algebra episode."""
    ar_dig = rng.random() < 0.40

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band_v2(seed)
    variant = seed % 5

    if variant == 0:
        # Cubic Vieta power sum: r1^3 + r2^3 + r3^3 OR 1/r1^2 + 1/r2^2 + 1/r3^2
        # Equation: x^3 + a*x^2 + b*x + c = 0 (s1 = -a, s2 = b, s3 = -c)
        # Note: r1^3 + r2^3 + r3^3 = s1^3 - 3*s1*s2 + 3*s3
        #       1/r1^2 + 1/r2^2 + 1/r3^2 = (s2^2 - 2*s1*s3) / s3^2
        a = rng.choice((-1, 1)) * (4 * rng.randint(1, 3) + band)
        if a == 0:
            a = 3
        b = rng.choice((-1, 1)) * rng.randint(2, 14)
        c = rng.choice((-1, 1)) * rng.randint(2, 11)
        s1 = Fraction(-a)
        s2 = Fraction(b)
        s3 = Fraction(-c)
        sub = (seed // 5) % 2
        poly_str = f"س^3{_fmt_signed_term(a, 'س^2', ar_dig)}{_fmt_signed_term(b, 'س', ar_dig)}{_fmt_signed_term(c, '', ar_dig)} = 0"
        if sub == 0:
            ans = s1**3 - 3 * s1 * s2 + 3 * s3
            expr_txt = "ر١^٣ + ر٢^٣ + ر٣^٣"
        else:
            ans = (s2**2 - 2 * s1 * s3) / (s3**2)
            expr_txt = "١/(ر١^٢) + ١/(ر٢^٢) + ١/(ر٣^٢)"
        ans_str = fmt_rational(ans)
        meta = {"variant": variant, "regime": "vieta_cubic_power_sum", "sub": sub, "arabic_digits": ar_dig}
        prompt = (
            f"لتكن ر١، ر٢، ر٣ جذور المعادلة التكعيبية (الحقيقية أو المركبة): {poly_str}. "
            f"باستخدام صيغ فييتا (دون الحاجة لإيجاد الجذور منفردة)، احسب القيمة الدقيقة للمقدار: {expr_txt} "
            f"(عدداً صحيحاً أو كسراً مبسطاً p/q). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    elif variant == 1:
        # Large-N modular linear recurrence (requires matrix exponentiation or cycle length mod p)
        a0 = rng.randint(1, 7)
        a1 = rng.randint(2, 9)
        p = rng.randint(2, 6)
        q = rng.randint(1, 5)
        mod = rng.choice((13, 17, 19, 23, 29, 31, 37))
        n_idx = (4 * rng.randint(250, 9500) + band)  # 1,000 .. 38,003
        ans_int = _recurrence_mod(a0, a1, p, q, n_idx, mod)
        ans_str = str(ans_int)
        meta = {"variant": variant, "regime": "modular_linear_recurrence", "n": n_idx, "mod": mod, "arabic_digits": ar_dig}
        prompt = (
            f"تُعرّف المتتالية الصحيحة بالعلاقة التكرارية: أ(٠) = {fn(a0)}، أ(١) = {fn(a1)}، "
            f"و أ(ن) = {fn(p)} × أ(ن - ١) + {fn(q)} × أ(ن - ٢) لكل ن ≥ ٢. "
            f"أوجد باقي قسمة الحد أ({fn(n_idx)}) عند قسمته على العدد الأولي {fn(mod)} بدقة "
            f"(استخدم الرفع الأسي للمصفوفات أو دورية البواقي بترديد {fn(mod)}). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 2:
        # Telescoping rational series -> exact reduced Fraction p/q
        d = rng.choice((2, 3, 4, 5))
        e = rng.randint(1, d - 1) if d > 1 else 1
        c = rng.randint(1, 7)
        k_start = 4 * rng.randint(1, 6) + band + 1
        k_end = k_start + rng.randint(15, 65)
        # sum_{k=k_start}^{k_end} c / ((d*k + e)*(d*k + e + d))
        # = (c / d) * (1 / (d*k_start + e) - 1 / (d*(k_end + 1) + e))
        direct_sum = sum(
            (Fraction(c, (d * k + e) * (d * k + e + d)) for k in range(k_start, k_end + 1)),
            Fraction(0),
        )
        closed_sum = Fraction(c, d) * (
            Fraction(1, d * k_start + e) - Fraction(1, d * (k_end + 1) + e)
        )
        assert direct_sum == closed_sum
        ans_str = fmt_rational(closed_sum)
        meta = {"variant": variant, "regime": "telescoping_rational_series", "arabic_digits": ar_dig}
        prompt = (
            f"احسب المجموع التلسكوبي الدقيق (على صورة كسر مبسط p/q) للمتسلسلة المنتهية:\n"
            f"مجموع {fn(c)} / (({fn(d)}ك + {fn(e)})({fn(d)}ك + {fn(e + d)})) "
            f"من ك = {fn(k_start)} إلى ك = {fn(k_end)}. "
            f"وضح خطوات التفكيك إلى كسور جزئية بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: p/q`."
        )

    elif variant == 3:
        # Convex Lattice Quadrilateral: Shoelace 2*Area + Pick's Theorem Interior Lattice Points
        # Construct guaranteed strictly convex CCW quad with band-disjoint vertex coordinates
        x0 = 0
        y0 = 0
        x1 = 4 * rng.randint(2, 6) + band + 2  # (x1, 0)
        y1 = rng.randint(0, 3)
        x2 = x1 + rng.randint(1, 5)
        y2 = y1 + rng.randint(4, 10)
        x3 = rng.randint(-3, 2)
        y3 = y2 + rng.randint(1, 5)
        pts = [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]
        # Verify strictly CCW convexity (all cross products > 0)
        crosses = []
        for i in range(4):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % 4]
            cx, cy = pts[(i + 2) % 4]
            crosses.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
        if not all(cr > 0 for cr in crosses):
            pts = [(0, 0), (x1, 1), (x1 - 1, y2), (1, y2 - 1)]
        twice_area = abs(
            sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))
        )
        boundary = sum(
            math.gcd(abs(pts[(i + 1) % 4][0] - pts[i][0]), abs(pts[(i + 1) % 4][1] - pts[i][1]))
            for i in range(4)
        )
        # Pick's theorem: 2*Area = 2*I + B - 2  =>  I = (2*Area - B + 2) // 2
        assert (twice_area - boundary + 2) % 2 == 0
        interior = (twice_area - boundary + 2) // 2
        ans_int = twice_area + interior
        ans_str = str(ans_int)
        pts_txt = "، ".join(f"({fn(px)}، {fn(py)})" for px, py in pts)
        meta = {
            "variant": variant,
            "regime": "shoelace_picks_lattice_geometry",
            "twice_area": twice_area,
            "boundary": boundary,
            "interior": interior,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"مضلع رباعي محدب رؤوسه بالترتيب العكسي لعقارب الساعة هي النقاط الشبكية: {pts_txt}. "
            f"باستخدام صيغة رباط الحذاء (Shoelace) ومبرهنة بيك (Pick's Theorem: المساحة = د + ح/٢ - ١ حيث د عدد النقاط الصحيحة الداخلية و ح عدد النقاط الصحيحة على المحيط)، "
            f"احسب بدقة القيمة الصحيحة: (٢ × مساحة المضلع) + (عدد النقاط الشبكية الصحيحة الواقعة تماماً داخل المضلع د). "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    else:
        # Functional involution system: c1 * f(x) + c2 * f(k - x) = p*x^2 + q*x + r -> exact rational f(x0)
        c1 = rng.randint(2, 6)
        c2 = rng.randint(1, 5)
        while abs(c1) == abs(c2):
            c2 = rng.randint(1, 6)
        k = rng.randint(4, 12)
        p = rng.randint(1, 5)
        q = rng.randint(-6, 8)
        r = rng.randint(1, 15)
        x0 = 4 * rng.randint(1, 5) + band
        if 2 * x0 == k:
            x0 += 1

        # At x = x0:      c1 * f(x0) + c2 * f(k - x0) = rhs1
        # At x = k - x0:  c2 * f(x0) + c1 * f(k - x0) = rhs2
        # => (c1^2 - c2^2) * f(x0) = c1 * rhs1 - c2 * rhs2
        rhs1 = p * x0 * x0 + q * x0 + r
        y0 = k - x0
        rhs2 = p * y0 * y0 + q * y0 + r
        ans = Fraction(c1 * rhs1 - c2 * rhs2, c1 * c1 - c2 * c2)
        ans_str = fmt_rational(ans)
        rhs_txt = f"{fn(p)}س^2{_fmt_signed_term(q, 'س', ar_dig)}{_fmt_signed_term(r, '', ar_dig)}"
        meta = {"variant": variant, "regime": "functional_involution_system", "arabic_digits": ar_dig}
        prompt = (
            f"تحقق الدالة د(س) المعادلة الدالية التالية لجميع الأعداد الحقيقية س:\n"
            f"{fn(c1)} × د(س) + {fn(c2)} × د({fn(k)} - س) = {rhs_txt}.\n"
            f"أوجد القيمة الدقيقة لـ د({fn(x0)}) على صورة عدد صحيح أو كسر مبسط p/q. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <exact integer or p/q>`."
        )

    return Episode(
        id=f"CA_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=ans_str,
        verifier_type="exact",
        meta=meta,
    )
