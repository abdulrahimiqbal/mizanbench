"""Shared schema, numeral formatting, Arabic grammar helpers, and disjoint seed-band utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

WESTERN_TO_ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

UAE_EMIRATES: tuple[str, ...] = (
    "أبوظبي",
    "دبي",
    "الشارقة",
    "عجمان",
    "رأس الخيمة",
    "الفجيرة",
)

UAE_FREE_ZONES: tuple[str, ...] = (
    "سوق أبوظبي العالمي",
    "مركز دبي المالي العالمي",
    "مركز دبي للسلع المتعددة",
    "مدينة مصدر الحرة",
    "المنطقة الحرة لجبل علي",
    "المنطقة الحرة بمطار دبي",
)

QATAR_CITIES: tuple[str, ...] = (
    "الدوحة",
    "لوسيل",
    "الوكرة",
    "الخور",
    "الريان",
    "مسيعيد",
)

# Gender-tagged (name, is_female) pan-Arab private-sector employee pools for natural MSA agreement
UAE_EMPLOYEES: tuple[tuple[str, bool], ...] = (
    ("طارق", False),
    ("سلمى", True),
    ("عمر", False),
    ("ليلى", True),
    ("كريم", False),
    ("نادية", True),
    ("يوسف", False),
    ("رنا", True),
    ("سامي", False),
    ("دينا", True),
)

QATAR_EMPLOYEES: tuple[tuple[str, bool], ...] = (
    ("ماجد", False),
    ("ريم", True),
    ("وليد", False),
    ("هالة", True),
    ("نبيل", False),
    ("سارة", True),
    ("باسل", False),
    ("منى", True),
    ("زياد", False),
    ("لينا", True),
)


@dataclass(frozen=True)
class Episode:
    id: str
    domain: str
    seed: int
    prompt: str
    expected: str
    verifier_type: str  # "exact" | "ifeval"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fmt_num(n: int, use_arabic_digits: bool) -> str:
    """Format an integer using Western (0-9) or Arabic-Indic (٠-٩) digits."""
    s = str(n)
    return s.translate(WESTERN_TO_ARABIC) if use_arabic_digits else s


def fmt_rational(val: Fraction) -> str:
    """Format an exact Fraction as an integer string or canonical reduced p/q."""
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def fmt_ar_years(n: int, ar_dig: bool) -> str:
    """Format years in grammatical MSA (oblique/genitive after لمدة / بعد)."""
    if n == 1:
        return "سنة واحدة"
    if n == 2:
        return "سنتين"
    if 3 <= n <= 10:
        return f"{fmt_num(n, ar_dig)} سنوات"
    return f"{fmt_num(n, ar_dig)} سنة"


def fmt_ar_months(n: int, ar_dig: bool) -> str:
    """Format months in grammatical MSA (oblique/genitive)."""
    if n == 1:
        return "شهر واحد"
    if n == 2:
        return "شهرين"
    if 3 <= n <= 10:
        return f"{fmt_num(n, ar_dig)} أشهر"
    return f"{fmt_num(n, ar_dig)} شهراً"


def fmt_ar_weeks(n: int, ar_dig: bool) -> str:
    """Format weeks in grammatical MSA (oblique/genitive)."""
    if n == 1:
        return "أسبوع واحد"
    if n == 2:
        return "أسبوعين"
    if 3 <= n <= 10:
        return f"{fmt_num(n, ar_dig)} أسابيع"
    return f"{fmt_num(n, ar_dig)} أسبوعاً"


def fmt_ar_days(n: int, ar_dig: bool) -> str:
    """Format days in grammatical MSA (oblique/genitive)."""
    if n == 1:
        return "يوم واحد"
    if n == 2:
        return "يومين"
    if 3 <= n <= 10:
        return f"{fmt_num(n, ar_dig)} أيام"
    return f"{fmt_num(n, ar_dig)} يوماً"


def fmt_ar_duration(years: int, months: int, ar_dig: bool) -> str:
    """Format a years+months duration naturally in MSA."""
    if years == 0:
        return fmt_ar_months(months, ar_dig)
    if months == 0:
        if years == 1:
            return "سنة كاملة"
        if years == 2:
            return "سنتين كاملتين"
        return f"{fmt_ar_years(years, ar_dig)} كاملة"
    return f"{fmt_ar_years(years, ar_dig)} و{fmt_ar_months(months, ar_dig)}"


def seed_band(seed: int) -> int:
    """Partition seeds into 3 mathematically disjoint bands across train/test/holdout.

    - Band 0 (Train): seeds < 900,000 (standard train range 0 .. 799,999)
    - Band 1 (Public held-out v1.1 test): 900,000..949,999 and 980,000..1,019,999
      (covers both direct DOMAINS_V1_1_NEW calls and canonical d_idx=8,9,10 at seed_offset=900,000)
    - Band 2 (Private quarterly holdout): 950,000..979,999 and >= 1,020,000
      (covers both direct DOMAINS_V1_1_NEW calls and canonical d_idx=8,9,10 at seed_offset=950,000+)
    """
    if seed < 900_000:
        return 0
    if (900_000 <= seed < 950_000) or (980_000 <= seed < 1_020_000):
        return 1
    return 2
