"""Diagnostics for cross-lingual chain-of-thought (Arabic vs English ratio) in HUMAIN M3."""

from __future__ import annotations

import re


def analyze_cot_language(reasoning_text: str) -> dict[str, object]:
    """Measure exact Arabic vs Latin character share in a model's `reasoning_content`."""
    ar_chars = len(re.findall(r"[\u0600-\u06FF]", reasoning_text))
    en_chars = len(re.findall(r"[A-Za-z]", reasoning_text))
    total = ar_chars + en_chars
    if total == 0:
        return {"ar_ratio": 0.0, "en_ratio": 0.0, "dominant_lang": "none", "ar_chars": 0, "en_chars": 0}
    ar_ratio = round(ar_chars / total, 3)
    en_ratio = round(en_chars / total, 3)
    dom = "arabic" if ar_ratio >= 0.6 else "english" if en_ratio >= 0.6 else "mixed"
    return {
        "ar_ratio": ar_ratio,
        "en_ratio": en_ratio,
        "dominant_lang": dom,
        "ar_chars": ar_chars,
        "en_chars": en_chars,
    }
