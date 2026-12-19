"""Deterministic <think> response parsing and language-purity RLVR rewards for Track 1.

Supports symmetric controlled ablations comparing:
  - Native-Arabic internal reasoning (`target_think_lang="ar"`, `ar_ratio >= 0.90`)
  - English-Pivot internal reasoning (`target_think_lang="en"`, `en_ratio >= 0.90`)

Joint Online GRPO reward:
    R(y) = 1.00 * r_verifier(visible)
         + 0.15 * r_think_purity(think, target_lang, threshold=0.90)
         + 0.05 * r_format(y)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

from mizanbench.cot_analyzer import analyze_cot_language
from mizanbench.gym import Episode, verify_episode
from mizanbench.verifiers import VerifyResult, verify_exact_rational

THINK_OPEN_RE = re.compile(r"<think>", flags=re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think>", flags=re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER\s*[:=]\s*[^\n]+", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ThinkParse:
    has_open_think: bool
    has_closed_think: bool
    think_block_count: int
    think_text: str
    visible_answer: str
    think_lang: dict[str, Any]
    visible_lang: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    r_verifier: float
    r_purity: float
    r_format: float
    passed: bool
    extracted: str
    expected: str
    feedback: str
    think_ar_ratio: float
    think_en_ratio: float
    think_ar_chars: int
    think_en_chars: int
    has_closed_think: bool
    purity_met: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_final_answer_marker(text: str) -> str:
    """Remove ASCII `FINAL_ANSWER:` boilerplate before measuring Arabic text purity."""
    return FINAL_ANSWER_RE.sub("", text or "").strip()


def parse_think_response(raw_response: str) -> ThinkParse:
    """Split a model completion into internal `<think>` content and visible final answer.

    Rules:
      - Well-formed `<think>...</think><visible>`: `think_text` is the inner block,
        `visible_answer` is the text strictly after the last `</think>`.
      - Truncated `<think>...` (opened without closing `</think>`): `has_closed_think=False`,
        `think_text` holds the partial reasoning, and `visible_answer=""` so truncated
        reasoning cannot bypass verification.
      - Direct responses with no `<think>` tag (e.g., Base ALLaM-7B): `think_text=""`,
        `visible_answer=raw_response.strip()`.
    """
    raw = (raw_response or "").strip()
    opens = THINK_OPEN_RE.findall(raw)
    closes = THINK_CLOSE_RE.findall(raw)
    has_open = len(opens) > 0

    matches = list(THINK_BLOCK_RE.finditer(raw))
    if matches:
        think_text = "\n".join(m.group(1).strip() for m in matches).strip()
        visible_answer = raw[matches[-1].end() :].strip()
        has_closed = len(opens) == len(closes) and len(matches) >= 1
        block_count = len(matches)
    elif has_open:
        first_open = THINK_OPEN_RE.search(raw)
        assert first_open is not None
        think_text = raw[first_open.end() :].strip()
        visible_answer = ""
        has_closed = False
        block_count = 0
    else:
        think_text = ""
        visible_answer = raw
        has_closed = False
        block_count = 0

    think_lang = analyze_cot_language(think_text)
    visible_lang = analyze_cot_language(strip_final_answer_marker(visible_answer))

    return ThinkParse(
        has_open_think=has_open,
        has_closed_think=has_closed,
        think_block_count=block_count,
        think_text=think_text,
        visible_answer=visible_answer,
        think_lang=think_lang,
        visible_lang=visible_lang,
    )


def verify_think_episode(ep: Episode, raw_response: str) -> tuple[VerifyResult, ThinkParse]:
    """Verify an episode strictly on the visible final answer outside `<think>...</think>`."""
    parsed = parse_think_response(raw_response)
    vr = verify_episode(ep, parsed.visible_answer)
    return vr, parsed


def verify_think_exact(raw_response: str, expected_str: str) -> tuple[VerifyResult, ThinkParse]:
    """Verify an exact-rational math question strictly on the visible answer outside `<think>`."""
    parsed = parse_think_response(raw_response)
    vr = verify_exact_rational(parsed.visible_answer, expected_str)
    return vr, parsed


def compute_think_reward(
    ep: Episode,
    completion: str,
    *,
    target_think_lang: Literal["ar", "en"] = "ar",
    purity_threshold: float = 0.90,
    min_think_chars: int = 40,
    verifier_weight: float = 1.0,
    purity_weight: float = 0.15,
    format_weight: float = 0.05,
) -> RewardBreakdown:
    """Compute joint RLVR + `<think>` language-purity + format reward for Online GRPO.

    Anti-reward-hacking safeguards:
      1. `verify_episode` runs strictly on `visible_answer` (after `</think>`), never on
         unclosed or internal `<think>` scratchpad numbers.
      2. Language purity requires BOTH `has_closed_think`, a single clean `<think>` block,
         at least `min_think_chars` characters in the target script (preventing 1-word
         collapse), and ratio >= `purity_threshold` (`0.90`).
      3. Format bonus checks single `<think>...</think>` + non-empty visible answer +
         exact `FINAL_ANSWER:` marker on exact tasks (or Arabic-dominant visible answer
         on IFEval tasks).
    """
    vr, parsed = verify_think_episode(ep, completion)
    r_ver = verifier_weight if vr.passed else 0.0

    ar_ratio = float(parsed.think_lang["ar_ratio"])
    en_ratio = float(parsed.think_lang["en_ratio"])
    ar_chars = int(parsed.think_lang["ar_chars"])
    en_chars = int(parsed.think_lang["en_chars"])

    single_clean_think = parsed.has_closed_think and parsed.think_block_count == 1
    if target_think_lang == "ar":
        purity_met = single_clean_think and ar_chars >= min_think_chars and ar_ratio >= purity_threshold
    elif target_think_lang == "en":
        purity_met = single_clean_think and en_chars >= min_think_chars and en_ratio >= purity_threshold
    else:
        raise ValueError(f"Unsupported target_think_lang: {target_think_lang!r}")

    r_pur = purity_weight if purity_met else 0.0

    # Format shaping: 60% for clean <think>...</think> + non-empty visible answer, 40% for clean visible ending
    r_fmt = 0.0
    if single_clean_think and bool(parsed.visible_answer):
        r_fmt += round(format_weight * 0.6, 6)
        if ep.verifier_type == "exact":
            if FINAL_ANSWER_RE.search(parsed.visible_answer):
                r_fmt += round(format_weight * 0.4, 6)
        else:
            vis_ar_ratio = float(parsed.visible_lang["ar_ratio"])
            if vis_ar_ratio >= 0.60:
                r_fmt += round(format_weight * 0.4, 6)

    total = round(r_ver + r_pur + r_fmt, 6)
    return RewardBreakdown(
        total=total,
        r_verifier=r_ver,
        r_purity=r_pur,
        r_format=r_fmt,
        passed=vr.passed,
        extracted=vr.extracted,
        expected=vr.expected,
        feedback=vr.feedback,
        think_ar_ratio=ar_ratio,
        think_en_ratio=en_ratio,
        think_ar_chars=ar_chars,
        think_en_chars=en_chars,
        has_closed_think=parsed.has_closed_think,
        purity_met=purity_met,
    )
