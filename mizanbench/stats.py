"""Pure-stdlib exact statistical inference & SHA-256 verification receipts for MizanBench v2.0.

Zero external numerical dependencies (no scipy required):
  - `wilson_ci_95(k, n)`: exact 95% Wilson score confidence interval (percentages).
  - `exact_mcnemar_test(b, c)`: exact two-sided binomial McNemar p-value over discordant pairs.
  - `pearson_correlation(xs, ys)`: exact sample Pearson r for Thought-Language Audit correlations.
  - `seal_verification_receipt(...)` / `verify_receipt_signature(...)`: cryptographic SHA-256
    integrity seals binding split digest, Charter Rule 1 record, per-item verdicts, and summary.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def wilson_ci_95(passed: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval `(low_pct, high_pct)` in `[0.0, 100.0]`."""
    if total <= 0:
        return (0.0, 0.0)
    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return (round(lo, 2), round(hi, 2))


def exact_mcnemar_test(wins_a: int, wins_b: int) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar p-value from discordant pair counts `(b, c)`.

    Args:
        wins_a: Items passed by model A and failed by model B (`+` flips).
        wins_b: Items failed by model A and passed by model B (`-` flips).
    """
    n = wins_a + wins_b
    if n == 0:
        return {"wins_a": 0, "wins_b": 0, "discordant": 0, "net_flips": 0, "p_value": 1.0}
    k = min(wins_a, wins_b)
    # Exact two-sided binomial tail at p = 0.5: 2 * sum_{i=0..k} C(n, i) / 2^n
    tail_num = sum(math.comb(n, i) for i in range(k + 1))
    p_val = min(1.0, 2.0 * tail_num / (2**n))
    return {
        "wins_a": wins_a,
        "wins_b": wins_b,
        "discordant": n,
        "net_flips": wins_a - wins_b,
        "p_value": p_val,
    }


def paired_mcnemar_from_verdicts(
    verdicts_a: dict[str, bool],
    verdicts_b: dict[str, bool],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar test over matched episode IDs."""
    shared = sorted(set(verdicts_a.keys()) & set(verdicts_b.keys()))
    wins_a = sum(1 for k in shared if verdicts_a[k] and not verdicts_b[k])
    wins_b = sum(1 for k in shared if verdicts_b[k] and not verdicts_a[k])
    res = exact_mcnemar_test(wins_a, wins_b)
    res["matched_items"] = len(shared)
    return res


def pearson_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Compute sample Pearson correlation r between two equal-length series."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def compute_canonical_sha256(obj: Any) -> str:
    """Deterministic UTF-8 canonical JSON SHA-256 digest."""
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def seal_verification_receipt(
    *,
    benchmark_version: str,
    split_name: str,
    split_sha256: str,
    model_id: str,
    provider: str,
    charter_rule_1: dict[str, Any],
    summary: dict[str, Any],
    item_verdicts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a tamper-evident SHA-256 verification receipt for a MizanBench evaluation run."""
    compact_verdicts = [
        {
            "id": str(r["id"]),
            "domain": str(r["domain"]),
            "seed": int(r["seed"]),
            "passed": bool(r["passed"]),
            "extracted": str(r.get("extracted", "")),
            "is_tcw": bool(r.get("is_tcw", False)),
            "cot_ar_ratio": r.get("cot_ar_ratio"),
        }
        for r in item_verdicts
    ]
    verdicts_sha256 = compute_canonical_sha256(compact_verdicts)
    body = {
        "schema": "mizanbench.receipt.v2",
        "benchmark_version": benchmark_version,
        "split_name": split_name,
        "split_sha256": split_sha256,
        "model_id": model_id,
        "provider": provider,
        "charter_rule_1": charter_rule_1,
        "item_count": len(compact_verdicts),
        "verdicts_sha256": verdicts_sha256,
        "overall": summary.get("overall", {}),
        "thought_audit": summary.get("thought_audit", {}),
        "tcw_audit": summary.get("tcw_audit", {}),
    }
    receipt_sha256 = compute_canonical_sha256(body)
    return {**body, "receipt_sha256": receipt_sha256}


def verify_receipt_signature(receipt: dict[str, Any]) -> bool:
    """Verify that a MizanBench verification receipt's SHA-256 seal has not been tampered with."""
    claimed = str(receipt.get("receipt_sha256") or "")
    if len(claimed) != 64:
        return False
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return compute_canonical_sha256(body) == claimed
