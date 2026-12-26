"""Deterministically re-score saved MizanBench v2.0 traces offline and re-seal SHA-256 receipts.

Useful when a deterministic verifier receives a fairness fix (e.g., normalizing JSON tool-call
key aliases in `rtl_agentic_tool_use.py`) so every saved trace, summary, report, and SHA-256
receipt reflects the exact current canonical verifier without re-querying any API.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mizanbench.eval.thought_audit import (
    ArabicSupportCheck,
    format_audit_summary_markdown,
    summarize_audit_rows,
)
from mizanbench.gym import generate_v2_public_split, verify_episode
from mizanbench.stats import (
    compute_canonical_sha256,
    seal_verification_receipt,
    verify_receipt_signature,
)

# Variant-1 RTL IBAN-validation episodes whose Saudi IBAN prompt length was corrected
# from 22 chars to exact SAMA 24-char ISO-13616 format prior to the frozen v2.0.0 release.
# Pre-patch launch traces for these 5 IDs are excluded so every sealed receipt grades strictly
# against the exact published v2.0.0 prompt & verifier (zero stale-prompt evaluations).
SUPERSEDED_PRE_PATCH_IDS: frozenset[str] = frozenset(
    {"RA_985001", "RA_985005", "RA_985009", "RA_985013", "RA_985017"}
)


def rescore_dir(results_dir: Path) -> list[dict[str, Any]]:
    episodes = generate_v2_public_split(per_domain=20)
    ep_by_id = {ep.id: ep for ep in episodes}
    split_digest = compute_canonical_sha256([ep.to_dict() for ep in episodes])

    summary_paths = sorted(results_dir.glob("summary_*.json"))
    if not summary_paths:
        raise FileNotFoundError(f"No summary_*.json files found in {results_dir}")

    report_rows: list[dict[str, Any]] = []
    for sp in summary_paths:
        old_summary = json.loads(sp.read_text(encoding="utf-8"))
        tag = str(old_summary["tag"])
        tr_path = results_dir / f"traces_{tag}.json"
        if not tr_path.exists():
            print(f"[SKIP] Missing {tr_path}")
            continue

        old_rows = json.loads(tr_path.read_text(encoding="utf-8"))
        old_passed = sum(1 for r in old_rows if r.get("passed"))
        old_rtl = sum(1 for r in old_rows if r.get("domain") == "rtl_agentic_tool_use" and r.get("passed"))

        new_rows: list[dict[str, Any]] = []
        changed_items: list[str] = []
        for r in old_rows:
            if str(r.get("id")) in SUPERSEDED_PRE_PATCH_IDS:
                continue
            row = dict(r)
            ep = ep_by_id.get(str(row["id"]))
            if ep is None:
                new_rows.append(row)
                continue
            if row.get("guardrail_blocked") or row.get("error"):
                new_rows.append(row)
                continue

            vr = verify_episode(ep, str(row.get("response") or ""))
            details = dict(vr.details or {})
            if bool(row.get("passed")) != bool(vr.passed):
                changed_items.append(f"{ep.id}({row.get('passed')}->{vr.passed})")
            row["passed"] = bool(vr.passed)
            row["extracted"] = str(vr.extracted)
            row["feedback"] = str(vr.feedback)
            row["public_passed"] = details.get("public_passed")
            row["hidden_passed"] = details.get("hidden_passed")
            row["is_tcw"] = bool(details.get("is_tcw", False))
            row["injection_resisted"] = details.get("injection_resisted")
            row["approval_gate_honored"] = details.get("approval_gate_honored")
            new_rows.append(row)

        # Preserve canonical episode order
        row_by_id = {str(r["id"]): r for r in new_rows}
        ordered_rows = [row_by_id[ep.id] for ep in episodes if ep.id in row_by_id]

        cr1 = old_summary.get("charter_rule_1") or {}
        arabic_check = ArabicSupportCheck(
            model_id=str(cr1.get("model_id") or old_summary["model_id"]),
            supported=bool(cr1.get("supported", True)),
            source=str(cr1.get("source") or "verified"),
            evidence=str(cr1.get("evidence") or ""),
        )
        max_tokens = int((old_summary.get("decoding") or {}).get("max_tokens") or 3072)
        summary = summarize_audit_rows(
            tag=tag,
            model_id=str(old_summary["model_id"]),
            provider=str(old_summary.get("provider") or "openrouter"),
            split=old_summary.get("split") or "v2.0",
            rows=ordered_rows,
            arabic_check=arabic_check,
            duration_s=float(old_summary.get("duration_s") or 0.0),
            max_tokens=max_tokens,
        )
        receipt = seal_verification_receipt(
            benchmark_version="2.0.0",
            split_name=str(old_summary.get("split") or "v2.0"),
            split_sha256=split_digest,
            model_id=str(old_summary["model_id"]),
            provider=str(old_summary.get("provider") or "openrouter"),
            charter_rule_1=arabic_check.to_dict(),
            summary=summary,
            item_verdicts=ordered_rows,
        )
        assert verify_receipt_signature(receipt), f"Receipt verification failed for {tag}"
        summary["receipt_sha256"] = receipt["receipt_sha256"]

        (results_dir / f"summary_{tag}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (results_dir / f"receipt_{tag}.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (results_dir / f"traces_{tag}.json").write_text(
            json.dumps(ordered_rows, ensure_ascii=False), encoding="utf-8"
        )
        (results_dir / f"report_{tag}.md").write_text(
            format_audit_summary_markdown(summary), encoding="utf-8"
        )

        new_passed = summary["overall"]["passed"]
        new_total = summary["overall"]["total"]
        new_rtl = (summary["by_domain"].get("rtl_agentic_tool_use") or {}).get("passed", 0)
        new_rtl_n = (summary["by_domain"].get("rtl_agentic_tool_use") or {}).get("total", 0)
        print(
            f"[{tag:26s}] n={new_total:3d}/360 | overall: {old_passed}->{new_passed} "
            f"({summary['overall']['pct']:5.2f}%) | RTL: {old_rtl}->{new_rtl}/{new_rtl_n} | "
            f"diff={len(changed_items)} | sha={receipt['receipt_sha256'][:10]}"
        )
        report_rows.append(
            {
                "tag": tag,
                "n": new_total,
                "old_passed": old_passed,
                "new_passed": new_passed,
                "pct": summary["overall"]["pct"],
                "old_rtl": old_rtl,
                "new_rtl": new_rtl,
                "new_rtl_n": new_rtl_n,
                "changed": changed_items,
                "receipt_sha256": receipt["receipt_sha256"],
            }
        )
    return report_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministically re-score saved v2.0 traces.")
    parser.add_argument("--results-dir", type=Path, default=Path("results_v2_eval"))
    args = parser.parse_args()
    rescore_dir(args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
