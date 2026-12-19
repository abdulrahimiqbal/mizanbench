"""Controlled 3-arm ablation analysis for Track 1 ("Thinking in Arabic").

Computes across Arm 1 (Base), Arm 2 (English-Pivot <think>), and Arm 3 (ALLaM-7B-Think-AR):
  - Exact accuracy across all 4 zero-leakage benchmarks (`MizanBench-Test`, `IFM/Arabic-gsm8k_verified`,
    `khalidalt/arMath`, `OALL/Arabic_EXAMS`) + Macro Avg + Micro Aggregate (`n=1,097`).
  - Exact two-sided McNemar p-values and paired flips (+gain / -reg) for Arm 2 vs Arm 1,
    Arm 3 vs Arm 1, and head-to-head Arm 3 vs Arm 2.
  - Internal `<think>` Arabic character % (`mean`, `median`, `% >= 0.90`, closed-tag rate, truncation rate).
  - Completion tokens & wall-clock latency per solved item (token efficiency hypothesis H2).
  - Orthography/Abjad & Sovereign Statutory error rates and failure taxonomy (hypothesis H1).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median
from typing import Any

from mizanbench.training.rewards import parse_think_response

STATUTORY_DOMAINS: tuple[str, ...] = (
    "saudi_zatca_finance",
    "saudi_labor_mirath_zakat",
    "uae_corporate_tax_vat",
    "uae_labor_eosb",
    "qatar_labor_finance",
)
ABJAD_DOMAIN = "arabic_orthography_abjad"

BENCHMARK_KEYS: tuple[tuple[str, str], ...] = (
    ("arab_rlvr_test", "MizanBench-Test"),
    ("arabic_gsm8k_verified", "IFM/Arabic-gsm8k_verified"),
    ("armath_test", "khalidalt/arMath (OOD)"),
    ("arabic_exams", "OALL/Arabic_EXAMS (OOD)"),
)
GEN_BENCHMARKS: tuple[str, ...] = ("arab_rlvr_test", "arabic_gsm8k_verified", "armath_test")


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b=gain, c=regression)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use log-space summation when n is large to avoid float overflow on 2**n
    if n <= 900:
        p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    else:
        log_half = -n * math.log(2.0)
        p = 2.0 * sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half) for i in range(k + 1))
    return min(1.0, float(p))


def format_p_value(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def paired_flips(base_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (gain_count, regression_count, matched_n) keyed by item id."""
    bm = {str(r["id"]): bool(r["passed"]) for r in base_rows}
    cm = {str(r["id"]): bool(r["passed"]) for r in cand_rows}
    keys = [k for k in bm if k in cm]
    gain = sum(1 for k in keys if (not bm[k]) and cm[k])
    reg = sum(1 for k in keys if bm[k] and (not cm[k]))
    return gain, reg, len(keys)


def classify_abjad_failure(row: dict[str, Any]) -> str:
    """Categorize a failed `arabic_orthography_abjad` trace for diagnostic error analysis."""
    if row.get("passed"):
        return "passed"
    raw = str(row.get("response") or "")
    parsed = parse_think_response(raw)
    if row.get("truncated") or (parsed.has_open_think and not parsed.has_closed_think):
        return "truncated_unclosed_think"
    if not str(row.get("extracted") or "").strip():
        return "missing_final_answer"
    # Detect Latin transliteration / English leakage inside reasoning
    probe_text = parsed.think_text if parsed.think_text else raw
    en_chars = len(re.findall(r"[A-Za-z]", probe_text))
    ar_chars = len(re.findall(r"[\u0600-\u06FF]", probe_text))
    if en_chars >= 20 and (ar_chars == 0 or en_chars / (ar_chars + en_chars) > 0.25):
        return "cross_lingual_transliteration_or_en_cot"
    return "arabic_spelling_or_arithmetic_error"


def summarize_arm_metrics(summary: dict[str, Any], traces: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute unified accuracy, <think> Arabic %, token efficiency, and Abjad/statutory error rates."""
    b = summary["benchmarks"]
    pcts = [float(b[k]["pct"]) for k, _ in BENCHMARK_KEYS]
    macro_avg = round(sum(pcts) / len(pcts), 2)
    tot_passed = sum(int(b[k]["passed"]) for k, _ in BENCHMARK_KEYS)
    tot_items = sum(int(b[k]["total"]) for k, _ in BENCHMARK_KEYS)
    micro_avg = round(100.0 * tot_passed / max(1, tot_items), 2)

    # Generative benchmark metrics (MizanBench-Test + Arabic-GSM8K + ArMATH)
    gen_rows: list[dict[str, Any]] = []
    for k in GEN_BENCHMARKS:
        gen_rows.extend(traces.get(k, []))

    gen_solved = sum(1 for r in gen_rows if r.get("passed"))
    comp_toks = [int(r.get("completion_tokens", 0)) for r in gen_rows]
    think_toks = [int(r.get("think_tokens", 0)) for r in gen_rows]
    vis_toks = [int(r.get("visible_tokens", 0)) for r in gen_rows]
    total_comp_toks = sum(comp_toks)
    toks_per_solved = round(total_comp_toks / gen_solved, 1) if gen_solved > 0 else float("inf")
    mean_comp_toks = round(total_comp_toks / max(1, len(gen_rows)), 1)
    mean_think_toks = round(sum(think_toks) / max(1, len(gen_rows)), 1)
    mean_vis_toks = round(sum(vis_toks) / max(1, len(gen_rows)), 1)

    closed_think_count = 0
    truncated_count = 0
    think_ar_ratios: list[float] = []
    purity_ge_90 = 0
    en_purity_ge_90 = 0

    for r in gen_rows:
        if r.get("truncated"):
            truncated_count += 1
        parsed = parse_think_response(str(r.get("response") or ""))
        if parsed.has_closed_think:
            closed_think_count += 1
        if parsed.think_text:
            ar_r = float(parsed.think_lang["ar_ratio"])
            en_r = float(parsed.think_lang["en_ratio"])
            think_ar_ratios.append(ar_r)
            if ar_r >= 0.90:
                purity_ge_90 += 1
            if en_r >= 0.90:
                en_purity_ge_90 += 1

    mean_think_ar_pct = round(100.0 * sum(think_ar_ratios) / len(think_ar_ratios), 2) if think_ar_ratios else None
    median_think_ar_pct = round(100.0 * float(median(think_ar_ratios)), 2) if think_ar_ratios else None
    purity_ar_90_pct = round(100.0 * purity_ge_90 / len(think_ar_ratios), 2) if think_ar_ratios else 0.0
    purity_en_90_pct = round(100.0 * en_purity_ge_90 / len(think_ar_ratios), 2) if think_ar_ratios else 0.0

    # Latency efficiency from benchmark timings (if logged)
    gen_dur_s = float(summary.get("gen_duration_s") or 0.0)
    ms_per_item = round(1000.0 * gen_dur_s / max(1, len(gen_rows)), 1) if gen_dur_s > 0 else None
    ms_per_solved = round(1000.0 * gen_dur_s / gen_solved, 1) if (gen_dur_s > 0 and gen_solved > 0) else None

    # Abjad & Sovereign Statutory errors
    rlvr_rows = traces.get("arab_rlvr_test", [])
    abjad_rows = [r for r in rlvr_rows if r.get("domain") == ABJAD_DOMAIN]
    stat_rows = [r for r in rlvr_rows if r.get("domain") in STATUTORY_DOMAINS]
    zatca_rows = [r for r in rlvr_rows if r.get("domain") == "saudi_zatca_finance"]
    labor_rows = [r for r in rlvr_rows if r.get("domain") == "saudi_labor_mirath_zakat"]

    def _err_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        ok = sum(1 for x in rows if x.get("passed"))
        err = n - ok
        return {
            "passed": ok,
            "errors": err,
            "total": n,
            "acc_pct": round(100.0 * ok / n, 2) if n else 0.0,
            "error_pct": round(100.0 * err / n, 2) if n else 0.0,
        }

    abjad_taxonomy: dict[str, int] = {}
    for r in abjad_rows:
        if not r.get("passed"):
            cat = classify_abjad_failure(r)
            abjad_taxonomy[cat] = abjad_taxonomy.get(cat, 0) + 1

    return {
        "tag": summary.get("tag", ""),
        "macro_avg_pct": macro_avg,
        "micro_avg_pct": micro_avg,
        "total_passed": tot_passed,
        "total_items": tot_items,
        "benchmarks": {
            k: {
                "passed": int(b[k]["passed"]),
                "total": int(b[k]["total"]),
                "pct": float(b[k]["pct"]),
            }
            for k, _ in BENCHMARK_KEYS
        },
        "by_domain": b["arab_rlvr_test"].get("by_domain", {}),
        "think_metrics": {
            "gen_items": len(gen_rows),
            "gen_solved": gen_solved,
            "think_present_count": len(think_ar_ratios),
            "closed_think_rate_pct": round(100.0 * closed_think_count / max(1, len(gen_rows)), 2),
            "truncation_rate_pct": round(100.0 * truncated_count / max(1, len(gen_rows)), 2),
            "mean_think_ar_pct": mean_think_ar_pct,
            "median_think_ar_pct": median_think_ar_pct,
            "think_ar_purity_ge90_pct": purity_ar_90_pct,
            "think_en_purity_ge90_pct": purity_en_90_pct,
        },
        "efficiency": {
            "total_completion_tokens": total_comp_toks,
            "mean_completion_tokens": mean_comp_toks,
            "mean_think_tokens": mean_think_toks,
            "mean_visible_tokens": mean_vis_toks,
            "tokens_per_solved_item": toks_per_solved,
            "gen_duration_s": gen_dur_s,
            "ms_per_item": ms_per_item,
            "ms_per_solved": ms_per_solved,
        },
        "errors": {
            "abjad": _err_stats(abjad_rows),
            "abjad_failure_taxonomy": abjad_taxonomy,
            "statutory_combined": _err_stats(stat_rows),
            "saudi_zatca_finance": _err_stats(zatca_rows),
            "saudi_labor_mirath_zakat": _err_stats(labor_rows),
            "abjad_plus_statutory": _err_stats(abjad_rows + stat_rows),
        },
    }


def compare_pair(
    base_label: str,
    cand_label: str,
    base_traces: dict[str, list[dict[str, Any]]],
    cand_traces: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute paired flips and exact two-sided McNemar p-values across suites and key slices."""
    slices: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for k, name in BENCHMARK_KEYS:
        slices.append((name, base_traces.get(k, []), cand_traces.get(k, [])))

    # Key scientific slices: Abjad, Statutory, Abjad+Statutory, and Aggregate (n=1,097)
    b_rlvr = base_traces.get("arab_rlvr_test", [])
    c_rlvr = cand_traces.get("arab_rlvr_test", [])
    slices.append(
        (
            "Abjad + Statutory (n=60)",
            [r for r in b_rlvr if r.get("domain") in (ABJAD_DOMAIN, *STATUTORY_DOMAINS)],
            [r for r in c_rlvr if r.get("domain") in (ABJAD_DOMAIN, *STATUTORY_DOMAINS)],
        )
    )
    b_all = [r for k, _ in BENCHMARK_KEYS for r in base_traces.get(k, [])]
    c_all = [r for k, _ in BENCHMARK_KEYS for r in cand_traces.get(k, [])]
    slices.append(("Aggregate (all suites)", b_all, c_all))

    rows: list[dict[str, Any]] = []
    for sname, b_rows, c_rows in slices:
        gain, reg, n = paired_flips(b_rows, c_rows)
        delta_pp = round(100.0 * (gain - reg) / max(1, n), 2)
        p_val = exact_mcnemar_p(gain, reg)
        rows.append(
            {
                "slice": sname,
                "n": n,
                "gain": gain,
                "regression": reg,
                "net": gain - reg,
                "delta_pp": delta_pp,
                "mcnemar_p": p_val,
                "mcnemar_p_str": format_p_value(p_val),
            }
        )
    return {"base": base_label, "candidate": cand_label, "slices": rows}


def render_ablation_markdown(
    arm_specs: list[tuple[str, str]],
    arm_metrics: dict[str, dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> str:
    """Render a publication-grade Markdown report (strictly free of private infra/cost data)."""
    lines = [
        "# Track 1 — Thinking in Arabic: Controlled 3-Arm Ablation on `ALLaM-7B-Instruct-preview`",
        "",
        "- **Base Checkpoint:** `humain-ai/ALLaM-7B-Instruct-preview` (`bf16`, deterministic greedy decoding `do_sample=False` on generative suites; single-pass next-token log-likelihood on `OALL/Arabic_EXAMS`)",
        "- **Zero-Leakage Guarantee:** `0%` overlap between training prompts (`seed < 800,000` + `IFM/Arabic-gsm8k_verified:main_train`) and held-out evaluation (`MizanBench-Test` `seed >= 900,000`, `Arabic-GSM8K:main_test`, `khalidalt/arMath:test`, `OALL/Arabic_EXAMS:test`).",
        "",
        "## 1. Headline Zero-Leakage Accuracy, Internal `<think>` Purity & Token Efficiency",
        "",
        "| Arm | `MizanBench-Test` | `Arabic-GSM8K` | `ArMATH` (OOD) | `Arabic_EXAMS` (OOD) | **Macro Avg** | **Internal `<think>` AR %** | **Tokens / Solved** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for tag, label in arm_specs:
        if tag not in arm_metrics:
            continue
        m = arm_metrics[tag]
        bm = m["benchmarks"]
        tm = m["think_metrics"]
        ef = m["efficiency"]
        ar_str = f"{tm['mean_think_ar_pct']:.1f}%" if tm["mean_think_ar_pct"] is not None else "Direct AR (no `<think>`)"
        tps = f"{ef['tokens_per_solved_item']:.1f}" if math.isfinite(ef["tokens_per_solved_item"]) else "—"
        lines.append(
            f"| {label} | {bm['arab_rlvr_test']['passed']}/{bm['arab_rlvr_test']['total']} ({bm['arab_rlvr_test']['pct']:.2f}%) | "
            f"{bm['arabic_gsm8k_verified']['passed']}/{bm['arabic_gsm8k_verified']['total']} ({bm['arabic_gsm8k_verified']['pct']:.2f}%) | "
            f"{bm['armath_test']['passed']}/{bm['armath_test']['total']} ({bm['armath_test']['pct']:.2f}%) | "
            f"{bm['arabic_exams']['passed']}/{bm['arabic_exams']['total']} ({bm['arabic_exams']['pct']:.2f}%) | "
            f"**{m['macro_avg_pct']:.2f}%** | {ar_str} | {tps} |"
        )

    lines.extend(
        [
            "",
            "## 2. Exact Two-Sided McNemar Statistical Significance",
            "",
            "| Comparison | Suite / Slice | `n` | Delta | Paired Flips (`+Gain / −Reg`) | Exact Two-Sided McNemar `p` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for comp in comparisons:
        cname = f"{comp['candidate']} vs. {comp['base']}"
        for s in comp["slices"]:
            lines.append(
                f"| {cname} | {s['slice']} | {s['n']} | **{s['delta_pp']:+.2f} pp** | +{s['gain']} / −{s['regression']} | `{s['mcnemar_p_str']}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Orthography/Abjad & Sovereign Statutory Error Rates (Lower Is Better)",
            "",
            "| Arm | Abjad Error Rate | Saudi ZATCA Error Rate | Saudi Labor/Mirath/Zakat Error Rate | Combined Statutory Error Rate | Closed `<think>` Rate | Truncation Rate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for tag, label in arm_specs:
        if tag not in arm_metrics:
            continue
        m = arm_metrics[tag]
        er = m["errors"]
        tm = m["think_metrics"]
        lines.append(
            f"| {label} | {er['abjad']['errors']}/{er['abjad']['total']} ({er['abjad']['error_pct']:.1f}%) | "
            f"{er['saudi_zatca_finance']['errors']}/{er['saudi_zatca_finance']['total']} ({er['saudi_zatca_finance']['error_pct']:.1f}%) | "
            f"{er['saudi_labor_mirath_zakat']['errors']}/{er['saudi_labor_mirath_zakat']['total']} ({er['saudi_labor_mirath_zakat']['error_pct']:.1f}%) | "
            f"{er['statutory_combined']['errors']}/{er['statutory_combined']['total']} ({er['statutory_combined']['error_pct']:.1f}%) | "
            f"{tm['closed_think_rate_pct']:.1f}% | {tm['truncation_rate_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-Domain `MizanBench-Test` Breakdown",
            "",
        ]
    )
    present = [(t, l) for t, l in arm_specs if t in arm_metrics]
    if present:
        doms = sorted(arm_metrics[present[0][0]]["by_domain"].keys())
        header = "| Domain | " + " | ".join(l for _, l in present) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in present) + " |"
        lines.extend([header, sep])
        for d in doms:
            cells = [f"`{d}`"]
            for t, _ in present:
                dd = arm_metrics[t]["by_domain"].get(d, {"passed": 0, "total": 0, "pct": 0.0})
                cells.append(f"{dd['passed']}/{dd['total']} ({dd['pct']:.0f}%)")
            lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def build_full_ablation_report(
    results_dir: Path,
    arm_specs: list[tuple[str, str]],
    *,
    out_md: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Load saved summary/trace files, compute all metrics + McNemar tests, and write reports."""
    arm_metrics: dict[str, dict[str, Any]] = {}
    traces_by_tag: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for tag, _ in arm_specs:
        sp = results_dir / f"summary_{tag}.json"
        tp = results_dir / f"traces_{tag}.json"
        if sp.exists() and tp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            t = json.loads(tp.read_text(encoding="utf-8"))
            arm_metrics[tag] = summarize_arm_metrics(s, t)
            traces_by_tag[tag] = t

    comparisons: list[dict[str, Any]] = []
    label_map = dict(arm_specs)

    def _add_cmp(base_t: str, cand_t: str) -> None:
        if base_t in traces_by_tag and cand_t in traces_by_tag:
            comparisons.append(compare_pair(label_map[base_t], label_map[cand_t], traces_by_tag[base_t], traces_by_tag[cand_t]))

    _add_cmp("arm1_base", "arm2_think_en_sft")
    _add_cmp("arm1_base", "arm2_think_en_grpo")
    _add_cmp("arm1_base", "arm3_think_ar_sft")
    _add_cmp("arm1_base", "arm3_think_ar_grpo")
    _add_cmp("arm2_think_en_sft", "arm3_think_ar_sft")
    _add_cmp("arm2_think_en_grpo", "arm3_think_ar_grpo")

    md = render_ablation_markdown(arm_specs, arm_metrics, comparisons)
    payload = {"arms": arm_metrics, "comparisons": comparisons}

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Track 1 controlled 3-arm ablation report.")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    arm_specs = [
        ("arm1_base", "Arm 1: Base `ALLaM-7B`"),
        ("arm2_think_en_sft", "Arm 2a: EN-Pivot `<think>` (SFT)"),
        ("arm2_think_en_grpo", "Arm 2: EN-Pivot `<think>` (SFT+GRPO)"),
        ("arm3_think_ar_sft", "Arm 3a: Native-AR `<think>` (SFT)"),
        ("arm3_think_ar_grpo", "Arm 3: `ALLaM-7B-Think-AR` (SFT+GRPO)"),
    ]
    res = build_full_ablation_report(
        args.results_dir,
        arm_specs,
        out_md=args.out_md or (args.results_dir / "THINK_AR_ABLATION_REPORT.md"),
        out_json=args.out_json or (args.results_dir / "think_ar_ablation_report.json"),
    )
    print(f"Analyzed {len(res['arms'])} arms and {len(res['comparisons'])} paired McNemar comparisons.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
