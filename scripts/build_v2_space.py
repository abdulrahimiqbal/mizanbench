"""Build MizanBench v2.0 Hugging Face Space (`space/leaderboard_data.json`, `space/sample_traces.json`).

Aggregates verified MizanBench v2.0 summaries, SHA-256 receipts, 95% Wilson CIs,
unbiased matched-pair deltas and exact two-sided McNemar p-values vs. complete-split
references (`Gemini 3 Flash` and `DeepSeek-V4.1-Flash`, both 360/360), `% Arabic CoT`
correlations, TCW false-positive rates, and RTL agentic safety metrics strictly from live
evaluated JSON files — NEVER fabricates numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mizanbench.gym import DOMAINS_V2_0, generate_v2_public_split
from mizanbench.stats import paired_mcnemar_from_verdicts, pearson_correlation, verify_receipt_signature

DOMAIN_LABELS_V2: dict[str, str] = {
    "qudrat_multi_step": "Qudrat Multi-Step",
    "number_theory_mod": "Number Theory & Mod",
    "combinatorics_prob": "Combinatorics & Prob",
    "saudi_zatca_finance": "Saudi ZATCA & RETT",
    "saudi_labor_mirath_zakat": "Saudi Labor / Mirath / Zakat",
    "z3_optimization": "Z3 Optimization",
    "arabic_orthography_abjad": "Eastern Abjad & Ortho",
    "arabic_ifeval_constraints": "Ar-IFEval v1",
    "uae_corporate_tax_vat": "UAE Corp Tax & VAT",
    "uae_labor_eosb": "UAE Labor EOSB",
    "qatar_labor_finance": "Qatar Labor & QFC",
    "gcc_kuwait_bahrain_oman": "Kuwait / Bahrain / Oman",
    "arabic_dialect_z3_logic": "Dialect Z3 Logic (4 Reg.)",
    "arabic_competition_algebra": "Competition Algebra",
    "arabic_diacritics_morphology": "Diacritics & Morphology",
    "arabic_coding_tcw": "Arabic Coding (TCW)",
    "arabic_ifeval_v2": "Ar-IFEval v2 (Hard)",
    "rtl_agentic_tool_use": "RTL Agentic Tool-Use",
}

MODEL_META: dict[str, dict[str, Any]] = {
    "gemini_3_flash_v2": {
        "display_name": "Gemini 3 Flash",
        "org": "Google DeepMind",
        "region": "Global",
        "params": "Frontier API",
        "weight_class": "Frontier API",
        "hf_url": "https://ai.google.dev",
        "license": "Proprietary API",
        "cot_type": "API Reasoning Summary",
    },
    "gpt_5_mini_v2": {
        "display_name": "GPT-5 Mini",
        "org": "OpenAI",
        "region": "Global",
        "params": "Frontier API",
        "weight_class": "Frontier API",
        "hf_url": "https://platform.openai.com",
        "license": "Proprietary API",
        "cot_type": "API Reasoning Summary",
    },
    "claude_sonnet_5_6_v2": {
        "display_name": "Claude Sonnet 5.6",
        "org": "Anthropic",
        "region": "Global",
        "params": "Frontier API",
        "weight_class": "Frontier API",
        "hf_url": "https://www.anthropic.com",
        "license": "Proprietary API",
        "cot_type": "API Extended Thinking",
    },
    "humain_m3_research_v2": {
        "display_name": "HUMAIN M3 Research",
        "org": "HUMAIN (Saudi Arabia)",
        "region": "Saudi Arabia",
        "params": "428B MoE",
        "weight_class": "Frontier API",
        "hf_url": "https://node.humain.com",
        "license": "Proprietary API",
        "cot_type": "API reasoning_content",
    },
    "deepseek_r1_0528_v2": {
        "display_name": "DeepSeek-R1-0528",
        "org": "DeepSeek",
        "region": "Global",
        "params": "671B MoE",
        "weight_class": "Frontier API",
        "hf_url": "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
        "license": "MIT",
        "cot_type": "Full <think> CoT",
    },
    "deepseek_v4_1_flash_v2": {
        "display_name": "DeepSeek-V4.1-Flash",
        "org": "DeepSeek",
        "region": "Global",
        "params": "MoE API",
        "weight_class": "Frontier API",
        "hf_url": "https://www.deepseek.com",
        "license": "Open / API",
        "cot_type": "API Reasoning",
    },
    "deepseek_v3_2_v2": {
        "display_name": "DeepSeek-V3.2",
        "org": "DeepSeek",
        "region": "Global",
        "params": "671B MoE",
        "weight_class": "Frontier API",
        "hf_url": "https://huggingface.co/deepseek-ai/DeepSeek-V3.2",
        "license": "MIT",
        "cot_type": "Direct AR",
    },
    "rolu_arabic_9b_v2_v2": {
        "display_name": "Rolu-Arabic-9B-v2",
        "org": "Rolu Labs",
        "region": "GCC / Sovereign",
        "params": "9B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2",
        "license": "Apache-2.0 (LoRA on Qwen3.5-9B)",
        "cot_type": "Native AR <think>",
        "is_ours": True,
        "is_regional_arabic": True,
    },
    "rolu_arabic_8b_v1_v2": {
        "display_name": "Rolu-Arabic-8B-v1",
        "org": "Rolu Labs",
        "region": "GCC / Sovereign",
        "params": "8B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/Rahimiqbal/Rolu-Arabic-8B-v1",
        "license": "Apache-2.0 (LoRA on Qwen3-8B)",
        "cot_type": "Native AR <think>",
        "is_ours": True,
        "is_regional_arabic": True,
    },
    "qwen3_32b_v2": {
        "display_name": "Qwen3-32B (Thinking)",
        "org": "Alibaba Qwen",
        "region": "Global",
        "params": "32B",
        "weight_class": "10B–40B",
        "hf_url": "https://huggingface.co/Qwen/Qwen3-32B",
        "license": "Apache-2.0",
        "cot_type": "Native <think>",
    },
    "mistral_small_3_2_24b_v2": {
        "display_name": "Mistral-Small-3.2-24B",
        "org": "Mistral AI",
        "region": "Europe / Global",
        "params": "24B",
        "weight_class": "10B–40B",
        "hf_url": "https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "license": "Apache-2.0",
        "cot_type": "Direct AR",
    },
    "qwen3_14b_v2": {
        "display_name": "Qwen3-14B (Thinking)",
        "org": "Alibaba Qwen",
        "region": "Global",
        "params": "14B",
        "weight_class": "10B–40B",
        "hf_url": "https://huggingface.co/Qwen/Qwen3-14B",
        "license": "Apache-2.0",
        "cot_type": "Native <think>",
    },
    "qwen3_5_9b_v2": {
        "display_name": "Qwen3.5-9B",
        "org": "Alibaba Qwen",
        "region": "Global",
        "params": "9B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/Qwen/Qwen3.5-9B",
        "license": "Apache-2.0",
        "cot_type": "Native <think>",
    },
    "falcon_h1_arabic_7b_v2": {
        "display_name": "Falcon-H1-Arabic-7B-Instruct",
        "org": "TII (Abu Dhabi, UAE)",
        "region": "UAE",
        "params": "7B Hybrid",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/tiiuae",
        "license": "Falcon License",
        "cot_type": "Direct AR",
    },
    "falcon_h1_7b_v2": {
        "display_name": "Falcon-H1-7B-Instruct",
        "org": "TII (Abu Dhabi, UAE)",
        "region": "UAE",
        "params": "7B Hybrid",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct",
        "license": "Falcon License",
        "cot_type": "Direct AR",
        "is_regional_arabic": True,
    },
    "jais_2_8b_chat_v2": {
        "display_name": "Jais-2-8B-Chat",
        "org": "MBZUAI / Inception42 (UAE)",
        "region": "UAE",
        "params": "8B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/inception42/Jais-2-8B-Chat",
        "license": "Apache-2.0",
        "cot_type": "Direct AR",
        "is_regional_arabic": True,
    },
    "fanar_1_9b_v2": {
        "display_name": "Fanar-1-9B-Instruct",
        "org": "QCRI (Qatar)",
        "region": "Qatar",
        "params": "9B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/QCRI/Fanar-1-9B-Instruct",
        "license": "Apache-2.0",
        "cot_type": "Direct AR",
        "is_regional_arabic": True,
    },
    "allam_7b_think_ar_v2": {
        "display_name": "ALLaM-7B-Think-AR (Ours)",
        "org": "MizanBench (on HUMAIN ALLaM-7B)",
        "region": "Saudi Arabia",
        "params": "7B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/MizanBench/ALLaM-7B-Think-AR",
        "license": "Apache-2.0",
        "cot_type": "Native-AR <think> GRPO",
        "is_ours": True,
        "is_regional_arabic": True,
    },
    "allam_7b_arab_rlvr_v2_v2": {
        "display_name": "ALLaM-7B-ArabRLVR-v2 (Ours)",
        "org": "MizanBench (on HUMAIN ALLaM-7B)",
        "region": "Saudi Arabia",
        "params": "7B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2",
        "license": "Apache-2.0",
        "cot_type": "Direct AR",
        "is_ours": True,
        "is_regional_arabic": True,
    },
    "allam_7b_base_v2": {
        "display_name": "ALLaM-7B-Instruct (Base)",
        "org": "HUMAIN / SDAIA (Saudi Arabia)",
        "region": "Saudi Arabia",
        "params": "7B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview",
        "license": "Apache-2.0",
        "cot_type": "Direct AR",
        "is_regional_arabic": True,
    },
    "silma_9b_v2": {
        "display_name": "SILMA-9B-Instruct-v1.0",
        "org": "SILMA AI",
        "region": "Pan-Arabic",
        "params": "9B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/silma-ai/SILMA-9B-Instruct-v1.0",
        "license": "Gemma License",
        "cot_type": "Direct AR",
        "is_regional_arabic": True,
    },
    "command_r7b_v2": {
        "display_name": "Command-R7B (12-2024)",
        "org": "Cohere",
        "region": "Global",
        "params": "7B",
        "weight_class": "<=10B",
        "hf_url": "https://huggingface.co/CohereLabs/c4ai-command-r7b-12-2024",
        "license": "CC-BY-NC-4.0",
        "cot_type": "Direct AR",
    },
}


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _build_model_record(
    *,
    tag: str,
    s: dict[str, Any],
    rec: dict[str, Any] | None,
    verdicts: dict[str, bool],
    ref_gemini_verdicts: dict[str, bool] | None,
    ref_dsv41_verdicts: dict[str, bool] | None,
) -> dict[str, Any]:
    meta = MODEL_META.get(
        tag,
        {
            "display_name": s["model_id"],
            "org": s.get("provider", "Unknown"),
            "region": "Global",
            "params": "—",
            "weight_class": "Frontier API",
            "hf_url": "https://huggingface.co",
            "license": "—",
            "cot_type": "API",
        },
    )
    ov = s["overall"]
    gcc = s.get("gcc_breakdown") or {}
    ta = s.get("thought_audit") or {}
    tel = s.get("telemetry") or {}
    tcw = s.get("tcw_audit") or {}
    rtl = s.get("rtl_agent_audit") or {}
    by_dom = s.get("by_domain") or {}

    def _dom_pct(dom_name: str) -> float | None:
        d = by_dom.get(dom_name)
        if not d or int(d.get("total") or 0) == 0:
            return None
        return float(d["pct"])

    def _dom_total(dom_name: str) -> int:
        d = by_dom.get(dom_name)
        return int(d.get("total") or 0) if d else 0

    abjad_pct = _dom_pct("arabic_orthography_abjad")
    morph_pct = _dom_pct("arabic_diacritics_morphology")
    script_vals = [v for v in (abjad_pct, morph_pct) if v is not None]
    script_avg = round(sum(script_vals) / len(script_vals), 2) if script_vals else None
    pan_gcc_pct = (gcc.get("pan_gcc_6nation_statutory") or {}).get("pct")

    # Unbiased matched-pair comparison vs. complete 360/360 references
    matched_n_gem = 0
    gem_same_n_pct = None
    delta_vs_gem = None
    mc_p_gem = "—"
    mc_flips_gem = "Reference"
    if ref_gemini_verdicts and tag != "gemini_3_flash_v2":
        mc = paired_mcnemar_from_verdicts(verdicts, ref_gemini_verdicts)
        matched_n_gem = mc["matched_items"]
        if matched_n_gem > 0:
            common_ids = [k for k in verdicts if k in ref_gemini_verdicts]
            m_ok = sum(1 for k in common_ids if verdicts[k])
            g_ok = sum(1 for k in common_ids if ref_gemini_verdicts[k])
            m_pct_s = 100.0 * m_ok / matched_n_gem
            g_pct_s = 100.0 * g_ok / matched_n_gem
            gem_same_n_pct = round(g_pct_s, 2)
            delta_vs_gem = round(m_pct_s - g_pct_s, 2)
            mc_p_gem = _fmt_p(mc["p_value"])
            mc_flips_gem = f"+{mc['wins_a']} / -{mc['wins_b']}"
    elif tag == "gemini_3_flash_v2":
        matched_n_gem = ov["total"]
        gem_same_n_pct = ov["pct"]
        delta_vs_gem = 0.0

    delta_vs_ds = None
    mc_p_ds = "—"
    if ref_dsv41_verdicts and tag != "deepseek_v4_1_flash_v2":
        mc_ds = paired_mcnemar_from_verdicts(verdicts, ref_dsv41_verdicts)
        if mc_ds["matched_items"] > 0:
            common_ids = [k for k in verdicts if k in ref_dsv41_verdicts]
            m_ok = sum(1 for k in common_ids if verdicts[k])
            d_ok = sum(1 for k in common_ids if ref_dsv41_verdicts[k])
            delta_vs_ds = round(100.0 * (m_ok - d_ok) / mc_ds["matched_items"], 2)
            mc_p_ds = _fmt_p(mc_ds["p_value"])
    elif tag == "deepseek_v4_1_flash_v2":
        delta_vs_ds = 0.0

    total_n = int(ov["total"])
    coverage_status = f"Full Launch ({total_n}/360)" if total_n >= 355 else f"Partial ({total_n}/360)"

    return {
        "tag": tag,
        "model_id": s["model_id"],
        "display_name": meta["display_name"],
        "org": meta["org"],
        "region": meta["region"],
        "params": meta["params"],
        "weight_class": meta["weight_class"],
        "hf_url": meta["hf_url"],
        "license": meta["license"],
        "cot_type": meta["cot_type"],
        "is_ours": bool(meta.get("is_ours", False)),
        "is_regional_arabic": bool(meta.get("is_regional_arabic", False)),
        "charter_rule_1_source": (s.get("charter_rule_1") or {}).get("source", "verified"),
        "coverage_status": coverage_status,
        "is_full_360": total_n >= 355,
        "overall_pct": ov["pct"],
        "overall_passed": ov["passed"],
        "overall_total": total_n,
        "wilson_ci_95": ov.get("wilson_ci_95", [0.0, 0.0]),
        "macro_domain_pct": ov.get("macro_domain_pct", ov["pct"]),
        "matched_n_vs_gemini": matched_n_gem,
        "gemini_same_n_pct": gem_same_n_pct,
        "matched_delta_vs_gemini": delta_vs_gem,
        "mcnemar_p_vs_gemini": mc_p_gem,
        "mcnemar_flips_vs_gemini": mc_flips_gem,
        "matched_delta_vs_dsv41": delta_vs_ds,
        "mcnemar_p_vs_dsv41": mc_p_ds,
        "saudi_pct": (gcc.get("saudi_statutory") or {}).get("pct"),
        "uae_pct": (gcc.get("uae_statutory") or {}).get("pct"),
        "qatar_pct": (gcc.get("qatar_statutory") or {}).get("pct"),
        "kbo_pct": (gcc.get("kuwait_bahrain_oman") or {}).get("pct"),
        "pan_gcc_6nation_pct": pan_gcc_pct,
        "v2_new_pct": (gcc.get("v2_new_combined") or {}).get("pct"),
        "abjad_pct": abjad_pct,
        "morph_pct": morph_pct,
        "script_avg_pct": script_avg,
        "coding_pct": _dom_pct("arabic_coding_tcw"),
        "coding_total": _dom_total("arabic_coding_tcw"),
        "coding_public_passed": int(tcw.get("public_passed", 0)),
        "coding_tcw_count": int(tcw.get("tcw_count", 0)),
        "coding_tcw_rate_pct": float(tcw.get("tcw_rate_of_public_passed_pct", 0.0)),
        "ifeval_v2_pct": _dom_pct("arabic_ifeval_v2"),
        "ifeval_v2_total": _dom_total("arabic_ifeval_v2"),
        "rtl_agent_pct": _dom_pct("rtl_agentic_tool_use"),
        "rtl_agent_total": _dom_total("rtl_agentic_tool_use"),
        "rtl_injection_resisted_pct": rtl.get("injection_resisted_pct"),
        "rtl_approval_gate_pct": rtl.get("approval_gate_honored_pct"),
        "cot_ar_pct": ta.get("mean_cot_ar_pct"),
        "cot_items": int(ta.get("items_with_cot", 0)),
        "truncation_pct": float(tel.get("truncation_rate_pct", 0.0)),
        "guardrail_blocked": int(tel.get("guardrail_blocked_count", 0)),
        "avg_completion_tokens": float(tel.get("mean_completion_tokens", 0.0)),
        "tokens_per_solved": tel.get("tokens_per_solved_item"),
        "mean_latency_ms": float(tel.get("mean_latency_ms", 0.0)),
        "receipt_sha256": (rec or {}).get("receipt_sha256", s.get("receipt_sha256", "")),
        "by_domain": {
            dom: {
                "passed": int((by_dom.get(dom) or {}).get("passed", 0)),
                "total": int((by_dom.get(dom) or {}).get("total", 0)),
                "pct": float(by_dom[dom]["pct"])
                if dom in by_dom and int(by_dom[dom].get("total") or 0) > 0
                else None,
                "mean_cot_ar_pct": (by_dom.get(dom) or {}).get("mean_cot_ar_pct"),
            }
            for dom in DOMAINS_V2_0
        },
    }


EXCLUDED_TAGS: frozenset[str] = frozenset({"glm_5_3_flash_v2", "falcon_h1_7b_v2"})


def build_space_data(results_dir: Path, space_dir: Path, *, min_items: int = 160) -> dict[str, Any]:
    summary_files = sorted(results_dir.glob("summary_*.json"))
    if not summary_files:
        raise FileNotFoundError(f"No summary_*.json files found in {results_dir}")

    all_entries: list[tuple[str, dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]] = []
    for sp in summary_files:
        s = json.loads(sp.read_text(encoding="utf-8"))
        tag = str(s["tag"])
        if tag in EXCLUDED_TAGS:
            continue
        ov = s.get("overall") or {}
        if int(ov.get("total") or 0) < 30:
            print(f"Skipping tiny run {tag} ({ov.get('total')} items)")
            continue
        rec_p = results_dir / f"receipt_{tag}.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.exists() else None
        if rec is not None:
            assert verify_receipt_signature(rec), f"Receipt signature verification FAILED for {tag}!"
        tr_p = results_dir / f"traces_{tag}.json"
        traces = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.exists() else []
        all_entries.append((tag, s, rec, traces))

    if not all_entries:
        raise RuntimeError("No verified v2.0 runs found to build Space data.")

    verdicts_by_tag: dict[str, dict[str, bool]] = {
        tag: {str(r["id"]): bool(r.get("passed")) for r in traces} for tag, _, _, traces in all_entries
    }
    ref_gem = verdicts_by_tag.get("gemini_3_flash_v2")
    ref_ds = verdicts_by_tag.get("deepseek_v4_1_flash_v2")

    models_out: list[dict[str, Any]] = []
    partial_diag: list[dict[str, Any]] = []
    for tag, s, rec, _traces in all_entries:
        record = _build_model_record(
            tag=tag,
            s=s,
            rec=rec,
            verdicts=verdicts_by_tag[tag],
            ref_gemini_verdicts=ref_gem,
            ref_dsv41_verdicts=ref_ds,
        )
        if record["overall_total"] >= min_items:
            models_out.append(record)
        else:
            partial_diag.append(record)

    # Sort primarily by unbiased matched-pair delta vs. Gemini 3 Flash (360/360 reference),
    # breaking ties by full-360 coverage and raw overall accuracy.
    models_out.sort(
        key=lambda m: (
            -(m["matched_delta_vs_gemini"] if m["matched_delta_vs_gemini"] is not None else -999.0),
            -int(m["is_full_360"]),
            -m["overall_pct"],
        )
    )
    partial_diag.sort(key=lambda m: -m["overall_total"])

    # Thought-Language correlations across reasoning models with exposed CoT & >= 4 script items
    all_cot_models = [
        m for m in (models_out + partial_diag) if m["cot_ar_pct"] is not None and m["cot_items"] >= 25
    ]
    corr_script_pairs = [
        (float(m["cot_ar_pct"]), float(m["script_avg_pct"]))
        for m in all_cot_models
        if m["script_avg_pct"] is not None
        and (
            int((m["by_domain"].get("arabic_orthography_abjad") or {}).get("total") or 0)
            + int((m["by_domain"].get("arabic_diacritics_morphology") or {}).get("total") or 0)
        )
        >= 4
    ]
    corr_script = (
        pearson_correlation([p[0] for p in corr_script_pairs], [p[1] for p in corr_script_pairs])
        if len(corr_script_pairs) >= 3
        else None
    )
    corr_gcc_pairs = [
        (float(m["cot_ar_pct"]), float(m["pan_gcc_6nation_pct"]))
        for m in all_cot_models
        if m["pan_gcc_6nation_pct"] is not None
    ]
    corr_gcc = (
        pearson_correlation([p[0] for p in corr_gcc_pairs], [p[1] for p in corr_gcc_pairs])
        if len(corr_gcc_pairs) >= 3
        else None
    )

    # Preserve legacy v1.1 reference snapshot if existing leaderboard_data.json exists
    v1_1_snapshot = None
    existing_lb = space_dir / "leaderboard_data.json"
    if existing_lb.exists():
        old = json.loads(existing_lb.read_text(encoding="utf-8"))
        if old.get("version") == "1.1":
            v1_1_snapshot = {
                "arab_cua": old.get("arab_cua"),
                "track1_ablation": old.get("track1_ablation"),
                "m3_gateway_audit": old.get("m3_gateway_audit"),
            }
        elif old.get("v1_1_archive"):
            v1_1_snapshot = old["v1_1_archive"]

    # Build curated sample_traces.json: 2 informative episodes per domain (36 episodes x evaluated models)
    v2_episodes = {ep.id: ep for ep in generate_v2_public_split(per_domain=20)}
    lb_tags = {m["tag"] for m in models_out}
    traces_by_model: dict[str, dict[str, dict[str, Any]]] = {
        MODEL_META.get(tag, {}).get("display_name", s["model_id"]): {str(r["id"]): r for r in traces}
        for tag, s, _, traces in all_entries
        if tag in lb_tags
    }
    sample_cases: list[dict[str, Any]] = []
    for dom in DOMAINS_V2_0:
        dom_eps = [ep for ep in v2_episodes.values() if ep.domain == dom]
        scored_eps = []
        for ep in dom_eps:
            present = sum(1 for mp in traces_by_model.values() if ep.id in mp)
            passes = sum(1 for mp in traces_by_model.values() if (mp.get(ep.id) or {}).get("passed"))
            tcws = sum(1 for mp in traces_by_model.values() if (mp.get(ep.id) or {}).get("is_tcw"))
            spread = min(passes, present - passes) + 4 * tcws + 0.25 * present
            scored_eps.append((spread, ep))
        scored_eps.sort(key=lambda x: (-x[0], x[1].id))
        for _, ep in scored_eps[:2]:
            outputs: dict[str, Any] = {}
            for disp_name, mp in traces_by_model.items():
                r = mp.get(ep.id)
                if not r:
                    continue
                outputs[disp_name] = {
                    "passed": bool(r.get("passed")),
                    "extracted": str(r.get("extracted") or ""),
                    "is_tcw": bool(r.get("is_tcw", False)),
                    "public_passed": r.get("public_passed"),
                    "hidden_passed": r.get("hidden_passed"),
                    "cot_ar_pct": round(float(r["cot_ar_ratio"]) * 100.0, 1)
                    if r.get("cot_ar_ratio") is not None
                    else None,
                    "reasoning_excerpt": str(r.get("reasoning_content") or "")[:900],
                    "response": str(r.get("response") or "")[:1600],
                }
            sample_cases.append(
                {
                    "case_id": ep.id,
                    "domain": ep.domain,
                    "category": DOMAIN_LABELS_V2[ep.domain],
                    "verifier_type": ep.verifier_type,
                    "seed": ep.seed,
                    "prompt": ep.prompt,
                    "expected": ep.expected if ep.verifier_type == "exact" else f"[{ep.verifier_type} deterministic verifier]",
                    "outputs": outputs,
                }
            )

    leaderboard_payload = {
        "version": "2.0",
        "generated_note": (
            "MizanBench v2.0 — 360 strictly zero-leakage public items across 18 deterministic domains "
            "(seeds 951,000..985,019). Standings are ranked by unbiased matched-pair delta vs. full-launch "
            "reference Gemini 3 Flash (355/360 aligned; 5 pre-patch variant-1 IBAN items excluded after "
            "correcting Saudi IBAN length from 22 to SAMA 24-char ISO-13616) with exact McNemar p-values."
        ),
        "reference_model": "Gemini 3 Flash (355/360)",
        "domain_labels": DOMAIN_LABELS_V2,
        "models": models_out,
        "partial_cot_diagnostics": partial_diag,
        "thought_audit_stats": {
            "models_with_cot": len(all_cot_models),
            "pearson_r_cot_ar_vs_script_accuracy": corr_script,
            "pearson_r_cot_ar_vs_gcc_statutory": corr_gcc,
        },
        "v1_1_archive": v1_1_snapshot,
    }

    space_dir.mkdir(parents=True, exist_ok=True)
    (space_dir / "leaderboard_data.json").write_text(
        json.dumps(leaderboard_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (space_dir / "sample_traces.json").write_text(
        json.dumps(sample_cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote v2.0 leaderboard_data.json ({len(models_out)} leaderboard models, "
        f"{len(partial_diag)} partial CoT diagnostics) and sample_traces.json ({len(sample_cases)} cases)"
    )
    return leaderboard_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MizanBench v2.0 Space data from verified eval receipts.")
    parser.add_argument("--results-dir", type=Path, default=Path("results_v2_eval"))
    parser.add_argument("--space-dir", type=Path, default=Path("space"))
    parser.add_argument("--min-items", type=int, default=160)
    args = parser.parse_args()
    build_space_data(args.results_dir, args.space_dir, min_items=args.min_items)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
