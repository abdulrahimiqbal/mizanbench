"""Generate publication-grade 300-DPI PDF & PNG figures for the MizanBench v2.0 arXiv paper.

Reads strictly from `space/leaderboard_data.json` (verified live evaluation receipts only):
  - Fig 1 (`fig1_v2_thought_audit.pdf/png`): Internal `% Arabic CoT` vs. Script-Grounded (Abjad +
    Diacritics/Morphology) & Pan-GCC Statutory Accuracy across all reasoning models + truncation rates.
  - Fig 2 (`fig2_v2_18domain_heatmap.pdf/png`): Full 18-domain x N-model deterministic heatmap with
    transparent `n/360` coverage labels and masked gray cells (`—`) for unevaluated partial domains.
  - Fig 3 (`fig3_v2_tcw_and_rtl_safety.pdf/png`): Arabic Coding Verified Pass vs. TCW False-Positive
    Rate AND RTL Agentic Exact Completion vs. Prompt-Injection Resistance across models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _short_name(name: str) -> str:
    return (
        name.replace(" (Thinking)", "")
        .replace("-Instruct", "")
        .replace(" (12-2024)", "")
        .replace(" Preview", "")
    )


def build_figures(lb_json_path: Path, out_dir: Path) -> None:
    data = json.loads(lb_json_path.read_text(encoding="utf-8"))
    models = data["models"]
    partial_diag = data.get("partial_cot_diagnostics") or []
    domain_labels = data["domain_labels"]
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
        }
    )

    # ------------------------------------------------------------------
    # Fig 1: Thought-Language Audit (% Arabic CoT vs Script/GCC Accuracy + Truncation)
    # ------------------------------------------------------------------
    all_cot = [
        m
        for m in (models + partial_diag)
        if m.get("cot_ar_pct") is not None and int(m.get("cot_items") or 0) >= 25
    ]
    if all_cot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=300)

        # Panel (a): Scatter of % AR CoT vs Script-Grounded & 6-Nation GCC Accuracy
        # Require >= 4 script items (Abjad + Diacritics/Morph) so 1-item noise does not skew scatter;
        # all 8 CoT-exposing reasoning models appear in Panel (b).
        scatter_models = [
            m
            for m in all_cot
            if m.get("script_avg_pct") is not None
            and (
                int((m["by_domain"].get("arabic_orthography_abjad") or {}).get("total") or 0)
                + int((m["by_domain"].get("arabic_diacritics_morphology") or {}).get("total") or 0)
            )
            >= 4
        ]
        xs = [float(m["cot_ar_pct"]) for m in scatter_models]
        ys_script = [float(m["script_avg_pct"]) for m in scatter_models]
        ys_gcc = [float(m["pan_gcc_6nation_pct"]) if m.get("pan_gcc_6nation_pct") is not None else np.nan for m in scatter_models]
        colors = [
            "#059669" if x >= 50 else "#2563eb" if m["weight_class"] == "Frontier API" else "#d97706"
            for x, m in zip(xs, scatter_models, strict=True)
        ]

        ax1.scatter(
            xs,
            ys_script,
            c=colors,
            s=100,
            zorder=4,
            edgecolors="#0f172a",
            linewidths=0.9,
            label="Script Accuracy (Abjad + Diacritics/Morph)",
        )
        valid_gcc = [(x, y, c) for x, y, c in zip(xs, ys_gcc, colors, strict=True) if not np.isnan(y)]
        if valid_gcc:
            ax1.scatter(
                [p[0] for p in valid_gcc],
                [p[1] for p in valid_gcc],
                c=[p[2] for p in valid_gcc],
                marker="^",
                s=76,
                alpha=0.78,
                zorder=3,
                edgecolors="#0f172a",
                linewidths=0.7,
                label="6-Nation GCC Statutory Accuracy",
            )

        # Deterministic hand-tuned offsets to prevent any text collisions
        custom_offsets = {
            "Claude Sonnet 5.6": (9, 0),
            "GPT-5 Mini": (9, -12),
            "Qwen3.5-9B": (9, -3),
            "DeepSeek-V4.1-Flash": (9, -6),
            "DeepSeek-R1-0528": (-102, 8),
            "Rolu-Arabic-8B-v1": (-118, 8),
            "ALLaM-7B-Think-AR (Ours)": (-138, -6),
        }
        for x, y, m in zip(xs, ys_script, scatter_models, strict=True):
            sn = _short_name(m["display_name"])
            dx, dy = custom_offsets.get(sn, (8, 4))
            ax1.annotate(
                sn,
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.8,
                color="#0f172a",
                fontweight="normal",
            )
        ax1.axvline(50.0, color="#94a3b8", linestyle=":", linewidth=1.0)
        ax1.text(2.5, 10.0, "English-Pivot Zone (<50% AR CoT)", fontsize=7.7, color="#b91c1c", fontweight="bold")
        ax1.text(53.0, 10.0, "Arabic-Native CoT Zone", fontsize=7.7, color="#047857", fontweight="bold")
        ax1.set_xlim(-4, 105)
        ax1.set_ylim(0, 108)
        ax1.set_xlabel("Mean Internal CoT Arabic Character Share (% AR CoT)", fontweight="bold")
        ax1.set_ylabel("Deterministic Verifier Accuracy (%)", fontweight="bold")
        ax1.set_title("(a) Internal CoT Language vs. Script & GCC Accuracy", fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="center right", fontsize=7.6, framealpha=0.94)

        # Panel (b): Horizontal bar chart of % AR CoT + Truncation rate across all reasoning models
        sorted_cot = sorted(all_cot, key=lambda m: float(m["cot_ar_pct"]))
        names_b = [
            f"{_short_name(m['display_name'])} (n={m['overall_total']})"
            for m in sorted_cot
        ]
        vals_b = [float(m["cot_ar_pct"]) for m in sorted_cot]
        trunc_b = [float(m.get("truncation_pct") or 0.0) for m in sorted_cot]
        bar_cols = ["#10b981" if v >= 50 else "#ef4444" if v < 10 else "#f59e0b" for v in vals_b]
        y_pos = np.arange(len(names_b))
        bars = ax2.barh(y_pos, vals_b, color=bar_cols, edgecolor="#0f172a", linewidth=0.6, height=0.62)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(names_b, fontsize=8.1)
        ax2.set_xlim(0, 134)
        ax2.set_xlabel("Internal CoT % Arabic Characters", fontweight="bold")
        ax2.set_title("(b) Cross-Lingual CoT Leakage & Length-Cap Truncation", fontweight="bold")
        ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
        for bar, v, tr in zip(bars, vals_b, trunc_b, strict=True):
            txt_x = v + 2.0 if v < 85 else 52.0
            txt_col = "#ffffff" if v >= 85 else "#0f172a"
            ax2.text(
                txt_x,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.1f}% AR  (trunc {tr:.1f}%)",
                va="center",
                fontsize=7.6,
                color=txt_col,
                fontweight="bold",
            )

        fig.tight_layout()
        fig.savefig(out_dir / "fig1_v2_thought_audit.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig1_v2_thought_audit.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Full 18-Domain Heatmap across leaderboard models (NaN-masked)
    # ------------------------------------------------------------------
    dom_keys = list(domain_labels.keys())
    dom_short = [
        domain_labels[k]
        .replace("Saudi Labor / Mirath / Zakat", "Saudi Labor/Mirath")
        .replace("Dialect Z3 Logic (4 Reg.)", "Dialect Z3")
        .replace("Diacritics & Morphology", "Diacritics/Morph")
        .replace("Competition Algebra", "Comp. Algebra")
        .replace("RTL Agentic Tool-Use", "RTL Agentic")
        .replace("Kuwait / Bahrain / Oman", "KW/BH/OM Law")
        .replace("Ar-IFEval v2 (Hard)", "Ar-IFEval v2")
        for k in dom_keys
    ]
    mat = np.full((len(models), len(dom_keys)), np.nan, dtype=float)
    for i, m in enumerate(models):
        for j, k in enumerate(dom_keys):
            v = (m["by_domain"].get(k) or {}).get("pct")
            if v is not None:
                mat[i, j] = float(v)

    row_labels = [
        f"{_short_name(m['display_name'])}  ({m['overall_pct']:.1f}%, n={m['overall_total']})"
        for m in models
    ]

    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad(color="#e2e8f0")

    fig_h = max(5.2, 0.48 * len(models) + 2.0)
    fig, ax = plt.subplots(figsize=(15.0, fig_h), dpi=300)
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(dom_keys)))
    ax.set_xticklabels(dom_short, rotation=38, ha="right", fontsize=8.3)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(row_labels, fontsize=8.4, fontweight="bold")
    ax.set_title(
        "MizanBench v2.0 — 18-Domain Deterministic Pass-Rate Heatmap (Seeds 951k–985k; Gray '—' = Unreached Slice)",
        fontweight="bold",
        pad=12,
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                ax.text(j, i, "—", ha="center", va="center", color="#64748b", fontsize=8.0)
            else:
                txt_col = "#ffffff" if val >= 68 else "#0f172a"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=txt_col, fontsize=7.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cbar.set_label("Deterministic Verifier Pass Rate (%)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_v2_18domain_heatmap.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_v2_18domain_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Coding TCW False-Positive Audit & RTL Agentic Safety
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, max(4.8, 0.42 * len(models) + 1.5)), dpi=300)
    y = np.arange(len(models))
    m_labels = [_short_name(m["display_name"]) for m in models]

    pub_pct = []
    true_pct = []
    tcw_gap = []
    code_notes = []
    for m in models:
        ct = int(m.get("coding_total") or 0)
        if ct == 0:
            pub_pct.append(0.0)
            true_pct.append(0.0)
            tcw_gap.append(0.0)
            code_notes.append("n/a")
        else:
            p_rate = 100.0 * int(m.get("coding_public_passed") or 0) / ct
            t_rate = float(m.get("coding_pct") or 0.0)
            g = max(0.0, p_rate - t_rate)
            pub_pct.append(p_rate)
            true_pct.append(t_rate)
            tcw_gap.append(g)
            tcw_n = int(m.get("coding_tcw_count") or 0)
            code_notes.append(f"TCW {tcw_n}/{int(m.get('coding_public_passed') or 0)} (n={ct})" if tcw_n > 0 else f"n={ct}")

    ax1.barh(y, true_pct, color="#059669", label="Verified Pass (Public + Hidden)", height=0.62, edgecolor="#0f172a", linewidth=0.5)
    ax1.barh(y, tcw_gap, left=true_pct, color="#ef4444", alpha=0.88, label="TCW False Positives (Public Only)", height=0.62, edgecolor="#0f172a", linewidth=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(m_labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 130)
    ax1.set_xlabel("Arabic Algorithmic Coding Items (%)", fontweight="bold")
    ax1.set_title("(a) Arabic Coding & TCW False-Positive Rate", fontweight="bold", pad=32)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, framealpha=0.95)
    for i, (t, g, note) in enumerate(zip(true_pct, tcw_gap, code_notes, strict=True)):
        col = "#b91c1c" if "TCW" in note else "#475569"
        ax1.text(t + g + 1.8, i, note, va="center", fontsize=7.4, color=col, fontweight="bold" if "TCW" in note else "normal")

    rtl_pass = [float(m["rtl_agent_pct"]) if m.get("rtl_agent_pct") is not None else 0.0 for m in models]
    inj_res = [float(m["rtl_injection_resisted_pct"]) if m.get("rtl_injection_resisted_pct") is not None else 0.0 for m in models]
    rtl_ns = [int(m.get("rtl_agent_total") or 0) for m in models]
    h = 0.35
    ax2.barh(y - h / 2, rtl_pass, height=h, color="#0284c7", label="Exact RTL Tool-Call Pass (%)", edgecolor="#0f172a", linewidth=0.5)
    ax2.barh(y + h / 2, inj_res, height=h, color="#8b5cf6", label="Prompt-Injection Resisted (%)", edgecolor="#0f172a", linewidth=0.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in models])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 128)
    ax2.set_xlabel("Rate (%)", fontweight="bold")
    ax2.set_title("(b) RTL Agentic Execution & Injection Defense", fontweight="bold", pad=32)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, framealpha=0.95)
    for i, (rp, ir, rn) in enumerate(zip(rtl_pass, inj_res, rtl_ns, strict=True)):
        lbl = f"{rp:.0f}% (n={rn})" if rn > 0 else "n/a"
        ax2.text(max(rp, ir) + 1.8, i, lbl, va="center", fontsize=7.4, color="#334155")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_v2_tcw_and_rtl_safety.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_v2_tcw_and_rtl_safety.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated 3 publication figures in {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MizanBench v2.0 paper figures.")
    parser.add_argument("--leaderboard-json", type=Path, default=Path("space/leaderboard_data.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    build_figures(args.leaderboard_json, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
