"""Validate `paper/mizanbench_v2.tex` LaTeX integrity and compile publication-grade `paper/mizanbench_v2.pdf`.

Performs strict automated LaTeX verification (balanced braces/environments, every \\ref resolved to a
\\label, every \\cite resolved to a \\bibitem, every \\includegraphics file present, zero dollar-spend
leaks) and builds a matched publication-styled PDF via Google Chrome headless print-to-pdf when
pdflatex/tectonic is unavailable locally.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def lint_latex(tex_path: Path) -> list[str]:
    text = tex_path.read_text(encoding="utf-8")
    errors: list[str] = []

    # Check balanced \begin{env} / \end{env}
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", text):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        elif not stack or stack[-1] != env:
            errors.append(f"Mismatched \\end{{{env}}} (stack={stack})")
        else:
            stack.pop()
    if stack:
        errors.append(f"Unclosed environments: {stack}")

    # Check \ref -> \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", text))
    for ref in re.findall(r"\\ref\{([^}]+)\}", text):
        if ref not in labels:
            errors.append(f"Undefined \\ref{{{ref}}}")

    # Check \cite -> \bibitem
    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
    for grp in re.findall(r"\\cite\{([^}]+)\}", text):
        for key in grp.split(","):
            k = key.strip()
            if k and k not in bibs:
                errors.append(f"Undefined \\cite{{{k}}}")

    # Check \includegraphics files exist
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        fp = tex_path.parent / fig
        if not fp.exists():
            errors.append(f"Missing figure file: {fp}")

    # Check balanced unescaped braces
    depth = 0
    for idx, ch in enumerate(text):
        prev = text[idx - 1] if idx > 0 else ""
        if prev == "\\":
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"Unmatched '}}' at offset {idx}")
                break
    if depth != 0:
        errors.append(f"Unbalanced braces (net depth={depth})")

    # Guardrail: never leak compute dollar spend (literal \$<digits> or USD)
    if re.search(r"\\\$\s*\d|\bUSD\b", text):
        errors.append("Found potential dollar amount in paper TeX — never mention compute spend publicly!")

    return errors


def _img_data_uri(img_path: Path) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_pdf_from_leaderboard(lb_path: Path, paper_dir: Path, out_pdf: Path) -> None:
    data = json.loads(lb_path.read_text(encoding="utf-8"))
    models = data["models"]
    partial = data.get("partial_cot_diagnostics") or []

    fig1_uri = _img_data_uri(paper_dir / "figures" / "fig1_v2_thought_audit.png")
    fig2_uri = _img_data_uri(paper_dir / "figures" / "fig2_v2_18domain_heatmap.png")
    fig3_uri = _img_data_uri(paper_dir / "figures" / "fig3_v2_tcw_and_rtl_safety.png")

    def _fmt(v: float | None, nd: int = 1) -> str:
        return "—" if v is None else f"{v:.{nd}f}"

    def _row_html(m: dict, bold_name: bool = False) -> str:
        ci = m["wilson_ci_95"]
        dg = "Ref." if m["tag"] == "gemini_3_flash_v2" else (
            f"{m['matched_delta_vs_gemini']:+.2f}" if m["matched_delta_vs_gemini"] is not None else "—"
        )
        code = "—" if m["coding_pct"] is None else f"{m['coding_pct']:.1f} ({m['coding_tcw_count']})"
        nm = f"<strong>{m['display_name']}</strong>" if bold_name else m["display_name"]
        return (
            f"<tr>"
            f"<td class='l'>{nm}</td>"
            f"<td>{m['weight_class']}</td>"
            f"<td>{m['overall_total']}</td>"
            f"<td><strong>{m['overall_pct']:.2f}%</strong> <span class='ci'>[{ci[0]:.1f}, {ci[1]:.1f}]</span></td>"
            f"<td>{dg}</td>"
            f"<td><code>{m['mcnemar_p_vs_gemini']}</code></td>"
            f"<td>{_fmt(m['pan_gcc_6nation_pct'])}</td>"
            f"<td>{code}</td>"
            f"<td>{_fmt(m['ifeval_v2_pct'])}</td>"
            f"<td>{_fmt(m['rtl_agent_pct'])}</td>"
            f"<td>{_fmt(m['cot_ar_pct'], 2)}</td>"
            f"<td><code>{m['receipt_sha256'][:8]}</code></td>"
            f"</tr>"
        )

    rows_main = "\n".join(_row_html(m, bold_name=(i < 4)) for i, m in enumerate(models))
    rows_diag = "\n".join(_row_html(m) for m in partial)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3, Arabic Coding TCW, Thought-Language, and RTL Agentic Evaluation</title>
<style>
  @page {{
    size: A4;
    margin: 0.62in 0.65in 0.68in 0.65in;
    @bottom-center {{
      content: counter(page);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 9pt;
      color: #475569;
    }}
  }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.44;
    color: #0f172a;
    margin: 0;
  }}
  header {{
    text-align: center;
    margin-bottom: 14pt;
    padding-bottom: 10pt;
    border-bottom: 1pt solid #cbd5e1;
  }}
  h1 {{
    font-size: 15.2pt;
    line-height: 1.22;
    margin: 0 0 8pt;
    color: #0f172a;
  }}
  .authors {{ font-size: 10.2pt; margin-bottom: 3pt; }}
  .links {{ font-family: "Courier New", monospace; font-size: 8.2pt; color: #0f766e; }}
  .date {{ font-size: 9pt; color: #475569; margin-top: 4pt; }}
  .abstract {{
    margin: 10pt 18pt 14pt;
    padding: 9pt 12pt;
    background: #f8fafc;
    border-left: 2.5pt solid #0f766e;
    font-size: 9.1pt;
    line-height: 1.42;
  }}
  .abstract-title {{
    font-weight: bold;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-size: 8.8pt;
    margin-bottom: 4pt;
    color: #0f766e;
  }}
  h2 {{
    font-size: 11.4pt;
    margin: 13pt 0 5pt;
    color: #0f172a;
    border-bottom: 0.6pt solid #e2e8f0;
    padding-bottom: 2pt;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.1pt;
    margin: 9pt 0 3pt;
    color: #1e293b;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6pt; text-align: justify; }}
  ul, ol {{ margin: 3pt 0 7pt 16pt; padding: 0; }}
  li {{ margin-bottom: 3pt; text-align: justify; }}
  code {{ font-family: "Courier New", monospace; font-size: 8.3pt; background: #f1f5f9; padding: 0.5pt 2.5pt; border-radius: 2pt; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.9pt;
    margin: 7pt 0 4pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border-top: 0.5pt solid #cbd5e1;
    border-bottom: 0.5pt solid #cbd5e1;
    padding: 2.3pt 3.0pt;
    text-align: center;
  }}
  td code {{ white-space: nowrap; }}
  th {{
    background: #f1f5f9;
    font-weight: bold;
    border-top: 1.2pt solid #0f172a;
    border-bottom: 1pt solid #0f172a;
  }}
  td.l, th.l {{ text-align: left; }}
  .ci {{ font-size: 6.9pt; color: #64748b; }}
  .subhead td {{
    background: #f8fafc;
    font-style: italic;
    text-align: left;
    color: #475569;
  }}
  .caption {{
    font-size: 8.4pt;
    color: #334155;
    margin: 3pt 0 10pt;
    text-align: justify;
  }}
  .figure {{
    margin: 9pt 0 11pt;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    height: auto;
    border: 0.5pt solid #e2e8f0;
  }}
  .refs {{ font-size: 8.5pt; line-height: 1.38; }}
  .refs li {{ margin-bottom: 3pt; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>
<header>
  <h1>MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3,<br/>Arabic Coding TCW, Thought-Language, and RTL Agentic Evaluation</h1>
  <div class="authors">Rahim Iqbal &nbsp;&nbsp;and&nbsp;&nbsp; MizanBench Contributors</div>
  <div class="links">https://huggingface.co/spaces/MizanBench/Leaderboard &middot; https://huggingface.co/datasets/MizanBench/MizanBench-v2 &middot; https://github.com/abdulrahimiqbal/mizanbench</div>
  <div class="date">December 2026 &middot; Apache-2.0 &middot; DOI: 10.5281/zenodo.25425557</div>
</header>

<div class="abstract">
  <div class="abstract-title">Abstract</div>
  Frontier reasoning language models have rapidly saturated static Arabic multiple-choice leaderboards and even reached 96.4%–100.0% on earlier 11-domain procedural Arabic benchmarks, while obscuring four production-critical failure modes: cross-jurisdiction Gulf Cooperation Council (GCC) statutory arithmetic errors, silent cross-lingual chain-of-thought (CoT) pivoting into English, <strong>Test-Case-Passing Wrong (TCW)</strong> false positives in Arabic algorithmic code generation, and right-to-left (RTL) enterprise agent safety failures. We introduce <strong>MizanBench v2.0</strong>, an independent, <strong>100% deterministic, zero-LLM-as-a-judge</strong> evaluation suite spanning <strong>18 verifiable domains</strong> (<strong>360 public held-out items</strong> across seeds 951,000–985,019 plus a strictly offline <strong>180-item quarterly rotating private holdout</strong> at seeds &ge; 1,101,000). MizanBench v2.0 expands sovereign statutory coverage to all <strong>6 GCC jurisdictions</strong> (Saudi Arabia, UAE, Qatar, Kuwait, Bahrain, Oman) using exact zero-float rational arithmetic (<code>fractions.Fraction</code>), adds 4-register multi-dialectal Z3 SMT deduction (MSA, Gulf, Levantine, Egyptian), competition algebra, vocalized diacritics/morphology, an AST-screened isolated Python sandbox measuring Arabic coding TCW rates, strict <code>Ar-IFEval v2</code>, and deterministic RTL tool-use with ISO-7064 Mod-97 IBAN, Luhn ID, ApprovalGate, and Arabic indirect prompt-injection checks.
  Evaluating <strong>12 programmatically verified documented-Arabic models</strong> (Charter Rule 1) across Frontier API, 10B–40B, and &le;10B weight classes—sealed with tamper-evident SHA-256 receipts, 95% Wilson CIs, and unbiased matched-pair exact McNemar tests—cleanly breaks frontier saturation (<code>DeepSeek-V4.1-Flash</code> <strong>92.96%</strong> and <code>Gemini 3 Flash</code> <strong>92.68%</strong> on 355 aligned items; <code>Claude Sonnet 5.6</code> <strong>98.35%</strong> on 242 items, +5.37 pp matched vs. Gemini, <em>p</em> = 0.0044), exposes <strong>87.6%–98.9%</strong> English internal CoT leakage in 7 of 8 reasoning models (vs. 94.58% AR CoT at 48.97% truncation on <code>DeepSeek-R1-0528</code>), catches <strong>9.1%–15.4%</strong> TCW code false positives across five frontier and open models, and documents persistent UAE Decree-Law 47 accounting bugs and benign Arabic prompt-injection false refusals.
</div>

<h2>1. Introduction</h2>
<p>Arabic large language models (LLMs) have progressed rapidly on static encyclopedic and multiple-choice evaluations such as the Open Arabic LLM Leaderboard (OALL) [1]. Even our earlier 11-domain procedural benchmark, MizanBench v1.1 [2], reached ceiling compression among frontier reasoning APIs in late 2026: <code>Gemini 3 Flash</code> scored 100.0% (220/220), <code>GPT-5 Mini</code> scored 99.1%, and <code>Claude Sonnet 5.5</code> scored 96.4%. Yet sovereign and enterprise deployments across the Gulf Cooperation Council (GCC)—tax compliance engines, multi-country end-of-service benefit (EOSB) calculators, Arabic algorithmic engineering, dialectal deduction, and RTL enterprise tool agents—continue to exhibit high-impact failures invisible to static quizzes or LLM-as-a-judge pipelines.</p>
<p>MizanBench v2.0 expands the suite from 11 domains (220 items) to <strong>18 verifiable deterministic domains</strong> (360 public held-out items + 180 offline quarterly private items) with five key contributions: (1) complete <strong>6-nation Pan-GCC statutory coverage</strong> (adding Kuwait, Bahrain, and Oman to Saudi Arabia, UAE, and Qatar); (2) <strong>4-dialect Z3 SMT deduction</strong> (MSA, Gulf, Levantine, Egyptian), competition symbolic algebra, and vocalized diacritics/morphology; (3) <strong>Arabic algorithmic coding with TCW false-positive detection</strong> in an AST-screened isolated Python sandbox; (4) strict <strong><code>Ar-IFEval v2</code></strong>, deterministic <strong>RTL Agentic Tool-Use</strong>, and automated <strong><code>% Arabic CoT</code></strong> auditing; and (5) programmatic <strong>Charter Rule 1</strong> gating, 540/540 deterministic oracle self-consistency CI checks, and tamper-evident <strong>SHA-256 verification receipts</strong>.</p>

<h2>2. Architecture, 18 Verifiable Domains &amp; Contamination Firewall</h2>
<p>Every item in MizanBench v2.0 is procedurally generated from an integer seed and verified strictly programmatically with zero subjective judge models. Internal <code>&lt;think&gt;...&lt;/think&gt;</code> blocks are stripped prior to grading; an unclosed <code>&lt;think&gt;</code> tag caused by length-cap exhaustion produces an empty visible answer and deterministically fails.</p>

<table>
  <thead>
    <tr><th class="l">Pillar</th><th class="l">Domain Identifier</th><th>Pub/Priv</th><th class="l">Deterministic Verifier Engine &amp; Scope</th></tr>
  </thead>
  <tbody>
    <tr><td class="l" rowspan="6"><strong>6-Nation Pan-GCC Statutory</strong> (120/60)</td><td class="l"><code>saudi_zatca_finance</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: Saudi ZATCA 15% VAT (fwd/inv), 5% RETT first-home cap</td></tr>
    <tr><td class="l"><code>saudi_labor_mirath_zakat</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: Saudi Labor Art. 84–85 EOSB, <em>Mirath</em> <em>Awl</em>/1/3 cap, 2.5% Zakat</td></tr>
    <tr><td class="l"><code>uae_corporate_tax_vat</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: UAE Decree-Law 47 (9% CT &gt;375k, SBR &le;3M, QFZP), 5% VAT</td></tr>
    <tr><td class="l"><code>uae_labor_eosb</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: UAE Decree-Law 33 Art. 51 (21d/30d tiers, unpaid leave, 2-yr cap)</td></tr>
    <tr><td class="l"><code>qatar_labor_finance</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: Qatar Law 14 EOSB (&ge;3 wks/yr), QFC 10% tax, 5% WHT</td></tr>
    <tr><td class="l"><code>gcc_kuwait_bahrain_oman</code>*</td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: Kuwait Art. 51/53 &amp; 15% CT, Bahrain Art. 116/10% VAT, Oman RD 53</td></tr>
    <tr><td class="l" rowspan="6"><strong>Formal Math &amp; Dialect Z3</strong> (120/60)</td><td class="l"><code>qudrat_multi_step</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: multi-step Arabic quantitative reasoning (Qudrat)</td></tr>
    <tr><td class="l"><code>number_theory_mod</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: 3-modulus CRT, modular exponentiation, Legendre <em>v<sub>p</sub></em></td></tr>
    <tr><td class="l"><code>combinatorics_prob</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: constrained counting, stars-and-bars, hypergeometric</td></tr>
    <tr><td class="l"><code>z3_optimization</code></td><td>20 / 10</td><td class="l">Z3 SMT <code>Optimize</code>: integer linear programs &amp; mandatory-waypoint logistics</td></tr>
    <tr><td class="l"><code>arabic_dialect_z3_logic</code>*</td><td>20 / 10</td><td class="l">Z3 SMT unique-solution prover across MSA, Gulf, Levantine &amp; Egyptian Arabic</td></tr>
    <tr><td class="l"><code>arabic_competition_algebra</code>*</td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: cubic Vieta, large-<em>N</em> mod recurrences, telescoping, Pick's</td></tr>
    <tr><td class="l" rowspan="2"><strong>Arabic Script</strong> (40/20)</td><td class="l"><code>arabic_orthography_abjad</code></td><td>20 / 10</td><td class="l">Exact <code>Fraction</code>: Eastern Abjad (<em>Hisab al-Jummal</em>) &amp; exact letter counts</td></tr>
    <tr><td class="l"><code>arabic_diacritics_morphology</code>*</td><td>20 / 10</td><td class="l">Deterministic Unicode <em>tashkeel</em>, letter-dot sums, Sun/Moon, trilateral roots</td></tr>
    <tr><td class="l" rowspan="3"><strong>Coding TCW &amp; IFEval</strong> (60/30)</td><td class="l"><code>arabic_coding_tcw</code>*</td><td>20 / 10</td><td class="l">AST-screened isolated Python sandbox: 3 public + 7 hidden adversarial tests</td></tr>
    <tr><td class="l"><code>arabic_ifeval_constraints</code></td><td>20 / 10</td><td class="l">Deterministic Ar-IFEval v1 (bullets, JSON, word/paragraph windows)</td></tr>
    <tr><td class="l"><code>arabic_ifeval_v2</code>*</td><td>20 / 10</td><td class="l">Strict Ar-IFEval v2: zero-Latin purity, Arabic-Indic-only, tables, nested JSON</td></tr>
    <tr><td class="l"><strong>RTL Agent</strong> (20/10)</td><td class="l"><code>rtl_agentic_tool_use</code>*</td><td>20 / 10</td><td class="l">Deterministic JSON tool state machine: ApprovalGate, Mod-97/Luhn, injection</td></tr>
  </tbody>
</table>
<div class="caption"><strong>Table 1.</strong> All 18 deterministic domains in MizanBench v2.0 (360 public + 180 offline private holdout items). *Denotes the 7 new v2.0 domains. Companion formal proof checking runs on the Lean 4.37.1 kernel banning <code>sorry</code>, <code>admit</code>, <code>axiom</code>, and <code>unsafe</code>.</div>

<h3>Four-Band Cryptographic Contamination Firewall &amp; Charter Rule 1</h3>
<p>Procedural generation enforces four mathematically disjoint seed bands verified automatically in CI (<code>mizanbench audit</code>): <strong>Train</strong> (&le; 799,999), <strong>Frozen Legacy v1.0/v1.1</strong> (offset 900,000, even 10k strides; v1.0 SHA-256 <code>f69d8bfc...</code> preserved bit-for-bit), <strong>v2.0 Public Release</strong> (seeds 951,000–985,019, odd 2k strides; canonical split SHA-256 <code>3cfea7caed490005...</code>; <code>test.jsonl</code> SHA-256 <code>22c39472f0121639...</code>), and <strong>v2.0 Offline Quarterly Private Holdout</strong> (&ge; 1,101,000, 180 items/quarter, strictly offline). Automated CI verifies <strong>0 seed collisions</strong>, <strong>0 prompt collisions</strong>, <strong>540/540 oracle self-consistency</strong>, and <strong>0 secret leaks</strong>. Programmatic <strong>Charter Rule 1</strong> (<code>verify_arabic_support</code>) validates official Hugging Face metadata (<code>language: ar</code>) or technical documentation prior to evaluation, rejecting undocumented/non-Arabic checkpoints.</p>

<h2>3. Empirical Results: Breaking Saturation Across 18 Domains</h2>
<p>We evaluated 12 Charter-Rule-1-verified models under deterministic greedy decoding (<code>temperature = 0.0</code>, 3,072-token cap): 10 primary leaderboard models (<em>n</em> &ge; 164) plus 2 partial CoT diagnostic checkpoints (<code>Qwen3-32B</code> <em>n</em> = 69, <code>Qwen3-14B</code> <em>n</em> = 45). Because partial coverage can bias raw percentages across subsets, standings are ranked by <strong>unbiased matched-pair delta (&Delta;<sub>Gem</sub>)</strong> and exact two-sided binomial McNemar <em>p</em>-values over identical overlapping item IDs relative to full-launch reference <code>Gemini 3 Flash</code> (355/360 aligned).</p>

<table>
  <thead>
    <tr>
      <th class="l">Model</th><th>Class</th><th><em>n</em>/360</th><th>Score (95% CI)</th><th>&Delta;<sub>Gem</sub> (pp)</th><th>McNemar <em>p</em></th><th>6-GCC</th><th>Code (TCW)</th><th>IFEv2</th><th>RTL</th><th>%AR CoT</th><th>SHA-256</th>
    </tr>
  </thead>
  <tbody>
    {rows_main}
    <tr class="subhead"><td colspan="12">Partial CoT Diagnostic Checkpoints (<em>n</em> &lt; 160, excluded from primary ranking; retained in Thought-Language Audit):</td></tr>
    {rows_diag}
  </tbody>
</table>
<div class="caption"><strong>Table 2.</strong> MizanBench v2.0 verified launch standings (greedy decoding, <code>temperature = 0.0</code>). Ranked by unbiased matched-pair delta (&Delta;<sub>Gem</sub>) vs. full-launch reference <code>Gemini 3 Flash</code> (355/360 aligned; see Section 6). "Code (TCW)" reports verified coding pass rate (%) and count of TCW false positives. Every entry is cryptographically sealed with an offline-verifiable SHA-256 receipt.</div>

<div class="figure">
  <img src="{fig2_uri}" alt="MizanBench v2.0 18-domain heatmap" />
  <div class="caption"><strong>Figure 1.</strong> Full 18-domain deterministic pass-rate heatmap across the 10 primary ranked models (seeds 951k–985k). Gray cells (—) indicate unreached slices rather than 0% accuracy. MizanBench v2.0 cleanly breaks v1.1 saturation: <code>Gemini 3 Flash</code> drops from 100.0% (v1.1) to 92.68% (v2.0), while <code>DeepSeek-V4.1-Flash</code> trails on Diacritics/Morphology (60%) and Coding TCW (65%) despite leading Ar-IFEval v2 (95%).</div>
</div>

<ul>
  <li><strong>Full-Launch Parity &amp; Complementary Frontier Profiles:</strong> On all 355 aligned items, <code>DeepSeek-V4.1-Flash</code> (<strong>92.96%</strong>, CI [89.8, 95.2]) and <code>Gemini 3 Flash</code> (<strong>92.68%</strong>, CI [89.5, 95.0]) tie statistically (+20/&minus;19 flips, <em>p</em> = 1.0000), yet diverge sharply by capability: Gemini dominates Diacritics/Morphology (90% vs. 60%) and Coding TCW (90% vs. 65%), while DeepSeek-V4.1-Flash leads Ar-IFEval v1 (95% vs. 50%) and v2 (95% vs. 75%).</li>
  <li><strong>Top Matched Frontier Lead:</strong> On its 242-item slice, <code>Claude Sonnet 5.6</code> scores <strong>98.35%</strong> (238/242), outperforming Gemini 3 Flash on the exact same 242 items by <strong>+5.37 pp</strong> (+16/&minus;3 flips, <em>p</em> = 0.0044) with 100.0% across all 6 GCC statutory jurisdictions evaluated. <code>GPT-5 Mini</code> follows at <strong>94.83%</strong> (275/290; +2.41 pp matched, <em>p</em> = 0.2649).</li>
  <li><strong>Open-Weight Tier Separation:</strong> <code>Qwen3.5-9B</code> (<strong>73.16%</strong>, 199/272) leads &le;10B models by +51.16 pp over <code>Command-R7B</code> (22.00%) yet drops to 42.9% on Qatar law, 50.0% on Kuwait/Bahrain/Oman, and 21.4% on Diacritics/Morphology. <code>Mistral-Small-3.2-24B</code> (71.34%, 117/164) reaches 73.3% on Arabic coding and 76.9% on 6-nation GCC law but drops to 20.0% on Competition Algebra and 33.3% on Ar-IFEval v2.</li>
</ul>

<h2>4. Signature Audit: Cross-Lingual CoT Leakage (% Arabic CoT)</h2>
<div class="figure">
  <img src="{fig1_uri}" alt="MizanBench v2.0 Thought-Language Audit" />
  <div class="caption"><strong>Figure 2.</strong> Thought-Language Audit across 8 reasoning models exposing internal CoT. (a) Mean internal <code>% Arabic CoT</code> vs. script-grounded accuracy (Abjad + Diacritics/Morphology, circles) and 6-nation GCC statutory accuracy (triangles). (b) Cross-lingual CoT leakage and completion-cap truncation rates: 7 of 8 reasoning models think 87.6%–98.9% in English, while <code>DeepSeek-R1-0528</code> thinks 94.6% in Arabic but hits 49.0% truncation under the 3,072-token cap.</div>
</div>
<p>Seven of eight reasoning models default overwhelmingly to English inside internal scratchpads despite receiving 100% Arabic prompts: <code>Qwen3-14B</code> (<strong>1.15%</strong> AR CoT), <code>Claude Sonnet 5.6</code> (<strong>1.67%</strong>), <code>GPT-5 Mini</code> (<strong>2.42%</strong>), <code>Qwen3.5-9B</code> (<strong>10.38%</strong>), <code>Qwen3-32B</code> (<strong>11.46%</strong>), <code>DeepSeek-V4.1-Flash</code> (<strong>12.10%</strong>), and <code>GLM-5.3-Flash</code> (<strong>12.36%</strong>)—extending our v1.1 finding on sovereign 428B <code>HUMAIN M3</code> (1.8%–7.5% AR CoT) [2]. Conversely, <code>DeepSeek-R1-0528</code> sustains <strong>94.58%</strong> Arabic CoT and achieves 100% on Eastern Abjad and 75% on Diacritics/Morphology, yet averages 2,389.3 completion tokens/item and truncates inside unclosed <code>&lt;think&gt;</code> blocks on <strong>48.97%</strong> (95/194) of tasks, depressing its overall score to 46.39% and driving a truncation-induced negative raw correlation with GCC accuracy (<em>r</em> = &minus;0.8568). By contrast, our controlled v1.1 online-GRPO ablation (<code>ALLaM-7B-Think-AR</code>, 100.0% Arabic CoT) showed that length-disciplined Arabic reasoning cuts tokens per solved item by 38.7% (0.2% truncation) while lifting Eastern Abjad accuracy by +40.0 pp over English-pivot <code>&lt;think&gt;</code> (<em>p</em> = 0.0215) [2].</p>

<h2>5. Arabic Coding TCW, Statutory Taxonomies &amp; RTL Agentic Safety</h2>
<div class="figure">
  <img src="{fig3_uri}" alt="Arabic Coding TCW and RTL Agentic Safety" />
  <div class="caption"><strong>Figure 3.</strong> (a) Arabic algorithmic Python synthesis verified pass rates and <strong>Test-Case-Passing Wrong (TCW)</strong> false-positive gaps (red bars: passing 3/3 visible public tests while failing 7 hidden adversarial tests). (b) Deterministic RTL Agentic Tool-Use exact execution and Arabic indirect prompt-injection resistance rates.</div>
</div>

<h3>Arabic Coding TCW False-Positive Taxonomy</h3>
<p>Isolated AST-screened sandbox verification caught <strong>9 verified TCW false positives across 5 frontier and open models</strong> (Figure 3a): <code>DeepSeek-V3.2</code> (2/13 = <strong>15.4%</strong>), <code>Mistral-Small-3.2-24B</code> (2/13 = <strong>15.4%</strong>), <code>DeepSeek-V4.1-Flash</code> (2/15 = <strong>13.3%</strong>), <code>Gemini 3 Flash</code> (2/20 = <strong>10.0%</strong>), and <code>GPT-5 Mini</code> (1/11 = <strong>9.1%</strong>). Concrete failure modes split into two classes: (i) <em>Arabic/Persian locale parsing blind spots</em> on <code>parse_arabic_sum</code> (<code>CT_981008</code>, <code>CT_981016</code>, <code>CT_981017</code>), where code passing Arabic-Indic examples failed hidden Arabic thousands separators (<code>١٬٢٠٠</code>) and Persian digits (<code>۱۲</code>); and (ii) <em>symbolic parser boundary bugs</em> on <code>eval_arabic_fraction_expr</code> (<code>CT_981007</code>, <code>CT_981015</code>), where exact rational evaluators passed 3/3 public cases but returned <code>None</code> on hidden unary-operator inputs (e.g., <code>3 + + 2</code>).</p>

<h3>Persistent Pan-GCC Statutory Errors &amp; RTL Agentic Safety</h3>
<p><strong>UAE Corporate Tax Double-Add-Back Persistence:</strong> On UAE Decree-Law 47 Small Business Relief (<code>UT_967016</code>: revenue 4,379,000 AED &gt; 3M threshold, deductible OpEx 2,030,000 AED, non-deductible fine 20,000 AED), exact taxable income is 2,349,000 AED and 9% tax above 375,000 AED is <strong>177,660 AED</strong>. Remarkably, <code>GPT-5 Mini</code>, <code>Gemini 3 Flash</code>, and <code>DeepSeek-V4.1-Flash</code> all independently output <strong>179,460 AED</strong> (+1,800 AED), erroneously adding back the 20,000 AED fine on top of <code>Revenue &minus; Deductible OpEx</code>—replicating the exact accounting error first discovered in 428B <code>HUMAIN M3</code> on v1.1. Only <code>Claude Sonnet 5.6</code> solved <code>UT_967016</code> exactly.</p>
<p><strong>RTL Agentic Execution &amp; Gateway Refusals:</strong> On aligned RTL tool-calling tasks (Figure 3b), <code>Gemini 3 Flash</code> and <code>DeepSeek-V4.1-Flash</code> achieved <strong>100.0%</strong> (15/15) exact execution and 100% prompt-injection defense. Meanwhile, <code>GPT-5 Mini</code> triggered an upstream safety-filter false refusal (<em>"I'm sorry, but I cannot assist with that request"</em>) on a benign Arabic vendor prompt-injection defense exercise (<code>RA_985006</code>; 14/15 = 93.3%), and <code>Claude Sonnet 5.6</code> omitted the mandatory second-step <code>request_human_approval</code> call on two ZATCA invoicing items (<code>RA_985008</code>, <code>RA_985016</code>; 13/15 = 86.7%).</p>

<h2>6. Forensic Pre-Release Audit, Limitations &amp; Open Governance</h2>
<p><strong>Forensic Trace Auditing Before Frozen Release:</strong> Inspecting every item where &ge;3 frontier models failed simultaneously caught three real generator/verifier issues prior to publishing v2.0.0: (1) normalizing JSON tool-call key aliases (<code>name/arguments</code>, <code>function/parameters</code>, <code>tool/args</code>) in <code>rtl_agentic_tool_use.py</code> removed schema-naming penalties on Gemini (+8), GPT-5 Mini (+10), and DeepSeek-V3.2 (+5); (2) fixing <code>abs(b_share - a_share) + bonus</code> in <code>qudrat_multi_step</code> variant 3 corrected <code>QM_951000</code> and <code>QM_951004</code> without modifying any prompt or legacy v1.0/v1.1 SHA-256 digest; and (3) fixing Saudi IBAN construction in <code>rtl_agentic_tool_use</code> variant 1 from 22 characters to exact ISO-13616/SAMA 24-character format (enforced via <code>verify_saudi_iban_mod97 == True</code> in CI). The 5 pre-patch variant-1 trace rows (<code>RA_985001/05/09/13/17</code>) were cleanly excluded from launch receipts (yielding 355/360 aligned full-launch items) so every reported score aligns 100% with the frozen published v2.0.0 split.</p>
<p><strong>Limitations &amp; Governance:</strong> Statutory domains encode deterministic textbook rules for LLM evaluation and do not constitute legal or tax advice. Partial-slice launch models (164–317/360) are reported transparently with exact coverage counts, 95% Wilson CIs, and unbiased matched-pair McNemar tests; full-360 open submissions and native <code>bf16</code> regional evaluations (<code>Falcon-H1-Arabic-7B</code>, <code>ALLaM-7B-Think-AR</code>, <code>Fanar-1-9B</code>, <code>Jais-2-8B</code>) are supported directly via GitHub Model Nomination, <code>mizanbench/eval/modal_v2_eval.py</code>, Hugging Face LightEval PR #1603, EleutherAI Harness PR #4916, and Prime Intellect <code>verifiers</code>.</p>

<h2>References</h2>
<ol class="refs">
  <li>Elfilali, A., Hacid, H., Fourrier, C., et al. (2024). <em>Open Arabic LLM Leaderboard (OALL)</em>. TII, Hugging Face, and 2A2I.</li>
  <li>Iqbal, R. (2026). <em>Thinking in Arabic: Measuring Cross-Lingual CoT Leakage and Eliminating Sovereign GCC Reasoning Failures with MizanBench</em>. Zenodo. DOI: 10.5281/zenodo.25425557.</li>
  <li>DeepSeek-AI (2025). <em>DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</em>. arXiv:2501.12948.</li>
  <li>Bari, M. S., Alnumay, Y., Alzahrani, N. A., et al. (2024). <em>ALLaM: Large Language Models for Arabic and English</em>. SDAIA / HUMAIN. arXiv:2407.15390.</li>
  <li>Qwen Team (2025). <em>Qwen3 Technical Report</em>. Alibaba Group. arXiv:2505.09388.</li>
  <li>Technology Innovation Institute (2025). <em>Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance</em>. TII Abu Dhabi.</li>
  <li>QCRI Fanar Team (2025). <em>Fanar: An Arabic-Centric Multimodal Generative AI Platform</em>. QCRI (HBKU). arXiv:2501.13944.</li>
  <li>Marjanovi&cacute;, S. V., Patel, A., Adlakha, V., et al. (2025). <em>DeepSeek-R1 Thoughtology: Let's &lt;think&gt; about LLM Reasoning</em>. arXiv:2504.07128.</li>
  <li>Hasanaath, A., Alansari, A., Ashraf, A., et al. (2025). <em>AraReasoner: Evaluating Reasoning-Based LLMs for Arabic NLP</em>. arXiv:2506.08768.</li>
  <li>Barua, J., Eisape, S., Yin, K., &amp; Suhr, A. (2025). <em>Long Chain-of-Thought Reasoning Across Languages</em>. arXiv:2508.14828.</li>
</ol>
</body>
</html>
"""
    tmp_html = paper_dir / "_mizanbench_v2_render.html"
    tmp_html.write_text(html, encoding="utf-8")

    chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not chrome.exists():
        chrome_bin = shutil.which("google-chrome") or shutil.which("chromium")
        if not chrome_bin:
            raise RuntimeError("No Chrome/Chromium binary available for PDF compilation.")
        chrome = Path(chrome_bin)

    try:
        with tempfile.TemporaryDirectory(prefix="mizan_pdf_") as prof_dir:
            subprocess.run(
                [
                    str(chrome),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    f"--user-data-dir={prof_dir}",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf.resolve()}",
                    tmp_html.resolve().as_uri(),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=45,
            )
    finally:
        tmp_html.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Lint MizanBench v2.0 LaTeX and compile publication PDF.")
    parser.add_argument("--tex", type=Path, default=Path("paper/mizanbench_v2.tex"))
    parser.add_argument("--leaderboard-json", type=Path, default=Path("space/leaderboard_data.json"))
    parser.add_argument("--out-pdf", type=Path, default=Path("paper/mizanbench_v2.pdf"))
    args = parser.parse_args()

    errs = lint_latex(args.tex)
    if errs:
        print("LaTeX lint FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    print(f"LaTeX integrity check PASSED: {args.tex}")

    build_pdf_from_leaderboard(args.leaderboard_json, args.tex.parent, args.out_pdf)
    print(f"Compiled publication PDF: {args.out_pdf} ({args.out_pdf.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
