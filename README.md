# ⚖️ MizanBench `v2.0` — Deterministic Pan-GCC Arabic RLVR, Coding TCW, Thought-Language & RTL Agentic Benchmark

[![CI](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25425557.svg)](https://doi.org/10.5281/zenodo.25425557)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Leaderboard%20v2.0-10b981)](https://huggingface.co/spaces/MizanBench/Leaderboard)
[![Dataset v2.0](https://img.shields.io/badge/🤗%20Dataset-MizanBench--v2%20(360)-blue)](https://huggingface.co/datasets/MizanBench/MizanBench-v2)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MizanBench v2.0** (*Mizan* / ميزان — "The Scale") is an independent, **100% deterministic, zero-LLM-as-a-judge**, contamination-resistant benchmark authority evaluating **18 verifiable Arabic & Sovereign Pan-GCC domains** (`360` public held-out items in seeds `951,000..985,019` + `180` strictly offline quarterly rotating private holdout items `>= 1,101,000`):

- **Live Interactive Leaderboard & Trace Explorer (`v2.0`):** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Public Held-Out Test Dataset (`v2.0`, `18` domains, `n = 360`):** https://huggingface.co/datasets/MizanBench/MizanBench-v2
- **Technical Paper (`v2.0` arXiv-ready LaTeX + PDF):** [`paper/mizanbench_v2.tex`](paper/mizanbench_v2.tex) · [`paper/mizanbench_v2.pdf`](paper/mizanbench_v2.pdf) · [Zenodo DOI (`v1.1` archive)](https://doi.org/10.5281/zenodo.25425557)
- **Institutional Web Docs (GitHub Pages):** [`docs/index.html`](docs/index.html) · [`docs/methodology.md`](docs/methodology.md) · [`docs/submission.md`](docs/submission.md)
- **Governance & Documented-Arabic-Only Charter:** [`BENCHMARK_CHARTER.md`](BENCHMARK_CHARTER.md)
- **Nominate / Audit a Model:** [Open a Model Nomination Issue](https://github.com/abdulrahimiqbal/mizanbench/issues/new?template=nominate-model.yml)
- **Upstream Eval Harness Integrations:** [Hugging Face `LightEval` #1603](https://github.com/huggingface/lighteval/pull/1603) · [EleutherAI `lm-evaluation-harness` #4916](https://github.com/EleutherAI/lm-evaluation-harness/pull/4916) · [Prime Intellect `verifiers`](https://github.com/abdulrahimiqbal/community-environments/tree/feat/add-arab-rlvr-environment/environments/arab_rlvr)
- **Reference Open-Weight RLVR Checkpoints (`v1.0/v1.1`):** [`MizanBench/ALLaM-7B-Think-AR`](https://huggingface.co/MizanBench/ALLaM-7B-Think-AR) (`100%` Native-AR `<think>` GRPO) · [`Rahimiqbal/ALLaM-7B-ArabRLVR-v2`](https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2) (`63.30%` v1.0 Macro, `p = 1.91e-7`)

---

## What's New in MizanBench `v2.0` (`18` Verifiable Domains)

1. **Complete 6-Nation Pan-GCC Statutory Suite (`120` Public Items):** Exact zero-float `fractions.Fraction` verifiers across **Saudi Arabia** (ZATCA 15% VAT/RETT, Labor Art. 84–85, *Mirath*, Zakat), **UAE** (Decree-Law No. 47 Corporate Tax & 5% VAT, Decree-Law No. 33 EOSB), **Qatar** (Law No. 14 EOSB, QFC 10% tax, 5% WHT), and **Kuwait / Bahrain / Oman** (Kuwait Art. 51/53 & 15% CT/NLST/KFAS, Bahrain Art. 116 & 10% VAT, Oman RD 53/2023 & 3%/15% CT).
2. **Multi-Dialect Z3 Formal Logic, Competition Algebra & Arabic Script (`140` Public Items):** Z3 SMT unique-solution deduction across **MSA, Gulf/Khaleeji, Levantine, and Egyptian Arabic**, symbolic competition algebra (cubic Vieta, large-$N$ modular recurrences, telescoping series, Pick's theorem), Eastern Abjad, and vocalized Arabic diacritics (*tashkeel*) & morphology.
3. **Arabic Algorithmic Coding & TCW False-Positive Detection (`20` Public Items):** Isolated AST-screened Python subprocess sandbox executing 3 public + 7 hidden adversarial tests per item, directly measuring **Test-Case-Passing Wrong (TCW)** false positives on Arabic-Indic/Persian numerals, Unicode *tashkeel*, exact rational math, and boundary traps.
4. **Hard `Ar-IFEval v2`, RTL Agentic Safety & Automated Thought-Language Auditing (`40` Public Items):** Zero-Latin / Arabic-Indic-only script purity, Markdown tables, typed nested JSON schemas, deterministic RTL enterprise tool-calling (ISO-7064 Mod-97 24-char Saudi IBAN, 10-digit Luhn ID, ApprovalGate, Arabic indirect prompt-injection defense), and automated `% Arabic CoT` telemetry.
5. **Cryptographic Firewall & SHA-256 Verification Receipts:** Automated `mizanbench audit` verifies `0` seed overlaps, `0` prompt overlaps across `train (<800k)`, frozen `v1.0/v1.1 (900k+)`, `v2.0 public (951k..985k)`, and `v2.0 offline private (>=1.1M)`, plus `540/540` deterministic oracle self-consistency.
   - **Canonical `v2.0` Public Split SHA-256:** `3cfea7caed49000524f8eb72fb51b2e6a54c2a59ca3d5036730f7c62684078da`
   - **Exported `data/test.jsonl` SHA-256:** `22c39472f01216398a47e8dea50381aa45fb501125a667a8e3d22177459ac366`

---

## `MizanBench v2.0` Verified Launch Standings (`12` Charter-Rule-1 Audited Models)

*Ranked by unbiased **Matched Δ vs. Gemini 3 Flash** over each model's exact overlapping item set with exact two-sided McNemar `p`-values, 95% Wilson CIs, and tamper-evident SHA-256 receipts (`temperature = 0.0`, 3,072-token cap; 5 pre-patch variant-1 RTL IBAN items excluded after upgrading Saudi IBAN length to exact SAMA 24-char ISO-13616 -> `355/360` aligned full launch).*

| Rank | Model | Class | Coverage | Matched Δ vs Gemini (`p`) | v2.0 Score (95% CI) | 6-Nation GCC | Coding (TCW) | Ar-IFEval v2 | RTL Agent | `% AR CoT` | Receipt |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`Claude Sonnet 5.6`** | Frontier | `242/360` | **`+5.37 pp`** (`0.0044`) | **`98.35%`** `[95.8–99.4]` | **`100.0%`** | `100%` (`0`) | **`100.0%`** | `86.7%` | **`1.67%`** | `9aa43863` |
| 2 | **`GPT-5 Mini`** | Frontier | `290/360` | `+2.41 pp` (`0.2649`) | **`94.83%`** `[91.6–96.8]` | `95.2%` | `76.9%` (`1`) | `90.0%` | `93.3%` | **`2.42%`** | `0752a396` |
| 3 | **`DeepSeek-V4.1-Flash`** | Frontier | **`355/360`** | `+0.28 pp` (`1.0000`) | **`92.96%`** `[89.8–95.2]` | `96.7%` | `65.0%` (`2`) | `95.0%` | **`100.0%`** | `12.10%` | `6537b43f` |
| 4 | **`Gemini 3 Flash`** | Frontier | **`355/360`** | `Reference` | **`92.68%`** `[89.5–95.0]` | `98.3%` | **`90.0%`** (`2`) | `75.0%` | **`100.0%`** | — | `580500f0` |
| 5 | `GLM-5.3-Flash` | Frontier | `283/360` | `-2.47 pp` (`0.2962`) | `89.75%` `[85.7–92.8]` | `93.2%` | `56.2%` (`0`) | `62.5%` | — | `12.36%` | `558b6bdd` |
| 6 | `DeepSeek-V3.2` | Frontier | `317/360` | `-5.05 pp` (`0.0037`) | `87.70%` `[83.6–90.9]` | `95.8%` | `84.6%` (`2`) | `72.7%` | `77.8%` | — | `83d57fce` |
| **#1 ≤10B** | **`Qwen3.5-9B`** | `<=10B` | `272/360` | `-20.59 pp` (`1.20e-10`) | **`73.16%`** `[67.6–78.1]` | `69.4%` | `42.9%` (`0`) | `0.0%` | `66.7%` | `10.38%` | `6693d48e` |
| **#1 10–40B** | **`Mistral-Small-3.2-24B`** | `10B–40B` | `164/360` | `-25.00 pp` (`5.89e-11`) | **`71.34%`** `[64.0–77.7]` | `76.9%` | `73.3%` (`2`) | `33.3%` | `60.0%` | — | `fe50f154` |
| 9 | `DeepSeek-R1-0528` | Frontier | `194/360` | `-45.36 pp` (`1.73e-24`) | `46.39%` `[39.5–53.4]` | `47.5%` | `0.0%` (`0`) | `100.0%` | `100.0%` | **`94.58%`** *(49.0% trunc)* | `ac1bfba7` |
| 10 | `Command-R7B (12-2024)` | `<=10B` | `300/360` | `-71.00 pp` (`8.20e-63`) | `22.00%` `[17.7–27.0]` | `17.9%` | `18.2%` (`0`) | `0.0%` | `100.0%` | — | `969fab47` |

*Additional partial CoT diagnostics (`n < 160`, retained in the Thought-Language Audit): `Qwen3-14B (Thinking)` (`45/360`, `88.89%`, `1.15%` AR CoT, `6.7%` trunc, receipt `df869e0e`) and `Qwen3-32B (Thinking)` (`69/360`, `72.46%`, `11.46%` AR CoT, `24.6%` trunc, receipt `483f50be`). Legacy `v1.1` Pan-GCC standings (including `HUMAIN M3 Research` 93.6%, `Falcon-H1-7B` 58.6%, `ALLaM-7B-Think-AR` 100.0% AR CoT) are preserved in `space/leaderboard_data.json` (`v1_1_archive`) and `paper/mizanbench_thinking_in_arabic.tex`.*

---

## Quickstart CLI (`mizanbench`)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run full contamination firewall, 540-episode oracle consistency & secret scan
mizanbench audit

# 2. Enforce Charter Rule 1 (Documented-Arabic-Only) before evaluating any model
mizanbench check-model Qwen/Qwen3-32B

# 3. Evaluate any API or OpenRouter model on MizanBench v2.0 with SHA-256 receipt
mizanbench eval --provider openrouter --model qwen/qwen3-32b --split v2.0 --out-dir results_v2

# 4. Offline cryptographic verification of any evaluation receipt
mizanbench verify-receipt results_v2/receipt_qwen_qwen3-32b_v2.0.json

# 5. Run unit, TCW sandbox & verifier test suite
pytest -v
```

---

## Citation

```bibtex
@misc{iqbal2026mizanbenchv2,
  title        = {MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3, Arabic Coding TCW, Thought-Language, and RTL Agentic Evaluation},
  author       = {Iqbal, Rahim and MizanBench Contributors},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://huggingface.co/spaces/MizanBench/Leaderboard}},
  doi          = {10.5281/zenodo.25425557}
}
```
