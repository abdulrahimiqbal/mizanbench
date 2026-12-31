# MizanBench v2.0

> **Rolu Labs Research** · Full MizanBench v2.0 & OALL v2 audit: [rolulabs.xyz/research/mizanbench](https://rolulabs.xyz/research/mizanbench) · Public Weights: [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)

[![CI](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25425557.svg)](https://doi.org/10.5281/zenodo.25425557)
[![Leaderboard](https://img.shields.io/badge/🤗%20Space-Leaderboard-10b981)](https://huggingface.co/spaces/MizanBench/Leaderboard)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-MizanBench--v2-blue)](https://huggingface.co/datasets/MizanBench/MizanBench-v2)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MizanBench v2.0** (*Mizan* / ميزان) is a deterministic, zero-judge benchmark evaluating Arabic reasoning across 18 verifiable domains and all six GCC jurisdictions (`360` public items in seeds `951,000–985,019`, plus `180` offline quarterly holdouts `>= 1,101,000`). Every item is checked by executable code — exact Python `Fraction` statutory kernels, Z3 SMT, Lean 4.37, an AST-screened coding sandbox, and an RTL policy state machine.

[Leaderboard](https://huggingface.co/spaces/MizanBench/Leaderboard) · [Dataset](https://huggingface.co/datasets/MizanBench/MizanBench-v2) · [Paper (`v2.0`)](paper/mizanbench_v2.pdf) · [Weights (`Rolu-Arabic-9B-v2`)](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) · [LightEval #1603](https://github.com/huggingface/lighteval/pull/1603) · [lm-eval #4916](https://github.com/EleutherAI/lm-evaluation-harness/pull/4916) · [Charter](BENCHMARK_CHARTER.md)

---

## Flagship Unified Benchmarks (`MizanBench v2.0` + Full `OALL v2`)

*All scores are percentages (`%`) except **Tokens / Solved**. Bold marks the highest score in each row.*

| Benchmark (`n`) | [`Rolu-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) (`main`) | `Rolu-9B-v2` (`soup`) | `Qwen3.5-9B` (Base) | `Fanar-1-9B` | `Jais-2-8B` | `ALLaM-7B` |
|---|---:|---:|---:|---:|---:|---:|
| **MizanBench v2.0 — Deterministic GCC Reasoning, Coding & Security** | | | | | | |
| Overall (`360`) | **75.6** | 73.9 | 42.5 | 34.4 | 14.4 | 11.4 |
| Pan-GCC 6-Nation Statutory (`120`) | **70.8** | 68.3 | 44.2 | 41.7 | 8.3 | 12.5 |
| Saudi Statutory (`40`) | 85.0 | **87.5** | 57.5 | 52.5 | 15.0 | 27.5 |
| UAE Statutory (`40`) | **55.0** | 47.5 | 32.5 | 32.5 | 5.0 | 5.0 |
| Arabic Coding, hidden tests (`20`) | 95.0 | **100.0** | 35.0 | 50.0 | 5.0 | 20.0 |
| RTL Agentic (`20`) | 80.0 | **85.0** | 30.0 | 20.0 | 0.0 | 0.0 |
| RTL Prompt-Injection Defense (`20`) | **100.0** | **100.0** | 100.0 | 75.0 | 0.0 | 85.0 |
| **Official OALL v2 — General Arabic Knowledge & Safety (6/7 Deterministic Suites)** | | | | | | |
| AlGhafa (`22,375`) | 76.8 | 76.6 | 76.2 | 77.0 | **80.4** | 69.5† |
| ArabicMMLU (`14,455`) | 68.8 | 68.9 | 69.9 | 67.2 | **71.1** | 64.9† |
| Arabic EXAMS (`537`) | 54.9 | 54.9 | **55.3** | 54.2 | 54.2 | 51.6† |
| MadinahQA (`977`) | 53.5 | 53.2 | 53.2 | 73.5 | **78.7** | 54.2† |
| AraTrust (`521`) | 83.5 | 83.9 | 85.6 | **89.2** | 85.9 | 86.9† |
| ArbMMLU-HT (`52,440`) | 66.6 | **66.7** | 66.4 | 59.5 | 55.1 | 52.8† |
| **OALL-6 Macro Average (`91,305`)** | 67.3 | 67.4 | 67.8 | 70.1 | **70.9** | 63.3† |
| **External Arabic Math & English Retention** | | | | | | |
| IFM/Arabic-GSM8K (`200`) | 89.0 | **89.5** | 88.0 | 77.5 | — | — |
| khalidalt/arMath (`100`) | 91.0 | 92.0 | **94.0** | 85.0 | — | — |
| English MATH-500 + IFEval (`80`) | 52.5 | 51.3 | 52.5 | **53.8** | — | — |
| **Reasoning Purity & Efficiency** | | | | | | |
| Native-Arabic `<think>` (%) | **99.98** | 99.97 | 0.0 | Direct | Direct | Direct |
| Tokens / Solved (MizanBench v2) | 351 | **350** | 1,292 | 1,298 | 4,131 | 3,854 |

Paired `bf16` evaluation across 360 MizanBench v2.0 items and six deterministic OALL v2 suites (`ALRAGE` excluded as LLM-judge). Regional models lead classical grammar on `MadinahQA` while dropping to 14.4%–34.4% on deterministic GCC tasks; `Rolu-Arabic-9B-v2` keeps its base OALL-6 floor within 0.4 pp and 0.0 pp on English.

<details>
<summary>Evaluation protocol, exact p-values &amp; limitations</summary>

- **Protocol & calibration.** Greedy decoding on MizanBench v2.0; official `lighteval` 0-shot `LogProbCharNorm` on OALL v2. On `Fanar-1-9B`, this harness matches official `OALL/v2_results` within 0.9 pp (`70.1` vs `69.2`). `†` `ALLaM-7B` OALL-6 scores are official `OALL/v2_results`.
- **Significance.** Paired two-sided McNemar for `main` on MizanBench v2.0: `p = 4.0e-23` vs base, `p = 4.2e-32` vs `Fanar-1-9B`, `p = 6.1e-60` vs `Jais-2-8B`; `soup-a094` OALL-6 pooled `p = 0.076` vs base.
- **Limitations & receipts.** Relative to `Qwen3.5-9B`, `main` trails by 1.1 pp on full `ArabicMMLU` (`29/14,455` unsupervised `aya_dataset` overlap -> `0.00 pp` impact when removed), 2.2 pp on `AraTrust`, and on `arabic_ifeval_constraints` (55%) and `uae_labor_eosb` (50%). Lossless paired bitstrings and leakage receipts are published in [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2).

</details>

---

## MizanBench v2.0 Full Field (`17` Ranked Models)

*Models are grouped into self-hosted open weights and non-sovereign cloud ceilings, ranked within each bracket by matched-pair Δ against Gemini 3 Flash (`temperature = 0.0`; Charter Rule 1 excludes models without documented Arabic support).*

| Bracket | Model | Size | Coverage | Overall | 6-GCC | Coding (TCW) | Ar-IFEval v2 | RTL Agent | % AR CoT | Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Open #1 | **[`Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)** | `<=10B` | 360/360 | **75.6%** | **70.8%** | 95.0% (1) | **80.0%** | 80.0% | **99.98%** | `5a1c9f94` |
| Open #2 | **[`Rolu-Arabic-8B-v1`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-8B-v1)** | `<=10B` | 360/360 | **72.5%** | 69.2% | **100.0%** (0) | 70.0% | **85.0%** | **99.99%** | `a78ae294` |
| Open #3 | `Qwen3.5-9B` | `<=10B` | 272/360 | 73.2% | 69.4% | 42.9% (0) | 0.0% | 66.7% | 10.4% | `6693d48e` |
| Open #4 | `Mistral-Small-3.2-24B` | `10–40B` | 164/360 | 71.3% | 76.9% | 73.3% (2) | 33.3% | 60.0% | — | `fe50f154` |
| Open #5 | `QCRI Fanar-1-9B-Instruct` | `<=10B` | 360/360 | 34.4% | 41.7% | 50.0% (1) | 35.0% | 20.0% | Direct | `cb105401` |
| Open #6 | [`ALLaM-7B-Think-AR`](https://huggingface.co/MizanBench/ALLaM-7B-Think-AR) | `<=10B` | 360/360 | 25.3% | 27.5% | 0.0% (0) | 25.0% | 10.0% | 99.2% | `71bd9a43` |
| Open #7 | [`ALLaM-7B-ArabRLVR-v2`](https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2) | `<=10B` | 360/360 | 21.7% | 28.3% | 0.0% (4) | 25.0% | 0.0% | Direct | `89e9cd7d` |
| Open #8 | `Command-R7B (12-2024)` | `<=10B` | 300/360 | 22.0% | 17.9% | 18.2% (0) | 0.0% | 100.0% | Direct | `969fab47` |
| Open #9 | `Jais-2-8B-Chat` | `<=10B` | 360/360 | 14.4% | 8.3% | 5.0% (1) | 25.0% | 0.0% | Direct | `b1aca8f5` |
| Open #10 | `SILMA-9B-Instruct-v1.0` | `<=10B` | 360/360 | 14.2% | 16.7% | 0.0% (0) | 10.0% | 5.0% | Direct | `00855583` |
| Open #11 | `ALLaM-7B-Instruct-preview` | `<=10B` | 360/360 | 11.4% | 12.5% | 20.0% (2) | 15.0% | 0.0% | Direct | `80f41de1` |
| Cloud #1 | `Claude Sonnet 5.6` | Frontier | 242/360 | **98.4%** | **100.0%** | 100.0% (0) | **100.0%** | 86.7% | 1.7% | `9aa43863` |
| Cloud #2 | `GPT-5 Mini` | Frontier | 290/360 | 94.8% | 95.2% | 76.9% (1) | 90.0% | 93.3% | 2.4% | `0752a396` |
| Cloud #3 | `DeepSeek-V4.1-Flash` | Frontier | 355/360 | 93.0% | 96.7% | 65.0% (2) | 95.0% | **100.0%** | 12.1% | `6537b43f` |
| Cloud #4 | `Gemini 3 Flash` | Frontier | 355/360 | 92.7% | 98.3% | 90.0% (2) | 75.0% | **100.0%** | — | `580500f0` |
| Cloud #5 | `DeepSeek-V3.2` | Frontier | 317/360 | 87.7% | 95.8% | 84.6% (2) | 72.7% | 77.8% | — | `83d57fce` |
| Cloud #6 | `DeepSeek-R1-0528` | Frontier | 194/360 | 46.4% | 47.5% | 0.0% (0) | 100.0% | 100.0% | 94.6% | `ac1bfba7` |

*Full Wilson 95% CIs, exact matched-pair McNemar `p`-values, partial CoT diagnostics (`Qwen3-14B`, `Qwen3-32B`), and archived `v1.1` results are in [`space/leaderboard_data.json`](space/leaderboard_data.json). General-purpose `Falcon-H1-7B-Instruct` is omitted per maintainer guidance.*

---

## Domains (`18` Verifiable Suites)

| Group | Items | Scope | Verifier |
|---|---:|---|---|
| **Six-Nation Pan-GCC Statutes** | 120 | Saudi ZATCA/RETT & Labor/Mirath/Zakat, UAE Decree-Law 47 & EOSB, Qatar Law 14/QFC, Kuwait/Bahrain/Oman statutes | Exact zero-float `fractions.Fraction` |
| **Dialect Logic & Script** | 80 | Multi-dialect Z3 (MSA, Gulf, Levantine, Egyptian), competition algebra, Eastern Abjad, diacritics & morphology | Z3 SMT, symbolic math, Unicode parsers |
| **Coding TCW & RTL Agents** | 40 | Hidden-test Arabic Python coding (TCW false-positive traps) and RTL tool-calling (Mod-97 IBAN, Luhn, ApprovalGate, prompt injection) | AST-screened subprocess sandbox & policy FSM |
| **Formal Math & Constraints** | 120 | Qudrat, number theory, combinatorics, Z3 optimization, Ar-IFEval v1 & v2 | Lean 4.37, Z3, deterministic schema checks |

- Canonical `v2.0` public split SHA-256: `3cfea7caed49000524f8eb72fb51b2e6a54c2a59ca3d5036730f7c62684078da`
- Exported `data/test.jsonl` SHA-256: `22c39472f01216398a47e8dea50381aa45fb501125a667a8e3d22177459ac366`

---

## Quickstart CLI

```bash
pip install -e ".[dev]"

# Verify contamination firewall, 540-episode oracle self-consistency & secrets
mizanbench audit

# Check Charter Rule 1 (documented Arabic support) before evaluation
mizanbench check-model Qwen/Qwen3.5-9B

# Evaluate a model on MizanBench v2.0 with a SHA-256 receipt
mizanbench eval --provider openrouter --model qwen/qwen3.5-9b --split v2.0 --out-dir results_v2

# Verify an evaluation receipt offline
mizanbench verify-receipt results_v2/receipt_qwen_qwen3.5-9b_v2.0.json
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
