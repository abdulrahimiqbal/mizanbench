# ⚖️ MizanBench — Deterministic Pan-GCC Arabic RLVR & Thought-Language Benchmark

[![CI](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25425557.svg)](https://doi.org/10.5281/zenodo.25425557)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Leaderboard-blue)](https://huggingface.co/spaces/MizanBench/Leaderboard)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MizanBench** (*Mizan* / ميزان — "The Scale") is an independent, deterministic, contamination-resistant benchmark and research initiative evaluating **Pan-GCC statutory reasoning (Saudi Arabia, UAE, Qatar), Arabic script/orthography, cross-lingual Chain-of-Thought (CoT) leakage, and RTL agent execution**.

- **Preprint (Open-Access PDF, Zenodo DOI):** https://doi.org/10.5281/zenodo.25425557
- **Live Leaderboard & Trace Explorer (`v1.1`):** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Held-Out Test Dataset (`v1.1`, `11` domains, `n = 220`):** https://huggingface.co/datasets/MizanBench/ArabRLVR-Test
- **Native-Arabic Reasoning Checkpoint (`100%` AR `<think>` GRPO):** https://huggingface.co/MizanBench/ALLaM-7B-Think-AR
- **3-Way RLVR Model Soup (`+9.69 pp` v1.0 Macro, `p = 1.91e-7`):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2
- **Governance & Documented-Arabic-Only Charter:** [`BENCHMARK_CHARTER.md`](BENCHMARK_CHARTER.md)
- **Nominate / Audit a Model:** [Open a Model Nomination Issue](https://github.com/abdulrahimiqbal/mizanbench/issues/new?template=nominate-model.yml)
- **Upstream Eval Harness PRs:** [Hugging Face `LightEval` #1603](https://github.com/huggingface/lighteval/pull/1603) · [EleutherAI `lm-evaluation-harness` #4916](https://github.com/EleutherAI/lm-evaluation-harness/pull/4916) · [Prime Intellect `verifiers` Env](https://github.com/abdulrahimiqbal/community-environments/tree/feat/add-arab-rlvr-environment/environments/arab_rlvr)

---

## Why MizanBench?

1. **Zero LLM-as-a-Judge:** Every procedural item is verified programmatically via exact zero-float rational arithmetic (`fractions.Fraction`, normalizing Western & Eastern Arabic-Indic `٠-٩` digits and LaTeX `\dfrac`), Z3 SMT, Lean 4.36.0, or deterministic Arabic IFEval rules.
2. **Contamination-Resistant Pan-GCC Coverage (`11` Domains):** Strict mathematical seed separation (`train < 800,000`, `public test v1.0/v1.1: 900,000..949,999`, `private quarterly holdout: >= 950,000`) covering **Saudi** (ZATCA VAT/RETT, Labor Art. 84–85, Mirath, Zakat, Qudrat), **UAE** (Corporate Tax Decree-Law 47 + 5% VAT, Labor EOSB Decree-Law 33), and **Qatar** (Labor Law No. 14 + QFC finance).
3. **Programmatic Documented-Arabic-Only Charter (`Rule 1`):** `verify_arabic_support()` programmatically checks official model cards and technical reports prior to evaluation — never comparing non-Arabic checkpoints on Arabic benchmarks.
4. **Thought-Language Audit (`% Arabic CoT`):** Quantifies whether reasoning models genuinely think in Arabic inside `<think>` / `reasoning_content` or default to English (`~98%` English CoT on both 428B `HUMAIN M3` and 8B `Qwen3-8B`), exposing cross-lingual orthography corruption and runaway scratchpad truncation.

---

## `MizanBench v1.1` Pan-GCC Standings (`14` Charter-Rule-1 Verified Models)

| Rank (Pan-GCC) | Model | Params | Mizan `v1.1` (`220`) | Saudi (`40`) | UAE (`40`) | Qatar (`20`) | Ar-IFEval (`20`) | `v1.1` 4-Suite Macro | Internal `% AR CoT` | Truncation |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `Google Gemini 3 Flash` (API) | Frontier | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | — | **`0.5%`** | `0.0%` |
| 2 | `OpenAI GPT-5 Mini` (API) | Frontier | **`99.1%`** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | — | **`0.6%`** | `0.0%` |
| 3 | `Anthropic Claude Sonnet 5.5` (API) | Frontier | **`96.4%`** | `100.0%` | `100.0%` | `100.0%` | **`60.0%`** | — | **`2.0%`** | `0.0%` |
| 4 | `HUMAIN M3 Research` (API) | 428B MoE | **`93.6%`** | `100.0%` | `87.5%` | `100.0%` | `70.0%` | **`87.17%`** | **`1.8%` / `7.5%`** | `1.2%` |
| **#1 Open** | `tiiuae/Falcon-H1-7B-Instruct` | 7B Hybrid | **`58.6%`** | `70.0%` | **`67.5%`** | **`50.0%`** | `70.0%` | **`72.16%`** | Direct AR | `10.9%` |
| #2 Open | `Qwen/Qwen3-8B` (Thinking) | 8B | **`47.7%`** | `67.5%` | `35.0%` | `10.0%` | `100.0%` | `69.53%` | **`2.0%`** | **`50.5%`** |
| Frontier R1 | `DeepSeek-R1-0528` (API, 3k cap) | 671B MoE | **`44.6%`** | `62.5%` | `35.0%` | `5.0%` | `65.0%` | — | **`96.1%`** | **`52.7%`** |
| #3 Open | **`ALLaM-7B-Think-AR`** *(Ours)* | 7B | **`41.4%`** | **`77.5%`** | `2.5%†` | `5.0%†` | **`95.0%`** | `57.65%` | **`100.0%`** | **`0.2%`** |
| #4 Open | **`ALLaM-7B-ArabRLVR-v2`** *(Ours)* | 7B | **`39.6%`** | `75.0%` | `10.0%†` | `5.0%†` | `75.0%` | `60.37%` | Direct AR | — |
| #5 Open | `QCRI/Fanar-1-9B-Instruct` | 9B | **`33.6%`** | `45.0%` | `35.0%` | `20.0%` | `50.0%` | `62.83%` | Direct AR | — |
| #6 Open | `Qwen/Qwen2.5-7B-Instruct` | 7B | **`28.6%`** | `40.0%` | `17.5%` | `20.0%` | `55.0%` | `61.16%` | Direct AR | — |
| Base | `humain-ai/ALLaM-7B-Instruct` | 7B | **`17.3%`** | `27.5%` | `7.5%` | `0.0%` | `60.0%` | `52.46%` | Direct AR | `7.9%` |
| #7 Open | `silma-ai/SILMA-9B-Instruct-v1.0` | 9B | **`14.1%`** | `32.5%` | `7.5%` | `0.0%` | `5.0%` | `54.53%` | Direct AR | — |

*†`ALLaM-7B-ArabRLVR-v2` and `ALLaM-7B-Think-AR` received zero UAE/Qatar training prompts (100% zero-shot transfer). All API reasoning models (`HUMAIN M3`, `DeepSeek-R1-0528`, `GPT-5 Mini`, `Gemini 3 Flash`) were evaluated under the same 3,072-token completion cap (`Claude Sonnet 5.5` at 1,536 tokens, `0%` truncation).*

---

## Citation

```bibtex
@misc{iqbal2026mizanbench,
  title        = {Thinking in Arabic: Measuring Cross-Lingual CoT Leakage and Eliminating Sovereign GCC Reasoning Failures with MizanBench},
  author       = {Iqbal, Rahim},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.25425557},
  url          = {https://doi.org/10.5281/zenodo.25425557}
}
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```
