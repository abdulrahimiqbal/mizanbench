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
- **Upstream Hugging Face `LightEval` PR:** https://github.com/huggingface/lighteval/pull/1603

---

## Why MizanBench?

1. **Zero LLM-as-a-Judge:** Every procedural item is verified programmatically via exact zero-float rational arithmetic (`fractions.Fraction`, normalizing Western & Eastern Arabic-Indic `٠-٩` digits and LaTeX `\dfrac`), Z3 SMT, Lean 4.36.0, or deterministic Arabic IFEval rules.
2. **Contamination-Resistant Pan-GCC Coverage (`11` Domains):** Strict mathematical seed separation (`train < 800,000`, `public test v1.0/v1.1: 900,000..949,999`, `private quarterly holdout: >= 950,000`) covering **Saudi** (ZATCA VAT/RETT, Labor Art. 84–85, Mirath, Zakat, Qudrat), **UAE** (Corporate Tax Decree-Law 47 + 5% VAT, Labor EOSB Decree-Law 33), and **Qatar** (Labor Law No. 14 + QFC finance).
3. **Programmatic Documented-Arabic-Only Charter (`Rule 1`):** `verify_arabic_support()` programmatically checks official model cards and technical reports prior to evaluation — never comparing non-Arabic checkpoints on Arabic benchmarks.
4. **Thought-Language Audit (`% Arabic CoT`):** Quantifies whether reasoning models genuinely think in Arabic inside `<think>` / `reasoning_content` or default to English (`~98%` English CoT on both 428B `HUMAIN M3` and 8B `Qwen3-8B`), exposing cross-lingual orthography corruption and runaway scratchpad truncation.

---

## `MizanBench v1.1` Headline Standings (`n = 1,157` Zero-Leakage Items, Greedy `bf16`)

| Rank | Model | Params | `v1.1` Macro | Mizan (`220`) | Saudi (`40`) | UAE (`40`) | Qatar (`20`) | `GSM8K-Ar` (`200`) | `ArMATH` (`200`) | `EXAMS` (`537`) | Internal `% AR CoT` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frontier | `humain-m3-research-preview` (API) | 428B MoE | **`87.17%`** | `93.64%` | `100.0%` | `87.5%` | `100.0%` | `94.50%` | `96.50%` | `64.06%*` | `1.8%` (GCC) / `7.5%` (v1.0) |
| **#1 Open** | `tiiuae/Falcon-H1-7B-Instruct` | 7B Hybrid | **`72.16%`** | `58.64%` | `70.0%` | **`67.5%`** | **`50.0%`** | **`86.00%`** | `93.00%` | `51.02%` | Direct AR |
| #2 Open | `Qwen/Qwen3-8B` (Thinking) | 8B | **`69.53%`** | `47.73%` | `67.5%` | `35.0%` | `10.0%` | `84.00%` | **`95.00%`** | `51.40%` | `2.0%` (`50.5%` trunc) |
| #3 Open | `QCRI/Fanar-1-9B-Instruct` | 9B | **`62.83%`** | `33.64%` | `45.0%` | `35.0%` | `20.0%` | `74.50%` | `89.00%` | `54.19%` | Direct AR |
| #4 Open | `Qwen/Qwen2.5-7B-Instruct` | 7B | **`61.16%`** | `28.64%` | `40.0%` | `17.5%` | `20.0%` | `72.50%` | `92.50%` | `51.02%` | Direct AR |
| #5 Open | **`ALLaM-7B-ArabRLVR-v2`** *(Ours)* | 7B | **`60.37%`** | `39.55%` | `75.0%` | `10.0%†` | `5.0%†` | `60.00%` | `87.00%` | **`54.93%`** | Direct AR |
| #6 Open | **`ALLaM-7B-Think-AR`** *(Ours)* | 7B | **`57.65%`** | `41.36%` | **`77.5%`** | `2.5%†` | `5.0%†` | `56.00%` | `78.50%` | `54.75%` | **`100.0%`** (`0.2%` trunc) |
| #7 Open | `silma-ai/SILMA-9B-Instruct-v1.0` | 9B | **`54.53%`** | `14.09%` | `32.5%` | `7.5%` | `0.0%` | `64.00%` | `90.50%` | `49.53%` | Direct AR |
| Base | `humain-ai/ALLaM-7B-Instruct` | 7B | **`52.46%`** | `17.27%` | `27.5%` | `7.5%` | `0.0%` | `55.50%` | `82.50%` | `54.56%` | Direct AR |

*\*Open-weight models use exact next-token logprobs on `OALL/Arabic_EXAMS`; closed API `humain-m3-research-preview` uses greedy generative MCQ extraction (`temp=0`). †`ALLaM-7B-ArabRLVR-v2` and `ALLaM-7B-Think-AR` received zero UAE/Qatar training prompts (100% zero-shot transfer).*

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
