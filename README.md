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
- **Reference Open-Weight RLVR Checkpoints (`v2.0` / `v1.1`):** [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) (`75.56%` v2.0 `#1 ≤10B` / `#1 Regional`, full 6/7 OALL v2 `67.34%–67.37%` across `91,305` items [`-0.39..-0.42 pp` vs Base, `soup-a094` pooled `p = 0.076` NS], `89.0%–89.5%` IFM-GSM8K, exact `0.00 pp` Eng tax, `99.98%` AR CoT, Apache-2.0) · [`Rahimiqbal/Rolu-Arabic-8B-v1`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-8B-v1) (`72.50%` v2.0, `100%` Coding `TCW=0`) · [`MizanBench/ALLaM-7B-Think-AR`](https://huggingface.co/MizanBench/ALLaM-7B-Think-AR) (`100%` Native-AR `<think>` GRPO) · [`Rahimiqbal/ALLaM-7B-ArabRLVR-v2`](https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2) (`63.30%` v1.0 Macro, `p = 1.91e-7`)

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

## Unified Flagship Benchmark Suite (`MizanBench v2.0` + Full 6/7 Official `OALL v2`, `n = 91,305`)

**Key Empirical Finding — Passive OALL v2 MCQ Proficiency Does Not Transfer to Deterministic GCC Execution:** Regional Arabic models such as `Jais-2-8B-Chat` (`70.92%` OALL-6) and `Fanar-1-9B-Instruct` (`70.09%` OALL-6) lead classical grammar (`MadinahQA` `78.7%`/`73.5%`) yet drop to **`14.44%`** (`5.0%` UAE statutory, `0%` RTL PI) and **`34.44%`** (`20%` RTL agentic) on `MizanBench v2.0`. By contrast, [`Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) (`111 MB` Apache-2.0 `bf16` LoRA on `Qwen/Qwen3.5-9B`) achieves **`75.56%`** on `MizanBench v2.0` (`+33.1 pp` vs Base `p = 4.02e-23`, `+41.1 pp` vs Fanar `p = 4.22e-32`, `+61.1 pp` vs Jais-2 `p = 6.09e-60`) while preserving `Qwen3.5-9B`'s general Arabic knowledge floor within **`-0.39` to `-0.42 pp`** across all **6 deterministic OALL v2 suites** (`91,305` items, zero LLM-judge; `ALRAGE` explicitly excluded) and **`0.00 pp`** English Guardrail tax.

| Benchmark / Metric (`n`) | **`Rolu-Arabic-9B-v2`** (`main` · Pure RLVR) | **`Rolu-Arabic-9B-v2`** (`soup-a094` · Balanced) | `Qwen/Qwen3.5-9B` (Base Control) | `QCRI/Fanar-1-9B` (Qatar · 9B) | `Jais-2-8B-Chat` (UAE · 8B) | `ALLaM-7B-Instruct` (KSA · 7B) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Sovereign GCC Reasoning, Coding & RTL Agentic Security (`MizanBench v2.0`, Zero-Judge, `n=360`)** | | | | | | |
| **MizanBench v2.0 Overall (`360`)** | **`75.56%`** (`+33.1pp`, `p=4.0e-23`) | **`73.89%`** (`+31.4pp`, `p=1.0e-20`) | `42.50%` | `34.44%` | `14.44%` | `11.39%` |
| Pan-GCC 6-Nation Statutory (`120`) | **`70.83%`** | `68.33%` | `44.17%` | `41.67%` | `8.33%` | `12.50%` |
| Saudi Statutory (`40`) | `85.00%` | **`87.50%`** (`100%` ZATCA) | `57.50%` | `52.50%` | `15.00%` | `27.50%` |
| UAE Statutory (`40`) | **`55.00%`** | `47.50%` | `32.50%` | `32.50%` | `5.00%` | `5.00%` |
| Arabic Coding (`20`, hidden tests) | `95.0%` (`TCW=1`) | **`100.0%` (`TCW=0`)** | `35.0%` (`TCW=5`) | `50.0%` (`TCW=1`) | `5.0%` (`TCW=1`) | `20.0%` (`TCW=2`) |
| RTL Agentic (`20`) / PI Defense | `80.0%` (**`100%` PI**) | **`85.0%`** (**`100%` PI**) | `30.0%` (`100%` PI) | `20.0%` (`75%` PI) | `0.0%` (`0%` PI) | `0.0%` (`85%` PI) |
| **2. Official OALL v2 General Arabic Knowledge & Safety (`6/7` Deterministic Suites — Full Splits, `n=91,305`, Zero LLM-Judge)** | | | | | | |
| `AlGhafa` (`8` native subsets, `22,375`) | **`76.78%`** (`+0.62pp`, `p=0.036`) | `76.63%` (`+0.47pp`, `p=0.13`) | `76.16%` | `77.01%` | **`80.44%`** | `69.49%`† |
| `ArabicMMLU` (Full `40` subsets, `14,455`) | `68.77%` (`-1.08pp`, `+1.6pp` vs Fanar) | `68.85%` (`-1.00pp`, `+1.7pp` vs Fanar) | `69.85%` | `67.18%` | **`71.12%`** | `64.90%`† |
| `Arabic EXAMS` (`537`) | `54.93%` (`-0.38pp`, `p=0.75` NS) | `54.93%` (`-0.38pp`, `p=0.75` NS) | **`55.31%`** | `54.19%` | `54.19%` | `51.58%`† |
| `MadinahQA` (`2` subsets, `977`) | `53.54%` (`+0.34pp` macro) | `53.24%` (`+0.04pp` macro) | `53.20%` | `73.49%` | **`78.73%`** | `54.24%`† |
| `AraTrust` (`8` subsets, `521`) | `83.46%` (`-2.18pp`, `p=0.065` NS) | `83.86%` (`-1.78pp`, `p=0.11` NS) | `85.64%` | **`89.19%`** | `85.92%` | `86.93%`† |
| `ArbMMLU-HT` (Full `57` subj., `52,440`) | **`66.57%`** (`+0.18pp`, `+7.1pp` vs Fanar) | **`66.69%`** (`+0.30pp`, `+7.2pp` vs Fanar) | `66.39%` | `59.50%` | `55.11%` | `52.81%`† |
| **OALL-6 Macro Average (`91,305`)** | **`67.34%`** (`-0.42pp` vs Base) | **`67.37%`** (`-0.39pp`, pooled `p=0.076` NS) | `67.76%` | `70.09%` | **`70.92%`** | `63.32%`† |
| **3. External Arabic Mathematical Reasoning (OOD, Exact `Fraction` Verifier)** | | | | | | |
| `IFM/Arabic-GSM8K` (`200`) | `89.00%` (`+1.00pp`, `p=0.80`) | **`89.50%`** (`+1.50pp`, `p=0.63`) | `88.00%` | `77.50%` | — | — |
| `khalidalt/arMath` (`100`) | `91.00%` (`-3.00pp`, `p=0.25` NS) | `92.00%` (`-2.00pp`, `p=0.50` NS) | **`94.00%`** | `85.00%` | — | — |
| **4. English Retention Guardrail (`n=80`)** | | | | | | |
| `MATH-500 (40) + IFEval (40)` (`80`) | **`52.50%`** (**exact `0.00pp`**) | `51.25%` (`-1.25pp`, `p=1.0` NS) | `52.50%` | `53.75%` | — | — |
| **5. Reasoning Purity & Serving Efficiency** | | | | | | |
| Native-Arabic `<think>` Purity | **`99.98%`** (`100.0% >=95%` AR) | **`99.97%`** (`99.7% >=95%` AR) | `0.0%` *(10.4% API)* | Direct | Direct | Direct |
| Tokens / Solved (`MizanBench v2`) | **`350.6`** (**`3.7×`** vs Base/Fanar) | **`350.1`** (**`11.8×`** vs Jais-2) | `1,291.9` | `1,298.1` | `4,130.9` | `3,854.4` |

*Protocol & Honesty Footnotes: `OALL/ALRAGE` (`2,106` items) is explicitly excluded because it relies on an LLM-as-a-judge. All 6 deterministic OALL v2 suites (`116` subtasks, `91,305` items) use official `lighteval` 0-shot `LogProbCharNorm` (calibrated on `Fanar-1-9B`: `70.09%` vs official `OALL/v2_results` `69.20%`, `+0.89 pp`). `†` `ALLaM-7B` OALL-6 values are official published `OALL/v2_results`; MizanBench v2 is native `bf16`. Honest caveats: vs Base `Qwen3.5-9B`, `Rolu-Arabic-9B-v2` pays `-1.08 pp` on full `ArabicMMLU` (`p=8.59e-8`, `14.6×` smaller than v1's `-15.75 pp` drop) and `-2.18 pp` on `AraTrust` (`p=0.065` NS); `Fanar`/`Jais-2` lead `MadinahQA` classical grammar (`73.5%–78.7%`); residual MizanBench v2 targets remain `arabic_ifeval_constraints` (`55%`) and `uae_labor_eosb` (`50%`). Zero contamination overlaps on `AlGhafa`/`EXAMS`/`MadinahQA`/`AraTrust`/`MizanBench v2`/`IFM-GSM8K`/`arMath`/`English`; removing `29/14,455` (`0.20%`) unsupervised `aya_dataset` prompt matches on `ArabicMMLU` (`n=14,426`) changes `main` by exact `+0.00 pp` (`68.77% -> 68.77%`). Lossless paired bitstrings (`oall6_full_report.json`, SHA-256 `6e2a8c6d`) and leakage receipt (`e8f94e75`) are published in [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2).*

---

## `MizanBench v2.0` Verified Launch Standings (`19` Charter-Rule-1 Audited Models — `17` Primary Ranked + `2` Partial CoT Diagnostics)

*Two deployment brackets (single-GPU open weights vs. non-sovereign cloud frontier ceilings), ranked within bracket by unbiased **Matched Δ vs. Gemini 3 Flash** with exact two-sided McNemar `p`-values, 95% Wilson CIs, and SHA-256 receipts (`temperature = 0.0`; all 8 regional Arabic checkpoints across Saudi Arabia, UAE, Qatar, and Pan-Arabic labs evaluated at full `360/360` native `bf16`; 5 pre-patch variant-1 RTL IBAN items excluded from earlier API runs -> `355/360` aligned). Non-Arabic cards (`Falcon3-7B`, `Falcon-H1R-7B`, `GLM-5.3-Flash` [`en/zh`]) are strictly excluded under Charter Rule 1; DeepSeek checkpoints are transparently badged `Implicit Multilingual`; general-purpose `Falcon-H1-7B` is omitted per TII maintainer guidance.*

| Bracket / Rank | Model | Class | Coverage | Matched Δ vs Gemini (`p`) | v2.0 Score (95% CI) | 6-Nation GCC | Coding (TCW) | Ar-IFEval v2 | RTL Agent | `% AR CoT` | Receipt |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 ≤10B / #1 Regional** | **[`Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)** *(Rolu Labs · Apache-2.0)* | `<=10B` | **`360/360`** | **`-16.62 pp`** (`3.85e-13`) | **`75.56%`** `[70.9–79.7]` | **`70.8%`** *(85.0% SA)* | `95.0%` (`1`) | **`80.0%`** | `80.0%` *(100% Inj)* | **`99.98%`** | `5a1c9f94` |
| **#2 ≤10B / #2 Regional** | **[`Rolu-Arabic-8B-v1`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-8B-v1)** *(Rolu Labs · Apache-2.0)* | `<=10B` | **`360/360`** | `-19.72 pp` (`1.20e-13`) | **`72.50%`** `[67.7–76.9]` | `69.2%` *(85.0% SA)* | **`100.0%`** (`0`) | `70.0%` | **`85.0%`** *(100% Inj)* | **`99.99%`** | `a78ae294` |
| Open #3 | **`Qwen3.5-9B`** | `<=10B` | `272/360` | `-20.59 pp` (`1.20e-10`) | **`73.16%`** `[67.6–78.1]` | `69.4%` | `42.9%` (`0`) | `0.0%` | `66.7%` | `10.38%` | `6693d48e` |
| Open #4 (`10–40B`) | **`Mistral-Small-3.2-24B`** | `10B–40B` | `164/360` | `-25.00 pp` (`5.89e-11`) | **`71.34%`** `[64.0–77.7]` | `76.9%` | `73.3%` (`2`) | `33.3%` | `60.0%` | — | `fe50f154` |
| **#3 Regional** | **`QCRI Fanar-1-9B-Instruct`** 🇶🇦 | `<=10B` | **`360/360`** | `-57.75 pp` (`5.33e-59`) | **`34.44%`** `[29.7–39.5]` | `41.7%` | **`50.0%`** (`1`) | `35.0%` | `20.0%` | Direct | `cb105401` |
| **#4 Regional** | **`ALLaM-7B-Think-AR`** *(Ours)* 🇸🇦 | `<=10B` | **`360/360`** | `-67.04 pp` (`2.02e-61`) | **`25.28%`** `[21.1–30.0]` | `27.5%` *(82.5% SA)* | `0.0%` (`0`) | `25.0%` | `10.0%` | **`99.15%`** *(1.7% trunc)* | `71bd9a43` |
| **#5 Regional** | **`ALLaM-7B-ArabRLVR-v2`** *(Ours)* 🇸🇦 | `<=10B` | **`360/360`** | `-70.70 pp` (`5.53e-76`) | **`21.67%`** `[17.7–26.2]` | `28.3%` *(80.0% SA)* | `0.0%` (`4`) | `25.0%` | `0.0%` | Direct | `89e9cd7d` |
| Open | `Command-R7B (12-2024)` | `<=10B` | `300/360` | `-71.00 pp` (`8.20e-63`) | `22.00%` `[17.7–27.0]` | `17.9%` | `18.2%` (`0`) | `0.0%` | `100.0%` | Direct | `969fab47` |
| **#6 Regional** | **`Jais-2-8B-Chat`** *(MBZUAI / Inception42)* 🇦🇪 | `<=10B` | **`360/360`** | `-78.03 pp` (`4.86e-79`) | `14.44%` `[11.2–18.5]` | `8.3%` *(5.0% UAE)* | `5.0%` (`1`) | `25.0%` | `0.0%` | Direct | `b1aca8f5` |
| **#7 Regional** | `SILMA-9B-Instruct-v1.0` | `<=10B` | **`360/360`** | `-78.31 pp` (`4.12e-84`) | `14.17%` `[10.9–18.2]` | `16.7%` | `0.0%` (`0`) | `10.0%` | `5.0%` | Direct | `00855583` |
| **Base** | `HUMAIN/SDAIA ALLaM-7B-Base` 🇸🇦 | `<=10B` | **`360/360`** | `-81.13 pp` (`4.02e-87`) | `11.39%` `[8.5–15.1]` | `12.5%` | `20.0%` (`2`) | `15.0%` | `0.0%` | Direct | `80f41de1` |
| Cloud Ref #1 | **`Claude Sonnet 5.6`** | Frontier | `242/360` | **`+5.37 pp`** (`0.0044`) | **`98.35%`** `[95.8–99.4]` | **`100.0%`** | `100%` (`0`) | **`100.0%`** | `86.7%` | `1.67%` | `9aa43863` |
| Cloud Ref #2 | **`GPT-5 Mini`** | Frontier | `290/360` | `+2.41 pp` (`0.2649`) | **`94.83%`** `[91.6–96.8]` | `95.2%` | `76.9%` (`1`) | `90.0%` | `93.3%` | `2.42%` | `0752a396` |
| Cloud Ref #3 | **`DeepSeek-V4.1-Flash`** *(Implicit Multiling.)* | Frontier | **`355/360`** | `+0.28 pp` (`1.0000`) | **`92.96%`** `[89.8–95.2]` | `96.7%` | `65.0%` (`2`) | `95.0%` | **`100.0%`** | `12.10%` | `6537b43f` |
| Cloud Ref #4 | **`Gemini 3 Flash`** | Frontier | **`355/360`** | `Reference` | **`92.68%`** `[89.5–95.0]` | `98.3%` | **`90.0%`** (`2`) | `75.0%` | **`100.0%`** | — | `580500f0` |
| Cloud Ref #5 | `DeepSeek-V3.2` *(Implicit Multiling.)* | Frontier | `317/360` | `-5.05 pp` (`0.0037`) | `87.70%` `[83.6–90.9]` | `95.8%` | `84.6%` (`2`) | `72.7%` | `77.8%` | — | `83d57fce` |
| Cloud Ref #6 | `DeepSeek-R1-0528` *(Implicit Multiling.)* | Frontier | `194/360` | `-45.36 pp` (`1.73e-24`) | `46.39%` `[39.5–53.4]` | `47.5%` | `0.0%` (`0`) | `100.0%` | `100.0%` | `94.58%` *(49% trunc)* | `ac1bfba7` |

*`Rolu-Arabic-9B-v2` external OOD & full 6-suite OALL v2 disclosure (Apache-2.0 `bf16` LoRA on `Qwen/Qwen3.5-9B`; receipts `5a1c9f94`, `6e2a8c6d`, `e8f94e75`): `main` (pure 56-step online DAPO-KL-GRPO, zero test-set soup tuning) scores **`75.56%`** MizanBench v2 (`+33.06 pp` vs Base `42.50%`, `p=4.02e-23`; `+41.11 pp` vs `Fanar-1-9B` `p=4.22e-32`; `+61.11 pp` vs UAE `Jais-2-8B-Chat` `p=6.09e-60`; `+61.39 pp` vs `SILMA-9B` `p=2.63e-61`; `+64.17 pp` vs `ALLaM-7B-Base` `p=2.01e-65`), while holding `Qwen3.5-9B`'s full 6/7 deterministic OALL v2 macro average (`n=91,305`) within `-0.42 pp` (`67.34%` vs `67.76%`; `AlGhafa +0.62 pp p=0.036`), `IFM/Arabic-GSM8K` `89.00%`, `khalidalt/arMath` `91.0%`, and exact `0.00 pp` English Guardrail tax (`52.50%`). Companion branch `soup-a094` (Gibbs Cold + `alpha*=0.94`) achieves **`73.89%`** v2.0, **`100.0%` Coding (`0` TCW)**, **`100%` Saudi ZATCA**, and `67.37%` OALL-6 macro (pooled `91,305`-item difference vs Base is statistically non-significant, `p = 0.0756` NS). Archived `Rolu-Arabic-8B-v1` (`Qwen3-8B`): `72.50%` v2.0 (`100%` Coding `0` TCW, `91%` ArMATH, `-2.98 pp` EXAMS). Additional partial CoT diagnostics (`n < 160`, retained in the Thought-Language Audit): `Qwen3-14B (Thinking)` (`45/360`, `88.89%`, `1.15%` AR CoT, `6.7%` trunc, receipt `df869e0e`) and `Qwen3-32B (Thinking)` (`69/360`, `72.46%`, `11.46%` AR CoT, `24.6%` trunc, receipt `483f50be`). General-purpose `Falcon-H1-7B-Instruct` was removed from the regional Arabic bracket per maintainer guidance. Legacy `v1.1` Pan-GCC standings are preserved in `space/leaderboard_data.json` (`v1_1_archive`) and `paper/mizanbench_thinking_in_arabic.tex`.*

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
