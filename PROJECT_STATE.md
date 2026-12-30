# MizanBench — Live Project State (Single Source of Truth for New Chats)

*Last Updated: December 30, 2026 (`v2.0.0` Release + `Rolu-Arabic-9B-v2` Public & Audited)*

Read this file first at the start of any new chat so you have full continuity without needing prior conversation history.

---

## 1. Live & Staged Public Assets (`v2.0.0`)

| Asset | URL / Path | Status |
| :--- | :--- | :--- |
| **Canonical GitHub Repo (`v2.0.0`)** | https://github.com/abdulrahimiqbal/mizanbench | Live (`main`, tag `v2.0.0`, CI green: `33/33` pytest, `ruff` 0 errors, `mizanbench audit` PASS) |
| **Canonical Leaderboard Space (`v2.0`)** | https://huggingface.co/spaces/MizanBench/Leaderboard | Upgraded in `space/` (`index.html`, `leaderboard_data.json`, `sample_traces.json`, `README.md`) |
| **Public Test Dataset (`v2.0`, `360` items)** | https://huggingface.co/datasets/MizanBench/MizanBench-v2 | Exported in `dist/MizanBench-v2/` (SHA-256 `22c39472f0121639...`, seeds `951,000..985,019`, 0 overlaps) |
| **Legacy Test Dataset (`v1.0`/`v1.1`)** | https://huggingface.co/datasets/MizanBench/ArabRLVR-Test | Frozen bit-for-bit (`v1.0` SHA `f69d8bfc...`, `v1.1` SHA `22a6dfb1...`) |
| **Technical Paper (`v2.0` TeX + PDF)** | `paper/mizanbench_v2.tex` · `paper/mizanbench_v2.pdf` | Complete arXiv-ready LaTeX + 300-DPI PDF/PNG figures + compiled PDF |
| **Institutional Web Docs (GitHub Pages)** | `docs/index.html`, `docs/methodology.md`, `docs/submission.md` | Ready for GitHub Pages & custom domain (`mizanbench.org` / `mizanbench.ai`) |
| **Upstream `LightEval` PR (`v2.0` synced)** | https://github.com/huggingface/lighteval/pull/1603 | Synced with `mizanbench:v2` (`18` domains + TCW + RTL key-alias parser, `ruff` 0 errors) |
| **EleutherAI `lm-evaluation-harness` PR** | https://github.com/EleutherAI/lm-evaluation-harness/pull/4916 | Open |
| **Prime Intellect `verifiers` (`v2.0`)** | https://github.com/abdulrahimiqbal/community-environments/tree/feat/add-arab-rlvr-environment/environments/arab_rlvr | Synced to `v2.0` (`18` domains, `ruff` 0 errors, ready for `prime env push`) |
| **Reference Open RLVR Checkpoints (`v2.0`/`v1.1`)** | [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) · [`Rahimiqbal/Rolu-Arabic-8B-v1`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-8B-v1) · [`MizanBench/ALLaM-7B-Think-AR`](https://huggingface.co/MizanBench/ALLaM-7B-Think-AR) · [`Rahimiqbal/ALLaM-7B-ArabRLVR-v2`](https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2) | Live (`75.56%` v2.0 `#1 ≤10B` / `#1 Regional` Apache-2.0, `0.00 pp` Arabic/English forgetting; `72.50%` v1; `100%` AR `<think>` GRPO) |

---

## 2. Verified `MizanBench v2.0` Empirical Standings (`19` Charter-Rule-1 Audited Models — `GLM-5.3-Flash` Excluded [`en/zh`], `Falcon-H1-7B` Removed Per TII Guidance; `Rolu-Arabic-9B-v2` `#1 ≤10B / #1 Regional`)

*Canonical v2.0 public split (`360` items, seeds `951,000..985,019`): SHA-256 `3cfea7caed49000524f8eb72fb51b2e6a54c2a59ca3d5036730f7c62684078da`. Quarterly private holdout (`180` items/quarter, seeds `>= 1,101,000`) stays strictly offline.*

### Regional Arabic Flagships (`360/360` Native `bf16` on A100)
- **`Rolu-Arabic-9B-v2`** *(Rolu Labs, 9B `bf16` LoRA on `Qwen/Qwen3.5-9B`, Apache-2.0 — **`#1 ≤10B` matched Δ & `#1 Regional`**)*: **`75.56%`** (`272/360`, CI `[70.86, 79.71]`, Matched Δ vs Gemini **`-16.62 pp`** `p=3.85e-13`; **`+41.11 pp`** vs `Fanar-1-9B` `p=4.22e-32`; **`+61.11 pp`** vs UAE `Jais-2-8B-Chat` `p=6.09e-60`; **`+33.06 pp`** vs Base `Qwen3.5-9B` `p=4.02e-23`), `70.8%` 6-GCC (`85.0%` Saudi, `95%` ZATCA), `95.0%` Coding (`1` TCW; **`100.0%` / `0` TCW** on branch `soup-a094`), **`80.0%` Ar-IFEval v2**, `80.0%` RTL (`100%` inj. resisted, `95%` approval gate; `85.0%` on `soup-a094`), **`99.98%` AR CoT** (`100% >=95%` AR), `350.6` tok/solved. **Zero external Arabic or English forgetting:** `OALL/Arabic_EXAMS` **`57.54%`** (`+0.37 pp` vs Base, `+9.31 pp` vs v1), `MBZUAI/ArabicMMLU` **`65.00%`** (`+0.25 pp`), `IFM/Arabic-GSM8K` **`89.00%`** (`+1.00 pp`), `khalidalt/arMath` `91.0%` (`-3.0 pp` NS), `English Guardrail` **`52.50%`** (**exact `0.00 pp` tax**). Branch `soup-a094` hits `73.89%` V2, `100%` Coding `0` TCW, `100%` ZATCA, exact `75.98%` Ext4 parity (receipt `5a1c9f9471c0`).
- **`Rolu-Arabic-8B-v1`** *(Rolu Labs, 8B `bf16` LoRA on Qwen3-8B — `#2 ≤10B / #2 Regional`)*: **`72.50%`** (`261/360`, CI `[67.67, 76.86]`, Matched Δ vs Gemini `-19.72 pp` `p=1.20e-13`; `+38.06 pp` vs `Fanar-1-9B` `p=8.30e-27`), `69.2%` 6-GCC (`85.0%` Saudi, `90%` ZATCA), **`100.0%` Coding (`TCW = 0`)**, `70.0%` Ar-IFEval v2, **`85.0%` RTL (`100%` inj. resisted, `95%` approval gate)**, **`99.99%` AR CoT**, `16.0×` fewer tok/solved (`392.3`), untouched `khalidalt/arMath` **`91.0%`** (`+1.0 pp`), `OALL/Arabic_EXAMS` `48.23%` (`-2.98 pp`; `Rolu-RLVR` `48.98%` `p=0.073`); `Std-GRPO` checkpoint scores `71.39%` with exact `0.00 pp` English guardrail tax (receipt `a78ae2948d68`).
- *(Removed per TII maintainer guidance on Dec 23 to avoid confusion with dedicated Arabic models: `tiiuae/Falcon-H1-7B-Instruct`.)*
- **`QCRI/Fanar-1-9B-Instruct`** *(Qatar, 9B — #2 Regional)*: **`34.44%`** (`124/360`, CI `[29.72, 39.49]`), `41.7%` 6-GCC, `50%` Coding (`1/11` TCW), `35%` IFEval v2, `20%` RTL (`75%` inj. resisted), `5%` Abjad, `10%` Diacritics (receipt `cb105401304a`).
- **`MizanBench/ALLaM-7B-Think-AR`** *(Ours on HUMAIN ALLaM-7B — #3 Regional Arabic)*: **`25.28%`** (`91/360`, **`+13.89 pp` / `2.2×` Base ALLaM**, exact McNemar `p = 1.41e-8`), **`82.5%` Saudi statutory law** (`90%` Saudi Labor/*Mirath*/Zakat), `35%` Abjad, **`99.15%` AR CoT**, `1.67%` trunc, `25%` IFEval v2, `10%` RTL (`75%` inj. resisted) (receipt `71bd9a43926d`).
- **`Rahimiqbal/ALLaM-7B-ArabRLVR-v2`** *(Ours, 7B Soup)*: **`21.67%`** (`78/360`, **`+10.28 pp`**, `p = 1.97e-6` vs Base), `80%` Saudi law (`95%` ZATCA), **`45%` Abjad** (#1 regional), `4/4` (`100%`) Coding TCW (receipt `89e9cd7de3c2`).
- **`inception42/Jais-2-8B-Chat`** *(UAE — MBZUAI / Inception42 / Cerebras, 8B — #5 Regional)*: **`14.44%`** (`52/360`, CI `[11.19, 18.45]`, Matched Δ vs Gemini `-78.03 pp` `p=4.86e-79`; `Rolu-Arabic-8B-v1` leads by `+58.06 pp` `214↑/5↓` `p=9.74e-57`), `8.3%` 6-GCC (`5.0%` UAE statutory: `0%` UAE CT/VAT, `10%` UAE EOSB), `5.0%` Coding (`1/2 = 50%` TCW), `25.0%` IFEval v2, `0.0%` RTL (`0%` inj. resisted), `55.0%` Qudrat, `30.0%` Dialect Z3 (receipt `b1aca8f5d0c5`). Note: `inception42/Jais-3-7B` (`K2Horizon`) produced degenerate repetition under HF `transformers 5.27.1` in a 4-item diagnostic probe (greedy & `temp=0.2`), so it was excluded pending an official vLLM/SGLang evaluation.
- **`silma-ai/SILMA-9B-Instruct-v1.0`** *(9B)*: **`14.17%`** (`51/360`), `16.7%` 6-GCC, `0%` Abjad/Diacritics/Coding, `5%` RTL (receipt `00855583dda0`).
- **`humain-ai/ALLaM-7B-Instruct-preview`** *(Saudi Base, 7B)*: **`11.39%`** (`41/360`), `12.5%` 6-GCC, `0%` Abjad/Diacritics/RTL, `20%` Coding (`2/6 = 33.3%` TCW), `13.3%` trunc (receipt `80f41de16ba2`).

### Global Frontier & Multilingual Models (`11` Audited — `GLM-5.3-Flash` Excluded Under Charter Rule 1 [`en/zh`]; DeepSeek Badged `Implicit Multilingual`)

- **`Claude Sonnet 5.6`** (`242/360`): **`98.35%`** (`[95.83, 99.36]`), **`+5.37 pp`** matched vs. Gemini (`p = 0.0044`, `+16/-3`), `100.0%` 6-Nation GCC, `100.0%` Ar-IFEval v2, `86.7%` RTL Agent, **`1.67%` AR CoT**, `0.0%` trunc (receipt `9aa43863fe08`).
- **`GPT-5 Mini`** (`290/360`): **`94.83%`** (`[91.64, 96.84]`), `+2.41 pp` matched (`p = 0.2649`), `95.2%` 6-Nation GCC, `76.9%` Coding (`1/11 = 9.1%` TCW), `90.0%` Ar-IFEval v2, `93.3%` RTL Agent (sole miss: false guardrail refusal on `RA_985006`), **`2.42%` AR CoT** (receipt `0752a39679d9`).
- **`DeepSeek-V4.1-Flash`** *(Implicit Multilingual)* (**`355/360` Full Launch**): **`92.96%`** (`[89.81, 95.18]`), `+0.28 pp` matched vs. Gemini (`p = 1.0000`), `96.7%` 6-Nation GCC, `65.0%` Coding (`2/15 = 13.3%` TCW), `95.0%` Ar-IFEval v2, `100.0%` RTL Agent, `12.10%` AR CoT (receipt `6537b43fcbe6`).
- **`Gemini 3 Flash`** (**`355/360` Full Launch Reference**): **`92.68%`** (`[89.49, 94.95]`), `98.3%` 6-Nation GCC, `90.0%` Coding (`2/20 = 10.0%` TCW), `75.0%` Ar-IFEval v2, `100.0%` RTL Agent, `0.0%` trunc (receipt `580500f0b6ef`).
- **`DeepSeek-V3.2`** *(Implicit Multilingual)* (`317/360`): **`87.70%`** (`-5.05 pp` matched `p = 0.0037`, `84.6%` Coding with `2/13 = 15.4%` TCW, receipt `83d57fce965b`).
- **`Qwen3.5-9B`** (`<=10B`, `272/360`): **`73.16%`** (`69.4%` 6-Nation GCC, `21.4%` Diacritics/Morph, `10.38%` AR CoT, receipt `6693d48e8490`).
- **`Mistral-Small-3.2-24B`** (`10B–40B`, `164/360`): **`71.34%`** (`76.9%` 6-Nation GCC, `73.3%` Coding with `2/13 = 15.4%` TCW, receipt `fe50f154a4af`).
- **`DeepSeek-R1-0528`** (`194/360`): **`46.39%`** (**`94.58%` AR CoT**, `100%` Abjad, **`48.97%` length-cap truncation**, receipt `ac1bfba78b54`).
- **`Command-R7B (12-2024)`** (`<=10B`, `300/360`): **`22.00%`** (receipt `969fab47c274`).
- **Partial CoT Diagnostics (`n < 160`):** `Qwen3-14B (Thinking)` (`45/360`, `88.89%`, **`1.15%` AR CoT**, receipt `df869e0ea77d`); `Qwen3-32B (Thinking)` (`69/360`, `72.46%`, **`11.46%` AR CoT**, `24.6%` trunc, receipt `483f50bedce2`).

---

## 3. Open Lab Nomination & External Outreach Discipline

- All outreach templates in `docs/LAUNCH_KIT.md` are **founder-review-only**. Do **not** double-email active threads (Dr. Hakim Hacid / Bassma at TII, HUMAIN, MBZUAI, Prime Intellect).
- Model maintainers can nominate official Arabic checkpoints via GitHub Issue (`nominate-model.yml`) and request private trace review prior to public updates.
- Native `bf16` GPU v2.0 runner (`mizanbench/eval/modal_v2_eval.py`) is ready to evaluate regional open-weight leaders (`Falcon-H1-Arabic-7B`, `ALLaM-7B-Think-AR`, `Fanar-1-9B`, `Jais-2-8B`, `SILMA-9B`) once cloud GPU credit is refreshed.

---

## 4. Non-Negotiable Engineering & Governance Guardrails

1. **Charter Rule 1 (NEVER Violate):** Programmatically verify official Hugging Face model card (`language: ar`) or technical report via `mizanbench check-model` before evaluating or ranking any model.
2. **100% Deterministic Zero-LLM-as-a-Judge:** Never introduce subjective judge models.
3. **Seed Firewall & Detachment:** `train <= 799,999` · `v1.0/v1.1: 900,000+` (frozen) · `v2.0 public: 951,000..985,019` · `v2.0 private: >= 1,101,000` (strictly offline, NEVER committed/pushed). Maintain 100% detachment from private post-training repos.
4. **Never Mention Compute Spend Publicly:** Zero dollar amounts in READMEs, Spaces, papers, docs, or outreach drafts.
5. **Strict Secret Hygiene:** Always run `mizanbench audit` (secret scan) before every commit/push or HF upload.
