# MizanBench — Live Project State (Single Source of Truth for New Chats)

*Last Updated: December 26, 2026 (`v2.0.0` Release)*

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
| **Reference Open RLVR Checkpoints (`v1.1`)** | [`MizanBench/ALLaM-7B-Think-AR`](https://huggingface.co/MizanBench/ALLaM-7B-Think-AR) · [`Rahimiqbal/ALLaM-7B-ArabRLVR-v2`](https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2) | Live (`100%` AR `<think>` GRPO; `63.30%` v1.0 Macro, `p=1.91e-7`) |

---

## 2. Verified `MizanBench v2.0` Empirical Standings (`12` Charter-Rule-1 Audited Models)

*Canonical v2.0 public split (`360` items, seeds `951,000..985,019`): SHA-256 `3cfea7caed49000524f8eb72fb51b2e6a54c2a59ca3d5036730f7c62684078da`. Quarterly private holdout (`180` items/quarter, seeds `>= 1,101,000`) stays strictly offline. Pre-patch variant-1 RTL IBAN items (`5` IDs) excluded from launch receipts after upgrading Saudi IBAN generator from 22 to exact SAMA 24-char ISO-13616 (`355/360` aligned full launch).*

- **`Claude Sonnet 5.6`** (`242/360`): **`98.35%`** (`[95.83, 99.36]`), **`+5.37 pp`** matched vs. Gemini (`p = 0.0044`, `+16/-3`), `100.0%` 6-Nation GCC, `100.0%` Ar-IFEval v2, `86.7%` RTL Agent, **`1.67%` AR CoT**, `0.0%` trunc (receipt `9aa43863fe08`).
- **`GPT-5 Mini`** (`290/360`): **`94.83%`** (`[91.64, 96.84]`), `+2.41 pp` matched (`p = 0.2649`), `95.2%` 6-Nation GCC, `76.9%` Coding (`1/11 = 9.1%` TCW), `90.0%` Ar-IFEval v2, `93.3%` RTL Agent (sole miss: false guardrail refusal on `RA_985006`), **`2.42%` AR CoT** (receipt `0752a39679d9`).
- **`DeepSeek-V4.1-Flash`** (**`355/360` Full Launch**): **`92.96%`** (`[89.81, 95.18]`), `+0.28 pp` matched vs. Gemini (`p = 1.0000`), `96.7%` 6-Nation GCC, `65.0%` Coding (`2/15 = 13.3%` TCW), `95.0%` Ar-IFEval v2, `100.0%` RTL Agent, `12.10%` AR CoT (receipt `6537b43fcbe6`).
- **`Gemini 3 Flash`** (**`355/360` Full Launch Reference**): **`92.68%`** (`[89.49, 94.95]`), `98.3%` 6-Nation GCC, `90.0%` Coding (`2/20 = 10.0%` TCW), `75.0%` Ar-IFEval v2, `100.0%` RTL Agent, `0.0%` trunc (receipt `580500f0b6ef`).
- **`GLM-5.3-Flash`** (`283/360`): **`89.75%`** (`-2.47 pp` matched, `12.36%` AR CoT, receipt `558b6bdd8457`).
- **`DeepSeek-V3.2`** (`317/360`): **`87.70%`** (`-5.05 pp` matched `p = 0.0037`, `84.6%` Coding with `2/13 = 15.4%` TCW, receipt `83d57fce965b`).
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
