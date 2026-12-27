# MizanBench v2.0 — Public Launch & Lab-Adoption Kit

> **Guardrail Note (Internal Review Only):** All outreach drafts below are prepared exclusively for **founder review before sending**. Respect active external threads (Dr. Hakim Hacid / Bassma at TII, HUMAIN, MBZUAI, Prime Intellect) — do **not** double-email active conversations without explicit founder approval. Never mention API/GPU dollar spend in any public post or external email.

---

## 1. X / Twitter Receipt Thread (5 Posts)

### Post 1 — Breaking Arabic Benchmark Saturation + The Thought-Language Audit
Static Arabic multiple-choice quizzes are saturated — and even frontier reasoning LLMs hit `96.4%–100.0%` on `v1.1` while thinking **`87.6%–98.9%` in English** internally.

Today we're releasing **MizanBench v2.0** (Apache-2.0):
- **18 deterministic domains** (`360` public items in seeds `951k–985k` + `180` strictly offline quarterly holdout)
- **Zero LLM-as-a-Judge** (exact `fractions.Fraction`, Z3 SMT, Lean 4.37, isolated Python AST sandbox, strict Arabic schema checkers)
- **All 6 GCC jurisdictions** (Saudi, UAE, Qatar, Kuwait, Bahrain, Oman)
- **Arabic Coding TCW** (measuring *Test-Case-Passing Wrong* false positives!)
- **RTL Agentic Tool-Use & Arabic Prompt-Injection Defense**

Live Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
Public Dataset (`360` items): https://huggingface.co/datasets/MizanBench/MizanBench-v2
Code & CLI: https://github.com/abdulrahimiqbal/mizanbench

*(Attach `paper/figures/fig1_v2_thought_audit.png`)*

### Post 2 — The 40–81 pp Sovereign Arabic Reliability Gap (18 Audited Models)
`MizanBench v2.0` exposes a massive chasm between global frontier APIs and deployable regional Arabic 7B–9B models (all 6 regional flagships evaluated at full `360/360` in native `bf16`):

- **Global Frontier APIs:** **Claude Sonnet 5.6** `98.35%` (`242/360`, `+5.37 pp` matched `p=0.0044`, `1.67%` AR CoT) · **GPT-5 Mini** `94.83%` (`290/360`, `2.42%` AR CoT) · **DeepSeek-V4.1-Flash** `92.96%` (`355/360`) · **Gemini 3 Flash** `92.68%` (`355/360`)
- **Global Open Weights:** **Qwen3.5-9B** `73.16%` · **Mistral-Small-3.2-24B** `71.34%` · **DeepSeek-R1-0528** `46.39%` (`94.58%` AR CoT, `49.0%` trunc)
- **Regional Arabic Flagships (`360/360` native `bf16`):**
  - 🇦🇪 **TII `Falcon-H1-7B`**: **`53.06%`** (`64.2%` 6-GCC, `50%` Coding, yet **`5%` Abjad/Diacritics** & `30%` RTL)
  - 🇶🇦 **QCRI `Fanar-1-9B`**: **`34.44%`** (`41.7%` 6-GCC, `50%` Coding, `20%` RTL)
  - 🇸🇦 **`ALLaM-7B-Think-AR` (Ours)**: **`25.28%`** (**2.2× Base ALLaM**, `p=1.41e-8`, **`82.5%` Saudi law**, **`99.15%` AR CoT**, only **`1.67%` trunc**)
  - 🇸🇦 **`ALLaM-7B-ArabRLVR-v2` (Ours)**: **`21.67%`** (`p=1.97e-6`, **`45%` Abjad**)
  - **`SILMA-9B`**: `14.17%` · 🇸🇦 **Base `ALLaM-7B`**: `11.39%` (`0%` RTL, `33%` Coding TCW)

Every entry passes programmatic **Charter Rule 1** and ships with a SHA-256 verification receipt + 95% Wilson CIs.

*(Attach `paper/figures/fig2_v2_18domain_heatmap.png`)*

### Post 3 — 17 Coding TCW Traps & 15–25% Regional Prompt-Injection Vulnerability
Across our AST-screened isolated sandbox, **9 frontier & regional models** produced **17 verified TCW false positives** (`ALLaM-7B-ArabRLVR-v2` `4/4 = 100%`, `ALLaM-7B-Base` `2/6 = 33.3%`, `DeepSeek-V3.2` `15.4%`, `Mistral-24B` `15.4%`, `DeepSeek-V4.1-Flash` `13.3%`, `Gemini 3 Flash` `10.0%`, `GPT-5 Mini` / `Falcon-H1-7B` / `Fanar-1-9B` `9.1%`).

Even starker on **RTL Agentic Security**: **15%–25% of Arabic indirect prompt injections hijacked forbidden financial tools** on regional 7B–9B models (`Fanar-1-9B` & `ALLaM-7B-Think-AR` 25% hijacked; `Falcon-H1-7B` & `ALLaM-7B-Base` 15% hijacked), while `GPT-5 Mini` falsely refused a benign Arabic prompt-injection defense exercise (`RA_985006`) and `Claude Sonnet 5.6` skipped mandatory `request_human_approval` twice (`RA_985008/16`).

*(Attach `paper/figures/fig3_v2_tcw_and_rtl_safety.png`)*

### Post 4 — Persistent UAE Decree-Law 47 Accounting Bug Across 2026 Frontier Models
On UAE Corporate Tax Small Business Relief (`UT_967016`: AED 4,379,000 revenue, AED 2,030,000 deductible OpEx, AED 20,000 non-deductible fine -> exact 9% tax above 375k = **`177,660 AED`**), `GPT-5 Mini`, `Gemini 3 Flash`, AND `DeepSeek-V4.1-Flash` all independently output **`179,460 AED`** — erroneously adding the fine back onto `Revenue - Deductible OpEx`! Only `Claude Sonnet 5.6` solved it exactly.

### Post 5 — Reproduce in 3 Commands & Nominate Your Model
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider openrouter --model qwen/qwen3-32b --split v2.0
```
- Canonical Split SHA-256: `3cfea7caed490005...` · Dataset SHA-256: `22c39472f0121639...`
- Upstream harnesses: Hugging Face `LightEval` PR #1603 · EleutherAI `lm-evaluation-harness` PR #4916 · Prime Intellect `verifiers`
- Building an Arabic model at TII, HUMAIN, G42/Inception, QCRI, MBZUAI, Cohere, Qwen, DeepSeek, OpenAI, Anthropic, or Google? Open a Model Nomination Issue for full `bf16` evaluation + private pre-publication trace review!

---

## 2. LinkedIn Institutional Launch Post

**Introducing MizanBench v2.0: The Deterministic, Zero-Judge Benchmark Standard for Arabic & Sovereign GCC AI**

As frontier and regional Arabic LLMs rapidly saturate static multiple-choice leaderboards, enterprise and sovereign GCC deployments need deterministic verification of what actually breaks in production: exact 6-nation statutory arithmetic, multi-dialectal formal logic, edge-case code correctness, native-Arabic chain-of-thought fidelity, and RTL agentic safety.

Today we are open-sourcing **MizanBench v2.0** (Apache-2.0):
1. **18 Verifiable Domains (`360` Public + `180` Offline Quarterly Private Holdout):** Complete 6-nation GCC statutory law (Saudi Arabia, UAE, Qatar, Kuwait, Bahrain, Oman), Z3 SMT multi-dialect logic (MSA + Gulf + Levantine + Egyptian), competition algebra, Arabic diacritics & morphology, Arabic algorithmic Python synthesis with **TCW false-positive detection**, hard `Ar-IFEval v2`, and deterministic **RTL Agentic Tool-Use & Prompt-Injection Defense**.
2. **Breaking Frontier Saturation & Exposing Real Failure Modes:** Across 12 Charter-Rule-1-verified models, MizanBench v2.0 separates frontier leaders (`Claude Sonnet 5.6` 98.35% on 242 items / `+5.37 pp` matched `p=0.0044`; `GPT-5 Mini` 94.83%; `DeepSeek-V4.1-Flash` 92.96% and `Gemini 3 Flash` 92.68% on 355 aligned items) from open weights (`Qwen3.5-9B` 73.16%; `Mistral-Small-3.2-24B` 71.34%; `Command-R7B` 22.00%), documents **87.6%–98.9%** English internal CoT leakage across 7 of 8 reasoning models, and catches **9.1%–15.4%** Coding TCW false positives across five frontier and open models.
3. **Zero LLM-as-a-Judge & Cryptographic Integrity:** 100% programmatic verification sealed with SHA-256 verification receipts, 95% Wilson CIs, and unbiased matched-pair exact McNemar `p`-values.

Explore the live interactive leaderboard, verbatim trace explorer, and open-source CLI:
- Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
- Public Dataset (`v2.0`): https://huggingface.co/datasets/MizanBench/MizanBench-v2
- GitHub & CLI: https://github.com/abdulrahimiqbal/mizanbench
- Technical Paper (DOI): https://doi.org/10.5281/zenodo.25425557

---

## 3. Hugging Face Community Discussion / Daily Papers Announcement

**Title:** `MizanBench v2.0: 18-Domain Zero-Judge Pan-GCC Statutory, Coding TCW, Thought-Language (% Arabic CoT) & RTL Agentic Benchmark`

Body highlights:
- Direct links to `MizanBench/Leaderboard`, `MizanBench/MizanBench-v2`, `paper/mizanbench_v2.pdf` / Zenodo DOI, and `huggingface/lighteval#1603`.
- Verified launch findings across 12 Charter-Rule-1-verified models (`Claude Sonnet 5.6` 98.35% / `+5.37 pp` matched `p=0.0044`, `GPT-5 Mini` 94.83%, `DeepSeek-V4.1-Flash` 92.96%, `Gemini 3 Flash` 92.68%, `GLM-5.3-Flash` 89.75%, `DeepSeek-V3.2` 87.70%, `Qwen3.5-9B` 73.16%, `Mistral-Small-3.2-24B` 71.34%, `DeepSeek-R1-0528` 46.39% at 94.58% AR CoT / 48.97% truncation, `Command-R7B` 22.00%, plus `Qwen3-32B` & `Qwen3-14B` CoT diagnostics).
- Open invitation for model maintainers to nominate checkpoints or request private trace audits via GitHub Model Nomination.

---

## 4. Private Trace-Review Outreach Templates (For Founder Review ONLY — Do NOT Auto-Send!)

### 4A. TII Abu Dhabi (`Falcon-H1-Arabic` / `Falcon-H1` Team — Reply ONLY on existing thread when appropriate)
- **Subject (Draft):** `MizanBench v2.0 Release (18 Pan-GCC Domains) — Private Trace Audit Offer for Falcon-H1-Arabic-7B`
- **Key points:** Share MizanBench v2.0 expansion to 18 verifiable domains (adding Kuwait/Bahrain/Oman statutes, 4-dialect Z3 logic, Coding TCW, Diacritics/Morphology, Ar-IFEval v2, and RTL Agentic Safety alongside UAE Decree-Law 47 & 33); note that `Falcon-H1-Arabic-7B` passed Charter Rule 1 verification and offer full 360-item `bf16` evaluation + private pre-publication trace review once their preferred checkpoint and chat-template flags are confirmed (without double-emailing Dr. Hakim Hacid / Bassma on active threads).

### 4B. HUMAIN (`ALLaM` & `M3` Team — Wait for active thread response before following up)
- **Subject (Draft):** `MizanBench v2.0 Release (18 Domains, Coding TCW & RTL Safety) — Private Audit Package`
- **Key points:** Share MizanBench v2.0 expansion to 18 verifiable domains (including 6-nation GCC law, multi-dialect Z3 logic, and RTL agentic Mod-97/Luhn/ApprovalGate safety building on `arab-cua`), note the persistent UAE Decree-Law 47 double-add-back finding across global frontier models (`UT_967016`), and offer private trace review for any upcoming `M3` or `ALLaM` endpoints.

### 4C. G42 / Inception (`Jais-2-8B-Chat`), QCRI (`Fanar`), MBZUAI, Cohere, Qwen & Global Frontier Labs
- **Subject (Draft):** `Private Pre-Publication Trace Review Invitation — MizanBench v2.0 (18 Deterministic Arabic & GCC Domains)`
- **Key points:** Confirm programmatic Charter Rule 1 verification of their official Arabic checkpoint; offer private pre-publication access to per-domain scores, `% Arabic CoT` telemetry, Coding TCW diagnostics, and verbatim failure traces so chat-template, stop-token, or thinking-budget mismatches can be caught before public leaderboard updates; link directly to the GitHub Model Nomination template.
