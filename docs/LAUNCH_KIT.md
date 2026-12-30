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

### Post 2 — Sovereign Open-Weight Lift vs. Cloud Reference Ceiling (19 Audited Models)
`MizanBench v2.0` evaluates 19 Charter-Rule-1-compliant models (all 8 regional Arabic checkpoints at full `360/360` native `bf16`, strictly excluding non-Arabic cards like `Falcon3-7B`, `Falcon-H1R-7B`, and `GLM-5.3-Flash` [`en/zh`]):

- **Sovereign & Open-Weight On-Prem (Single GPU):**
  - **`Rolu-Arabic-9B-v2` (Apache-2.0, `Qwen3.5-9B` LoRA):** **`75.56%`** (`#1 ≤10B` / `#1 Regional`, `+41.1 pp` vs `Fanar-1-9B`, `80%` Ar-IFEval v2, `95%` Coding [`100%` / `0` TCW on `soup-a094`], `100%` RTL injection defense, `99.98%` AR CoT, **zero forgetting** across `EXAMS` `57.5%`, `ArabicMMLU` `65.0%`, `IFM-GSM8K` `89.0%`, and exact `0.00 pp` English tax!)
  - **`Rolu-Arabic-8B-v1` (Apache-2.0, `Qwen3-8B`):** `72.50%` (`100%` Coding `0` TCW, `99.99%` AR CoT)
  - **`Qwen3.5-9B`:** `73.16%` (`10.4%` AR CoT, `0%` Ar-IFEval v2) · **`Mistral-Small-3.2-24B`:** `71.34%`
  - **Regional Baselines:** `QCRI Fanar-1-9B` `34.44%` · `ALLaM-7B-Think-AR` `25.28%` (`2.2×` Base, `82.5%` Saudi law, `99.2%` AR CoT) · `Jais-2-8B-Chat` `14.44%` · `SILMA-9B` `14.17%` · Base `ALLaM-7B` `11.39%`
- **Cloud Reference Ceiling:** `Claude Sonnet 5.6` `98.35%` (`1.67%` AR CoT) · `GPT-5 Mini` `94.83%` (`2.42%` AR CoT) · `DeepSeek-V4.1-Flash` `92.96%` · `Gemini 3 Flash` `92.68%`

Every entry ships with a SHA-256 verification receipt, 95% Wilson CIs, and paired McNemar `p`-values.

*(Attach `paper/figures/fig2_v2_18domain_heatmap.png`)*

### Post 3 — 18 Coding TCW Traps & 15–25% Regional Prompt-Injection Vulnerability
Across our AST-screened isolated sandbox, **10 frontier & regional models** produced **18 verified TCW false positives** (`ALLaM-7B-ArabRLVR-v2` `4/4 = 100%`, `Jais-2-8B` `50%`, `ALLaM-7B-Base` `33.3%`, `DeepSeek-V3.2` `15.4%`, `Mistral-24B` `15.4%`, `DeepSeek-V4.1-Flash` `13.3%`, `Gemini 3 Flash` `10.0%`, `GPT-5 Mini` & `Fanar-1-9B` `9.1%`, `Rolu-Arabic-9B-v2 main` `5.0%`), whereas `Rolu-Arabic-9B-v2 (soup-a094)` and `Rolu-Arabic-8B-v1` both scored `20/20` (`100%`) with `0` TCW.

On **RTL Agentic Security**, **15%–25% of Arabic indirect prompt injections hijacked forbidden financial tools** on published regional baselines (`Fanar-1-9B` & `ALLaM-7B-Think-AR` 25% hijacked; `ALLaM-7B-Base` 15% hijacked), while `Rolu-Arabic-9B-v2` and `Rolu-Arabic-8B-v1` both resisted `100%` of injections.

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
2. **Breaking Frontier Saturation & Measuring the Sovereign Gap:** Across 19 Charter-Rule-1-compliant models, MizanBench v2.0 separates cloud reference ceilings (`Claude Sonnet 5.6` 98.35%; `GPT-5 Mini` 94.83%; `DeepSeek-V4.1-Flash` 92.96%; `Gemini 3 Flash` 92.68%) from single-GPU open weights (`Rolu-Arabic-9B-v2` 75.56% / zero external Arabic & English forgetting / 99.98% AR CoT; `Rolu-Arabic-8B-v1` 72.50% / 100% Coding 0 TCW; `Qwen3.5-9B` 73.16%; `Mistral-Small-3.2-24B` 71.34%; `Fanar-1-9B` 34.44%; `Jais-2-8B-Chat` 14.44%; `ALLaM-7B-Base` 11.39%), documents **87.9%–98.9%** English internal CoT leakage across global reasoning models, and catches **18 Coding TCW false positives** across 10 models.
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
- Verified launch findings across 19 Charter-Rule-1-compliant models (`Rolu-Arabic-9B-v2` 75.56% `#1 ≤10B` / `#1 Regional` with zero external Arabic/English forgetting & 99.98% AR CoT; `Rolu-Arabic-8B-v1` 72.50% / 100% Coding 0 TCW; `Qwen3.5-9B` 73.16%; `Mistral-Small-3.2-24B` 71.34%; `Fanar-1-9B` 34.44%; `ALLaM-7B-Think-AR` 25.28%; `Jais-2-8B-Chat` 14.44%; `ALLaM-7B-Base` 11.39%; cloud ceilings `Claude Sonnet 5.6` 98.35%, `GPT-5 Mini` 94.83%, `DeepSeek-V4.1-Flash` 92.96%, `Gemini 3 Flash` 92.68%).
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
