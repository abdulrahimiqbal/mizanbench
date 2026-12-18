# MizanBench Roadmap — Scope & Priorities (Tracks 1 + 3)

**North Star (14-Day Release Target):**
Ship **`MizanBench v1.1`** (Pan-GCC deterministic benchmark + Frontier Arabic Thought-Language Audit) alongside the research release & **arXiv preprint: *"Thinking in Arabic: Eliminating Cross-Lingual CoT Leakage and Sovereign GCC Statutory Failures via Verifiable RLVR"*** (`MizanBench/ALLaM-7B-Think-AR`).

---

## Track 3 — `MizanBench v1.1` Pan-GCC Authority & Frontier Audit

### P0 (Must-Ship — Days 1–4)
1. **3 New Deterministic UAE & Qatar Statutory Modules (`mizanbench/domains/`):**
   - `uae_corporate_tax_vat.py` — UAE Federal Decree-Law No. 47 (9% Corporate Tax above AED 375,000 taxable income, Small Business Relief ≤ AED 3M revenue, 5% UAE VAT forward/inverse, exact zero-float `Fraction`).
   - `uae_labor_eosb.py` — UAE Federal Decree-Law No. 33 (21 days basic wage/yr for years 1–5 + 30 days/yr beyond 5 yrs, strict 2-year total basic-wage statutory cap, pro-rata partial years).
   - `qatar_labor_finance.py` — Qatar Law No. 14 EOSB (≥ 3 weeks basic wage/yr, exact integer/rational verification) + QFC / GCC commercial fee & tax calculations.
   - **Output:** Expands procedural `MizanBench-Test` from 8 domains (`160` items) → **11 Pan-GCC domains (`220` items, unseen seeds `>= 900,000`)**, making Abu Dhabi (TII, G42, MBZUAI, Hub71) and Doha (QCRI, QDB) first-class alongside Riyadh (HUMAIN, SDAIA).
2. **Frontier & Open Arabic Thought-Language Audit (`mizanbench/eval/`):**
   - Strictly enforce Charter Rule 1 (**documented Arabic `ar` support only** — verify every model card before running!).
   - Evaluate reasoning models that expose internal `<think>` / `reasoning_content` + top open Arabic models on `MizanBench v1.1`:
     - **Open Reasoning / Arabic (Modal L40S `bf16`):** `Qwen/Qwen3-8B` (exposes `<think>`!), TII's nominated Arabic Falcon (`Falcon-H1-7B-Instruct` or Dr. Hakim Hacid's pick), `CohereLabs/c4ai-command-r7b-arabic-02-2025` (accept auto-gate), `inception42/Jais-2-8B-Chat` (accept gate), plus re-running our existing 5 core open models on the 3 new UAE/Qatar domains (60 items = ~45s each!).
     - **Frontier Reasoning APIs:** `HUMAIN M3 Research (428B)` (already logged `7.4%` Arabic CoT on v1.0!), `DeepSeek-R1` (full `<think>` CoT), `Gemini 2.5 Pro/Flash`, and optionally `OpenAI o4-mini`.
   - **Signature Chart:** *Internal CoT Arabic Character % vs. Pan-GCC Statutory & Abjad Accuracy*.
3. **Upgrade `MizanBench/Leaderboard` Space (`space/`) to `v1.1`:**
   - Add dedicated **"🧠 Thought-Language Audit (`% Arabic CoT`)"** tab comparing verbatim `<think>` traces across models.
   - Publish `MizanBench/ArabRLVR-Test` `v1.1` (`220` items) and sync `huggingface/lighteval#1603`.

### P1 (Nice-to-Have — Days 5–10)
- Add a clean custom domain (`mizanbench.org` / `mizanbench.ai`) pointing to `MizanBench/Leaderboard`.
- Create matching GitHub Org `github.com/MizanBench` and transfer `mizanbench` cleanly.
- Add `v1.1` quarterly rotating private holdout split (`seed_offset = 950,000`, stored strictly offline for contamination-proof lab evaluations).

---

## Track 1 — *"Thinking in Arabic"* (`MizanBench/ALLaM-7B-Think-AR`)

### P0 (Must-Ship — Days 4–9)
1. **Controlled 3-Arm CoT Language Ablation on `ALLaM-7B` (Modal L40S `bf16`):**
   - **Arm 1 (`Base`):** `humain-ai/ALLaM-7B-Instruct-preview`
   - **Arm 2 (`English-Pivot <think>`):** SFT/GRPO with English `<think>` reasoning + Arabic final answer (reproducing current frontier model behavior like M3 / DeepSeek-R1 / Qwen3).
   - **Arm 3 (`Native-Arabic <think>` — `ALLaM-7B-Think-AR`):** Verifier-filtered native-Arabic `<think>` cold start + Online GRPO with joint reward:
     `R = 1.0 * r_exact_verifier + 0.15 * r_arabic_think_purity (ar_ratio >= 0.90 inside <think>) + 0.05 * r_format`
2. **Primary Hypotheses to Prove/Disprove Honestly:**
   - **H1 (Orthography & Statutory Lift):** Native-Arabic `<think>` eliminates English-transliteration corruption on Eastern Abjad/orthography and lifts pan-GCC statutory accuracy over English-pivoted `<think>`.
   - **H2 (Token & Latency Efficiency):** Native-Arabic `<think>` uses fewer completion tokens per solved item than English-pivoted CoT on Arabic prompts.
   - **H3 (Zero OOD Forgetting):** Preserves or improves `OALL/Arabic_EXAMS` (`537`) and `khalidalt/arMath` (`200`) with exact two-sided McNemar `p`-values.
3. **Publish Weights & Queue on Official OALL:**
   - Upload `MizanBench/ALLaM-7B-Think-AR` (`PreTrainedTokenizerFast`) to Hugging Face under `MizanBench/` and submit to official `OALL/Open-Arabic-LLM-Leaderboard`.

---

## Publication & Distribution (Days 9–14)

### P0 (Must-Ship)
- **6–8 Page arXiv Paper (`paper/mizanbench_thinking_in_arabic.tex`):**
  - Submit to `arXiv` (`cs.CL` / `cs.AI`) + submit to **Hugging Face Daily Papers**.
  - Include BibTeX on `MizanBench/Leaderboard`, GitHub `README.md`, and `MizanBench/ALLaM-7B-Think-AR`.
- **Crisp Receipt Thread (X/Twitter & Hugging Face):**
  - 2 visual receipts: (1) `% Arabic CoT` across 428B M3 / DeepSeek-R1 / Qwen3 vs `ALLaM-7B-Think-AR`, (2) Pan-GCC statutory heatmap (`Saudi + UAE + Qatar`).

---

## Strict Non-Goals (Do NOT Build in This 14-Day Sprint)
- ❌ **No SaaS web app, auth, or billing UI** (`Mizan Guard` stays scoped as a future enterprise play if a lab/VC asks for it on a call).
- ❌ **No >9B model training or multi-GPU distributed jobs** (7B/8B on single Modal L40S proves every scientific claim cleanly).
- ❌ **No non-Arabic benchmarks or non-Arabic base models** (enforce Charter Rule 1 ruthlessly — never repeat the `Falcon3-7B` mistake!).
- ❌ **No self-reported unverified claims or LLM-as-a-judge metrics.**
