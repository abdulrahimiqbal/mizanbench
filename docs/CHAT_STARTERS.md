# Multi-Chat Starter Playbook (Copy-Paste Prompts for Parallel Chats)

Set `/Users/rahim/Downloads/mizanbench` as your active workspace in Antigravity, then paste any starter prompt below into a fresh chat so each workstream stays focused and conflict-free.

---

## Chat A — Track 3A: Pan-GCC Statutory Verifiers (`MizanBench v1.1` UAE + Qatar Modules)

```text
Read PROJECT_STATE.md, ROADMAP.md, and BENCHMARK_CHARTER.md first.

Your job is Track 3A (MizanBench v1.1 Pan-GCC expansion):
1. Build 3 new strictly deterministic, zero-float (`fractions.Fraction`), zero-leakage procedural Arabic domains under `mizanbench/domains/`:
   - `uae_corporate_tax_vat.py` (UAE Federal Decree-Law No. 47: 9% Corporate Tax above AED 375,000 taxable income, Small Business Relief <= AED 3M revenue, 5% UAE VAT)
   - `uae_labor_eosb.py` (UAE Federal Decree-Law No. 33: 21 days basic wage/yr for first 5 yrs + 30 days/yr after, strict 2-year basic wage statutory cap, pro-rata partial years)
   - `qatar_labor_finance.py` (Qatar Law No. 14 EOSB >= 3 weeks basic wage/yr + QFC commercial calculations)
2. Wire them into `mizanbench/gym.py` (strictly keeping train seeds < 800,000 and held-out test seeds >= 900,000, expanding `MizanBench-Test` from 160 -> 220 items across 11 domains).
3. Add thorough unit tests in `tests/test_gcc_domains.py` verifying 0% train/test overlap, statutory edge cases (caps, thresholds, Arabic-Indic digits), and round-trip verification.
4. Ensure `pytest -v` and `ruff check` pass 100% cleanly before committing.
```

---

## Chat B — Track 3B: Frontier & Open Arabic Thought-Language Audit

```text
Read PROJECT_STATE.md, ROADMAP.md, and BENCHMARK_CHARTER.md first.

Your job is Track 3B (Arabic Thought-Language & Pan-GCC Statutory Audit):
1. Before evaluating ANY model, programmatically verify its official model card confirms Arabic (`ar`) support (strictly enforce Charter Rule 1 — never include EN-only models like Falcon3 or Falcon-H1R).
2. Build `mizanbench/eval/thought_audit.py` to evaluate reasoning models that expose internal CoT (`<think>` or `reasoning_content`) across `MizanBench v1.1` (`220` items), recording:
   - Exact verifier pass rate per domain (Saudi + UAE + Qatar + Math + Z3 + Abjad + Ar-IFEval)
   - Mean internal CoT Arabic character ratio (`analyze_cot_language`)
   - Token count, latency, and truncation rate
3. Target models (confirm API keys / Modal budget with me before launching):
   - Open on Modal L40S: `Qwen/Qwen3-8B` (exposes `<think>`), `tiiuae/Falcon-H1-7B-Instruct` (or TII's nominated checkpoint if Dr. Hakim replied), plus the 3 new UAE/Qatar domains on our existing 5 open baselines.
   - Frontier APIs: `humain-m3-research-preview` (on new UAE/Qatar domains), `DeepSeek-R1`, `Gemini 2.5`.
4. Generate a clean Thought-Language Audit tab update for `space/index.html` and summary tables for the paper.
```

---

## Chat C — Track 1: *"Thinking in Arabic"* (`MizanBench/ALLaM-7B-Think-AR` Native-AR GRPO)

```text
Read PROJECT_STATE.md, ROADMAP.md, and BENCHMARK_CHARTER.md first.

Your job is Track 1 (Research Breakthrough — "Thinking in Arabic"):
1. Design and run a controlled 3-arm ablation on `humain-ai/ALLaM-7B-Instruct-preview` (Modal L40S `bf16`, never locally on M1):
   - Arm 1: Base `ALLaM-7B-Instruct-preview`
   - Arm 2: English-Pivot `<think>` baseline (English reasoning inside `<think>`, Arabic final answer)
   - Arm 3: `ALLaM-7B-Think-AR` — Native-Arabic `<think>` cold start + Online GRPO with joint verifier + Arabic `<think>` purity reward (`ar_ratio >= 0.90` inside `<think>`).
2. Evaluate all 3 arms on the exact zero-leakage suite (`MizanBench-Test`, `IFM/Arabic-gsm8k_verified`, `khalidalt/arMath`, `OALL/Arabic_EXAMS`) measuring:
   - Exact accuracy & two-sided McNemar p-values
   - Internal `<think>` Arabic character %
   - Completion tokens & latency per solved problem
   - Orthography/Abjad & GCC statutory error rates
3. Confirm budget cap with me before launching Modal training jobs, and save `PreTrainedTokenizerFast` config so the final `MizanBench/ALLaM-7B-Think-AR` checkpoint can be submitted directly to official OALL.
```

---

## Chat D — Paper & `MizanBench v1.1` Public Launch

```text
Read PROJECT_STATE.md, ROADMAP.md, paper/OUTLINE.md, and BENCHMARK_CHARTER.md first.

Your job is writing and packaging the arXiv preprint + v1.1 public launch:
1. Draft the clean 6-8 page LaTeX paper (`paper/mizanbench_thinking_in_arabic.tex`) using ONLY verified numbers and exact McNemar p-values from our saved JSON summaries (never mention GPU dollar spend!).
2. Build publication-grade matplotlib/SVG figures for the paper and launch thread:
   - Figure 1: Internal CoT Arabic % vs. Pan-GCC Statutory & Abjad Accuracy across Frontier & Open models
   - Figure 2: 11-Domain Pan-GCC Sovereign Heatmap (Saudi + UAE + Qatar)
   - Figure 3: Telegraphic-SFT CoT Compression Trap vs. Native-AR `<think>` GRPO & 3-Way Model Soup
3. Prepare the final `MizanBench/Leaderboard` v1.1 Space update, `MizanBench/ArabRLVR-Test` v1.1 HF dataset update, `huggingface/lighteval#1603` sync, and a concise 4-post receipt thread for X / Hugging Face Daily Papers.
```
