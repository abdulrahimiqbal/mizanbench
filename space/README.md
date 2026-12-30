---
title: MizanBench v2.0 — Pan-GCC Arabic RLVR, Coding TCW & Thought Audit
emoji: ⚖️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - Rahimiqbal/Rolu-Arabic-9B-v2
  - Rahimiqbal/Rolu-Arabic-8B-v1
  - QCRI/Fanar-1-9B-Instruct
  - MizanBench/ALLaM-7B-Think-AR
  - Rahimiqbal/ALLaM-7B-ArabRLVR-v2
  - inception42/Jais-2-8B-Chat
  - silma-ai/SILMA-9B-Instruct-v1.0
  - humain-ai/ALLaM-7B-Instruct-preview
  - Qwen/Qwen3-32B
  - Qwen/Qwen3-14B
  - Qwen/Qwen3.5-9B
  - mistralai/Mistral-Small-3.2-24B-Instruct-2506
  - CohereLabs/c4ai-command-r7b-12-2024
  - deepseek-ai/DeepSeek-R1-0528
  - deepseek-ai/DeepSeek-V3.2
datasets:
  - MizanBench/MizanBench-v2
  - MizanBench/ArabRLVR-Test
tags:
  - leaderboard
  - arabic
  - rlvr
  - benchmark
  - reasoning
  - gcc
  - coding-tcw
  - rtl-agent
  - mizanbench
short_description: "18-domain Pan-GCC Arabic, Coding TCW & CoT Leaderboard"
---

# MizanBench v2.0 — Pan-GCC Arabic RLVR, Coding TCW & Thought-Language Leaderboard

**MizanBench v2.0** (*Mizan* / ميزان — "The Scale") is an independent, zero-LLM-as-a-judge, contamination-resistant benchmark suite spanning **18 deterministic domains** (`360` public held-out items in `951,000..985,019` + `180` strictly offline quarterly rotating private holdout items `>= 1,101,000`):

- **Full 6-Nation Pan-GCC Statutory Suite (`120` items):** Saudi ZATCA 15% VAT/RETT & Labor Art. 84–85/*Mirath*/Zakat, UAE Decree-Law 47 Corporate Tax/5% VAT & Decree-Law 33 EOSB, Qatar Law No. 14/QFC, and Kuwait/Bahrain/Oman statutes in exact zero-float `fractions.Fraction`.
- **Formal Reasoning, Multi-Dialect Z3 & Native Arabic Script (`140` items):** Qudrat, Number Theory, Combinatorics, Z3 Optimization, 4-Dialect Z3 Formal Logic (MSA/Gulf/Levantine/Egyptian), Competition Algebra, Eastern Abjad, and Vocalized Diacritics/Morphology.
- **Arabic Coding TCW, Hard Ar-IFEval v2 & RTL Agentic Safety (`100` items):** Isolated AST-screened Python sandbox measuring **Test-Case-Passing Wrong (TCW)** false positives, `Ar-IFEval v1` & `v2`, and deterministic RTL tool-calling with Mod-97 IBAN/Luhn gates, ApprovalGate, and Arabic indirect prompt-injection defense.
- **Unified Flagship Benchmark Table (`MizanBench v2.0` + Full 6/7 Deterministic `OALL v2`, `n = 91,305`):** Apples-to-apples native `bf16` audit across `AlGhafa`, `ArabicMMLU` (Full 14.5k), `Arabic EXAMS`, `MadinahQA`, `AraTrust`, and `ArbMMLU-HT` (57 subjects; `ALRAGE` excluded as LLM-judge) verifying near-zero forgetting (`-0.39` to `-0.42 pp` macro, `soup-a094` pooled `p = 0.076` NS) on `Rolu-Arabic-9B-v2` alongside the passive-MCQ vs. deterministic-execution chasm (`Jais-2-8B` `70.9%` OALL-6 -> `14.4%` MizanBench v2; `Fanar-1-9B` `70.1%` OALL-6 -> `34.4%` MizanBench v2).

### Governance & Links
- **Charter Rule 1 (Documented-Arabic-Only):** Programmatically verified via `mizanbench check-model`.
- **Cryptographic Verification Receipts:** Every entry is sealed with a SHA-256 receipt, 95% Wilson CI, and exact two-sided McNemar `p`-value.
- **Code & CLI:** https://github.com/abdulrahimiqbal/mizanbench
- **Public Dataset (`v2.0`):** https://huggingface.co/datasets/MizanBench/MizanBench-v2
- **Upstream Harnesses:** [HF LightEval #1603](https://github.com/huggingface/lighteval/pull/1603) · [EleutherAI Harness #4916](https://github.com/EleutherAI/lm-evaluation-harness/pull/4916)
