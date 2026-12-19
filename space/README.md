---
title: MizanBench v1.1 — Pan-GCC Arabic RLVR & Thought Audit
emoji: ⚖️
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - tiiuae/Falcon-H1-7B-Instruct
  - Qwen/Qwen3-8B
  - QCRI/Fanar-1-9B-Instruct
  - Qwen/Qwen2.5-7B-Instruct
  - MizanBench/ALLaM-7B-Think-AR
  - Rahimiqbal/ALLaM-7B-ArabRLVR-v2
  - silma-ai/SILMA-9B-Instruct-v1.0
  - humain-ai/ALLaM-7B-Instruct-preview
datasets:
  - MizanBench/ArabRLVR-Test
  - IFM/Arabic-gsm8k_verified
  - khalidalt/arMath
  - OALL/Arabic_EXAMS
tags:
  - leaderboard
  - arabic
  - rlvr
  - benchmark
  - reasoning
  - gcc
  - mizanbench
short_description: "1,157-item Pan-GCC Arabic RLVR & CoT language audit"
---

# ⚖️ MizanBench `v1.1` — Pan-GCC Sovereign Arabic RLVR & Thought-Language Audit

**MizanBench** (*Mizan* / ميزان — "The Scale") is an independent, deterministic, zero-leakage benchmark suite for Arabic reasoning, Pan-GCC statutory compliance (Saudi Arabia, UAE, Qatar), internal chain-of-thought language auditing (`% Arabic CoT`), and RTL visual agent execution across **1,157 verified test items**:

- **`MizanBench/ArabRLVR-Test v1.1` (`n = 220`)**: Unseen procedural tasks (`seed >= 900,000`) across **11 Pan-GCC domains** — Saudi ZATCA & Labor/Mirath/Zakat (`40`), UAE Corporate Tax/VAT & Labor EOSB (`40`), Qatar Law No. 14 & QFC (`20`), Qudrat, Number Theory, Combinatorics, Z3 Optimization, Eastern Abjad Orthography, and Arabic IFEval (`120`).
- **`IFM/Arabic-gsm8k_verified` (`n = 200`)**: Official verified Arabic GSM8K test split.
- **`khalidalt/arMath` (`n = 200`)**: 100% out-of-distribution Arabic math word problems.
- **`OALL/Arabic_EXAMS` (`n = 537`)**: Full official Open Arabic LLM Leaderboard school-exam test split (100% OOD).

### Governance & Links
- **Charter Rule 1 (Documented-Arabic-Only):** Every listed model is programmatically verified against official Hugging Face metadata or technical documentation before evaluation.
- **Zero LLM-as-a-Judge:** Exact zero-float `fractions.Fraction`, Z3 SMT, Lean 4.36.0, and deterministic Arabic constraint verifiers.
- **Code & Open Nomination:** https://github.com/abdulrahimiqbal/mizanbench
- **Upstream `LightEval` Integration:** https://github.com/huggingface/lighteval/pull/1603
