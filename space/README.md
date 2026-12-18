---
title: MizanBench — Sovereign Arabic RLVR Leaderboard
emoji: ⚖️
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - humain-ai/ALLaM-7B-Instruct-preview
  - Rahimiqbal/ALLaM-7B-ArabRLVR-v2
  - Rahimiqbal/ALLaM-7B-ArabRLVR-v1
  - Rahimiqbal/ALLaM-7B-Zero-GRPO
  - QCRI/Fanar-1-9B-Instruct
  - silma-ai/SILMA-9B-Instruct-v1.0
  - Qwen/Qwen2.5-7B-Instruct
datasets:
  - MizanBench/ArabRLVR-Test
  - Rahimiqbal/ArabRLVR-1K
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
short_description: "1,097-item deterministic Arabic & GCC RLVR benchmark"
---

# ⚖️ MizanBench — Sovereign Arabic & GCC RLVR Benchmark

**MizanBench** (*Mizan* / ميزان — "The Scale") is an independent, deterministic, zero-leakage benchmark suite for Arabic reasoning, regional statutory compliance, and RTL computer-use across **1,097 verified test items**:

- **`ArabRLVR-Test` (`n = 160`)**: Unseen procedural tasks (`seed >= 900,000`) across 8 domains (Saudi Qudrat, Number Theory, Combinatorics, ZATCA VAT/RETT, Saudi Labor Law Art. 84–85 / *Mirath* / Zakat, Z3 Optimization, Eastern Abjad Orthography, and Arabic IFEval).
- **`IFM/Arabic-gsm8k_verified` (`n = 200`)**: Official verified Arabic GSM8K test split.
- **`khalidalt/arMath` (`n = 200`)**: 100% out-of-distribution Arabic math word problems.
- **`OALL/Arabic_EXAMS` (`n = 537`)**: Full official Open Arabic LLM Leaderboard school-exam test split (100% OOD).

### Benchmark Governance
- **Documented-Arabic-Only Policy:** Only models with officially documented Arabic (`ar`) support are included.
- **Zero LLM-as-a-Judge:** Every item is scored via exact zero-float `fractions.Fraction`, Z3 SMT, or deterministic Arabic constraint verifiers.
- **Open Lab Nomination:** Maintainers can nominate checkpoints or request private pre-publication trace audits via [GitHub Model Nomination](https://github.com/abdulrahimiqbal/mizanbench/issues/new?template=nominate-model.yml).
- **Upstream `LightEval` Integration:** https://github.com/huggingface/lighteval/pull/1603
