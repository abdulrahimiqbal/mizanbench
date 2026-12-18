# arXiv Paper Outline (`cs.CL` / `cs.AI`)

**Working Title:** *Thinking in Arabic: Measuring Cross-Lingual CoT Leakage and Eliminating Sovereign GCC Reasoning Failures with MizanBench*

## Abstract (~180 words)
- Problem: Existing Arabic benchmarks (e.g., OALL) rely heavily on static multiple-choice knowledge, missing multi-step statutory reasoning and hiding a severe failure mode in modern reasoning LLMs: **cross-lingual CoT leakage** (even 428B sovereign Arabic models think `>92%` in English internally on Arabic prompts).
- Contribution 1 (**MizanBench**): An 11-domain, strictly zero-leakage procedural Pan-GCC RLVR benchmark (Saudi ZATCA/Labor/Mirath/Zakat, UAE Corporate Tax/VAT/Labor, Qatar Labor/Finance, Qudrat, Number Theory, Combinatorics, Z3 SMT, Lean 4.36.0, Eastern Abjad, Arabic IFEval) with 100% deterministic symbolic verifiers (zero LLM-as-a-judge) and quarterly rotating seeds.
- Contribution 2 (**Cross-Lingual CoT & Statutory Audit**): Systematic audit across frontier (`HUMAIN M3`, `DeepSeek-R1`, `Gemini`) and documented-Arabic open models (`ALLaM`, `Fanar`, `Qwen`, `SILMA`, `Falcon-H1`, `Jais`, `Command-R7B-Arabic`).
- Contribution 3 (**Thinking in Arabic + Model Soup**): Isolating the **Telegraphic-SFT CoT Compression Trap** (`-65%` Arabic CoT length, `-7.5 pp` GSM8K) and demonstrating that native-Arabic `<think>` Online GRPO + verifier-filtered distillation + Task-Arithmetic Model Soup achieves `+9.69 pp` (`p = 1.91e-7`, zero regression across all suites) at 7B while cutting token overhead and orthography drift.

## Sections
1. **Introduction** — Why static MCQ Arabic benchmarks saturate and why enterprise GCC deployments require deterministic symbolic + statutory reasoning.
2. **MizanBench Design & Zero-Leakage Guarantee** — Procedural domain specs (Saudi + UAE + Qatar + Formal/Symbolic), exact zero-float `Fraction`/Z3/Lean/IFEval verifiers, seed disjointness (`< 800k` vs `>= 900k`), LightEval integration (`#1603`).
3. **Empirical Audit: The Statutory Blind Spot & Cross-Lingual CoT Leakage** — Full standings table, 11-domain heatmap, `% Arabic CoT` across frontier & open reasoning models, concrete transliteration corruption traces (`الرياض -> Al-Riyadh -> الرياضد`).
4. **Post-Training Diagnostics: CoT Compression vs. Native-Arabic RLVR (`Thinking in Arabic`)** — 6-way ablation + controlled English-`<think>` vs Native-Arabic-`<think>` GRPO comparison + Task-Arithmetic Model Soup + exact two-sided McNemar tests.
5. **Companion Grounding Study (`arab-cua`)** — Brief section linking symbolic reasoning failures to real `dir="rtl"` browser execution (`0% -> 80%` / `100%` unblocked) and false-positive gateway guardrails.
6. **Limitations, Charter Governance & Ethical Scope** — Strict documented-Arabic inclusion policy, statutory disclaimers (deterministic mathematical rules, not legal advice), quarterly seed rotation.
