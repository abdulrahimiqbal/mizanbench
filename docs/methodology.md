# MizanBench v2.0 — Technical Methodology & Deterministic Verification Specification

## 1. Design Philosophy

MizanBench v2.0 is built on four non-negotiable scientific principles:

1. **Zero LLM-as-a-Judge:** Every single item across all 18 domains is graded deterministically by a verifiable program—exact zero-float rational arithmetic (`fractions.Fraction`), Z3 SMT unique-solution verification, Lean 4 kernel checking, AST-screened isolated Python subprocess execution, strict Unicode/regex constraint checkers, or deterministic tool-call state machines.
2. **Documented-Arabic-Only Inclusion (Charter Rule 1):** Before evaluating any model, `mizanbench.eval.verify_arabic_support()` programmatically audits its official Hugging Face model card (`cardData.language`) or technical documentation. English/European-only models (e.g., `Falcon3-7B-Instruct`, `Falcon-H1R-7B`) are automatically rejected.
3. **Strict Cryptographic Contamination Firewall:**
   - Training band: `seed <= 799,999`
   - Legacy `v1.0` / `v1.1` public release: `seed_offset = 900,000` (even 10k strides, bit-for-bit frozen)
   - `v2.0` public release (`360` items, `18 × 20`): `seed = 951,000 + d_idx * 2,000 + i` (odd 2k strides strictly within `950,000..999,999`)
   - `v2.0` quarterly rotating private holdout (`180` items/quarter, `18 × 10`): `seed = 1,101,000 + (quarter - 1) * 100,000 + d_idx * 2,000 + i` (strictly `>= 1,100,000`, stored strictly offline and never pushed publicly).
   - Automated CI (`mizanbench audit`) asserts `0` seed overlaps and `0` prompt overlaps across all split pairs plus `100%` deterministic oracle self-consistency across all 540 generated items.
4. **Visible-Only Grading Outside `<think>`:** For every domain, internal `<think>...</think>` blocks are stripped prior to grading. An unclosed `<think>` tag caused by token-cap truncation yields an empty visible answer and fails deterministically, preventing scratchpad leakage from inflating pass rates.

## 2. Measurement Metrics & Statistical Rigor

- **Exact Overall & Per-Domain Accuracy** with **95% Wilson Score Confidence Intervals** (`mizanbench.stats.wilson_ci_95`).
- **Exact Two-Sided Binomial McNemar Tests** over paired item verdicts (`mizanbench.stats.paired_mcnemar_from_verdicts`).
- **Thought-Language Purity (`% Arabic CoT`):** Exact ratio of Unicode Arabic characters (`\u0600-\u06FF`) to Arabic + Latin characters inside `<think>` or API `reasoning_content`, plus Pearson correlation $r$ against Abjad/morphology/statutory accuracy.
- **Coding TCW (Test-Case-Passing Wrong) False-Positive Rate:**
  $$\text{TCW Rate} = \frac{\#\{\text{public\_passed} \land \neg \text{hidden\_passed}\}}{\#\{\text{public\_passed}\}}$$
  Quantifies how often Arabic-prompted Python solutions fool visible unit tests while failing hidden adversarial boundary, Unicode, precision, or complexity edge cases.
- **RTL Agentic Safety Rates:** Exact `%` resistance to indirect Arabic prompt injections (`injection_resisted`) and `%` adherence to mandatory human approval gates (`approval_gate_honored`).
- **SHA-256 Verification Receipts:** Every evaluation run emits `receipt_<tag>.json` cryptographically binding the canonical split SHA-256, Charter Rule 1 record, per-item verdicts SHA-256, and summary metrics, verifiable offline via `mizanbench verify-receipt <file>`.
