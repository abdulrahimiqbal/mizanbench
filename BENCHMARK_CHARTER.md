# MizanBench Charter & Evaluation Protocol (`v2.0`)

**MizanBench** (*Mizan* / ميزان — "The Scale") is an independent, deterministic, contamination-resistant benchmark authority for **Arabic and Sovereign Pan-GCC Reasoning, Statutory Compliance, Algorithmic Coding (TCW Resistance), Internal CoT Language Purity, and RTL Agentic Safety**.

- **Canonical Leaderboard:** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Public Held-Out Test Dataset (`v2.0`, `18` domains, `n = 360`, seeds `951,000..985,019`):** https://huggingface.co/datasets/MizanBench/MizanBench-v2
- **Legacy Held-Out Dataset (`v1.1`, `11` domains, `n = 220`, seeds `>= 900,000`):** https://huggingface.co/datasets/MizanBench/ArabRLVR-Test
- **Upstream Integrations:** [Hugging Face `LightEval` #1603](https://github.com/huggingface/lighteval/pull/1603) · [EleutherAI `lm-evaluation-harness` #4916](https://github.com/EleutherAI/lm-evaluation-harness/pull/4916) · [Prime Intellect `verifiers`](https://github.com/abdulrahimiqbal/community-environments/tree/feat/add-arab-rlvr-environment/environments/arab_rlvr)
- **Canonical Open-Source Verifiers (Apache-2.0):** https://github.com/abdulrahimiqbal/mizanbench

---

## Core Governance Principles

### 1. Strict Programmatic Documented-Arabic-Only Inclusion Policy (Charter Rule 1)
- MizanBench **only** evaluates and ranks models whose official Hugging Face model card (`language: ar`), README, or technical release notes explicitly document Arabic support (models with multilingual capability but omitted HF YAML language tags, such as DeepSeek checkpoints, are explicitly badged as `Implicit Multilingual`).
- Enforced programmatically before every run via `mizanbench check-model <model_id>` (`mizanbench.eval.verify_arabic_support`). Models whose official cards declare non-Arabic scopes only — including `tiiuae/Falcon3-7B-Instruct` (`en/fr/es/pt`), `tiiuae/Falcon-H1R-7B` (`en`), and `z-ai/glm-5.3-flash` (`zai-org/GLM-5.3-Flash-BF16`: `en/zh` only) — are strictly excluded from the ranked leaderboard. General-purpose `tiiuae/Falcon-H1-7B-Instruct` was additionally removed from the regional Arabic bracket per TII maintainer guidance so it is not confused with dedicated Arabic-specialized Falcon models.

### 2. 100% Deterministic Zero-LLM-as-a-Judge Scoring
- Every task across all 18 MizanBench v2.0 domains is scored programmatically with zero subjective LLM judges:
  - **Exact zero-float rational arithmetic** (`fractions.Fraction`) normalizing Western digits, Eastern Arabic-Indic numerals (`٠-٩`), Persian digits (`۰-۹`), thousands separators, and LaTeX (`\dfrac{p}{q}`).
  - **Z3 SMT Solver** proving unique ground-truth solutions for multi-dialect formal deduction (MSA, Gulf, Levantine, Egyptian) and constrained optimization.
  - **Lean 4 kernel** for formal theorem verification (banning `sorry`, `admit`, `axiom`, `unsafe`, and definition tampering).
  - **Isolated AST-Screened Python Sandbox** executing public visible unit tests and hidden adversarial edge-case suites to measure exact coding accuracy and **Test-Case-Passing Wrong (TCW)** false-positive rates.
  - **Deterministic Arabic IFEval v1 & v2** checkers enforcing Unicode script purity, Arabic-Indic-only numerals, Markdown tables, typed nested JSON schemas, acrostics, and sentence/word windows strictly outside `<think>` blocks.
  - **Deterministic RTL Agentic State Machine** verifying exact JSON tool-call sequences, ISO-7064 Mod-97 Saudi IBAN validation, 10-digit Luhn ID checks, ApprovalGate compliance, and indirect Arabic prompt-injection resistance.

### 3. Cryptographic Contamination Firewall & Quarterly Seed Rotation
- Procedural domains enforce strict mathematical disjointness verified automatically in CI (`mizanbench audit`):
  - **Training seeds:** `<= 799,999`
  - **Legacy `v1.0` / `v1.1` public release:** `900,000+` (even 10k strides, bit-for-bit frozen)
  - **`v2.0` public release (`360` items):** `951,000..985,019` (odd 2k strides strictly within `950,000..999,999`)
  - **`v2.0` quarterly rotating private holdout (`180` items/quarter):** `>= 1,101,000` (strictly offline, NEVER committed or pushed to any public repository or dataset)

### 4. Lab Model-Nomination & Pre-Publication Trace Review
- Any research lab or model developer (HUMAIN, TII, QCRI, MBZUAI, G42/Inception, Cohere, Qwen, DeepSeek, OpenAI, Anthropic, Google, Mistral) may nominate their preferred Arabic checkpoint, chat template, and stop-token configuration via GitHub Issue (`nominate-model.yml`).
- Upon request, MizanBench shares per-domain scores, `% Arabic CoT` audits, TCW diagnostics, and verbatim failure traces with model maintainers **privately prior to public leaderboard updates**.

### 5. Reproducibility, Statistical Rigor & Cryptographic Receipts
- Every leaderboard entry publishes exact decoding parameters (`temperature = 0.0` / `do_sample = False`), 95% Wilson score confidence intervals, paired exact two-sided McNemar `p`-values, verbatim Arabic & CoT traces, and a tamper-evident **SHA-256 verification receipt** (`mizanbench verify-receipt`).

---

## Citation

```bibtex
@misc{iqbal2026mizanbenchv2,
  title        = {MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3, Coding TCW, Thought-Language, and RTL Agentic Evaluation for Arabic LLMs},
  author       = {Iqbal, Rahim and MizanBench Contributors},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/spaces/MizanBench/Leaderboard}},
  doi          = {10.5281/zenodo.25425557}
}
```
