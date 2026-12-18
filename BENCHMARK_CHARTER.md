# MizanBench Charter & Evaluation Protocol (`v1.0`)

**MizanBench** (*Mizan* / ميزان — "The Scale") is an independent, deterministic, contamination-resistant benchmark suite for **Arabic and Sovereign GCC Reasoning, Statutory Compliance, and RTL Agent Execution**.

- **Canonical Leaderboard:** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Held-Out Procedural Test Dataset (`v1.0`, seeds `>= 900,000`):** https://huggingface.co/datasets/MizanBench/ArabRLVR-Test
- **Upstream `LightEval` Integration:** https://github.com/huggingface/lighteval/pull/1603
- **Reference Implementation & Verifiers (Apache-2.0):** https://github.com/abdulrahimiqbal/arab-rlvr

---

## Core Governance Principles

### 1. Strict Documented-Arabic Inclusion Policy
- MizanBench **only** includes models whose official documentation, model card (`language: ar`), or release notes explicitly claim Arabic support.
- Non-Arabic models (e.g., English/European-only checkpoints) are excluded from comparative Arabic tables to ensure every benchmarked organization is evaluated fairly on models built for Arabic.

### 2. Zero LLM-as-a-Judge Scoring
- Every task in MizanBench is scored by an auditable, deterministic program:
  - **Exact zero-float rational arithmetic** (`fractions.Fraction`) supporting Western digits, Arabic-Indic numerals (`٠-٩`), Persian digits (`۰-۹`), commas, and LaTeX (`\dfrac{p}{q}`).
  - **Z3 SMT** for integer linear optimization and constrained shortest-path logistics.
  - **Lean 4.36.0 kernel** for formal theorem verification (banning `sorry`, `admit`, `axiom`, `unsafe`, and definition tampering).
  - **Deterministic Arabic IFEval** checks for structural, lexical, JSON schema, and word-window constraints.
  - **Single-pass next-token log-likelihood** for open-weight models on `OALL/Arabic_EXAMS` (closed API models without logprobs are explicitly marked with `*` for greedy generative MCQ extraction).

### 3. Contamination Resistance via Quarterly Rotating Seed Splits
- Procedural domains enforce strict mathematical disjointness between public training seeds (`< 800,000`), public held-out test seeds (`v1.0: 900,000..949,999`), and private rotating quarterly holdout slices (`v1.1: 950,000+`).
- Public datasets (`IFM/Arabic-gsm8k_verified`, `khalidalt/arMath`, `OALL/Arabic_EXAMS`) are strictly separated from procedural training generators and verified for `0%` exact prompt overlap.

### 4. Lab Model-Nomination & Pre-Publication Trace Review
- Any research lab or model developer (e.g., HUMAIN, TII, QCRI, MBZUAI, Inception/G42, Cohere, Qwen, OpenAI, Anthropic, Google) may nominate their preferred Arabic checkpoint, chat template, and stop-token configuration via GitHub Issue (`nominate-model.yml`) or direct contact.
- Upon request, MizanBench shares per-domain scores and raw failure traces with the model's maintainers **prior to public leaderboard updates** so configuration or template mismatches can be caught before publication.

### 5. Reproducibility & Open Failure Traces
- Every leaderboard entry publishes exact decoding parameters (`do_sample=False` / `temperature=0.0`, `bf16` precision, max token budget), paired exact two-sided McNemar `p`-values where applicable, and verbatim side-by-side Arabic output traces.

---

## Citation

```bibtex
@misc{mizanbench2026arabrlvr,
  title        = {MizanBench: Deterministic Zero-Leakage Evaluation of Arabic and Sovereign GCC Reasoning},
  author       = {Iqbal, Rahim and MizanBench Contributors},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/spaces/MizanBench/Leaderboard}},
  note         = {ArabRLVR-Test v1.0 benchmark and LightEval integration}
}
```
