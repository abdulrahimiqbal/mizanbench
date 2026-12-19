# ⚖️ MizanBench — Deterministic Arabic & Sovereign GCC RLVR Benchmark

[![CI](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrahimiqbal/mizanbench/actions/workflows/ci.yml)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Leaderboard-blue)](https://huggingface.co/spaces/MizanBench/Leaderboard)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MizanBench** (*Mizan* / ميزان — "The Scale") is an independent, deterministic, contamination-resistant benchmark and research initiative evaluating **Arabic reasoning, GCC statutory compliance, cross-lingual Chain-of-Thought (CoT) leakage, and RTL agent execution**.

- **Live Leaderboard & 240-Trace Explorer:** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Held-Out Test Dataset (`v1.0`, `n = 160`):** https://huggingface.co/datasets/MizanBench/ArabRLVR-Test
- **Governance & Inclusion Charter:** [`BENCHMARK_CHARTER.md`](BENCHMARK_CHARTER.md)
- **Nominate / Verify a Model:** [Open a Model Nomination Issue](https://github.com/abdulrahimiqbal/mizanbench/issues/new?template=nominate-model.yml)
- **Upstream Hugging Face `LightEval` PR:** https://github.com/huggingface/lighteval/pull/1603
- **Reference RLVR Model (`#1` Open 7B–9B, `63.30%` Macro, `p = 1.91e-7`):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2

---

## Why MizanBench?

1. **Zero LLM-as-a-Judge:** Every item is verified programmatically via exact zero-float rational arithmetic (`fractions.Fraction`, supporting Arabic-Indic `٠-٩` & LaTeX `\dfrac`), Z3 SMT, Lean 4.36.0, or deterministic Arabic IFEval rules.
2. **Contamination-Resistant:** Strict mathematical seed separation (`train < 800,000`, `public test v1.0: 900,000..949,999`, `quarterly rotating holdout v1.1: 950,000+`).
3. **Documented-Arabic-Only Policy:** Only models with officially documented Arabic (`ar`) support are ranked; labs may nominate checkpoints and review traces before publication.
4. **Measures Internal Arabic CoT Purity:** Tracks whether reasoning models actually think in Arabic (`reasoning_content` / `<think>`) or silently pivot to English (which causes Arabic orthography/Abjad and statutory drift).

---

## Current `v1.0` Headline Standings (`n = 1,097` Zero-Leakage Items)

| Rank | Model | Params | `ArabRLVR` (`160`) | `GSM8K-Ar` (`200`) | `ArMATH` (`200`, OOD) | `Arabic_EXAMS` (`537`, OOD) | **Macro Avg** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `humain-m3-research-preview` (API) | 428B MoE | `94.38%` | `94.50%` | `96.50%` | `64.06%*` | **`87.36%`** |
| **2 (#1 Open 7B–9B)** | **`ALLaM-7B-ArabRLVR-v2`** | **7B** | **`51.25%`** | **`60.00%`** | **`87.00%`** | **`54.93%`** | **`63.30%`** |
| 3 | `QCRI/Fanar-1-9B-Instruct` | 9B | `35.00%` | `74.50%` | `89.00%` | `54.19%` | **`63.17%`** |
| 4 | `Qwen/Qwen2.5-7B-Instruct` | 7B | `32.50%` | `72.50%` | `92.50%` | `51.02%` | **`62.13%`** |
| 5 | `silma-ai/SILMA-9B-Instruct-v1.0` | 9B | `17.50%` | `64.00%` | `90.50%` | `49.53%` | **`55.38%`** |
| 6 | `humain-ai/ALLaM-7B-Instruct` (Base) | 7B | `21.88%` | `55.50%` | `82.50%` | `54.56%` | **`53.61%`** |

*\*Open-weight models use exact next-token logprobs on `OALL/Arabic_EXAMS`; closed API `humain-m3-research-preview` uses greedy generative MCQ extraction (`temp=0`).*

---

## Project Navigation (For Parallel Workstreams)
- **[`ROADMAP.md`](ROADMAP.md)** — 14-day scope, P0/P1/P2 priorities, and explicit non-goals for **Track 1 (*Thinking in Arabic*)** + **Track 3 (*MizanBench v1.1 Pan-GCC*)**.
- **[`PROJECT_STATE.md`](PROJECT_STATE.md)** — Live single source of truth across all assets, repos, PRs, and rules.
- **[`docs/CHAT_STARTERS.md`](docs/CHAT_STARTERS.md)** — Copy-paste starter prompts for spinning up parallel chats safely.
- **[`paper/OUTLINE.md`](paper/OUTLINE.md)** — arXiv technical paper structure (`cs.CL` / `cs.AI`).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```
