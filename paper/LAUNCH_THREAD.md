# MizanBench v1.1 & "Thinking in Arabic" — 4-Post Receipt Thread (X / HF Daily Papers)

## Post 1 — The Cross-Lingual CoT Hook + Fig 1 (`fig1_cot_audit.png`)
Even when prompted in Arabic on Saudi, UAE, and Qatar statutory law, modern reasoning LLMs think ~98% in English:

- HUMAIN M3 Research (428B): **1.8% Arabic CoT** on UAE/Qatar statutes (7.45% overall)
- Qwen3-8B (Thinking): **1.99% Arabic CoT** across 620 Arabic tasks — burning 1,617 avg tokens and hitting **50.5% truncation** at 2,048 tokens

Today we are releasing **MizanBench v1.1** (1,157 strictly zero-leakage Pan-GCC items, 100% deterministic verifiers, zero LLM-as-a-judge) + **ALLaM-7B-Think-AR** (100.0% Arabic `<think>` Online GRPO).

Paper (DOI / PDF): https://doi.org/10.5281/zenodo.25425557
Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
Code & Verifiers: https://github.com/abdulrahimiqbal/mizanbench

*(Attach `paper/figures/fig1_cot_audit.png`)*

---

## Post 2 — Pan-GCC Statutory Blind Spots + Fig 2 (`fig2_gcc_heatmap.png`)
We expanded MizanBench from 8 to **11 Pan-GCC domains** (220 procedural items, unseen seeds >= 900,000), adding exact zero-float verifiers for UAE Decree-Law 47 (9% Corporate Tax + 5% VAT), UAE Decree-Law 33 (Labor EOSB), and Qatar Law No. 14.

Every listed model passes our programmatic **Charter Rule 1** check (documented Arabic support only — zero non-Arabic checkpoints).

Key Pan-GCC findings (`bf16` greedy, `n = 1,157`):
- **TII Falcon-H1-7B-Instruct** leads all open 7B–9B models at **72.16% Macro** and **58.64% v1.1**, tying 428B M3 at **80% on UAE Corporate Tax/VAT** (yet dropping to 25% on Eastern Abjad & 45% on Saudi Labor).
- **QCRI Fanar-1-9B** leads the remaining regional 7B–9B baselines on UAE/Qatar (30%), while Base ALLaM-7B & SILMA-9B sit at **5%**.
- Even 428B **HUMAIN M3** drops to 80% on UAE Corporate Tax due to a systemic accounting add-back bug (adding non-deductible fines back onto `Revenue - OpEx`).

*(Attach `paper/figures/fig2_gcc_heatmap.png`)*

---

## Post 3 — The Controlled 1-to-1 `<think>` Bifurcation + Fig 3 (`fig3_ablation_bifurcation.png`)
What actually happens when you force a 7B Arabic model to think natively in Arabic vs. English on the *exact same* 1,762 prompts and identical visible answers?

Our controlled ablation on `ALLaM-7B` (`bf16`, exact two-sided McNemar tests) uncovers a sharp **orthography-vs-symbolic bifurcation**:
- **Script-grounded & sovereign Arabic tasks:** Native-Arabic `<think>` Online GRPO (`ALLaM-7B-Think-AR`, **100.0% AR CoT**) beats matched English-pivot `<think>` by **+40 pp on Eastern Abjad** (`50% vs 10%`, `p = 0.0215`), hits **75% (#1 open) on Saudi Labor/Mirath/Zakat** (`p = 0.0005` vs Base; `+30 pp` pure GRPO gain, `p = 0.0312`), and scores **95% on Arabic IFEval** (beating 428B M3's 70%).
- **Formal math/Z3:** English-pivot `<think>` leads at SFT (`45% vs 15%`, `p = 0.0005`), explaining why unregularized RL drifts to English — before Arabic GRPO recovers `+17.5 pp`.
- **Efficiency & zero OOD forgetting:** `ALLaM-7B-Think-AR` cuts tokens/solved by **38.7%** (`428.9 -> 262.9`), hits **0.2% truncation**, and preserves `OALL/Arabic_EXAMS` (`54.75%` vs `54.56%` Base).

*(Attach `paper/figures/fig3_ablation_bifurcation.png`)*

---

## Post 4 — Open Release, Preprint & Lab Nomination
Everything is open-source (Apache-2.0) and reproducible:
- Preprint PDF (Open-Access DOI): https://doi.org/10.5281/zenodo.25425557
- Live Pan-GCC `v1.1` Leaderboard & Thought-Language Trace Explorer: https://huggingface.co/spaces/MizanBench/Leaderboard
- `MizanBench/ArabRLVR-Test v1.1` (220 held-out items): https://huggingface.co/datasets/MizanBench/ArabRLVR-Test
- `MizanBench/ALLaM-7B-Think-AR` (`PreTrainedTokenizerFast`): https://huggingface.co/MizanBench/ALLaM-7B-Think-AR
- Upstream `huggingface/lighteval#1603` & deterministic verifiers: https://github.com/abdulrahimiqbal/mizanbench

Building an Arabic model at HUMAIN, TII, QCRI, MBZUAI, Inception, Cohere, or Qwen? Open a model nomination issue on GitHub — we run full `bf16` audits and share raw failure traces privately before publication.
