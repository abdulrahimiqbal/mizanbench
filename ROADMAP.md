# MizanBench Roadmap — `v2.0` Shipped & `v2.1` Milestones

*Last Updated: December 26, 2026*

---

## Completed — `MizanBench v2.0` Release

- [x] **18-Domain Deterministic Suite (`mizanbench/`):** Added 7 new verifiable domains (`gcc_kuwait_bahrain_oman`, `arabic_dialect_z3_logic`, `arabic_competition_algebra`, `arabic_diacritics_morphology`, `arabic_coding_tcw`, `arabic_ifeval_v2`, `rtl_agentic_tool_use`) with exact zero-float `Fraction`, Z3 SMT, Lean 4.37, AST-screened isolated Python sandbox, and deterministic RTL state-machine verifiers (`360` public + `180` offline quarterly private holdout; `0` overlaps; `540/540` oracle self-consistency).
- [x] **Automated Governance & Cryptographic Receipts (`mizanbench/audit.py`, `mizanbench/stats.py`, `mizanbench/cli.py`):** Programmatic Charter Rule 1 validator (`mizanbench check-model`), 95% Wilson CIs, exact two-sided McNemar tests, Pearson Thought-Language correlations, and offline-verifiable SHA-256 receipts (`mizanbench verify-receipt`).
- [x] **Verified `v2.0` Frontier & Open-Weight Launch Audit:** Audited 12 Charter-Rule-1-verified models (`Claude Sonnet 5.6`, `GPT-5 Mini`, `DeepSeek-V4.1-Flash`, `Gemini 3 Flash`, `GLM-5.3-Flash`, `DeepSeek-V3.2`, `Qwen3.5-9B`, `Mistral-Small-3.2-24B`, `DeepSeek-R1-0528`, `Command-R7B`, plus `Qwen3-32B` & `Qwen3-14B` CoT diagnostics) with unbiased matched-pair deltas and verbatim trace inspection.
- [x] **Global Ecosystem & Online Presence:** Upgraded `space/` to v2.0 interactive UI, exported `dist/MizanBench-v2/` dataset bundle, built institutional GitHub Pages site (`docs/index.html`, `docs/methodology.md`, `docs/submission.md`), synced Hugging Face `LightEval` PR #1603 and Prime Intellect `verifiers` package to `v2.0`.
- [x] **arXiv Paper & Launch Kit:** Authored `paper/mizanbench_v2.tex`, 300-DPI figures (`paper/figures/fig1–fig3`), compiled `paper/mizanbench_v2.pdf`, and finalized founder-review `docs/LAUNCH_KIT.md`.

---

## Next (`v2.1` — Post-Launch Expansion)

1. **Full `360/360` Native `bf16` Regional Open-Weight Sweep:** Execute `mizanbench/eval/modal_v2_eval.py` across `tiiuae/Falcon-H1-Arabic-7B`, `MizanBench/ALLaM-7B-Think-AR`, `Rahimiqbal/ALLaM-7B-ArabRLVR-v2`, `QCRI/Fanar-1-9B-Instruct`, `inception42/Jais-2-8B-Chat`, `CohereLabs/c4ai-command-r7b-arabic-02-2025`, and `SILMA-9B`, plus complete `360/360` sweeps for partial frontier launch slices.
2. **arXiv (`cs.CL` / `cs.AI`) + Hugging Face Daily Papers Submission:** Upload `paper/mizanbench_v2.tex` + `paper/figures/*.pdf` to arXiv and link directly on `MizanBench/Leaderboard` and `MizanBench/MizanBench-v2`.
3. **GitHub Org & Custom Domain Binding:** Follow `docs/GITHUB_ORG_TRANSFER_CHECKLIST.md` to transfer to `github.com/MizanBench/mizanbench` and bind `mizanbench.org` / `mizanbench.ai` to GitHub Pages.
4. **Q2 2027 Private Holdout Rotation (`quarter=2`):** Run private lab audits on the strictly offline `>= 1,201,000` holdout band upon lab nomination.
