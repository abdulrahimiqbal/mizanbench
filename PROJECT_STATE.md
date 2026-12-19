# MizanBench — Live Project State (Single Source of Truth for New Chats)

*Last Updated: December 18, 2026*

Read this file first at the start of any new chat so you have full continuity without needing prior conversation history.

---

## 1. Live Public Assets

| Asset | URL | Status |
| :--- | :--- | :--- |
| **Canonical Leaderboard Space** | https://huggingface.co/spaces/MizanBench/Leaderboard | `RUNNING` (Static Space, 11 Arabic-supported models, Charter + Nomination tab) |
| **Held-Out Benchmark Dataset (`v1.0`)** | https://huggingface.co/datasets/MizanBench/ArabRLVR-Test | Live (`160` items, seeds `>= 900,000`, `0%` overlap with train) |
| **#1 Open 7B–9B Model (`v2`)** | https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v2 | Live (`63.30%` macro, `+9.69 pp` vs Base, `p=1.91e-7`, `PreTrainedTokenizerFast`) |
| **Official OALL Queue Submission** | https://huggingface.co/datasets/OALL/requests_v2/blob/main/Rahimiqbal/ALLaM-7B-ArabRLVR-v2_eval_request_False_bfloat16_Original.json | `PENDING` (`chat_template: true`, exact match to Base `ALLaM-7B`) |
| **Upstream `LightEval` PR** | https://github.com/huggingface/lighteval/pull/1603 | `OPEN`, `MERGEABLE`, `ruff` 0 errors |
| **Source Repo (`arab-rlvr` v1)** | https://github.com/abdulrahimiqbal/arab-rlvr | Live, CI green (`12/12` local pytest incl. Z3 + Lean 4.36.0) |
| **RTL Visual CUA Repo (`arab-cua`)** | https://github.com/abdulrahimiqbal/arab-cua | Live, CI green (`0% -> 80%` / `100%` unblocked on Saudi `dir="rtl"` portals) |
| **Prime Intellect `verifiers` Package** | https://github.com/abdulrahimiqbal/community-environments/tree/feat/add-arab-rlvr-environment/environments/arab_rlvr | Ready for `prime env push` |
| **Verified Training Dataset (`1K`)** | https://huggingface.co/datasets/Rahimiqbal/ArabRLVR-1K | Live (`1,180` verified episodes) |
| **Pure Zero-SFT GRPO Adapter** | https://huggingface.co/Rahimiqbal/ALLaM-7B-Zero-GRPO | Live (`88.0%` OOD `ArMATH`) |
| **Upstream Tooling PRs** | `cline/cline#16087` (`MERGEABLE`), `BerriAI/litellm#58325` (`CONFLICTING` — needs rebase if desired) | Open |

---

## 2. Verified Key Empirical Results (`v1.0`, `n = 1,097` Zero-Leakage Items)

- **`humain-m3-research-preview` (428B MoE, API):** `87.36%` macro (`94.38%` ArabRLVR, `94.50%` GSM8K, `96.50%` ArMATH, `64.06%*` EXAMS), `0/1,097` guardrail blocks, **`7.4%` mean Arabic chars inside internal `reasoning_content`** (`92.6%` English!).
- **`ALLaM-7B-ArabRLVR-v2` (Ours, 7B, 3-Way Soup `0.60 M3-Distill + 0.25 Mixed-RFT + 0.15 Pure-GRPO`):** **`63.30%` macro** (`51.25%` ArabRLVR, `60.00%` GSM8K, `87.00%` ArMATH OOD, `54.93%` EXAMS OOD, `+67` net solved, exact McNemar `p = 1.91e-7`, zero regression on any suite) — **#1 open 7B–9B**.
- **`QCRI/Fanar-1-9B-Instruct` (9B):** `63.17%` macro (`35.0%` ArabRLVR, `74.5%` GSM8K, `89.0%` ArMATH, `54.19%` EXAMS).
- **`Qwen/Qwen2.5-7B-Instruct` (7B):** `62.13%` macro (`32.5%` ArabRLVR, `72.5%` GSM8K, `92.5%` ArMATH, `51.02%` EXAMS).
- **`silma-ai/SILMA-9B-Instruct-v1.0` (9B):** `55.38%` macro (`17.5%` ArabRLVR, `64.0%` GSM8K, `90.5%` ArMATH, `49.53%` EXAMS).
- **`humain-ai/ALLaM-7B-Instruct-preview` (Base, 7B):** `53.61%` macro (`21.88%` ArabRLVR, `55.5%` GSM8K, `82.5%` ArMATH, `54.56%` EXAMS).

---

## 3. Open Lab Nomination & Pre-Publication Audit Protocol

- Model maintainers (HUMAIN, TII, QCRI, MBZUAI, Inception/G42, Cohere, Qwen, etc.) can nominate official Arabic checkpoints via GitHub Issue (`nominate-model.yml`) and optionally request private failure-trace review before public leaderboard updates.
- Every included model is programmatically checked against Charter Rule 1 (`mizanbench/eval/thought_audit.py`) before evaluation.

---

## 4. Non-Negotiable Engineering & Strategic Guardrails

1. **Charter Rule 1 (NEVER Violate):** Before evaluating ANY model on MizanBench, programmatically verify its official Hugging Face model card (`language: ar` or explicit README Arabic support). Never include EN-only models (e.g., `Falcon3-7B-Instruct`, `Falcon-H1R-7B`).
2. **GPU Execution (`bf16`):** Run 7B–9B training and evaluation in native `bf16` on cloud L40S/A100 GPUs (pass your profile via `MODAL_PROFILE=<profile>`). Keep external HF caches ephemeral (`/tmp/hf_cache`) so volume commits stay fast.
3. **Neutral Reporting:** Keep public READMEs, papers, and Spaces strictly focused on scientific methodology, deterministic verifiers, and reproducible metrics.
4. **Strict Secret Hygiene:** Never commit API keys, HF tokens, or `.env` files. Run secret grep before every `git push`.
5. **Fast Tokenizer Rule for OALL:** Always save `tokenizer_config.json` with `"tokenizer_class": "PreTrainedTokenizerFast"` (without `sp_model_kwargs`, `model_input_names: ["input_ids", "attention_mask"]`, verified bit-for-bit identical token IDs) when pushing models intended for OALL submission.
