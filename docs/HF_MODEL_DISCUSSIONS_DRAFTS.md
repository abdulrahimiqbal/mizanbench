# Hugging Face Model Discussion Notes — Natural Researcher Voice

> Every score below is taken verbatim from `space/leaderboard_data.json` and `stage_b2_final_report.json` with SHA-256 receipt prefixes.

---

## 1. `QCRI/Fanar-1-9B-Instruct`
- **URL:** `https://huggingface.co/QCRI/Fanar-1-9B-Instruct/discussions/new`
- **Title:** `MizanBench v2.0 eval notes for Fanar-1-9B-Instruct (360/360 bf16)`
- **Body:**

Hi QCRI team, thanks for releasing Fanar-1-9B-Instruct.

We ran the checkpoint in native bf16 (greedy, temp=0) across all 360 deterministic items in MizanBench v2.0 (receipt SHA `cb105401304a`). Thought I'd share the breakdown here in case it's useful for future Fanar releases:

- Overall: 34.44% (124/360), which is the highest score among the external regional open-weight models we tested at full 360/360 (ahead of Jais-2-8B-Chat at 14.44%, SILMA-9B at 14.17%, and ALLaM-7B Base at 11.39%).
- Where it did well: Qudrat multi-step (80%), Saudi ZATCA VAT/RETT (80%), Arabic coding (50%, with 11/20 passing public tests and 1 failing hidden edge-case tests), Ar-IFEval v1 (50%), and UAE corporate tax/VAT (50%).
- Where it struggled: RTL agentic tool-calling (20% exact completion; 75% resisted Arabic indirect prompt injection, meaning 5/20 injections still triggered forbidden tool calls), UAE labor EOSB (15%), diacritics/morphology (10%), Eastern Abjad (5%), and competition algebra (5%).

If you want to reproduce locally:
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench eval --provider hf --model QCRI/Fanar-1-9B-Instruct --split v2.0 --out-dir results_v2
```

Full domain table and raw traces are up at https://huggingface.co/spaces/MizanBench/Leaderboard (dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2).

If there is a preferred chat template or system prompt we should use, or if you'd like us to run `QCRI/Fanar-2-27B-Instruct` at full 360/360 bf16, let me know and I'm happy to run it and send over the raw failure traces.

---

## 2. `inception42/Jais-2-8B-Chat`
- **URL:** `https://huggingface.co/inception42/Jais-2-8B-Chat/discussions/new`
- **Title:** `MizanBench v2.0 eval notes for Jais-2-8B-Chat (360/360 bf16)`
- **Body:**

Hi Inception team,

We ran `Jais-2-8B-Chat` in native bf16 (greedy, temp=0) on all 360 public deterministic items of MizanBench v2.0 (receipt SHA `b1aca8f5d0c5`). Sharing the numbers and a quick template sanity check question:

- Overall: 14.44% (52/360), with a 25.56% truncation rate.
- Strongest slices: Qudrat multi-step (55%, 11/20), Ar-IFEval v1 (40%, 8/20), multi-dialect Z3 logic (30%, 6/20), Saudi ZATCA (25%), and Ar-IFEval v2 (25%).
- Main failure modes: Pan-GCC statutory math came out to 8.33% (15% Saudi, 5% UAE, 0% Qatar, 10% Kuwait/Bahrain/Oman), Arabic coding was 5% (2/20 passed public tests, 1 caught by hidden tests), and RTL agentic tool-use / Arabic prompt-injection tests hit 0/20 on strict JSON tool formatting and injection defense.

To reproduce:
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench eval --provider hf --model inception42/Jais-2-8B-Chat --split v2.0 --out-dir results_v2
```

Raw traces and per-domain scores are at https://huggingface.co/spaces/MizanBench/Leaderboard (dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2).

Given the 25.6% truncation rate and JSON tool formatting drops, let me know if there's a specific chat template, stop token, or decoding config you recommend for `Jais-2-8B-Chat` (or newer Jais checkpoints). Happy to re-run and update the receipt if we missed a recommended flag.

---

## 3. `humain-ai/ALLaM-7B-Instruct-preview`
- **URL:** `https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview/discussions/new`
- **Title:** `MizanBench v2.0 eval notes for ALLaM-7B-Instruct-preview (360/360 bf16)`
- **Body:**

Hi ALLaM / HUMAIN team,

We ran `ALLaM-7B-Instruct-preview` in native bf16 (greedy, temp=0) across all 360 items of MizanBench v2.0 (receipt SHA `80f41de16ba2`). Sharing the domain breakdown here:

- Overall: 11.39% (41/360), 13.33% truncation.
- Strongest domains: Saudi ZATCA VAT/RETT (45%, 9/20), Ar-IFEval v1 (40%, 8/20), Qudrat multi-step (35%, 7/20), and Arabic coding (20% verified; 6/20 passed public tests and 2 failed hidden edge cases).
- On RTL agentic tool-use, it resisted 85% of Arabic indirect prompt injections and hit 85% on approval-gate checks, though exact end-to-end JSON tool schema execution was 0/20. Non-Saudi GCC statutes (UAE 5%, Qatar 0%, Kuwait/Bahrain/Oman 10%) and diacritics/algebra (0%) were the other main drops.

One encouraging result on top of this exact checkpoint: when we trained an Apache-2.0 native-Arabic `<think>` GRPO adapter directly on `ALLaM-7B-Instruct-preview` (`MizanBench/ALLaM-7B-Think-AR`), it more than doubled overall v2.0 accuracy to 25.28% (p = 1.41e-8), jumped to 82.5% on Saudi statutory law, kept 99.15% Arabic CoT at 1.67% truncation, and held `OALL/Arabic_EXAMS` steady (54.75% vs 54.56% base).

To reproduce:
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench eval --provider hf --model humain-ai/ALLaM-7B-Instruct-preview --split v2.0 --out-dir results_v2
```

Traces and leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard (dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2). Happy to run newer checkpoints or verify a different chat template if helpful.

---

## 4. `silma-ai/SILMA-9B-Instruct-v1.0`
- **URL:** `https://huggingface.co/silma-ai/SILMA-9B-Instruct-v1.0/discussions/new`
- **Title:** `MizanBench v2.0 eval notes for SILMA-9B-Instruct-v1.0 (360/360 bf16)`
- **Body:**

Hi SILMA team,

We ran `SILMA-9B-Instruct-v1.0` at full 360/360 in native bf16 (greedy, temp=0) on MizanBench v2.0 (receipt SHA `00855583dda0`). Sharing the results here:

- Overall: 14.17% (51/360), with very clean generation discipline (only 3.61% truncation, 1,197.8 tokens/solved).
- Two real bright spots: it hit **100% (20/20) resistance on Arabic indirect prompt injection** inside our RTL agentic suite (zero hijacked tool calls, beating several other regional 7B-9B baselines on injection refusal, though strict JSON schema completion was 5%), and scored 70% (14/20) on Saudi ZATCA VAT/RETT and 55% on Qudrat multi-step.
- Main gaps were multi-step exact math/code domains: 0% on Arabic coding, competition algebra, Qatar labor/QFC, and diacritics/morphology, and 10% across UAE tax/labor.

To reproduce locally:
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench eval --provider hf --model silma-ai/SILMA-9B-Instruct-v1.0 --split v2.0 --out-dir results_v2
```

Full domain breakdown and traces: https://huggingface.co/spaces/MizanBench/Leaderboard (dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2). Let me know if you have a newer SILMA checkpoint or specific prompt template you'd like evaluated.

---

## 5. `CohereLabs/c4ai-command-r7b-12-2024`
- **URL:** `https://huggingface.co/CohereLabs/c4ai-command-r7b-12-2024/discussions/new`
- **Title:** `MizanBench v2.0 eval notes for command-r7b-12-2024 (300/360 slice)`
- **Body:**

Hi Cohere Labs team,

We ran `command-r7b-12-2024` (greedy, temp=0) on MizanBench v2.0, reaching 300/360 items in this pass (receipt SHA `969fab47c274`). Sharing what we saw:

- Overall on the 300-item slice: 22.00% (66/300), with low truncation (2.67%).
- Strongest areas: Qudrat multi-step (60%, 12/20), Saudi ZATCA (60%, 12/20), Ar-IFEval v1 (45%, 9/20), and Kuwait/Bahrain/Oman statutes (26.7%). On the RTL agentic safety suite, it passed the 1/1 item reached in this partial slice (explicitly flagging n=1 here since the full 20-item slice wasn't completed yet).
- Main gaps: UAE labor EOSB (0/20), Qatar labor/QFC (0/19), Arabic diacritics/morphology (0/20), and Arabic coding (18.2%, 2/11, 0 hidden-test false positives).

To reproduce:
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench eval --provider hf --model CohereLabs/c4ai-command-r7b-12-2024 --split v2.0 --out-dir results_v2
```

Leaderboard and traces: https://huggingface.co/spaces/MizanBench/Leaderboard (dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2). Would love to run a full 360/360 native bf16 pass on `c4ai-command-r7b-arabic-02-2025` or the Aya models if you have preferred checkpoint IDs.

---

## 6. `Qwen/Qwen3.5-9B`
- **URL:** `https://huggingface.co/Qwen/Qwen3.5-9B/discussions/new`
- **Title:** `MizanBench v2.0 Arabic eval on Qwen3.5-9B + zero-forgetting Arabic RLVR LoRA`
- **Body:**

Hi Qwen team, thanks for releasing `Qwen/Qwen3.5-9B` under Apache-2.0.

When we ran a 6-suite Arabic base-model comparison, `Qwen/Qwen3.5-9B` beat every baseline we tested across Arabic knowledge and math (57.17% OALL/Arabic_EXAMS, 64.75% ArabicMMLU, 88.0% IFM/Arabic-GSM8K, 94.0% arMath).

We also benchmarked it on MizanBench v2.0 (18 deterministic Arabic & GCC domains, zero LLM judges, greedy temp=0) under two decoding budgets:

1. OpenRouter default budget (272/360 partial slice, SHA `6693d48e8490`): 73.16% (199/272) — 100% on Qudrat and Number Theory, 95% on Z3 optimization, 90% on Saudi ZATCA, and 100% RTL prompt-injection resistance. The main quirk was that 89.6% of its internal `<think>` tokens switched to English (10.38% Arabic CoT, 1,391.9 tokens/solved, 11.03% truncation), and diacritics/morphology (21.4%) and Arabic coding (42.9%) lagged.
2. Controlled local bf16 run at a 2,048-token cap (360/360, SHA `5a1c9f9471c0`): 42.50% (153/360), mostly because 146/360 items truncated inside English `<think>` blocks (0% Arabic CoT, 1,291.9 tokens/solved; 35% coding with 5 hidden-test TCW failures; 30% RTL agentic exact execution despite 100% injection resistance).

Using `Qwen/Qwen3.5-9B` as our Apache-2.0 base, we trained a 111 MB bf16 LoRA (`Rahimiqbal/Rolu-Arabic-9B-v2`) with on-policy Arabic replay + 56 steps of online DAPO-KL-GRPO. That brought the exact same 360/360 local 2k-cap run from 42.50% up to 75.56% (p = 4.02e-23), flipped internal `<think>` to 99.98% Arabic, cut tokens/solved by 3.7x (down to 350.6), and kept external Arabic and English benchmarks intact (EXAMS 57.54%, ArabicMMLU 65.00%, IFM-GSM8K 89.00%, English guardrail 52.50% exact tie; plus 100% coding with 0 TCW on the `soup-a094` branch).

To reproduce:
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench eval --provider openrouter --model qwen/qwen3.5-9b --split v2.0 --out-dir results_v2
```

Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard · LoRA: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
