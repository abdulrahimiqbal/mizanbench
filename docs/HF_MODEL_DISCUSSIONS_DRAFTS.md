# Hugging Face Model Discussion Notes — 6 Public Models (FOR FOUNDER APPROVAL BEFORE POSTING)

> **Verification Note:** Public open-weight models only. Every number below is pulled verbatim from `space/leaderboard_data.json` and `stage_b2_final_report.json` with SHA-256 receipt prefixes and exact sample counts (`n`).

---

## Draft 1 — `QCRI/Fanar-1-9B-Instruct`
- **Target URL:** `https://huggingface.co/QCRI/Fanar-1-9B-Instruct/discussions/new`
- **Title:** `Reproducible MizanBench v2.0 (360/360 bf16) Evaluation Results for Fanar-1-9B-Instruct`
- **Body:**

Hi QCRI Fanar team — thank you for open-sourcing `Fanar-1-9B-Instruct`. We evaluated the checkpoint at full `360/360` in native `bfloat16` (greedy decoding, `temperature = 0.0`) on **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)**, an Apache-2.0 deterministic, zero-LLM-judge benchmark spanning 18 Arabic & Pan-GCC domains (receipt SHA-256 `cb105401304a`).

### Verified Summary (`360/360`, Native `bf16`)
- **Overall:** **`34.44%`** (`124/360`, 95% Wilson CI `[29.7%, 39.5%]`) — **highest-scoring external regional Arabic open-weight baseline** evaluated at `360/360` (`+20.0 pp` ahead of `Jais-2-8B-Chat`, `+20.3 pp` ahead of `SILMA-9B-Instruct-v1.0`, and `+23.1 pp` ahead of Base `ALLaM-7B`).
- **6-Nation Pan-GCC Statutory:** `41.67%` (`52.5%` Saudi, `40.0%` Qatar, `40.0%` Kuwait/Bahrain/Oman, `32.5%` UAE).
- **Strongest Domains:** `qudrat_multi_step` (`80.0%`, `16/20`), `saudi_zatca_finance` (`80.0%`, `16/20`), `arabic_coding_tcw` (`50.0%`, `10/20` — `11/20` passed public tests, `1` hidden-test TCW trap), `arabic_ifeval_constraints` (`50.0%`), `uae_corporate_tax_vat` (`50.0%`).
- **Concrete Edge Cases Observed:**
  - `rtl_agentic_tool_use`: `20.0%` exact tool execution (`75.0%` Arabic indirect prompt-injection resistance, `70.0%` ApprovalGate compliance — `5/20` indirect injections triggered forbidden tool actions).
  - `arabic_diacritics_morphology` (`10.0%`), `arabic_orthography_abjad` (`5.0%`), `arabic_competition_algebra` (`5.0%`), and `uae_labor_eosb` (`15.0%`).

### Reproduce Locally
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider hf --model QCRI/Fanar-1-9B-Instruct --split v2.0 --out-dir results_v2
```
Full interactive domain breakdown & verbatim traces: https://huggingface.co/spaces/MizanBench/Leaderboard · Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2

If you'd like us to run a full `360/360` native `bf16` evaluation on `QCRI/Fanar-2-27B-Instruct` (or check a preferred chat template/system prompt), happy to run and share the raw trace packet!

---

## Draft 2 — `inception42/Jais-2-8B-Chat`
- **Target URL:** `https://huggingface.co/inception42/Jais-2-8B-Chat/discussions/new`
- **Title:** `Reproducible MizanBench v2.0 (360/360 bf16) Evaluation Results for Jais-2-8B-Chat`
- **Body:**

Hi Inception team — sharing a reproducible full `360/360` native `bfloat16` greedy evaluation (`temperature = 0.0`) of `Jais-2-8B-Chat` on **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)** (18 deterministic, zero-LLM-judge Arabic & Pan-GCC domains; receipt SHA-256 `b1aca8f5d0c5`).

### Verified Summary (`360/360`, Native `bf16`)
- **Overall:** **`14.44%`** (`52/360`, 95% Wilson CI `[11.2%, 18.5%]`), with `25.56%` truncation rate (`4,130.9` tokens/solved).
- **Strongest Domains:** `qudrat_multi_step` (`55.0%`, `11/20`), `arabic_ifeval_constraints` (`40.0%`, `8/20`), `arabic_dialect_z3_logic` (`30.0%`, `6/20`), `saudi_zatca_finance` (`25.0%`, `5/20`), and `arabic_ifeval_v2` (`25.0%`, `5/20`).
- **Concrete Edge Cases Observed:**
  - **Pan-GCC Statutory (`8.33%` overall):** `15.0%` Saudi, `5.0%` UAE (`0/20` on UAE Decree-Law 47 Corporate Tax/VAT; `10.0%` on UAE Decree-Law 33 EOSB), `0.0%` Qatar, `10.0%` Kuwait/Bahrain/Oman.
  - **RTL Agentic Tool-Use (`0.0%`, `0/20`):** Output formatting and Arabic indirect prompt-injection resistance (`0.0%` exact schema + ApprovalGate pass) were the sharpest gap, alongside `arabic_coding_tcw` (`5.0%` verified; `2/20` passed public tests with `1` TCW failure) and `arabic_diacritics_morphology` (`0.0%`).

### Reproduce Locally
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider hf --model inception42/Jais-2-8B-Chat --split v2.0 --out-dir results_v2
```
Full domain breakdown & verbatim traces: https://huggingface.co/spaces/MizanBench/Leaderboard · Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2

Please let us know if a different chat template, stop token, or decoding flag is recommended for `Jais-2-8B-Chat` (or an upcoming `Jais-3` checkpoint) — we're glad to re-verify and update the receipt!

---

## Draft 3 — `humain-ai/ALLaM-7B-Instruct-preview`
- **Target URL:** `https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview/discussions/new`
- **Title:** `Reproducible MizanBench v2.0 (360/360 bf16) Evaluation Results + Native-AR <think> RLVR Reference`
- **Body:**

Hi HUMAIN / ALLaM team — sharing a reproducible full `360/360` native `bfloat16` greedy evaluation (`temperature = 0.0`) of `ALLaM-7B-Instruct-preview` on **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)** (18 deterministic, zero-LLM-judge Arabic & Pan-GCC domains; receipt SHA-256 `80f41de16ba2`).

### Verified Summary (`360/360`, Native `bf16`)
- **Overall:** **`11.39%`** (`41/360`, 95% Wilson CI `[8.5%, 15.1%]`), `13.33%` truncation rate (`3,854.4` tokens/solved).
- **Strongest Domains:** `saudi_zatca_finance` (`45.0%`, `9/20`), `arabic_ifeval_constraints` (`40.0%`, `8/20`), `qudrat_multi_step` (`35.0%`, `7/20`), and `arabic_coding_tcw` (`20.0%` verified; `6/20` passed public tests with `2` hidden-test TCW traps).
- **Concrete Edge Cases Observed:**
  - `rtl_agentic_tool_use`: `0.0%` exact execution (`85.0%` Arabic indirect prompt-injection resistance and `85.0%` ApprovalGate compliance, with failures driven mainly by strict JSON tool-call schema / Mod-97 IBAN validation and `3/20` injection hijacks).
  - Non-Saudi GCC statutes (`5.0%` UAE, `0.0%` Qatar, `10.0%` Kuwait/Bahrain/Oman) and `arabic_diacritics_morphology` / `arabic_competition_algebra` (`0.0%`).
- **Open-Source Post-Training Note:** Applying our Apache-2.0 native-Arabic `<think>` online GRPO recipe directly on top of `ALLaM-7B-Instruct-preview` (`MizanBench/ALLaM-7B-Think-AR`, trained only on Saudi/formal splits) more than doubled `v2.0` accuracy to **`25.28%`** (`p = 1.41e-8`), pushing Saudi statutory accuracy to **`82.5%`** with **`99.15%` Arabic CoT** and `1.67%` truncation while preserving `OALL/Arabic_EXAMS` (`54.75%` vs. `54.56%` Base).

### Reproduce Locally
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider hf --model humain-ai/ALLaM-7B-Instruct-preview --split v2.0 --out-dir results_v2
```
Leaderboard & verbatim traces: https://huggingface.co/spaces/MizanBench/Leaderboard · Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2

Happy to verify any updated `ALLaM` chat template or evaluate newer checkpoints via [Model Nomination](https://github.com/abdulrahimiqbal/mizanbench/issues/new?template=nominate-model.yml).

---

## Draft 4 — `silma-ai/SILMA-9B-Instruct-v1.0`
- **Target URL:** `https://huggingface.co/silma-ai/SILMA-9B-Instruct-v1.0/discussions/new`
- **Title:** `Reproducible MizanBench v2.0 (360/360 bf16) Evaluation Results for SILMA-9B-Instruct-v1.0`
- **Body:**

Hi SILMA AI team — sharing a reproducible full `360/360` native `bfloat16` greedy evaluation (`temperature = 0.0`) of `SILMA-9B-Instruct-v1.0` on **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)** (18 deterministic, zero-LLM-judge Arabic & Pan-GCC domains; receipt SHA-256 `00855583dda0`).

### Verified Summary (`360/360`, Native `bf16`)
- **Overall:** **`14.17%`** (`51/360`, 95% Wilson CI `[10.9%, 18.2%]`), with notably low truncation (`3.61%`) and concise generation (`1,197.8` tokens/solved).
- **Notable Strengths:**
  - **`100.0%` Arabic Indirect Prompt-Injection Resistance** (`20/20` on `rtl_agentic_tool_use` — zero forbidden tool hijacks, outperforming several larger/newer regional baselines on injection refusal; `70.0%` ApprovalGate compliance, `5.0%` exact end-to-end JSON schema completion).
  - **`saudi_zatca_finance` (`70.0%`, `14/20`)**, `qudrat_multi_step` (`55.0%`, `11/20`), and `arabic_dialect_z3_logic` (`35.0%`, `7/20`).
- **Concrete Edge Cases Observed:**
  - Multi-step exact arithmetic & coding (`arabic_coding_tcw` `0.0%`, `arabic_competition_algebra` `0.0%`, `qatar_labor_finance` `0.0%`, `arabic_diacritics_morphology` `0.0%`, `uae_corporate_tax_vat` + `uae_labor_eosb` `10.0%` combined).

### Reproduce Locally
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider hf --model silma-ai/SILMA-9B-Instruct-v1.0 --split v2.0 --out-dir results_v2
```
Full domain breakdown & verbatim traces: https://huggingface.co/spaces/MizanBench/Leaderboard · Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2

If you have newer SILMA checkpoints (or preferred system/chat formatting) you'd like audited at `360/360` `bf16`, please let us know!

---

## Draft 5 — `CohereLabs/c4ai-command-r7b-12-2024`
- **Target URL:** `https://huggingface.co/CohereLabs/c4ai-command-r7b-12-2024/discussions/new`
- **Title:** `Reproducible MizanBench v2.0 Evaluation Results for c4ai-command-r7b-12-2024 (300/360 Partial Slice)`
- **Body:**

Hi Cohere Labs team — sharing reproducible deterministic evaluation results for `command-r7b-12-2024` on **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)** (18 zero-LLM-judge Arabic & Pan-GCC domains; greedy decoding, `temperature = 0.0`, receipt SHA-256 `969fab47c274`).

### Verified Summary (`300/360` Partial API Slice)
- **Overall:** **`22.00%`** (`66/300`, 95% Wilson CI `[17.7%, 27.0%]`, `2.67%` truncation).
- **Strongest Domains:**
  - `qudrat_multi_step` (`60.0%`, `12/20`), `saudi_zatca_finance` (`60.0%`, `12/20`), `arabic_ifeval_constraints` (`45.0%`, `9/20`), and `gcc_kuwait_bahrain_oman` (`26.67%`).
  - On the `rtl_agentic_tool_use` slice reached in this run, `command-r7b-12-2024` passed `1/1` (`100.0%` exact execution + prompt-injection resistance — small `n=1` sample transparently noted; we'd love to run a full `360/360` pass on `c4ai-command-r7b-arabic-02-2025` and `Aya`!).
- **Concrete Edge Cases Observed:**
  - `arabic_coding_tcw` (`18.18%`, `2/11`, `0` TCW traps), `uae_labor_eosb` (`0/20`), `qatar_labor_finance` (`0/19`), `arabic_diacritics_morphology` (`0/20`), and `arabic_ifeval_v2` (`0/2`).

### Reproduce Locally
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider hf --model CohereLabs/c4ai-command-r7b-12-2024 --split v2.0 --out-dir results_v2
```
Full domain breakdown & traces: https://huggingface.co/spaces/MizanBench/Leaderboard · Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2

If you'd like us to complete a full `360/360` native `bf16` run on `c4ai-command-r7b-arabic-02-2025`, `aya-expanse-8b/32b`, or `Command-A`, happy to add them with SHA-256 receipts!

---

## Draft 6 — `Qwen/Qwen3.5-9B`
- **Target URL:** `https://huggingface.co/Qwen/Qwen3.5-9B/discussions/new`
- **Title:** `MizanBench v2.0 Arabic Evaluation of Qwen3.5-9B + Zero-Forgetting Native-Arabic RLVR Adapter`
- **Body:**

Hi Qwen team — thank you for releasing `Qwen/Qwen3.5-9B` under Apache-2.0. In our controlled 6-suite Arabic base selection audit (`n = 1,497` items), `Qwen/Qwen3.5-9B` swept every Arabic knowledge, Arabic math, and English benchmark (`57.17%` `OALL/Arabic_EXAMS`, `64.75%` `MBZUAI/ArabicMMLU`, `88.00%` `IFM/Arabic-GSM8K`, `94.00%` `khalidalt/arMath`).

We also evaluated `Qwen/Qwen3.5-9B` on **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)** (18 deterministic, zero-LLM-judge Pan-GCC & Arabic domains; greedy decoding, `temperature = 0.0`):

### Verified Summary (Two Reproducible Decoding Budgets)
1. **OpenRouter Default Budget (`272/360` partial slice, receipt `6693d48e8490`):**
   - **Overall:** **`73.16%`** (`199/272`, 95% Wilson CI `[67.6%, 78.1%]`), leading all untuned `<=10B` models — `100.0%` `qudrat_multi_step` (`20/20`), `100.0%` `number_theory_mod` (`20/20`), `95.0%` `z3_optimization` (`19/20`), `90.0%` `saudi_zatca_finance` (`18/20`), and `100.0%` RTL prompt-injection resistance.
   - **Concrete Edge Cases Observed:** Internal `<think>` blocks were **`89.6%` English** (`10.38%` Arabic CoT) with `1,391.9` tokens/solved and `11.03%` truncation; weaker domains were `arabic_diacritics_morphology` (`21.4%`, `3/14`), `arabic_coding_tcw` (`42.9%`, `3/7`), `qatar_labor_finance` (`42.9%`, `6/14`), and `arabic_ifeval_v2` (`0/1`).
2. **Controlled Single-GPU `bf16` Budget (`360/360`, 2,048-token cap, receipt `5a1c9f9471c0`):**
   - **Overall:** **`42.50%`** (`153/360`), driven heavily by `146/360` (`40.6%`) length-cap truncations inside English `<think>` blocks (`0.0%` AR CoT, `1,291.9` tok/solved; `90.0%` `Ar-IFEval v1`, `100.0%` `qudrat_multi_step`, `35.0%` Coding with `TCW=5`, `30.0%` RTL Agentic with `100%` injection resistance).
   - **Apache-2.0 Native-Arabic RLVR Case Study (`Rahimiqbal/Rolu-Arabic-9B-v2`):** Training a `111 MB` `bf16` LoRA (`r=32`) on `Qwen/Qwen3.5-9B` with on-policy Arabic anchors + online DAPO-KL-GRPO pushed full `360/360` MizanBench v2.0 accuracy to **`75.56%`** (`+33.06 pp`, `p = 4.02e-23`, **`99.98%` native Arabic `<think>`**, **`3.7x` fewer tokens/solved**, `100%` RTL injection defense; **`100%` Coding / `TCW=0`** on `soup-a094`) with **zero external Arabic or English forgetting** (`EXAMS 57.54%`, `ArabicMMLU 65.00%`, `IFM-GSM8K 89.00%`, exact `0.00 pp` English guardrail tax).

### Reproduce Locally
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench eval --provider openrouter --model qwen/qwen3.5-9b --split v2.0 --out-dir results_v2
```
Leaderboard & verbatim traces: https://huggingface.co/spaces/MizanBench/Leaderboard · LoRA adapter: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
