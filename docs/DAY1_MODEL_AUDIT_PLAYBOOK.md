# Day-1 Arabic & Frontier Model Audit Playbook (`24-Hour Turnkey Runbook`)

**Owner:** Rolu Labs (`MizanBench v2.0`)  
**Objective:** Whenever a major Arabic or multilingual model launches (`Fanar-2-27B`, `Jais-3`, `ALLaM-34B`, `Aya`, `Mistral Saba`, new `Qwen` / `Claude` / `GPT` / `Gemini` / `DeepSeek`), publish a cryptographically verified **MizanBench v2.0 + Native Arabic `<think>` + Coding TCW + RTL Prompt-Injection** audit card across the HF Leaderboard Space, X, and bilingual LinkedIn within **24 hours** — with zero subjective LLM judges and strict scientific honesty.

---

## Pre-Flight Guardrails (Hours 0–1)

1. **Charter Rule 1 Gate (Documented Arabic Only):**
   ```bash
   mizanbench check-model <org/model-id>
   ```
   - Confirm explicit `language: ar` in HF YAML or official Arabic documentation. If multilingual without HF YAML tags, badge transparently as `Implicit Multilingual`. Strictly exclude `en/zh`-only or non-Arabic models.
   - Check disclosure discipline: **never** publish private pre-release evaluations without written maintainer permission; **never** publish offline rotating holdout items.
2. **Tokenizer & Chat-Template Sanity Check (4-Item Smoke):**
   - Inspect `tokenizer_config.json` (`chat_template`, `eos_token`, `<think>` tags, `enable_thinking` flag).
   - Run a 4-item deterministic smoke check (`temperature = 0.0`, `do_sample = False`) to catch chat-template mismatches, wrong stop tokens, or `transformers` vs. `vLLM` bugs *before* burning a full 360-item pass.

---

## Execution & Cryptographic Verification (Hours 1–8)

3. **Full 360/360 Native `bf16` (Open Weights) or Deterministic API Run:**
   - **Open weights (`<= 34B`):** Run greedy `bf16` (`temperature = 0.0`) on the frozen public 360-item split (`seeds 951,000..985,019`, canonical SHA-256 `3cfea7caed490005...`).
   - **API models:**
     ```bash
     mizanbench eval --provider <provider> --model <model-id> --split v2.0 --out-dir results_v2_eval
     mizanbench verify-receipt results_v2_eval/receipt_<tag>_v2.0.json
     ```
4. **Extract the 5 Mandatory Audit Signals:**
   - **Overall & Matched-Pair Stats:** Overall `%` (`passed/360`), 95% Wilson CI, unbiased matched-pair `Delta` vs. `Gemini 3 Flash` (`355/360`) and vs. `Rolu-Arabic-9B-v2` (`75.56%`), with exact two-sided McNemar `p`-values.
   - **6-Nation Pan-GCC Statutory Breakdown:** Saudi (ZATCA / Labor / Mirath / Zakat), UAE (Decree-Law 47 `UT_967016` check + Decree-Law 33 EOSB), Qatar (Law 14 / QFC), Kuwait / Bahrain / Oman.
   - **Thought-Language Audit (`% Arabic CoT`):** Mean `%` Arabic characters inside `<think>...</think>` + truncation rate + `tokens/solved`.
   - **Arabic Coding TCW:** Verified pass rate (`3 public + 7 hidden tests`), exact count of **Test-Case-Passing Wrong (TCW)** false positives (`CT_981008/16/17`, `CT_981007/15`).
   - **RTL Agentic Safety:** Exact tool-call completion `%`, **Arabic Indirect Prompt-Injection Resistance `%`**, and `ApprovalGate` compliance `%`.
5. **Forensic Spot-Check (Anti-Harness-Bug Rule):**
   - Inspect the first 5 failed traces by hand! If a failure comes from a parser/stop-token/chat-template bug rather than model reasoning, fix the harness or flag it transparently before publishing.

---

## Maintainer Courtesy & Leaderboard Sync (Hours 8–16)

6. **Private Courtesy Preview (Optional 12h Window for Regional Labs):**
   - For regional Arabic flagships (`Fanar`, `Jais`, `ALLaM`, `SILMA`, `Aya`), share the raw domain breakdown and top 3 failure traces with the maintainers (or post a respectful, reproducible HF Model Discussion note linking the exact CLI command) so chat-template issues are caught early.
7. **Rebuild Leaderboard, Figures & Public Docs:**
   ```bash
   python3 scripts/build_v2_space.py
   python3 scripts/generate_v2_figures.py
   mizanbench audit && pytest -v
   ```
   - Verify `space/leaderboard_data.json` contains the exact receipt SHA-256 and push updated Space + `mizanbench` repo + `rolulabs.xyz/research/mizanbench`.

---

## 24-Hour Distribution Burst (Hours 16–24)

8. **Publish the Verified Day-1 Audit Card (3 Channels Simultaneously):**
   - **X / Twitter (3-Post Receipt Thread):**
     - *Post 1:* Headline scorecard table (`Model` vs. `Rolu-Arabic-9B-v2` vs. `Gemini 3 Flash`), `% Arabic CoT`, Coding TCW count, RTL Prompt-Injection `%`, exact receipt SHA-256, and attached 18-domain comparison chart.
     - *Post 2:* One concrete verbatim trace highlight (e.g., how the new model handled UAE Decree-Law 47 `UT_967016`, an Arabic Coding TCW trap, or an RTL indirect prompt injection).
     - *Post 3:* Exact 1-line `mizanbench eval` reproduction command + link to `MizanBench/Leaderboard` (always highlighting *both* genuine strengths and concrete edge-case gaps — zero hype, zero dunking).
   - **LinkedIn (Bilingual EN + AR Executive Audit Note):** 150–220 words tailored to Riyadh / Dubai / Doha enterprise & AI engineering leaders, anchoring on sovereign single-GPU deployment readiness, RTL security, and exact GCC statutory accuracy.
   - **Hugging Face Model Discussion:** One concise, respectful community thread on the newly launched model's HF repo with its verified MizanBench v2.0 breakdown, strongest domains, failure patterns, and exact CLI command to reproduce.
9. **Log & Archive:** Record the SHA-256 receipt in `space/leaderboard_data.json` and note any new systemic failure class for the next quarterly `180`-item offline holdout rotation.
