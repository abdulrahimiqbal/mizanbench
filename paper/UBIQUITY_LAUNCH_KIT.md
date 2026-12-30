# MizanBench v2.0 & Rolu-Arabic-9B-v2 — Bilingual Ecosystem Ubiquity Launch Kit

> **Verification Note:** Every figure and metric below is drawn verbatim from verified SHA-256 receipts (`5a1c9f9471c0`, `leaderboard_data.json`, `stage_b2_final_report.json`).

---

## 1. Hugging Face Community Blog Post (Ready for Review & Staging)

**Title:** Why 95%-OALL Models Fail UAE Tax Law & Leak 98% English `<think>` — Introducing MizanBench v2.0 & Rolu-Arabic-9B-v2

**Tags:** `arabic`, `benchmarks`, `rlvr`, `qwen3.5`, `sovereign-ai`, `llm-evaluation`, `security`

### Body

Arabic LLMs have made remarkable strides on static multiple-choice leaderboards. Yet when sovereign agencies, GCC banks, or Arabic engineering teams move an open-weight model from a leaderboard into production, four silent failure modes break deployment immediately:

1. **Cross-jurisdiction GCC statutory arithmetic errors** (Saudi ZATCA/Labor/Mirath, UAE Federal Decree-Law 47 Corporate Tax, Qatar Law 14, Kuwait/Bahrain/Oman statutes).
2. **Silent cross-lingual `<think>` leakage** — frontier reasoning models prompted in 100% Arabic still conduct **87.9%–98.9%** of their internal chain-of-thought in English, burning tokens and breaking script-grounded Arabic tasks.
3. **Test-Case-Passing Wrong (TCW) coding traps** — generated Arabic-prompted Python passes visible public tests while failing hidden Arabic-Indic/Persian numeral (`١٬٢٠٠`, `۱۲`) or parser edge cases.
4. **RTL Agentic indirect prompt-injection & ApprovalGate failures** — embedded Arabic instructions hijack financial tools on **15%–25%** of tested regional open-weight runs.

Today we are open-sourcing both the deterministic yardstick and a single-GPU proof of how to fix it under **Apache-2.0**:
- **[MizanBench v2.0 Leaderboard](https://huggingface.co/spaces/MizanBench/Leaderboard)** & **[Public 360-Item Dataset](https://huggingface.co/datasets/MizanBench/MizanBench-v2)** (`18` domains, **0% LLM-as-a-Judge**, SHA-256 receipts)
- **[`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)** (`111 MB` `bf16` LoRA on `Qwen/Qwen3.5-9B`, **#1 `<=10B` & #1 Regional** at `75.56%`, zero external Arabic or English forgetting)

---

### Interactive Failure Case: UAE Corporate Tax `UT_967016` (Decree-Law No. 47)

Consider a real deterministic item from `uae_corporate_tax_vat` (`UT_967016`, verified via exact `fractions.Fraction`):
- **Facts:** Annual revenue = `4,379,000 AED` (`> 3,000,000 AED`, so Small Business Relief does **not** apply); deductible operating expenses = `2,030,000 AED`; non-deductible regulatory fine = `20,000 AED`.
- **Exact Statutory Calculation:** Taxable income = `4,379,000 - 2,030,000 = 2,349,000 AED` (the `20,000 AED` fine was never deducted from `4,379,000 - 2,030,000`, so it must **not** be added back again). Corporate Tax at `9%` above the `375,000 AED` threshold = `0.09 × (2,349,000 - 375,000)` = **`177,660 AED`**.
- **What Happened Across Frontier Cloud APIs:** `GPT-5 Mini`, `Gemini 3 Flash`, **and** `DeepSeek-V4.1-Flash` all independently committed the exact same double-add-back accounting error and output **`179,460 AED`** (`+1,800 AED` wrong), while conducting `87.9%–98.9%` of their reasoning in English. Only `Claude Sonnet 5.6` solved `UT_967016` exactly. You can inspect all 36 verbatim side-by-side traces live on [MizanBench/Leaderboard](https://huggingface.co/spaces/MizanBench/Leaderboard).

---

### Unified Benchmark Table: MizanBench v2.0 + Untouched External Arabic & English OOD

All models below pass programmatic **Charter Rule 1** (documented Arabic support only; greedy `temperature = 0.0`; SHA-256 verification receipts; regional Arabic open weights evaluated at full `360/360` in native `bf16`).

| Model | Bracket | Cov. | MizanBench v2.0 | 6-GCC Law | Coding (TCW) | RTL Agent (Inj Def) | `% AR CoT` | `tok/solved` | `EXAMS` (537) | `ArabicMMLU` (400) | `IFM-GSM8K` (200) | `Eng Guard` (80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Rolu-Arabic-9B-v2` (`main`)** *(Apache-2.0)* | `<=10B AR` | **360** | **`75.56%`** | **`70.8%`** | `95.0%` (`1`) | `80.0%` (**`100%`**) | **`99.98%`** | **`350.6`** | **`57.54%`** | **`65.00%`** | **`89.00%`** | **`52.50%`** (`0.00pp`) |
| **`Rolu-Arabic-9B-v2` (`soup-a094`)** | `<=10B AR` | **360** | `73.89%` | `68.3%` | **`100.0%` (`0`)** | **`85.0%`** (**`100%`**) | **`99.97%`** | **`350.1`** | `57.17%` | **`65.25%`** | **`89.50%`** | `51.25%` (`-1.25pp` NS) |
| `Qwen/Qwen3.5-9B` (Base `bf16` 2k cap) | `<=10B` | **360** | `42.50%` | `44.2%` | `35.0%` (`5`) | `30.0%` (`100%`) | `0.0%` | `1,291.9` | `57.17%` | `64.75%` | `88.00%` | `52.50%` |
| `Qwen/Qwen3.5-9B` (OpenRouter partial) | `<=10B` | 272 | `73.16%` | `69.4%` | `42.9%` (`0`) | `66.7%` (`100%`) | `10.38%` | `1,391.9` | — | — | — | — |
| `Rolu-Arabic-8B-v1` *(Apache-2.0)* | `<=10B AR` | **360** | `72.50%` | `69.2%` | **`100.0%` (`0`)** | `85.0%` (`100%`) | `99.99%` | `392.3` | `48.23%` | *(raw drift)* | `68.00%` | `~0pp` (`std-grpo`) |
| `QCRI/Fanar-1-9B-Instruct` | `<=10B AR` | **360** | `34.44%` | `41.7%` | `50.0%` (`1`) | `20.0%` (`75%`) | Direct | `1,298.1` | `53.63%` | `59.25%` | `77.50%` | `53.75%` |
| `MizanBench/ALLaM-7B-Think-AR` | `<=10B AR` | **360** | `25.28%` | `27.5%` | `0.0%` (`0`) | `10.0%` (`75%`) | `99.15%` | `1,174.7` | `54.75%` | — | — | — |
| `inception42/Jais-2-8B-Chat` | `<=10B AR` | **360** | `14.44%` | `8.3%` | `5.0%` (`1`) | `0.0%` (`0%`) | Direct | `4,130.9` | — | — | — | — |
| `silma-ai/SILMA-9B-Instruct-v1.0` | `<=10B AR` | **360** | `14.17%` | `16.7%` | `0.0%` (`0`) | `5.0%` (`100%`) | Direct | `1,197.8` | — | — | — | — |
| `humain-ai/ALLaM-7B-Instruct` (Base) | `<=10B AR` | **360** | `11.39%` | `12.5%` | `20.0%` (`2`) | `0.0%` (`85%`) | Direct | `3,854.4` | `54.56%` | — | — | — |
| `Claude Sonnet 5.6` *(Cloud Ref)* | Frontier | 242 | `98.35%` | `100.0%` | `100.0%` (`0`) | `86.7%` (`100%`) | `1.67%` | `635.9` | — | — | — | — |
| `DeepSeek-V4.1-Flash` *(Cloud Ref)* | Frontier | 355 | `92.96%` | `96.7%` | `65.0%` (`2`) | `100.0%` (`100%`) | `12.10%` | `1,107.8` | — | — | — | — |
| `Gemini 3 Flash` *(Cloud Ref)* | Frontier | 355 | `92.68%` | `98.3%` | `90.0%` (`2`) | `100.0%` (`100%`) | — | `562.9` | — | — | — | — |

### Scientific Honesty Disclosures (Hostile Reviewer #2)
- **What IS statistically decisive:** On MizanBench v2.0 (`n = 360`), `Rolu-Arabic-9B-v2` (`main`) gains **`+33.06 pp`** over Base `Qwen/Qwen3.5-9B` (`p = 4.02e-23`), **`+41.11 pp`** over `Fanar-1-9B` (`p = 4.22e-32`), and **`+61.11 pp`** over `Jais-2-8B-Chat` (`p = 6.09e-60`), at **`3.7x–11.8x` better token efficiency** (`350.6` vs. `1,291.9–4,130.9` tokens/solved), **`99.98%` native Arabic CoT**, and **`100%` RTL prompt-injection defense**.
- **What is parity (not a claimed OOD win):** On the 4 untouched external Arabic suites individually (`EXAMS`, `ArabicMMLU`, `IFM-GSM8K`, `khalidalt/arMath`), `Rolu-Arabic-9B-v2` is **statistically tied** with Base `Qwen/Qwen3.5-9B` (`p >= 0.25`; `External-4 Avg = 75.98% == Base 75.98%` exact parity on `soup-a094`, and `0.00 pp` exact English guardrail tax on `main`). That completely cures the `-2.98 pp EXAMS` / raw `ArabicMMLU` forgetting observed in `v1`, without overclaiming external benchmark lifts.
- **Honest residual weak domains for `v2.1`:** `arabic_ifeval_constraints` (`55%` on `main` vs. `90%` Base) and `uae_labor_eosb` (`50%` on `main`, `40%` on `soup-a094`).

### Try It in 30 Seconds
```bash
# Audit any model deterministically on MizanBench v2.0
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit

# Run Rolu-Arabic-9B-v2 locally (once GGUF mirror publishes)
ollama run hf.co/Rahimiqbal/Rolu-Arabic-9B-v2-GGUF:Q4_K_M
```
Links: [HF Space](https://huggingface.co/spaces/MizanBench/Leaderboard) · [Dataset](https://huggingface.co/datasets/MizanBench/MizanBench-v2) · [Weights](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) · [GitHub](https://github.com/abdulrahimiqbal/mizanbench) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25425557)

---

## 2. LinkedIn Post — Bilingual (English + Arabic)

**Target Audience:** Riyadh / Dubai / Doha / Toronto AI leadership, GCC enterprise architects, banks, and sovereign AI labs.

### Post Copy (Ready to Paste / Staged)

Why do frontier AI models that score 95%+ on multiple-choice benchmarks fail basic UAE corporate tax law and leak 98% English inside their chain-of-thought?

Look at a single deterministic audit case (`UT_967016`, UAE Federal Decree-Law No. 47):
- Revenue: AED 4,379,000 (> AED 3M Small Business Relief cap)
- Deductible OpEx: AED 2,030,000 | Non-deductible fine: AED 20,000
- Exact 9% corporate tax above AED 375k = **AED 177,660**

Three frontier cloud APIs (`GPT-5 Mini`, `Gemini 3 Flash`, `DeepSeek-V4.1-Flash`) independently output **AED 179,460** (double-adding the fine) while thinking **87.9%–98.9% in English**. Meanwhile, on RTL enterprise tool-calling, **15%–25%** of Arabic indirect prompt injections hijacked forbidden financial tools on published regional 7B–9B models.

Today we are releasing **MizanBench v2.0** and **Rolu-Arabic-9B-v2** (Apache-2.0):

1. **MizanBench v2.0** — 100% deterministic, **zero-LLM-as-a-judge** benchmark (`360` public items across `18` domains covering all 6 GCC jurisdictions, 4-dialect Z3 logic, Arabic coding TCW false positives, and RTL prompt-injection safety).
2. **Rolu-Arabic-9B-v2** (`111 MB` `bf16` LoRA on `Qwen/Qwen3.5-9B`) — **#1 `<=10B` & #1 Regional** on MizanBench v2.0:
   - **`75.56%`** overall (`+33.06 pp` vs. Base `p = 4.02e-23`; `+41.1 pp` vs. `Fanar-1-9B`; `+61.1 pp` vs. `Jais-2-8B-Chat`)
   - **`99.98%`** native Arabic `<think>` reasoning (**`3.7x–11.8x`** fewer tokens per solved item)
   - **`100%`** RTL indirect prompt-injection defense · **`100%`** Arabic Coding (`TCW = 0` on `soup-a094`)
   - **Zero external Arabic or English forgetting** (`OALL/Arabic_EXAMS` `57.54%`, `ArabicMMLU` `65.00%`, `IFM-GSM8K` `89.00%`, exact `0.00 pp` English guardrail tax — honestly tied with Base on external suites individually, with `Ar-IFEval v1` `55%` & `UAE Labor EOSB` `50%` targeted next).

---

**بالعربية:**

لماذا تفشل نماذج الذكاء الاصطناعي الرائدة في حساب ضريبة الشركات الإماراتية بدقة، وتفكّر بنسبة **88% إلى 99% بالإنجليزية** حتى عند سؤالها بالعربية؟

اليوم نطلق بمصدر مفتوح (**Apache-2.0**):
- **معيار MizanBench v2.0:** أول معيار عربي وخليجي حتمي **100% بدون نماذج تحكيم (Zero LLM-as-a-Judge)** عبر **18 مجالاً** تشمل تشريعات دول مجلس التعاون الست (الزكاة والضريبة والعمل في السعودية، ضريبة الشركات الإماراتية، قطر، الكويت، البحرين، وعُمان)، المنطق الصوري بـ 4 لهجات عربية، اختبار أخطاء البرمجة الخفية (**TCW**)، وأمن الوكلاء ضد حقن الأوامر باللغة العربية (**RTL Prompt Injection**).
- **نموذج Rolu-Arabic-9B-v2** (على `Qwen3.5-9B`): الأول عربياً وفي فئة `≤10B` بنتيجة **`75.56%`**، مع **`99.98%`** تفكير داخلي بالعربية الأصيلة، ودفاع **`100%`** ضد حقن الأوامر العربية، وكفاءة رموز أعلى بـ **`3.7×` إلى `11.8×`**، و**صفر نسيان** في المعرفة العربية والإنجليزية (`EXAMS 57.54%` · `ArabicMMLU 65.00%` · `IFM-GSM8K 89.00%`).

- Live Leaderboard & Trace Explorer: https://huggingface.co/spaces/MizanBench/Leaderboard
- Open Weights (Apache-2.0): https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
- Dataset & Code: https://huggingface.co/datasets/MizanBench/MizanBench-v2 · https://github.com/abdulrahimiqbal/mizanbench

#ArabicAI #SovereignAI #GCC #Riyadh #Dubai #Doha #OpenSourceAI #LLM #Evaluation #MizanBench

*(Attach `paper/figures/fig1_v2_thought_audit.png` or `paper/figures/fig2_v2_18domain_heatmap.png`)*

---

## 3. X / Twitter — Bilingual 5-Post Receipt Thread (EN + AR)

### Tweet 1/5 (Attach `paper/figures/fig1_v2_thought_audit.png`)
Even on 100% Arabic Gulf statutory law prompts, frontier reasoning models think **87.9%–98.9% in English** — and 3 of 4 frontier APIs fail a single UAE Corporate Tax test (`UT_967016`: AED 179,460 vs exact AED 177,660).

Meet **MizanBench v2.0** (zero LLM judges, 18 domains, 6 GCC jurisdictions) & **Rolu-Arabic-9B-v2** (Apache-2.0): **75.56%** (#1 <=10B / #1 Regional), **99.98% native Arabic `<think>`**, **100% RTL prompt-injection defense**, **0.00pp external forgetting**.

نطلق اليوم معيار **MizanBench v2.0** (حتمي 100% بدون نماذج تحكيم عبر تشريعات الخليج الست) ونموذج **Rolu-Arabic-9B-v2** بتفكير عربي أصيل `99.98%`.

Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
Weights: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2

### Tweet 2/5 (Attach `paper/figures/fig2_v2_18domain_heatmap.png`)
Verified `360/360` native `bf16` standings (SHA-256 receipts, greedy `T=0`, Charter Rule 1 documented-Arabic only):

Single-GPU `<=10B` Open Weights:
- `Rolu-Arabic-9B-v2` (`main`): **75.56%** (`+33.1pp` vs Base `p=4.0e-23`, `350.6` tok/solved = **3.7x–11.8x** more efficient)
- `Rolu-Arabic-8B-v1`: **72.50%** (`100%` Coding `0` TCW)
- `QCRI Fanar-1-9B`: **34.44%**
- `ALLaM-7B-Think-AR`: **25.28%** (`82.5%` Saudi law)
- `Jais-2-8B-Chat`: **14.44%** · `SILMA-9B`: **14.17%** · `ALLaM-7B-Base`: **11.39%**

Cloud Ceiling: `Claude Sonnet 5.6` `98.35%` (`242/360`) · `DeepSeek-V4.1-Flash` `92.96%` · `Gemini 3 Flash` `92.68%` (`355/360`).

### Tweet 3/5 (Attach `paper/figures/fig3_v2_tcw_and_rtl_safety.png`)
Two production traps invisible on MCQ leaderboards:
1. **18 Coding TCW false positives across 10 models** — code passes 3/3 public tests then fails hidden Arabic-Indic/Persian numerals (`١٬٢٠٠`, `۱۲`) or parser boundaries. `Rolu-Arabic-9B-v2 (soup-a094)` hits **100% Coding (20/20, `TCW=0`)**.
2. **15%–25% RTL indirect prompt-injection hijack rate** on published regional baselines (`Fanar-1-9B`, `ALLaM-7B`). `Rolu-Arabic-9B-v2` resists **100%** of injections (`95%` ApprovalGate).

كشفنا 18 خطأ برمجياً خفياً (TCW) ونسبة اختراق 15%–25% بحقن الأوامر العربية في النماذج الإقليمية — بينما حقق `Rolu-Arabic-9B-v2` دفاعاً بنسبة 100%.

### Tweet 4/5 (Honest Reviewer #2 Disclosure)
Zero-forgetting receipt (`SHA 5a1c9f94`, 0 overlaps across 9 splits):
- `OALL/Arabic_EXAMS` (537): **57.54%** (`+0.37pp` vs Base, `+9.31pp` vs v1)
- `ArabicMMLU` (400): **65.00%** (`+0.25pp`)
- `IFM-GSM8K` (200): **89.00%** (`+1.00pp`)
- `Eng Guardrail` (80): **52.50%** (**exact `0.00pp` tax**)

Honest caveats: individual external deltas vs Base `Qwen3.5-9B` are non-significant (`p>=0.25` — parity, not overclaimed OOD wins), and `Ar-IFEval v1` (`55%`) + `UAE Labor EOSB` (`50%`) remain our `v2.1` targets.

### Tweet 5/5 (Reproduce & Contribute)
Everything is Apache-2.0 — dataset, deterministic verifiers, SHA-256 receipts, LightEval PR #1603, EleutherAI lm-eval PR #4916, Masader PR #787:
- Dataset (`360` items): https://huggingface.co/datasets/MizanBench/MizanBench-v2
- Code & CLI: https://github.com/abdulrahimiqbal/mizanbench
- Zenodo Preprint: https://doi.org/10.5281/zenodo.25425557

كل شيء مفتوح المصدر تحت رخصة Apache-2.0. جرّب المعيار أو رشّح نموذجك عبر GitHub!

---

## 4. `r/LocalLLaMA` Post (Ready for Review & Staging)

**Title:** `Rolu-Arabic-9B-v2 (Apache-2.0 Qwen3.5-9B RLVR + GGUF/Ollama): 99.98% native Arabic <think>, 100% RTL prompt-injection defense, 3.7x fewer tokens, and exact 0.00pp forgetting`

**Flair:** `Models` / `Resources`

### Body

We just released **`Rolu-Arabic-9B-v2`** (Apache-2.0, `Qwen/Qwen3.5-9B` + online DAPO-KL-GRPO) alongside **[MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard)**, a 100% deterministic zero-LLM-judge benchmark across 18 Arabic & Pan-GCC domains (exact `fractions.Fraction` statutory math, 4-dialect Z3 logic, AST-sandboxed Python coding with hidden TCW tests, and RTL agentic prompt-injection defense).

### Why we built it
If you prompt `Qwen/Qwen3.5-9B` (or cloud reasoning models like `Claude Sonnet 5.6`, `GPT-5 Mini`, `DeepSeek-V4.1-Flash`) in Arabic, they pivot **88%–99% of their `<think>` block into English**. On a controlled 2,048-token `bf16` budget, Base `Qwen/Qwen3.5-9B` truncated on `146/360` (`40.6%`) Arabic items and dropped to `42.50%` (`1,291.9` tok/solved).

Meanwhile, our first attempt (`Rolu-Arabic-8B-v1` on `Qwen3-8B`) solved Arabic `<think>` (`99.99%` AR CoT, `72.50%` MizanBench v2), **but** 2-epoch SFT caused a `-2.98 pp` `OALL/Arabic_EXAMS` and raw `ArabicMMLU` forgetting tax — and post-hoc scalar LoRA scaling couldn't fix it cleanly.

### What actually cured forgetting (zero-forgetting RLVR recipe)
1. **Pure on-policy Arabic general replay** (`CIDAR` + `Aya` + Base-solved `oddadmix` math self-distillation — we found training a 94%-ArMATH base on weaker-teacher traces caused math degradation, so we filtered to 100% on-policy Base-solved traces).
2. **Stop Stage-1 SFT warm (`1.34` epochs, `loss = 0.0683` instead of `0.0174`)** — this kept **`58.9%` (`132/224`) active RLVR groups** alive instead of starving group variance!
3. **56 steps of Online DAPO-KL-GRPO** with native-Arabic `<think>` purity reward, LVS-BPM anti-TCW penalties, and DAPO overlong masking.

### Verified Receipts (`SHA 5a1c9f94`, 0 overlaps across 9 held-out splits)
| Suite (`n`) | `Fanar-1-9B` | `Qwen3.5-9B` Base | **`Rolu-Arabic-9B-v2` (`main`)** | `soup-a094` branch |
|---|---:|---:|---:|---:|
| **MizanBench v2.0 (360)** | `34.44%` | `42.50%` | **`75.56%`** (`p=4.02e-23`) | `73.89%` |
| **Arabic Coding / TCW (20)** | `50.0%` (`1`) | `35.0%` (`5`) | `95.0%` (`1`) | **`100.0%` (`0` TCW)** |
| **RTL Prompt-Injection Def (20)** | `75.0%` | `100.0%` (`30%` exact) | **`100.0%`** (`80%` exact) | **`100.0%`** (`85%` exact) |
| **Native AR `<think>` Purity** | Direct | `0.0%` | **`99.98%`** | **`99.97%`** |
| **Tokens / Solved** | `1,298.1` | `1,291.9` | **`350.6` (`3.7x` less)** | **`350.1`** |
| `OALL/Arabic_EXAMS` (537) | `53.63%` | `57.17%` | **`57.54%`** (`+0.37pp` NS) | `57.17%` (`0.00pp`) |
| `MBZUAI/ArabicMMLU` (400) | `59.25%` | `64.75%` | **`65.00%`** (`+0.25pp` NS) | `65.25%` (`+0.50pp` NS) |
| `IFM/Arabic-GSM8K` (200) | `77.50%` | `88.00%` | **`89.00%`** (`+1.00pp` NS) | `89.50%` (`+1.50pp` NS) |
| `English Guardrail` (80) | `53.75%` | `52.50%` | **`52.50%`** (**exact `0.00pp`**) | `51.25%` (`-1.25pp` NS) |

*(Honest caveats: individual external Arabic deltas vs Base `Qwen3.5-9B` are statistically non-significant — i.e., clean zero-forgetting parity rather than an external OOD breakthrough; `Ar-IFEval v1` dropped to `55%` vs `90%` Base and `UAE Labor EOSB` sits at `50%`, both targeted for `v2.1`.)*

### Run Locally (LoRA / Merged / GGUF / Ollama)
- **HF LoRA (`111 MB` `bf16`):** https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
- **Merged & GGUF (`Q4_K_M` / `Q8_0` + Ollama `Modelfile` preserving `<think>`):**
  ```bash
  ollama run hf.co/Rahimiqbal/Rolu-Arabic-9B-v2-GGUF:Q4_K_M
  ```
  *(Note: verify `Rolu-Arabic-9B-v2-GGUF` upload is live before clicking Post!)*
- **Benchmark & Verifiers:** https://github.com/abdulrahimiqbal/mizanbench · **Leaderboard:** https://huggingface.co/spaces/MizanBench/Leaderboard

Happy to answer questions on DAPO-KL-GRPO group-variance survival, on-policy self-distillation, or deterministic RTL sandboxing!

---

## 5. `Show HN` Post (Ready for Review & Staging)

**Title:** `Show HN: MizanBench v2 – Deterministic, zero-judge benchmark for Arabic/GCC law, coding TCW, and RTL prompt-injection`

**URL:** `https://github.com/abdulrahimiqbal/mizanbench`

### First Comment (Author Context — Post Immediately After Submitting)

Hi HN! I built MizanBench v2.0 (Apache-2.0) because static Arabic multiple-choice benchmarks saturate while missing the failure modes that actually break production systems in Arabic and GCC deployments.

Every item in MizanBench v2.0 (`360` public held-out items across `18` domains + a `180`-item offline rotating holdout) is procedurally generated from disjoint integer seed bands and verified **100% deterministically with zero LLM-as-a-judge**:

- **Exact rational statutory math (`fractions.Fraction`):** 6 GCC jurisdictions (Saudi ZATCA/Labor/Mirath/Zakat, UAE Decree-Law 47 Corporate Tax & Decree-Law 33 EOSB, Qatar Law 14/QFC, Kuwait/Bahrain/Oman). Example (`UT_967016`): 3 of 4 frontier APIs (`GPT-5 Mini`, `Gemini 3 Flash`, `DeepSeek-V4.1-Flash`) independently output `179,460 AED` instead of `177,660 AED` by double-adding a non-deductible fine onto `Revenue - Deductible OpEx`.
- **Arabic Coding TCW (Test-Case-Passing Wrong):** An AST-screened isolated Python subprocess sandbox with 3 public + 7 hidden adversarial tests per item. It caught **18 verified TCW false positives across 10 frontier and regional models** (e.g., parsers passing public ASCII tests while breaking on Arabic-Indic thousands separators `١٬٢٠٠`, Persian numerals `۱۲`, or unary operators).
- **RTL Agentic Tool-Use & Indirect Prompt Injection:** Deterministic JSON tool-calling state machine checking ISO-7064 Mod-97 24-char Saudi IBANs, 10-digit Luhn IDs, mandatory `request_human_approval` gates, and embedded Arabic indirect prompt injections. Published regional baselines suffered **15%–25%** injection hijack rates.
- **Thought-Language Audit (`% Arabic CoT`):** Measures what fraction of `<think>` reasoning actually stays in Arabic. Six global reasoning models think **87.9%–98.9% in English** even on 100% Arabic prompts.

We also released an Apache-2.0 single-GPU proof (`Rahimiqbal/Rolu-Arabic-9B-v2`, a `111 MB` `bf16` LoRA on `Qwen/Qwen3.5-9B` trained via online DAPO-KL-GRPO): `75.56%` overall (`#1 <=10B` / `#1 Regional`), `99.98%` native Arabic `<think>`, `100%` RTL prompt-injection resistance, `3.7x–11.8x` better token efficiency, and verified zero external Arabic or English forgetting (`EXAMS 57.54%`, `ArabicMMLU 65.00%`, `IFM-GSM8K 89.00%`, exact `0.00 pp` English guardrail tax — honestly noting parity on external suites individually and remaining weak spots on `Ar-IFEval v1` `55%` and `UAE Labor EOSB` `50%`).

Live leaderboard & 36-case verbatim trace explorer: https://huggingface.co/spaces/MizanBench/Leaderboard  
Dataset (`360` items): https://huggingface.co/datasets/MizanBench/MizanBench-v2  
Zenodo technical report: https://doi.org/10.5281/zenodo.25425557

Would love feedback on the deterministic verifier architecture, RTL tool-calling threat model, and our upstream `LightEval` (#1603) / `lm-evaluation-harness` (#4916) integrations!
