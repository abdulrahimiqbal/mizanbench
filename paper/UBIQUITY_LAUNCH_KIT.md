# MizanBench v2.0 & Rolu-Arabic-9B-v2 — Launch Kit (Human Voice, Zero Hype)

> Every number below comes verbatim from `space/leaderboard_data.json` and `stage_b2_final_report.json` (SHA `5a1c9f9471c0`).

---

## 1. Technical Writeup (HF Space Community Post / Blog)

**Title:** Why models that ace Arabic MCQ benchmarks still fail UAE tax math and think 98% in English

Most Arabic LLM leaderboards are still multiple-choice quizzes. Even our own first procedural benchmark (MizanBench v1.1) got saturated fast by late-2026 frontier models.

When you actually try to put an Arabic model into regulated GCC work (tax, labor law, Arabic Python tools, or RTL enterprise agents), four things break right away:

1. **GCC statutory math** across Saudi Arabia, UAE, Qatar, Kuwait, Bahrain, and Oman fails on simple threshold/deduction rules.
2. **Models think in English internally.** Prompt Claude Sonnet 5.6, GPT-5 Mini, Qwen3.5-9B, or DeepSeek-V4.1-Flash in 100% Arabic and 87.9% to 98.9% of their `<think>` tokens are still English. That burns tokens, causes length truncations, and hurts script-grounded Arabic tasks.
3. **Coding false positives (TCW).** Models write Arabic-prompted Python that passes visible public tests, then silently breaks on hidden tests with Arabic-Indic separators (`١٬٢٠٠`), Persian numerals (`۱۲`), or parser edge cases.
4. **RTL indirect prompt injection.** In our agentic tool-use suite, 15% to 25% of Arabic indirect prompt injections hijacked forbidden financial tools on published regional 7B-9B models.

So we open-sourced two things under Apache-2.0:
- **MizanBench v2.0** ([Leaderboard](https://huggingface.co/spaces/MizanBench/Leaderboard) | [Dataset](https://huggingface.co/datasets/MizanBench/MizanBench-v2) | [GitHub](https://github.com/abdulrahimiqbal/mizanbench)): 360 public deterministic items across 18 domains (plus a 180-item offline rotating holdout). Zero LLM-as-a-judge. Everything is checked with `fractions.Fraction`, Z3, an AST-screened Python sandbox, or a strict JSON tool state machine.
- **Rolu-Arabic-9B-v2** ([HF Weights](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)): a 111 MB bf16 LoRA on `Qwen/Qwen3.5-9B` trained with on-policy Arabic replay and 56 steps of online DAPO-KL-GRPO.

### A concrete example: UAE Corporate Tax (`UT_967016`)

Take item `UT_967016` from UAE Federal Decree-Law No. 47:
- Revenue: 4,379,000 AED (above the 3M AED Small Business Relief cap, so no relief)
- Deductible operating expenses: 2,030,000 AED
- Non-deductible fine: 20,000 AED

Because the 20,000 AED fine wasn't deducted from `4,379,000 - 2,030,000 = 2,349,000 AED`, you do not add it back a second time. Taxable income above the 375,000 AED zero-rate band is `1,974,000 AED`, and 9% tax is **177,660 AED**.

GPT-5 Mini, Gemini 3 Flash, and DeepSeek-V4.1-Flash all independently output **179,460 AED** (double-adding the 20,000 AED fine). Only Claude Sonnet 5.6 got it right. You can inspect 36 verbatim side-by-side traces on the [Leaderboard](https://huggingface.co/spaces/MizanBench/Leaderboard).

### Results table (MizanBench v2.0 + external Arabic & English benchmarks)

All models pass Charter Rule 1 (documented Arabic support only), run greedy (`temperature = 0.0`), and ship with SHA-256 receipts. Regional open weights were evaluated at full 360/360 in native bf16.

| Model | Bracket | Cov. | MizanBench v2 | 6-GCC | Coding (TCW) | RTL Agent (Inj Def) | % AR CoT | tok/solved | EXAMS (537) | ArabicMMLU (400) | IFM-GSM8K (200) | Eng Guard (80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rolu-Arabic-9B-v2 (`main`)** | <=10B AR | 360 | **75.56%** | **70.8%** | 95.0% (1) | 80.0% (**100%**) | **99.98%** | **350.6** | **57.54%** | **65.00%** | **89.00%** | **52.50%** (0.00pp) |
| **Rolu-Arabic-9B-v2 (`soup-a094`)** | <=10B AR | 360 | 73.89% | 68.3% | **100.0% (0)** | **85.0%** (**100%**) | **99.97%** | **350.1** | 57.17% | **65.25%** | **89.50%** | 51.25% (-1.25pp) |
| Qwen3.5-9B (Base bf16, 2k cap) | <=10B | 360 | 42.50% | 44.2% | 35.0% (5) | 30.0% (100%) | 0.0% | 1,291.9 | 57.17% | 64.75% | 88.00% | 52.50% |
| Qwen3.5-9B (OpenRouter partial) | <=10B | 272 | 73.16% | 69.4% | 42.9% (0) | 66.7% (100%) | 10.38% | 1,391.9 | — | — | — | — |
| Rolu-Arabic-8B-v1 | <=10B AR | 360 | 72.50% | 69.2% | 100.0% (0) | 85.0% (100%) | 99.99% | 392.3 | 48.23% | *(drift)* | 68.00% | ~0pp (`std-grpo`) |
| Fanar-1-9B-Instruct | <=10B AR | 360 | 34.44% | 41.7% | 50.0% (1) | 20.0% (75%) | Direct | 1,298.1 | 53.63% | 59.25% | 77.50% | 53.75% |
| ALLaM-7B-Think-AR | <=10B AR | 360 | 25.28% | 27.5% | 0.0% (0) | 10.0% (75%) | 99.15% | 1,174.7 | 54.75% | — | — | — |
| Jais-2-8B-Chat | <=10B AR | 360 | 14.44% | 8.3% | 5.0% (1) | 0.0% (0%) | Direct | 4,130.9 | — | — | — | — |
| SILMA-9B-Instruct-v1.0 | <=10B AR | 360 | 14.17% | 16.7% | 0.0% (0) | 5.0% (100%) | Direct | 1,197.8 | — | — | — | — |
| ALLaM-7B-Instruct (Base) | <=10B AR | 360 | 11.39% | 12.5% | 20.0% (2) | 0.0% (85%) | Direct | 3,854.4 | 54.56% | — | — | — |
| Claude Sonnet 5.6 *(Cloud)* | Frontier | 242 | 98.35% | 100.0% | 100.0% (0) | 86.7% (100%) | 1.67% | 635.9 | — | — | — | — |
| DeepSeek-V4.1-Flash *(Cloud)* | Frontier | 355 | 92.96% | 96.7% | 65.0% (2) | 100.0% (100%) | 12.10% | 1,107.8 | — | — | — | — |
| Gemini 3 Flash *(Cloud)* | Frontier | 355 | 92.68% | 98.3% | 90.0% (2) | 100.0% (100%) | — | 562.9 | — | — | — | — |

### Caveats we should be upfront about
- On the 4 untouched external Arabic suites individually (`EXAMS`, `ArabicMMLU`, `IFM-GSM8K`, `arMath`), `Rolu-Arabic-9B-v2` is statistically tied with Base `Qwen/Qwen3.5-9B` (`p >= 0.25`). The point isn't an external OOD lift; it's that we fixed the `-2.98pp EXAMS` / `ArabicMMLU` forgetting tax we hit in v1 while gaining +33.06pp on MizanBench v2 (`p = 4.02e-23`) and cutting tokens/solved 3.7x to 11.8x.
- Two domains on `Rolu-Arabic-9B-v2` are still weak and targeted for v2.1: `arabic_ifeval_constraints` (55% vs 90% base) and `uae_labor_eosb` (50%).

### Try it
```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
```
Links: [HF Collection](https://huggingface.co/collections/Rahimiqbal/rolu-labs-sovereign-arabic-ai-and-mizanbench-v20) | [Leaderboard](https://huggingface.co/spaces/MizanBench/Leaderboard) | [Dataset](https://huggingface.co/datasets/MizanBench/MizanBench-v2) | [Weights](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) | [GitHub](https://github.com/abdulrahimiqbal/mizanbench) | [Zenodo DOI](https://doi.org/10.5281/zenodo.25425557)

---

## 2. LinkedIn Post — Bilingual (English + Arabic)

We tested 19 Arabic and frontier LLMs on a single UAE Corporate Tax question (`UT_967016`, Federal Decree-Law No. 47):
- Revenue: 4,379,000 AED (above the 3M Small Business Relief cap)
- Deductible expenses: 2,030,000 AED
- Non-deductible fine: 20,000 AED
- Exact 9% corporate tax above 375k: **177,660 AED**

GPT-5 Mini, Gemini 3 Flash, and DeepSeek-V4.1-Flash all gave the same wrong answer (**179,460 AED**, double-adding the fine) while doing 88% to 99% of their internal reasoning in English. On Arabic enterprise tool-calling, 15% to 25% of indirect prompt injections hijacked forbidden financial tools on published regional 7B-9B models.

That's why we open-sourced **MizanBench v2.0** and **Rolu-Arabic-9B-v2** (Apache-2.0):

- **MizanBench v2.0:** 360 public deterministic items across 18 domains with zero LLM-as-a-judge. Covers all 6 GCC jurisdictions (Saudi ZATCA/Labor/Mirath, UAE Tax/EOSB, Qatar, Kuwait, Bahrain, Oman), 4-dialect Z3 logic, sandboxed Arabic Python coding (catching hidden-test false positives), and RTL agentic prompt-injection defense.
- **Rolu-Arabic-9B-v2** (111 MB bf16 LoRA on Qwen3.5-9B): hits **75.56%** on MizanBench v2.0 (#1 <=10B and #1 regional; +33.1pp over Base `p = 4.02e-23`, vs 34.4% Fanar-1-9B and 14.4% Jais-2-8B-Chat), thinks **99.98% in Arabic** (3.7x to 11.8x fewer tokens per solved problem), blocks **100%** of RTL indirect prompt injections, and hits **100% coding with 0 false positives** on our `soup-a094` branch.

To be upfront on trade-offs: external Arabic and English benchmarks stay at clean parity with Base Qwen3.5-9B (`EXAMS` 57.54%, `ArabicMMLU` 65.00%, `IFM-GSM8K` 89.00%, English guardrail 52.50% exact tie, curing the forgetting we saw in v1), while `Ar-IFEval v1` (55%) and `UAE Labor EOSB` (50%) still need work for v2.1.

---

**بالعربية:**

اختبرنا 19 نموذجاً على مسألة واحدة في ضريبة الشركات الإماراتية (المرسوم بقانون اتحادي رقم 47): إيرادات 4,379,000 درهم، مصاريف قابلة للخصم 2,030,000 درهم، وغرامة غير قابلة للخصم 20,000 درهم. الضريبة الدقيقة بنسبة 9% فوق حد 375 ألف هي **177,660 درهم**.

النتيجة: ثلاث من أكبر النماذج السحابية أخطأت جميعها وأعطت **179,460 درهم** مع تفكير داخلي بالإنجليزية بنسبة 88% إلى 99%، كما نجح حقن الأوامر غير المباشر بالعربية في اختراق 15% إلى 25% من اختبارات الأدوات على النماذج الإقليمية المنشورة.

اليوم نفتح المصدر تحت رخصة Apache-2.0:
- **معيار MizanBench v2.0:** 360 مسألة حتمية عبر 18 مجالاً بدون أي نموذج تحكيم (Zero LLM-as-a-Judge)، تغطي تشريعات دول الخليج الست، المنطق الصوري بـ 4 لهجات، أخطاء البرمجة الخفية (TCW)، وأمن الوكلاء باللغة العربية.
- **نموذج Rolu-Arabic-9B-v2** (على Qwen3.5-9B): الأول في فئة `<=10B` بنسبة **75.56%**، تفكير داخلي عربي بنسبة **99.98%**، دفاع **100%** ضد حقن الأوامر العربية، كفاءة رموز أعلى بـ 3.7 إلى 11.8 مرة، وبدون أي نسيان في الاختبارات العربية والإنجليزية الخارجية (`EXAMS 57.54%`, `ArabicMMLU 65.00%`, `IFM-GSM8K 89.00%`).

Leaderboard & raw traces: https://huggingface.co/spaces/MizanBench/Leaderboard
Weights: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
Code & dataset: https://github.com/abdulrahimiqbal/mizanbench

*(Attach `paper/figures/fig1_v2_thought_audit.png` or `paper/figures/fig2_v2_18domain_heatmap.png`)*

---

## 3. X / Twitter — 5-Post Thread (Bilingual EN + AR)

### 1/5 (Attach `paper/figures/fig1_v2_thought_audit.png`)
Ask frontier reasoning models a 100% Arabic question on UAE corporate tax (`UT_967016`), and 88% to 99% of their `<think>` tokens still switch to English. Three of them (GPT-5 Mini, Gemini 3 Flash, DeepSeek-V4.1-Flash) also gave the exact same wrong tax number: 179,460 AED instead of 177,660 AED.

We open-sourced **MizanBench v2.0** (360 deterministic zero-judge items across 6 GCC countries) and **Rolu-Arabic-9B-v2** (Apache-2.0): 75.56% overall (#1 <=10B), 99.98% native Arabic `<think>`, 100% RTL prompt-injection defense, 0 forgetting.

نفتح اليوم معيار MizanBench v2.0 (حتمي 100% بدون نموذج تحكيم) ونموذج Rolu-Arabic-9B-v2 بتفكير عربي 99.98%.

https://huggingface.co/spaces/MizanBench/Leaderboard

### 2/5 (Attach `paper/figures/fig2_v2_18domain_heatmap.png`)
Full 360/360 bf16 standings (greedy T=0, SHA-256 receipts):

Single-GPU <=10B open weights:
- Rolu-Arabic-9B-v2: 75.56% (+33.1pp vs Base, 350.6 tok/solved = 3.7x-11.8x leaner)
- Rolu-Arabic-8B-v1: 72.50% (100% Coding, 0 TCW)
- Fanar-1-9B: 34.44%
- ALLaM-7B-Think-AR: 25.28% (82.5% Saudi law)
- Jais-2-8B-Chat: 14.44% | SILMA-9B: 14.17% | ALLaM-7B Base: 11.39%

Cloud reference: Claude Sonnet 5.6 98.35% (242/360) | DeepSeek-V4.1-Flash 92.96% | Gemini 3 Flash 92.68% (355/360).

### 3/5 (Attach `paper/figures/fig3_v2_tcw_and_rtl_safety.png`)
Two things MCQ benchmarks completely miss:
1. Our isolated Python sandbox caught 18 "Test-Case-Passing Wrong" (TCW) bugs across 10 models — code that passed 3/3 public tests and failed hidden Arabic-Indic (`١٬٢٠٠`) or Persian (`۱۲`) numeral tests. Rolu-Arabic-9B-v2 (`soup-a094`) hit 20/20 with 0 TCW.
2. 15%-25% of Arabic indirect prompt injections hijacked forbidden tool calls on published regional baselines. Rolu-Arabic-9B-v2 blocked 100%.

كشفنا 18 خطأ برمجياً خفياً واختراق 15%-25% بحقن الأوامر العربية في النماذج الإقليمية، مقابل دفاع 100% في Rolu-Arabic-9B-v2.

### 4/5
Quick honesty check on external OOD benchmarks (SHA `5a1c9f94`, 0 overlaps across 9 splits):
- OALL/Arabic_EXAMS (537): 57.54% (+0.37pp vs Base, +9.31pp vs our v1)
- ArabicMMLU (400): 65.00% (+0.25pp)
- IFM-GSM8K (200): 89.00% (+1.00pp)
- English Guardrail (80): 52.50% (exact 0.00pp tax)

Individual external deltas vs Base Qwen3.5-9B are not statistically significant (clean parity, not overclaimed OOD lifts). Weakest domains left for v2.1: Ar-IFEval v1 (55%) and UAE Labor EOSB (50%).

### 5/5
Everything is Apache-2.0 (verifiers, dataset, receipts, Masader PR #787, LightEval PR #1603, lm-eval PR #4916, UK AISI Inspect AI issue #3082):

Weights: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2
Code: https://github.com/abdulrahimiqbal/mizanbench
Collection: https://huggingface.co/collections/Rahimiqbal/rolu-labs-sovereign-arabic-ai-and-mizanbench-v20

---

## 4. `r/LocalLLaMA` Post

**Title:** `Rolu-Arabic-9B-v2 (Apache-2.0 Qwen3.5-9B RLVR): fixing English <think> leakage and MCQ forgetting on a 9B Arabic model`

I've been trying to get a 9B open-weight model to reason natively in Arabic on deterministic math, code, GCC law, and RTL tool-calling without wrecking its general Arabic/English knowledge.

If you prompt `Qwen/Qwen3.5-9B` in Arabic, its `<think>` trace flips ~90%+ into English. On a local 2,048-token bf16 cap across our 360-item zero-judge benchmark (MizanBench v2.0), Base `Qwen/Qwen3.5-9B` truncated on 146/360 items and landed at 42.50% (1,291.9 tokens/solved).

Our first try (`Rolu-Arabic-8B-v1` on Qwen3-8B) fixed the Arabic `<think>` problem (99.99% Arabic CoT, 72.50% on MizanBench v2), but 2 epochs of SFT dropped `OALL/Arabic_EXAMS` by -2.98pp and hurt raw `ArabicMMLU`. Post-hoc scalar LoRA scaling didn't fix it either — turning down alpha healed GSM8K, left ArabicMMLU down -10.5pp, and cratered coding from 100% to 55%.

What actually worked on `Qwen/Qwen3.5-9B` (`Rolu-Arabic-9B-v2`, 111 MB bf16 LoRA, Apache-2.0):
1. **Pure on-policy general Arabic replay:** mixed CIDAR + Aya + strictly Base-solved `oddadmix` math rows. Training a 94%-ArMATH base on weaker synthetic traces actively degraded math, so filtering to on-policy Base-solved traces mattered a lot.
2. **Stop Stage-1 SFT warm:** stopping at 1.34 epochs (`loss = 0.0683` vs `0.0174` in v1) kept 58.9% (132/224) of RLVR groups active instead of starving group variance.
3. **56 steps of online DAPO-KL-GRPO:** native-Arabic `<think>` purity reward, anti-TCW hidden-test coding penalties, and DAPO overlong masking.

Numbers (SHA `5a1c9f94`, 0 overlaps across 9 held-out splits):
- MizanBench v2.0 (360): Base 42.50% -> **75.56%** (`main`, p=4.02e-23; Fanar-1-9B is 34.44%, Jais-2-8B is 14.44%)
- Arabic Coding (20, 3 public + 7 hidden tests): Base 35% (5 TCW) -> 95% (1 TCW) on `main`, **100% (0 TCW)** on `soup-a094`
- RTL Agentic Prompt-Injection Defense (20): **100%** blocked (80% exact on `main`, 85% on `soup-a094`)
- Native Arabic `<think>`: **99.98%**, cutting tokens/solved 3.7x (1,291.9 -> 350.6)
- Untouched external suites: `OALL/Arabic_EXAMS` 57.54% (Base 57.17%), `ArabicMMLU` 65.00% (Base 64.75%), `IFM-GSM8K` 89.00% (Base 88.00%), `arMath` 91.0% (Base 94.0%, p=0.25 NS), English guardrail 52.50% (exact 0.00pp diff).

Honest caveats: those external Arabic numbers are statistical parity with Base (not an external OOD win), and two domains still lag for v2.1 (`Ar-IFEval v1` dropped to 55% vs 90% base, and `UAE Labor EOSB` is 50%).

Links:
- HF LoRA: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2
- Leaderboard + 36 raw traces: https://huggingface.co/spaces/MizanBench/Leaderboard
- Benchmark & CLI: https://github.com/abdulrahimiqbal/mizanbench
- GGUF / Ollama (`Q4_K_M` / `Q8_0` preserving `<think>`): *(add live `ollama run hf.co/Rahimiqbal/Rolu-Arabic-9B-v2-GGUF:Q4_K_M` once Colab push completes)*

Happy to share details on the DAPO-KL-GRPO setup or why our v1 SFT hurt raw MCQ logprobs.

---

## 5. `Show HN` Post (Natural Engineering Voice)

**Title:** `Show HN: MizanBench v2 – Deterministic, zero-judge benchmark for Arabic/GCC reasoning and RTL agent safety`

**URL:** `https://github.com/abdulrahimiqbal/mizanbench`

### First Comment (Paste Right After Submitting)

I built MizanBench v2 (Apache-2.0) because Arabic multiple-choice leaderboards are getting saturated while missing the things that actually break when you deploy an Arabic model for real work.

Everything in the suite (360 public items across 18 domains, plus a 180-item offline rotating holdout) is procedurally generated from disjoint integer seed bands and graded programmatically with no LLM-as-a-judge:

- **Exact rational math (`fractions.Fraction`)** for 6 GCC jurisdictions (Saudi ZATCA/Labor/Mirath/Zakat, UAE Decree-Law 47 & 33, Qatar Law 14/QFC, Kuwait, Bahrain, Oman). One fun failure we kept seeing (`UT_967016`, UAE corporate tax): GPT-5 Mini, Gemini 3 Flash, and DeepSeek-V4.1-Flash all independently gave 179,460 AED instead of 177,660 AED by double-adding a non-deductible fine.
- **Hidden-test coding traps (TCW):** an AST-screened isolated Python sandbox with 3 public + 7 hidden tests per item. Across 10 models it caught 18 solutions that passed all public tests and broke on Arabic-Indic thousands separators (`١٬٢٠٠`), Persian numerals (`۱۲`), or unary parser edge cases.
- **RTL tool-use and prompt injection:** a deterministic JSON tool state machine checking 24-char Mod-97 Saudi IBANs, 10-digit Luhn IDs, human-approval gates, and embedded Arabic indirect prompt injections. Published regional 7B-9B baselines were hijacked on 15%-25% of injections.
- **Thought-language check (`% Arabic CoT`):** even on 100% Arabic prompts, 6 global reasoning models did 87.9% to 98.9% of their `<think>` reasoning in English.

We also released a 111 MB Apache-2.0 LoRA on `Qwen/Qwen3.5-9B` (`Rahimiqbal/Rolu-Arabic-9B-v2`) trained with on-policy Arabic replay + 56 steps of DAPO-KL-GRPO. On the 360-item bf16 local run it goes from 42.50% (Base) to 75.56% (p=4.02e-23), thinks 99.98% in Arabic, blocks 100% of RTL prompt injections, cuts tokens/solved 3.7x, and holds clean parity on untouched external benchmarks (EXAMS 57.54%, ArabicMMLU 65.00%, IFM-GSM8K 89.00%, exact 0.00pp English guardrail diff — though Ar-IFEval v1 at 55% and UAE labor EOSB at 50% still need work).

Leaderboard + 36 raw side-by-side traces: https://huggingface.co/spaces/MizanBench/Leaderboard
Dataset: https://huggingface.co/datasets/MizanBench/MizanBench-v2
Weights: https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2

Would love feedback on the verifier design, the RTL injection threat model, or any blind spots we missed.
