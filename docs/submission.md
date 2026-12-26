# Submitting & Nominating a Model for MizanBench v2.0

## 1. Eligibility (Charter Rule 1)

Any open-weight checkpoint or commercial API whose official model card (`language: ar`) or technical report explicitly documents Arabic support is eligible for MizanBench v2.0. Verify eligibility locally before submitting:

```bash
mizanbench check-model <org/model-id>
```

## 2. Lab Nomination & Private Pre-Publication Audit

Model developers (HUMAIN, TII, QCRI, MBZUAI, Inception/G42, Cohere, Qwen, DeepSeek, Google, OpenAI, Anthropic, and independent labs) may nominate their preferred checkpoint, official chat template, stop tokens, and thinking-mode flags via:

- **GitHub Issue Form:** https://github.com/abdulrahimiqbal/mizanbench/issues/new?template=nominate-model.yml

Upon request, MizanBench shares full per-domain scores and raw failure traces with the model's maintainers **privately prior to public leaderboard publication** so chat-template, tokenizer, or stop-token discrepancies can be resolved transparently.

## 3. Self-Evaluation & Cryptographic Receipt Submission

To run a reproducible evaluation locally or on cloud GPUs and generate a tamper-evident SHA-256 receipt:

```bash
# OpenRouter / HUMAIN / OpenAI-compatible API
mizanbench eval --provider openrouter --model <org/model-id> --split v2.0 --out-dir results_v2

# Verify receipt integrity before opening a nomination PR/issue
mizanbench verify-receipt results_v2/receipt_<tag>.json
```

All leaderboard runs enforce deterministic greedy decoding (`temperature = 0.0` / `do_sample = False`), native `bfloat16` precision for open-weight models, and a documented completion token cap (`max_tokens = 3072` for reasoning models, `2048` for standard instruct models).
