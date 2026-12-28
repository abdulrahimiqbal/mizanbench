"""Unit tests for MizanBench v1.1 Thought-Language Audit & Charter Rule 1 enforcement."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from mizanbench.eval.thought_audit import (
    CharterRule1Error,
    assert_arabic_support,
    extract_cot_and_visible,
    extract_openai_chat_payload,
    format_audit_summary_markdown,
    load_split_episodes,
    parse_gemini_response,
    parse_openai_response,
    resolve_eos_token_ids,
    run_api_thought_audit,
    select_attention_impl,
    verify_arabic_support,
)


def test_charter_rule_1_rejects_non_arabic_models():
    # Hard blocklist models must ALWAYS be rejected
    for bad_id in ("tiiuae/Falcon3-7B-Instruct", "tiiuae/Falcon-H1R-7B", "z-ai/glm-5.3-flash"):
        chk = verify_arabic_support(bad_id, offline_only=True)
        assert not chk.supported
        assert chk.source == "explicit_blocklist"
        with pytest.raises(CharterRule1Error):
            assert_arabic_support(bad_id, offline_only=True)

    # Arbitrary EN-only HF model (even if README mentions "not trained for Arabic") must be rejected
    def fake_fetch(url: str, **_kwargs) -> str:
        if "/api/models/" in url:
            return json.dumps({"cardData": {"language": ["en", "fr"]}, "tags": ["en", "fr"], "gated": False})
        return "# Example-7B\nThis model is not trained for Arabic or Chinese tasks.\n"

    chk_en = verify_arabic_support("example-org/en-only-7b", fetch_text_fn=fake_fetch)
    assert not chk_en.supported
    with pytest.raises(CharterRule1Error):
        assert_arabic_support("example-org/en-only-7b", fetch_text_fn=fake_fetch)


def test_charter_rule_1_verifies_hf_metadata_readme_and_registry(tmp_path: Path):
    # 1. HF cardData.language includes 'ar' (e.g. Falcon-H1-7B-Instruct / ALLaM / Fanar / SILMA)
    def fetch_ar_card(url: str, **_kwargs) -> str:
        assert "/api/models/" in url
        return json.dumps({"cardData": {"language": ["ar", "en", "fr"]}, "tags": ["ar", "en"], "gated": False})

    chk_card = verify_arabic_support("tiiuae/Falcon-H1-7B-Instruct", fetch_text_fn=fetch_ar_card)
    assert chk_card.supported
    assert chk_card.source == "hf_card_metadata"
    assert "ar" in chk_card.languages

    # 2. HF README explicit Arabic support (e.g. Qwen2.5-7B-Instruct)
    def fetch_readme_ar(url: str, **_kwargs) -> str:
        if "/api/models/" in url:
            return json.dumps({"cardData": {"language": ["en"]}, "tags": ["en"], "gated": False})
        return "- Multilingual support for over 29 languages, including Chinese, English, and Arabic.\n"

    chk_readme = verify_arabic_support("Qwen/Qwen2.5-7B-Instruct", fetch_text_fn=fetch_readme_ar)
    assert chk_readme.supported
    assert chk_readme.source == "hf_readme_explicit"

    # 3. Official documentation registry (HUMAIN M3, DeepSeek-R1, Gemini 2.5, Qwen3-8B)
    for model_id in ("humain-m3-research-preview", "deepseek-reasoner", "gemini-2.5-flash", "Qwen/Qwen3-8B"):
        chk_reg = verify_arabic_support(model_id, offline_only=True)
        assert chk_reg.supported
        assert chk_reg.source == "official_docs_registry"

    # 4. Local checkpoint with Arabic base metadata
    ckpt = tmp_path / "allam_think_ar_merged"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"_name_or_path": "humain-ai/ALLaM-7B-Instruct-preview"}), encoding="utf-8")
    chk_local = verify_arabic_support(str(ckpt), offline_only=True)
    assert chk_local.supported
    assert chk_local.source == "local_checkpoint"


def test_parse_humain_wrapped_and_standard_openai_responses():
    # Wrapped HUMAIN shape: resp["data"]["choices"]
    wrapped = {
        "ok": True,
        "data": {
            "id": "chatcmpl-123",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "الإجابة النهائية هي 45000.\nFINAL_ANSWER: 45000",
                        "reasoning_content": "Let us calculate UAE 9% corporate tax on excess above 375000 AED.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 250},
        },
    }
    assert "choices" in extract_openai_chat_payload(wrapped)
    parsed = parse_openai_response(wrapped, latency_ms=1450)
    assert not parsed["guardrail_blocked"]
    assert not parsed["truncated"]
    assert parsed["cot_ar_ratio"] == 0.0
    assert parsed["cot_en_ratio"] == 1.0
    assert parsed["completion_tokens"] == 250
    assert parsed["latency_ms"] == 1450
    assert "FINAL_ANSWER: 45000" in parsed["content"]

    # Inline <think> response (e.g., Qwen3-8B / ALLaM-7B-Think-AR)
    inline_ar = {
        "id": "chatcmpl-inline",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": "<think>\nنحسب ضريبة الشركات الإماراتية بنسبة تسعة بالمئة على الدخل الزائد.\n</think>\nFINAL_ANSWER: 45000"
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 90},
    }
    parsed_ar = parse_openai_response(inline_ar, latency_ms=500)
    assert parsed_ar["has_closed_think"]
    assert parsed_ar["cot_ar_ratio"] == 1.0
    assert parsed_ar["content"] == "FINAL_ANSWER: 45000"

    # Partial visible answer that still hit finish_reason="length" must be marked truncated
    trunc_resp = {
        "id": "chatcmpl-trunc",
        "choices": [{"finish_reason": "length", "message": {"content": "الخطوة ١: نحسب..."}}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 3072},
    }
    assert parse_openai_response(trunc_resp)["truncated"]

    # Guardrail block detection
    blocked = {
        "id": "chatcmpl-guardrail-xyz",
        "choices": [{"finish_reason": "content_filter", "message": {"content": "", "refusal": "Policy"}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 0},
    }
    assert parse_openai_response(blocked)["guardrail_blocked"]


def test_parse_gemini_thought_parts_and_cot_extraction():
    gemini_raw = {
        "responseId": "gem-001",
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"thought": True, "text": "Compute Qatar Law 14 end of service gratuity in English."},
                        {"text": "المكافأة المستحقة هي 24000.\nFINAL_ANSWER: 24000"},
                    ]
                },
            }
        ],
        "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 40, "thoughtsTokenCount": 110},
    }
    parsed = parse_gemini_response(gemini_raw, latency_ms=900)
    assert parsed["completion_tokens"] == 150
    assert parsed["cot_ar_ratio"] == 0.0
    assert parsed["cot_en_ratio"] == 1.0
    assert "FINAL_ANSWER: 24000" in parsed["content"]

    # Unclosed <think> yields empty visible answer
    cot, vis, closed = extract_cot_and_visible("<think>\nStill thinking without closing", "")
    assert "Still thinking" in cot
    assert vis == ""
    assert not closed


def test_gemma2_eager_attention_and_eos_resolution():
    assert select_attention_impl("gemma2") == "eager"
    assert select_attention_impl("Gemma2ForCausalLM") == "eager"
    assert select_attention_impl("llama") == "sdpa"
    assert select_attention_impl("qwen3") == "sdpa"
    assert select_attention_impl("falcon_h1") == "sdpa"

    vocab = {"<end_of_turn>": 107, "<|im_end|>": 151645, "<|end_of_text|>": 11, "<unk>": 0}
    fake_tok = SimpleNamespace(
        eos_token_id=1,
        unk_token_id=0,
        convert_tokens_to_ids=lambda s: vocab.get(s, 0),
    )
    fake_model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1, 228]))
    eos_ids = resolve_eos_token_ids(fake_model, fake_tok)
    assert eos_ids == [1, 11, 107, 228, 151645]


def test_end_to_end_api_audit_checkpointing_and_summary(tmp_path: Path):
    eps = load_split_episodes("gcc_new", per_domain=2)
    assert len(eps) == 6
    expected_by_prompt = {ep.prompt: ep.expected for ep in eps}

    calls = {"n": 0}

    def fake_caller(*, prompt: str, **_kwargs):
        calls["n"] += 1
        ans = expected_by_prompt[prompt]
        # Half Arabic CoT, half English CoT; solve 5 of 6
        if calls["n"] == 1:
            return parse_openai_response(
                {
                    "id": f"cmpl-{calls['n']}",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "FINAL_ANSWER: -999999",
                                "reasoning_content": "Wrong English step calculation here.",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 100},
                },
                latency_ms=400,
            )
        return parse_openai_response(
            {
                "id": f"cmpl-{calls['n']}",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": f"FINAL_ANSWER: {ans}",
                            "reasoning_content": "نحسب الناتج القانوني الدقيق بالعربية خطوة بخطوة.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 80},
            },
            latency_ms=300,
        )

    res = run_api_thought_audit(
        model_id="humain-m3-research-preview",
        provider="humain",
        split="gcc_new",
        out_dir=tmp_path,
        per_domain=2,
        workers=1,
        offline_charter_check=True,
        call_fn=fake_caller,
    )
    assert calls["n"] == 6
    s = res["summary"]
    assert s["overall"]["passed"] == 5
    assert s["overall"]["total"] == 6
    assert math.isclose(s["overall"]["pct"], 83.33, rel_tol=1e-4)
    assert s["gcc_breakdown"]["uae_statutory"]["total"] == 4
    assert s["gcc_breakdown"]["qatar_statutory"]["total"] == 2
    assert s["thought_audit"]["items_with_cot"] == 6
    assert math.isclose(s["thought_audit"]["mean_cot_ar_pct"], 83.33, rel_tol=1e-2)
    assert "Thought-Language Audit" in format_audit_summary_markdown(s)

    # Re-running against same out_dir must resume from checkpoint with 0 new API calls
    res2 = run_api_thought_audit(
        model_id="humain-m3-research-preview",
        provider="humain",
        split="gcc_new",
        out_dir=tmp_path,
        per_domain=2,
        workers=1,
        offline_charter_check=True,
        call_fn=fake_caller,
    )
    assert calls["n"] == 6
    assert res2["summary"]["overall"]["passed"] == 5

    # Attempting to audit Falcon3 must fail BEFORE any call_fn invocation
    with pytest.raises(CharterRule1Error):
        run_api_thought_audit(
            model_id="tiiuae/Falcon3-7B-Instruct",
            provider="openai_compat",
            split="gcc_new",
            out_dir=tmp_path,
            per_domain=1,
            offline_charter_check=True,
            call_fn=fake_caller,
        )
    assert calls["n"] == 6
