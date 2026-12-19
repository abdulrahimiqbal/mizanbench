"""Unit tests for Track 1 ("Thinking in Arabic") rewards, corpus pairing, analysis, and tokenizer export."""

from __future__ import annotations

import json
import math
from pathlib import Path

from mizanbench.gym import Episode, generate_episode
from mizanbench.training.ablation_analysis import (
    classify_abjad_failure,
    compare_pair,
    exact_mcnemar_p,
    paired_flips,
    summarize_arm_metrics,
)
from mizanbench.training.build_think_corpus import (
    build_abjad_en_think,
    build_ifeval_paired_thinks,
    clean_arabic_think_body,
    format_think_pair,
)
from mizanbench.training.rewards import (
    compute_think_reward,
    parse_think_response,
    verify_think_episode,
)
from mizanbench.training.tokenizer_export import clean_fast_tokenizer_config


def test_parse_think_well_formed_and_truncated():
    raw = "<think>\nنحسب المجموع الكلي للضريبة خطوة بخطوة بدقة تامة.\n</think>\nالإجابة النهائية هي 1150.\nFINAL_ANSWER: 1150"
    parsed = parse_think_response(raw)
    assert parsed.has_open_think
    assert parsed.has_closed_think
    assert parsed.think_block_count == 1
    assert parsed.think_lang["ar_ratio"] == 1.0
    assert "FINAL_ANSWER: 1150" in parsed.visible_answer

    # Truncated unclosed <think> must NOT leak visible answer
    trunc = "<think>\nنحسب خطوة ١ ثم نصل إلى FINAL_ANSWER: 1150 ولكن النص انقطع"
    parsed_t = parse_think_response(trunc)
    assert parsed_t.has_open_think
    assert not parsed_t.has_closed_think
    assert parsed_t.visible_answer == ""

    # Direct response without <think> (Base model)
    direct = "الحل المباشر هو 1150.\nFINAL_ANSWER: 1150"
    parsed_d = parse_think_response(direct)
    assert not parsed_d.has_open_think
    assert not parsed_d.has_closed_think
    assert parsed_d.think_text == ""
    assert parsed_d.visible_answer == direct


def test_compute_think_reward_symmetric_ar_and_en():
    ep = Episode(
        id="ZF_000001",
        domain="saudi_zatca_finance",
        seed=1,
        prompt="احسب ضريبة القيمة المضافة ١٥٪ على ١٠٠٠ ريال.",
        expected="1150",
        verifier_type="exact",
    )

    ar_good = (
        "<think>\nنحسب ضريبة القيمة المضافة السعودية بنسبة خمسة عشر بالمئة على ألف ريال، "
        "فتكون الضريبة مئة وخمسين ريالاً، والمجموع الكلي ألف ومئة وخمسون ريالاً.\n</think>\n"
        "الإجابة النهائية هي 1150.\nFINAL_ANSWER: 1150"
    )
    en_good = (
        "<think>\nLet us calculate the 15 percent Saudi VAT on 1000 riyals step by step. "
        "Fifteen percent of 1000 is 150, so the exact total invoice amount is 1150.\n</think>\n"
        "الإجابة النهائية هي 1150.\nFINAL_ANSWER: 1150"
    )

    # Arm 3 (Native-AR) rewards Arabic think purity and rejects English think purity
    r_ar_on_ar = compute_think_reward(ep, ar_good, target_think_lang="ar")
    r_ar_on_en = compute_think_reward(ep, en_good, target_think_lang="ar")
    assert r_ar_on_ar.passed and r_ar_on_ar.purity_met
    assert math.isclose(r_ar_on_ar.total, 1.20, rel_tol=1e-6)
    assert r_ar_on_en.passed and (not r_ar_on_en.purity_met)
    assert math.isclose(r_ar_on_en.total, 1.05, rel_tol=1e-6)

    # Arm 2 (English-Pivot) rewards English think purity symmetrically
    r_en_on_en = compute_think_reward(ep, en_good, target_think_lang="en")
    r_en_on_ar = compute_think_reward(ep, ar_good, target_think_lang="en")
    assert r_en_on_en.passed and r_en_on_en.purity_met
    assert math.isclose(r_en_on_en.total, 1.20, rel_tol=1e-6)
    assert r_en_on_ar.passed and (not r_en_on_ar.purity_met)
    assert math.isclose(r_en_on_ar.total, 1.05, rel_tol=1e-6)

    # Anti-reward-hacking: 1-word Arabic <think> must NOT earn purity reward
    hacked = "<think>حسناً</think>\nFINAL_ANSWER: 1150"
    r_hack = compute_think_reward(ep, hacked, target_think_lang="ar")
    assert r_hack.passed
    assert not r_hack.purity_met
    assert r_hack.r_purity == 0.0

    # Unclosed <think> containing the answer must fail verifier
    unclosed = "<think>\nنحسب بدقة تامة حتى نصل إلى FINAL_ANSWER: 1150"
    r_unc = compute_think_reward(ep, unclosed, target_think_lang="ar")
    assert not r_unc.passed
    assert r_unc.r_verifier == 0.0


def test_ifeval_verified_strictly_outside_think():
    spec = json.dumps(
        {
            "exact_bullets": 2,
            "required_words": ["الرياض", "التقنية"],
            "forbidden_words": ["الاستيراد"],
            "exact_ending": "انتهى.",
        },
        ensure_ascii=False,
    )
    ep = Episode(
        id="IF_000001",
        domain="arabic_ifeval_constraints",
        seed=1,
        prompt="ملخص",
        expected=spec,
        verifier_type="ifeval",
    )
    # Forbidden word mentioned in `<think>` as a reminder must NOT fail visible output check!
    resp = (
        "<think>\nنلتزم بكتابة نقطتين بالضبط وتجنب كلمة الاستيراد تماماً في النص النهائي.\n</think>\n"
        "- تقود الرياض مبادرات التقنية الحديثة.\n- تتوسع البنية الرقمية بخطوات ثابتة.\nانتهى."
    )
    vr, parsed = verify_think_episode(ep, resp)
    assert vr.passed
    assert parsed.has_closed_think
    rew = compute_think_reward(ep, resp, target_think_lang="ar")
    assert rew.passed and rew.purity_met and math.isclose(rew.total, 1.20, rel_tol=1e-6)


def test_paired_corpus_helpers_and_abjad_en_think():
    # Clean LaTeX -> Arabic purity
    dirty = r"نحسب $3 \times 4 = 12$ و $\frac{12}{2} = 6$ ريال SAR مع VAT"
    cleaned = clean_arabic_think_body(dirty)
    assert "SAR" not in cleaned and "VAT" not in cleaned and r"\times" not in cleaned

    # Deterministic Abjad EN think has >= 0.90 Latin ratio
    ep = generate_episode("arabic_orthography_abjad", 42)
    en_think = build_abjad_en_think(ep.prompt, "", ep.expected)
    assert en_think
    ar_think = "نهجّئ كل كلمة حرفاً بحرف بالعربية ونجمع القيم العددية بدقة تامة حتى نحصل على الناتج الصحيح تماماً."
    vis = f"الإجابة النهائية هي {ep.expected}.\nFINAL_ANSWER: {ep.expected}"
    row_ar, row_en = format_think_pair(
        ep.prompt,
        ar_think,
        en_think,
        vis,
        domain=ep.domain,
        expected=ep.expected,
        verifier_type="exact",
    )
    assert row_ar["meta"]["think_ar_ratio"] >= 0.90
    assert row_en["meta"]["think_en_ratio"] >= 0.90

    # Deterministic IFEval paired thinks
    ifeval_ep = generate_episode("arabic_ifeval_constraints", 10)
    ar_t, en_t = build_ifeval_paired_thinks(ifeval_ep.prompt, "- بند ١\n- بند ٢\nانتهى الملخص.")
    assert len(ar_t) >= 40 and len(en_t) >= 40


def test_mcnemar_and_ablation_metrics():
    assert math.isclose(exact_mcnemar_p(0, 0), 1.0)
    assert math.isclose(exact_mcnemar_p(6, 0), 2 * (1 / 64), rel_tol=1e-6)
    assert exact_mcnemar_p(58, 5) < 1e-10

    base = [{"id": "1", "passed": False}, {"id": "2", "passed": True}, {"id": "3", "passed": False}]
    cand = [{"id": "1", "passed": True}, {"id": "2", "passed": True}, {"id": "3", "passed": True}]
    assert paired_flips(base, cand) == (2, 0, 3)

    abjad_en_fail = {
        "passed": False,
        "extracted": "999",
        "truncated": False,
        "response": "<think>Let us transliterate Riyadh to English letters and add values.</think>\nFINAL_ANSWER: 999",
    }
    assert classify_abjad_failure(abjad_en_fail) == "cross_lingual_transliteration_or_en_cot"

    # End-to-end summary + comparison smoke test
    s_dummy = {
        "tag": "arm3_think_ar_grpo",
        "gen_duration_s": 10.0,
        "benchmarks": {
            "arab_rlvr_test": {"passed": 2, "total": 2, "pct": 100.0, "by_domain": {"arabic_orthography_abjad": {"passed": 1, "total": 1, "pct": 100.0}, "saudi_zatca_finance": {"passed": 1, "total": 1, "pct": 100.0}}},
            "arabic_gsm8k_verified": {"passed": 1, "total": 1, "pct": 100.0},
            "armath_test": {"passed": 1, "total": 1, "pct": 100.0},
            "arabic_exams": {"passed": 1, "total": 1, "pct": 100.0},
        },
    }
    t_dummy = {
        "arab_rlvr_test": [
            {"id": "AO_1", "domain": "arabic_orthography_abjad", "passed": True, "completion_tokens": 100, "think_tokens": 80, "visible_tokens": 20, "truncated": False, "response": "<think>نهجّئ الكلمة العربية حرفاً بحرف بدقة تامة تماماً.</think>\nFINAL_ANSWER: 10"},
            {"id": "ZF_1", "domain": "saudi_zatca_finance", "passed": True, "completion_tokens": 120, "think_tokens": 90, "visible_tokens": 30, "truncated": False, "response": "<think>نحسب ضريبة القيمة المضافة السعودية خطوة بخطوة بدقة.</think>\nFINAL_ANSWER: 115"},
        ],
        "arabic_gsm8k_verified": [{"id": "G1", "passed": True, "completion_tokens": 80, "think_tokens": 60, "visible_tokens": 20, "truncated": False, "response": "<think>نجمع القيم بدقة تامة للوصول إلى الجواب الصحيح.</think>\nFINAL_ANSWER: 5"}],
        "armath_test": [{"id": "A1", "passed": True, "completion_tokens": 60, "think_tokens": 40, "visible_tokens": 20, "truncated": False, "response": "<think>نطرح العددين بشكل مباشر وصحيح تماماً.</think>\nFINAL_ANSWER: 2"}],
        "arabic_exams": [{"id": "E1", "passed": True}],
    }
    m = summarize_arm_metrics(s_dummy, t_dummy)
    assert m["macro_avg_pct"] == 100.0
    assert m["efficiency"]["tokens_per_solved_item"] == 90.0
    assert m["think_metrics"]["mean_think_ar_pct"] == 100.0
    assert m["errors"]["abjad"]["error_pct"] == 0.0
    cmp_res = compare_pair("Base", "Think-AR", t_dummy, t_dummy)
    assert all(s["mcnemar_p"] == 1.0 for s in cmp_res["slices"])


def test_clean_fast_tokenizer_config(tmp_path: Path):
    cfg_path = tmp_path / "tokenizer_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "sp_model_kwargs": {"add_dummy_prefix": True},
                "chat_template": "{{ messages }}",
                "bos_token": "<s>",
                "eos_token": "</s>",
            }
        ),
        encoding="utf-8",
    )
    cleaned = clean_fast_tokenizer_config(cfg_path)
    assert cleaned["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert "sp_model_kwargs" not in cleaned
    assert cleaned["chat_template"] == "{{ messages }}"
