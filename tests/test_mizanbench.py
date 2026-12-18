"""Core verification tests for MizanBench v1.0 procedural gym, verifiers, and CoT analyzer."""

from __future__ import annotations

import json

from mizanbench import (
    DOMAINS,
    analyze_cot_language,
    generate_split,
    verify_episode,
    verify_exact_rational,
    verify_lean4_proof,
)


def test_disjoint_train_and_test_splits_zero_leakage():
    train_eps = generate_split(per_domain=25, seed_offset=0)
    test_eps = generate_split(per_domain=20, seed_offset=900_000)
    assert len(train_eps) == 25 * len(DOMAINS)
    assert len(test_eps) == 20 * len(DOMAINS)
    train_prompts = {e.prompt for e in train_eps}
    test_prompts = {e.prompt for e in test_eps}
    assert train_prompts.isdisjoint(test_prompts), "Leakage detected between train and held-out test splits!"


def test_exact_episodes_round_trip():
    test_eps = generate_split(per_domain=5, seed_offset=900_000)
    for ep in test_eps:
        if ep.verifier_type == "exact":
            res = verify_episode(ep, f"الحل خطوة بخطوة...\nFINAL_ANSWER: {ep.expected}")
            assert res.passed, f"{ep.id} failed round-trip: {res.feedback}"


def test_exact_rational_arabic_digits_and_latex():
    assert verify_exact_rational("FINAL_ANSWER: ٣٨١٥٠", "38150").passed
    assert verify_exact_rational(r"FINAL_ANSWER: \dfrac{7}{12}", "7/12").passed
    assert verify_exact_rational(r"الإجابة \boxed{60,000}", "60000").passed
    assert not verify_exact_rational("FINAL_ANSWER: 90000", "60000").passed


def test_ifeval_strictness():
    spec = json.dumps(
        {
            "exact_bullets": 2,
            "required_words": ["الرياض", "التقنية"],
            "forbidden_words": ["الاستيراد"],
            "exact_ending": "انتهى.",
        },
        ensure_ascii=False,
    )
    from mizanbench.gym import verify_ifeval_constraints

    ok = "- تقود الرياض مبادرات التقنية.\n- تتوسع البنية الرقمية.\nانتهى."
    bad = "- تقود الرياض الاستيراد والتقنية.\n- نقطة ثانية.\nانتهى."
    assert verify_ifeval_constraints(ok, spec).passed
    assert not verify_ifeval_constraints(bad, spec).passed


def test_lean_anti_cheat_without_binary():
    res = verify_lean4_proof(
        "```lean\ntheorem foo : 1 = 1 := by sorry\n```",
        header_code="",
        required_signature="theorem foo : 1 = 1",
    )
    assert not res.passed
    assert "sorry" in res.feedback.lower()


def test_cot_language_analyzer():
    en_cot = analyze_cot_language("Let us calculate 15% VAT on 1000 SAR = 150 SAR.")
    ar_cot = analyze_cot_language("نحسب ضريبة القيمة المضافة بنسبة ١٥٪ على ١٠٠٠ ريال فتكون ١٥٠ ريالاً.")
    assert en_cot["ar_ratio"] < 0.05
    assert ar_cot["ar_ratio"] > 0.90
