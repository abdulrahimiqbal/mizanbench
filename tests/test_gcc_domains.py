"""Exhaustive verification suite for MizanBench v1.1 Pan-GCC statutory domains (UAE & Qatar)."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction

from mizanbench import (
    DOMAINS_V1_0,
    DOMAINS_V1_1,
    DOMAINS_V1_1_NEW,
    PRIVATE_HOLDOUT_SEED_OFFSET,
    PUBLIC_TEST_SEED_OFFSET,
    TRAIN_SEED_MAX,
    generate_episode,
    generate_gcc_new_split,
    generate_split,
    generate_v1_1_test_split,
    verify_episode,
)
from mizanbench.domains._common import WESTERN_TO_ARABIC

# Exact SHA-256 digest of the canonical 160 v1.0 held-out test episodes (seed_offset=900_000, per_domain=20).
EXPECTED_V1_0_TEST_SHA256 = "f69d8bfc6b13ccafb515c913b2d6e62227999e9cb2266c87cbbfe69e936ffc05"


def test_v1_0_bit_for_bit_preservation():
    assert len(DOMAINS_V1_0) == 8
    assert DOMAINS_V1_1_NEW == (
        "uae_corporate_tax_vat",
        "uae_labor_eosb",
        "qatar_labor_finance",
    )
    assert DOMAINS_V1_1 == DOMAINS_V1_0 + DOMAINS_V1_1_NEW
    assert len(DOMAINS_V1_1) == 11

    v1_0_only = generate_split(per_domain=20, seed_offset=PUBLIC_TEST_SEED_OFFSET, domains=DOMAINS_V1_0)
    full_v1_1 = generate_split(per_domain=20, seed_offset=PUBLIC_TEST_SEED_OFFSET, domains=DOMAINS_V1_1)
    helper_v1_1 = generate_v1_1_test_split()
    new_60 = generate_gcc_new_split()

    assert len(v1_0_only) == 160
    assert len(full_v1_1) == 220
    assert full_v1_1 == helper_v1_1
    assert full_v1_1[:160] == v1_0_only
    assert full_v1_1[160:] == new_60
    assert len(new_60) == 60

    # Verify cryptographic bit-for-bit identity of all 160 original v1.0 test episodes
    payload = json.dumps([e.to_dict() for e in v1_0_only], ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert digest == EXPECTED_V1_0_TEST_SHA256, f"v1.0 test split drifted! Got {digest}"


def test_deterministic_reproducibility_and_zero_leakage():
    assert TRAIN_SEED_MAX == 799_999
    assert PUBLIC_TEST_SEED_OFFSET == 900_000
    assert PRIVATE_HOLDOUT_SEED_OFFSET == 950_000

    # Reproducibility check
    run_a = generate_v1_1_test_split()
    run_b = generate_v1_1_test_split()
    assert run_a == run_b

    # 440 train episodes (40/domain, >300+) vs 220 public test vs 60 private holdout (canonical & direct)
    train_eps = generate_split(per_domain=40, seed_offset=0, domains=DOMAINS_V1_1)
    test_eps = generate_v1_1_test_split()
    holdout_canonical = generate_gcc_new_split(per_domain=20, seed_offset=PRIVATE_HOLDOUT_SEED_OFFSET)
    holdout_direct = generate_split(
        per_domain=20,
        seed_offset=PRIVATE_HOLDOUT_SEED_OFFSET,
        domains=DOMAINS_V1_1_NEW,
    )

    assert len(train_eps) == 440
    assert all(e.seed <= TRAIN_SEED_MAX for e in train_eps)
    assert len(test_eps) == 220
    assert len(holdout_canonical) == 60
    assert len(holdout_direct) == 60

    train_prompts = {e.prompt for e in train_eps}
    test_prompts = {e.prompt for e in test_eps}
    holdout_c_prompts = {e.prompt for e in holdout_canonical}
    holdout_d_prompts = {e.prompt for e in holdout_direct}

    # 100% uniqueness inside the 60 new Pan-GCC public test and 60 private holdout items
    assert len({e.prompt for e in test_eps[160:]}) == 60
    assert len(holdout_c_prompts) == 60
    assert len(holdout_d_prompts) == 60

    # Strict 0% overlap across all pairs of splits
    assert train_prompts.isdisjoint(test_prompts)
    assert train_prompts.isdisjoint(holdout_c_prompts)
    assert train_prompts.isdisjoint(holdout_d_prompts)
    assert test_prompts.isdisjoint(holdout_c_prompts)
    assert test_prompts.isdisjoint(holdout_d_prompts)

    # Seed disjointness for the 3 new domains across all three bands
    train_new_seeds = {e.seed for e in train_eps if e.domain in DOMAINS_V1_1_NEW}
    test_new_seeds = {e.seed for e in test_eps if e.domain in DOMAINS_V1_1_NEW}
    holdout_c_seeds = {e.seed for e in holdout_canonical}
    assert train_new_seeds.isdisjoint(test_new_seeds)
    assert train_new_seeds.isdisjoint(holdout_c_seeds)
    assert test_new_seeds.isdisjoint(holdout_c_seeds)


def test_uae_corporate_tax_vat_statutory_boundaries():
    # Sweep 120 episodes on public test band to exercise every statutory boundary & regime
    eps = [generate_episode("uae_corporate_tax_vat", 980_000 + i) for i in range(120)]

    # 1. Standard CT <= 375,000 (-> 0) vs > 375,000 (-> 9% on excess)
    std_eps = [e for e in eps if e.meta["regime"] == "standard_ct_deductibility"]
    below_375 = [e for e in std_eps if e.meta["below_or_equal_375k"]]
    above_375 = [e for e in std_eps if not e.meta["below_or_equal_375k"]]
    assert below_375 and above_375
    for e in below_375:
        assert e.meta["taxable_income"] <= 375_000
        assert e.expected == "0"
    for e in above_375:
        ti = e.meta["taxable_income"]
        assert ti > 375_000
        assert Fraction(e.expected) == Fraction(9, 100) * (ti - 375_000)

    # 2. Small Business Relief (Art. 21): Revenue <= 3M (-> 0, including exact 3,000,000) vs > 3M (-> >0)
    sbr_eps = [e for e in eps if e.meta["regime"] == "small_business_relief"]
    sbr_yes = [e for e in sbr_eps if e.meta["sbr_eligible"]]
    sbr_no = [e for e in sbr_eps if not e.meta["sbr_eligible"]]
    assert sbr_yes and sbr_no
    assert any(e.meta["revenue"] == 3_000_000 for e in sbr_yes)
    for e in sbr_yes:
        assert e.meta["revenue"] <= 3_000_000
        assert e.expected == "0"
    for e in sbr_no:
        assert e.meta["revenue"] > 3_000_000
        assert Fraction(e.expected) > 0

    # 3. Free Zone QFZP Qualifying (0%) + Domestic PE (9% from first dirham, NO 375k exemption!)
    fz_eps = [e for e in eps if e.meta["regime"] == "free_zone_qualifying_split"]
    pe_under = [e for e in fz_eps if e.meta["pe_below_375k"]]
    pe_over = [e for e in fz_eps if not e.meta["pe_below_375k"]]
    assert pe_under and pe_over
    for e in fz_eps:
        pe_ti = e.meta["pe_taxable_income"]
        assert Fraction(e.expected) == Fraction(9, 100) * pe_ti

    # 4. QFZP De Minimis cap: min(5% * total_rev, 5,000,000)
    dm_eps = [e for e in eps if e.meta["regime"] == "free_zone_de_minimis"]
    cases = {e.meta["de_minimis_case"] for e in dm_eps}
    assert cases == {"pass_de_minimis", "breach_5pct_cap", "breach_5m_abs_cap"}
    for e in dm_eps:
        cap = min(Fraction(5, 100) * e.meta["total_revenue"], Fraction(5_000_000))
        if e.meta["passes_de_minimis"]:
            assert Fraction(e.meta["non_qualifying_revenue"]) <= cap
            assert e.expected == "0"
        else:
            assert Fraction(e.meta["non_qualifying_revenue"]) > cap
            assert Fraction(e.expected) > 0

    # 5. UAE 5% VAT inverse extraction + credit note: includes both integers and exact reduced Fractions
    vat_eps = [e for e in eps if e.meta["regime"] == "uae_vat_inverse_credit_net"]
    assert any("/" in e.expected for e in vat_eps), "Expected exact reduced Fraction cases in UAE 5% VAT"
    assert any("/" not in e.expected for e in vat_eps), "Expected exact integer cases in UAE 5% VAT"
    for e in vat_eps:
        assert Fraction(e.expected) > 0

    # Canonical 20-item public split covers all 5 variants evenly (4 each)
    pub_20 = [generate_episode("uae_corporate_tax_vat", 980_000 + i) for i in range(20)]
    for v in range(5):
        assert sum(1 for e in pub_20 if e.meta["variant"] == v) == 4


def test_uae_labor_eosb_statutory_boundaries():
    eps = [generate_episode("uae_labor_eosb", 990_000 + i) for i in range(120)]

    # 1. < 1 year direct AND via unpaid leave -> strictly 0 AED
    u1_direct = [e for e in eps if e.meta["regime"] == "under_one_year_direct"]
    u1_unpaid = [e for e in eps if e.meta["regime"] == "under_one_year_via_unpaid_leave"]
    assert u1_direct and u1_unpaid
    for e in u1_direct + u1_unpaid:
        assert e.expected == "0"
    for e in u1_unpaid:
        assert e.meta["calendar_days"] > 365
        assert e.meta["net_days"] < 365

    # 2. 1-5 years pro-rata + voluntary resignation (no reduction under Decree-Law 33)
    v1_eps = [e for e in eps if e.meta["regime"] == "one_to_five_years_resignation"]
    assert v1_eps
    for e in v1_eps:
        assert 1 <= e.meta["years"] <= 4
        assert Fraction(e.expected) > 0

    # 3. > 5 years package extraction (basic wage extracted from total package minus allowances)
    v2_eps = [e for e in eps if e.meta["regime"] == "over_five_years_package_extract"]
    assert v2_eps
    for e in v2_eps:
        basic = e.meta["basic_wage"]
        total_years = Fraction(e.meta["years"]) + Fraction(e.meta["months"], 12)
        expected_val = (Fraction(5 * 21) + (total_years - Fraction(5)) * Fraction(30)) * Fraction(basic, 30)
        assert Fraction(e.expected) == expected_val

    # 4. Day-level unpaid leave exclusion (365-day year): both crossing below 5 yrs & staying above 5 yrs + exact Fractions
    v3_eps = [e for e in eps if e.meta["regime"] == "unpaid_leave_days_365"]
    assert any(e.meta["crossed_below_five_years"] for e in v3_eps)
    assert any(not e.meta["crossed_below_five_years"] for e in v3_eps)
    assert any("/" in e.expected for e in v3_eps), "Expected exact reduced Fraction cases in 365-day unpaid leave"

    # 5. Strict 2-year basic-wage statutory cap (24 * basic): mix of capped and uncapped high-tenure cases
    v4_eps = [e for e in eps if e.meta["regime"] == "two_year_statutory_cap"]
    capped = [e for e in v4_eps if e.meta["cap_triggered"]]
    uncapped = [e for e in v4_eps if not e.meta["cap_triggered"]]
    assert capped and uncapped
    for e in capped:
        assert e.meta["years"] >= 27
        assert Fraction(e.expected).denominator == 1
        assert int(e.expected) % 24 == 0  # Strictly 24 * basic_monthly
    for e in uncapped:
        assert 20 <= e.meta["years"] <= 24
        assert Fraction(e.expected) > 0

    # Canonical 20-item public split covers all 5 variants evenly (4 each)
    pub_20 = [generate_episode("uae_labor_eosb", 990_000 + i) for i in range(20)]
    for v in range(5):
        assert sum(1 for e in pub_20 if e.meta["variant"] == v) == 4


def test_qatar_labor_finance_statutory_boundaries():
    eps = [generate_episode("qatar_labor_finance", 1_000_000 + i) for i in range(120)]

    # 1. Qatar Law No. 14 Art. 54: < 1 yr (-> 0) vs >= 1 yr (flat 3 weeks / 21 days/yr even beyond 5 yrs)
    q_under = [e for e in eps if e.meta["regime"] == "qatar_eosb_under_one_year"]
    q_over = [e for e in eps if e.meta["regime"] == "qatar_eosb_flat_3_weeks"]
    assert q_under and q_over
    for e in q_under:
        assert e.meta["months"] < 12
        assert e.expected == "0"
    for e in q_over:
        assert e.meta["years"] >= 6
        assert Fraction(e.expected) > 0

    # 2. Contractual vs. statutory floor trap: 2 weeks (void -> 21d override) vs 4 weeks (valid -> 28d)
    floor_eps = [e for e in eps if e.meta["regime"] == "qatar_contract_vs_statutory_floor"]
    overridden = [e for e in floor_eps if e.meta["statutory_override"]]
    contractual = [e for e in floor_eps if not e.meta["statutory_override"]]
    assert overridden and contractual
    for e in overridden:
        assert e.meta["contract_weeks"] == 2
        assert e.meta["effective_days_per_year"] == 21
    for e in contractual:
        assert e.meta["contract_weeks"] == 4
        assert e.meta["effective_days_per_year"] == 28

    # 3. Qatar Law No. 24 10% corporate tax on non-GCC foreign share only
    tax_eps = [e for e in eps if e.meta["regime"] == "qatar_10pct_foreign_share_tax"]
    assert tax_eps
    for e in tax_eps:
        assert e.meta["qatari_pct"] + e.meta["gcc_pct"] + e.meta["foreign_pct"] == 100
        assert Fraction(e.expected) > 0

    # 4. QFC 10% corporate tax on local-source profits + proportional overhead (includes exact Fractions)
    qfc_eps = [e for e in eps if e.meta["regime"] == "qfc_local_source_tax"]
    assert qfc_eps
    assert any("/" in e.expected for e in qfc_eps), "Expected exact reduced Fraction cases in QFC overhead split"
    for e in qfc_eps:
        assert Fraction(e.expected) > 0

    # 5. Qatar 5% WHT + exempt hardware + retention initial & post-release
    wht_init = [e for e in eps if e.meta["regime"] == "qatar_wht_initial_settlement"]
    wht_rel = [e for e in eps if e.meta["regime"] == "qatar_wht_after_retention_release"]
    assert wht_init and wht_rel
    for e in wht_init + wht_rel:
        assert Fraction(e.expected) > 0

    # Canonical 20-item public split covers all 5 variants evenly (4 each)
    pub_20 = [generate_episode("qatar_labor_finance", 1_000_000 + i) for i in range(20)]
    for v in range(5):
        assert sum(1 for e in pub_20 if e.meta["variant"] == v) == 4


def test_round_trip_western_arabic_indic_and_zero_float_strictness():
    # Test all 60 new public test episodes + 240 additional episodes across all 3 new domains
    eps = generate_gcc_new_split() + generate_split(
        per_domain=80,
        seed_offset=10_000,
        domains=DOMAINS_V1_1_NEW,
    )
    assert len(eps) == 300

    ar_digit_count = 0
    non_terminating_checked = 0
    for ep in eps:
        assert ep.verifier_type == "exact"
        if ep.meta.get("arabic_digits"):
            ar_digit_count += 1

        # 1. Standard Western FINAL_ANSWER round-trip
        res_west = verify_episode(ep, f"نحسب خطوة بخطوة...\nFINAL_ANSWER: {ep.expected}")
        assert res_west.passed, f"{ep.id} Western round-trip failed: {res_west.feedback}"

        # 2. Arabic-Indic numeral (٠-٩) round-trip
        ar_ans = ep.expected.translate(WESTERN_TO_ARABIC)
        res_ar = verify_episode(ep, f"الإجابة النهائية هي:\nFINAL_ANSWER: {ar_ans}")
        assert res_ar.passed, f"{ep.id} Arabic-Indic round-trip failed ({ar_ans}): {res_ar.feedback}"

        # 3. For exact reduced fractions, verify LaTeX \dfrac{p}{q} passes and rounded float fails
        if "/" in ep.expected:
            num, den = ep.expected.split("/")
            res_latex = verify_episode(ep, rf"FINAL_ANSWER: \dfrac{{{num}}}{{{den}}}")
            assert res_latex.passed, f"{ep.id} LaTeX fraction failed: {res_latex.feedback}"
            val = Fraction(ep.expected)
            # Check non-terminating decimal denominators (factors other than 2 and 5) reject 2-decimal rounding
            d = val.denominator
            while d % 2 == 0:
                d //= 2
            while d % 5 == 0:
                d //= 5
            if d > 1:
                approx = f"{float(val):.2f}"
                assert not verify_episode(ep, f"FINAL_ANSWER: {approx}").passed
                non_terminating_checked += 1

    # Confirm ~45% Arabic-Indic mixing rate (generous statistical window [0.30, 0.60])
    ar_ratio = ar_digit_count / len(eps)
    assert 0.30 <= ar_ratio <= 0.60, f"Arabic-Indic ratio out of expected ~45% range: {ar_ratio:.3f}"
    assert non_terminating_checked >= 10, "Expected >=10 non-terminating exact Fraction checks"
