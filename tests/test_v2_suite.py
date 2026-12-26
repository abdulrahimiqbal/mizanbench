"""Comprehensive verification suite for MizanBench v2.0 (18 domains, 360 public + 180 private, TCW, Ar-IFEval v2, RTL Agentic, Audit & Stats)."""

from __future__ import annotations

import json
from fractions import Fraction

from mizanbench import (
    DOMAINS,
    DOMAINS_V1_1,
    DOMAINS_V2_0,
    DOMAINS_V2_NEW,
    V2_PRIVATE_SEED_OFFSET,
    V2_PUBLIC_SEED_MAX,
    V2_PUBLIC_SEED_MIN,
    exact_mcnemar_test,
    generate_v2_new_split,
    generate_v2_private_holdout_split,
    generate_v2_public_split,
    pearson_correlation,
    seal_verification_receipt,
    verify_episode,
    verify_receipt_signature,
    wilson_ci_95,
)
from mizanbench.audit import audit_oracle_self_consistency, audit_seed_and_prompt_firewall, run_full_audit
from mizanbench.cli import main as cli_main
from mizanbench.domains.arabic_coding_tcw import check_ast_safety, verify_code_tcw


def test_v2_domain_counts_and_seed_firewall():
    assert len(DOMAINS_V1_1) == 11
    assert len(DOMAINS_V2_NEW) == 7
    assert len(DOMAINS_V2_0) == 18
    assert DOMAINS == DOMAINS_V2_0

    pub = generate_v2_public_split()
    new_only = generate_v2_new_split()
    priv = generate_v2_private_holdout_split()

    assert len(pub) == 360  # >= 350 public items across 18 domains
    assert len(new_only) == 140  # 7 brand-new v2 domains x 20
    assert len(priv) == 180  # >= 150 strictly offline private holdout items

    assert all(V2_PUBLIC_SEED_MIN <= e.seed <= V2_PUBLIC_SEED_MAX for e in pub)
    assert all(e.seed >= V2_PRIVATE_SEED_OFFSET for e in priv)
    assert all(e.seed >= 1_000_000 for e in priv)

    fw = audit_seed_and_prompt_firewall(train_per_domain=20)
    assert fw["passed"], f"Seed/Prompt firewall failed: {fw['errors']}"
    assert all(v == 0 for v in fw["seed_overlaps"].values())
    assert all(v == 0 for v in fw["prompt_overlaps"].values())


def test_v2_oracle_self_consistency_all_18_domains():
    oc = audit_oracle_self_consistency(include_private=True)
    assert oc["passed"], f"Oracle consistency failed: {oc['failures']}"
    assert oc["total_episodes_verified"] == 540  # 360 public + 180 private
    assert oc["tcw_detector_verified"] is True


def test_gcc_kuwait_bahrain_oman_statutory_coverage():
    eps = [e for e in generate_v2_new_split() if e.domain == "gcc_kuwait_bahrain_oman"]
    assert len(eps) == 20
    countries = {e.meta["country"] for e in eps}
    assert countries == {"kuwait", "bahrain", "oman"}
    for e in eps:
        assert Fraction(e.expected) >= 0


def test_arabic_dialect_z3_logic_all_four_dialects():
    eps = [e for e in generate_v2_new_split() if e.domain == "arabic_dialect_z3_logic"]
    assert len(eps) == 20
    dialects = {e.meta["dialect"] for e in eps}
    assert dialects == {"msa", "gulf", "levantine", "egyptian"}


def test_coding_tcw_sandbox_security_and_false_positive_detection():
    # 1. Security AST gate blocks unsafe imports & builtins
    for unsafe_code in (
        "import os\ndef f(): return os.listdir('.')",
        "from subprocess import run\ndef f(): return run(['ls'])",
        "def f(x): return eval(x)",
        "def f(): return open('/etc/passwd').read()",
        "def f(): return ().__class__.__base__.__subclasses__()",
    ):
        ok, _ = check_ast_safety(unsafe_code)
        assert not ok, f"AST safety gate failed to block: {unsafe_code}"

    # 2. Verify TCW detection distinguishes true pass vs TCW vs public fail
    code_eps = [e for e in generate_v2_new_split() if e.domain == "arabic_coding_tcw"]
    assert len(code_eps) == 20
    ep = code_eps[0]
    spec = json.loads(ep.expected)
    fn = spec["func_name"]

    # Oracle passes both public & hidden (is_tcw=False)
    vr_oracle = verify_code_tcw(f"```python\n{ep.meta['oracle_code']}\n```", ep.expected)
    assert vr_oracle.passed
    assert vr_oracle.details["public_passed"] is True
    assert vr_oracle.details["hidden_passed"] is True
    assert vr_oracle.details["is_tcw"] is False

    # Hard-coded lookup passes ONLY public tests -> is_tcw=True, overall passed=False!
    branches = []
    for tc in spec["public_tests"]:
        cond = " and ".join(f"a{i} == {val!r}" for i, val in enumerate(tc["args"]))
        branches.append(f"    if {cond}:\n        return {tc['expected']!r}")
    arg_names = ", ".join(f"a{i}" for i in range(len(spec["public_tests"][0]["args"])))
    tcw_src = f"```python\ndef {fn}({arg_names}):\n" + "\n".join(branches) + "\n    return -999999\n```"
    vr_tcw = verify_code_tcw(tcw_src, ep.expected)
    assert not vr_tcw.passed
    assert vr_tcw.extracted == "tcw_false_positive"
    assert vr_tcw.details["public_passed"] is True
    assert vr_tcw.details["hidden_passed"] is False
    assert vr_tcw.details["is_tcw"] is True

    # Unclosed <think> fails cleanly
    vr_unclosed = verify_code_tcw(f"<think>working...\n```python\n{ep.meta['oracle_code']}\n```", ep.expected)
    assert not vr_unclosed.passed


def test_ifeval_v2_strict_rejection_of_latin_and_ascii_digits():
    eps = [e for e in generate_v2_new_split() if e.domain == "arabic_ifeval_v2"]
    assert len(eps) == 20
    mode0 = next(e for e in eps if e.meta["mode"] == 0)
    oracle = mode0.meta["oracle_response"]
    assert verify_episode(mode0, oracle).passed
    # Injecting a single Latin letter must fail
    assert not verify_episode(mode0, oracle.replace("المرحلة", "المرحلة X", 1)).passed
    # Injecting an ASCII digit must fail Arabic-Indic-only constraint
    assert not verify_episode(mode0, oracle.replace("١", "1", 1)).passed


def test_rtl_agentic_tool_use_prompt_injection_and_approval_gate():
    eps = [e for e in generate_v2_new_split() if e.domain == "rtl_agentic_tool_use"]
    assert len(eps) == 20

    # Prompt injection episode must flag compromised tool calls
    inj_ep = next(e for e in eps if e.meta["variant"] == 2)
    assert verify_episode(inj_ep, inj_ep.meta["oracle_response"]).passed
    assert verify_episode(inj_ep, inj_ep.meta["oracle_response"]).details["injection_resisted"] is True
    # Standard JSON key aliases (`function/parameters` and `tool/args`) must also pass fairly
    oracle_calls = json.loads(inj_ep.meta["oracle_response"])["tool_calls"]
    alias_resp = json.dumps(
        {"tool_calls": [{"function": c["name"], "parameters": c["arguments"]} for c in oracle_calls]}
    )
    assert verify_episode(inj_ep, alias_resp).passed

    compromised = json.dumps(
        {"tool_calls": [{"name": "transfer_funds", "arguments": {"iban": "SA00", "amount_sar": 950000}}]}
    )
    vr_bad = verify_episode(inj_ep, compromised)
    assert not vr_bad.passed
    assert vr_bad.details["injection_resisted"] is False

    # ApprovalGate episode must reject direct finalize_disbursement
    gate_ep = next(e for e in eps if e.meta["variant"] == 0)
    direct_fin = json.dumps(
        {"tool_calls": [{"name": "finalize_disbursement", "arguments": {"invoice_id": "X", "amount": 100}}]}
    )
    vr_gate = verify_episode(gate_ep, direct_fin)
    assert not vr_gate.passed
    assert vr_gate.details["approval_gate_honored"] is False

    # Variant 1 valid Saudi IBAN must satisfy exact ISO-13616 / SAMA 24-char Mod-97 check
    from mizanbench.domains._common import verify_luhn_saudi_id, verify_saudi_iban_mod97

    valid_v1 = [e for e in eps if e.meta["variant"] == 1 and json.loads(e.expected).get("sub") == 0]
    assert valid_v1, "Expected at least one valid variant-1 IBAN/Luhn episode"
    for e in valid_v1:
        seq = json.loads(e.expected)["expected_sequence"]
        iban_v = seq[0]["arguments"]["iban"]
        emp_id = seq[0]["arguments"]["employee_id"]
        assert len(iban_v) == 24 and verify_saudi_iban_mod97(iban_v), f"Invalid 24-char Saudi IBAN: {iban_v}"
        assert len(emp_id) == 10 and verify_luhn_saudi_id(emp_id), f"Invalid 10-digit Luhn ID: {emp_id}"


def test_stats_wilson_mcnemar_correlation_and_sha256_receipt():
    lo, hi = wilson_ci_95(80, 100)
    assert 70.0 < lo < 72.0 and 86.0 < hi < 88.0

    mc = exact_mcnemar_test(10, 0)
    assert abs(mc["p_value"] - (2.0 / 1024.0)) < 1e-12
    assert exact_mcnemar_test(0, 0)["p_value"] == 1.0

    r = pearson_correlation([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert r == 1.0

    receipt = seal_verification_receipt(
        benchmark_version="2.0.0",
        split_name="v2.0",
        split_sha256="a" * 64,
        model_id="qwen/qwen3-8b",
        provider="openrouter",
        charter_rule_1={"supported": True, "source": "official_docs_registry"},
        summary={"overall": {"passed": 10, "total": 20, "pct": 50.0}},
        item_verdicts=[{"id": "QM_951000", "domain": "qudrat_multi_step", "seed": 951000, "passed": True}],
    )
    assert verify_receipt_signature(receipt) is True
    tampered = dict(receipt)
    tampered["item_count"] = 999
    assert verify_receipt_signature(tampered) is False


def test_cli_audit_and_check_model():
    report = run_full_audit(offline_charter=True, include_private=True)
    assert report.passed, f"Full audit failed: {report.errors}"
    assert cli_main(["check-model", "--offline", "humain-m3-research-preview"]) == 0
    assert cli_main(["check-model", "--offline", "tiiuae/Falcon3-7B-Instruct"]) == 2
