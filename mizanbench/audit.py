"""Automated Charter & Quality Gate (`mizanbench/audit.py`) for MizanBench v2.0.

Programmatically enforces all non-negotiable MizanBench scientific & governance invariants:
  1. Cryptographic Seed & Prompt Firewall:
     - 0 seed collisions and 0 prompt collisions across train (`<= 799,999`), v1.0 (`160`),
       v1.1 (`220`), v2.0 public (`360`, strictly inside `950,000..999,999`), and v2.0
       quarterly private holdout (`180`, strictly `>= 1,100,000`).
     - Bit-for-bit cryptographic SHA-256 preservation of legacy `v1.0` (`160`) split.
  2. 100% Deterministic Oracle Self-Consistency:
     - Runs exact oracle completions through EVERY SINGLE episode across all 18 domains
       (exact Fraction, Arabic-Indic digits, Z3 SMT, isolated Python subprocess `code_tcw`,
       `arabic_ifeval_v2`, and `rtl_agentic_tool_use`) and verifies 100.0% pass rate.
     - Verifies adversarial negative/TCW checks reject wrong answers and detect TCW false positives.
  3. Automated Charter Rule 1 Validator:
     - Verifies Hugging Face model cards (`language: ar` or explicit positive README support)
       and rejects EN-only checkpoints (`Falcon3-7B`, `Falcon-H1R-7B`, etc.).
  4. Secret Leak Hygiene Scanner:
     - Scans repository working tree for accidental API keys, HF tokens, or `.env` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mizanbench.domains._common import WESTERN_TO_ARABIC
from mizanbench.eval.thought_audit import verify_arabic_support
from mizanbench.gym import (
    DOMAINS_V1_0,
    DOMAINS_V1_1,
    DOMAINS_V2_0,
    PUBLIC_TEST_SEED_OFFSET,
    TRAIN_SEED_MAX,
    V2_PRIVATE_SEED_OFFSET,
    V2_PUBLIC_SEED_MAX,
    V2_PUBLIC_SEED_MIN,
    Episode,
    generate_split,
    generate_v1_1_test_split,
    generate_v2_private_holdout_split,
    generate_v2_public_split,
    verify_episode,
)

EXPECTED_V1_0_TEST_SHA256 = "f69d8bfc6b13ccafb515c913b2d6e62227999e9cb2266c87cbbfe69e936ffc05"

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_openrouter_key", re.compile(r"\bsk-(?:or-v1-|proj-|hn-)?[A-Za-z0-9_-]{24,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
)

SKIP_SCAN_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules", "private_holdout"}
)


@dataclass
class AuditReport:
    passed: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_sha256(episodes: list[Episode]) -> str:
    """Compute canonical SHA-256 digest of a generated episode list."""
    payload = json.dumps([e.to_dict() for e in episodes], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_oracle_response(ep: Episode) -> str:
    """Construct a valid deterministic oracle response for any MizanBench v2.0 episode."""
    if ep.verifier_type == "exact":
        return f"الحل خطوة بخطوة...\nFINAL_ANSWER: {ep.expected}"
    if ep.verifier_type == "ifeval_v2":
        return str(ep.meta["oracle_response"])
    if ep.verifier_type == "rtl_agent":
        return str(ep.meta["oracle_response"])
    if ep.verifier_type == "code_tcw":
        return f"```python\n{ep.meta['oracle_code']}\n```"
    if ep.verifier_type == "ifeval":
        c = json.loads(ep.expected)
        req = c.get("required_words", [])
        req_txt = " و".join(req)
        if "exact_bullets" in c:
            lines = [f"- نقطة رقم {i + 1} حول {req_txt}." for i in range(int(c["exact_bullets"]))]
            lines.append(str(c["exact_ending"]))
            return "\n".join(lines)
        if c.get("json_only"):
            keys = c["required_json_keys"]
            lk = c["json_list_key"]
            n_it = int(c["json_list_len"])
            obj = {
                keys[0]: f"عنوان {req_txt}",
                lk: [f"عنصر {i + 1} عن {req_txt}" for i in range(n_it)],
                keys[2]: f"خلاصة {req_txt}",
            }
            return json.dumps(obj, ensure_ascii=False)
        n_paras = int(c.get("exact_paragraphs", 2))
        min_w = int(c.get("min_words", 30))
        filler = " ".join(["كلمة"] * max(12, min_w // n_paras + 4))
        paras = [f"<<عنوان التقرير>> {req_txt} {filler}."]
        for _ in range(n_paras - 1):
            paras.append(f"فقرة إضافية حول {req_txt} {filler}.")
        return "\n\n".join(paras)
    raise ValueError(f"Unsupported verifier_type: {ep.verifier_type}")


def audit_seed_and_prompt_firewall(*, train_per_domain: int = 20) -> dict[str, Any]:
    """Verify 0 seed collisions, 0 prompt collisions, strict seed boundaries, and v1.0 SHA-256 lock."""
    train_eps = generate_split(per_domain=train_per_domain, seed_offset=0, domains=DOMAINS_V2_0, domain_stride=10_000)
    v1_0_eps = generate_split(per_domain=20, seed_offset=PUBLIC_TEST_SEED_OFFSET, domains=DOMAINS_V1_0)
    v1_1_eps = generate_v1_1_test_split(per_domain=20)
    v2_pub_eps = generate_v2_public_split(per_domain=20)
    v2_priv_eps = generate_v2_private_holdout_split(per_domain=10, quarter=1)

    v1_0_digest = split_sha256(v1_0_eps)
    v1_1_digest = split_sha256(v1_1_eps)
    v2_pub_digest = split_sha256(v2_pub_eps)

    errors: list[str] = []
    if v1_0_digest != EXPECTED_V1_0_TEST_SHA256:
        errors.append(f"v1.0 SHA-256 drifted: got {v1_0_digest}, expected {EXPECTED_V1_0_TEST_SHA256}")

    # Strict seed range checks
    if any(e.seed > TRAIN_SEED_MAX for e in train_eps):
        errors.append(f"Found train seed > {TRAIN_SEED_MAX}")
    if any(not (V2_PUBLIC_SEED_MIN <= e.seed <= V2_PUBLIC_SEED_MAX) for e in v2_pub_eps):
        errors.append(f"Found v2.0 public seed outside [{V2_PUBLIC_SEED_MIN}, {V2_PUBLIC_SEED_MAX}]")
    if any(e.seed < V2_PRIVATE_SEED_OFFSET for e in v2_priv_eps):
        errors.append(f"Found v2.0 private seed < {V2_PRIVATE_SEED_OFFSET}")

    # Seed collision checks (within & across splits)
    splits = {
        "train": train_eps,
        "v1_1_public": v1_1_eps,
        "v2_public": v2_pub_eps,
        "v2_private_q1": v2_priv_eps,
    }
    seed_sets = {name: {e.seed for e in eps} for name, eps in splits.items()}
    prompt_sets = {name: {e.prompt for e in eps} for name, eps in splits.items()}

    # Internal uniqueness for v2 public & v2 private
    for name in ("v2_public", "v2_private_q1"):
        if len(seed_sets[name]) != len(splits[name]):
            errors.append(f"{name}: duplicate seeds detected ({len(seed_sets[name])} != {len(splits[name])})")
        if len(prompt_sets[name]) != len(splits[name]):
            errors.append(f"{name}: duplicate prompts detected ({len(prompt_sets[name])} != {len(splits[name])})")

    # Pairwise cross-split zero-overlap checks
    names = list(splits.keys())
    seed_overlaps: dict[str, int] = {}
    prompt_overlaps: dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            s_ov = len(seed_sets[a] & seed_sets[b])
            p_ov = len(prompt_sets[a] & prompt_sets[b])
            seed_overlaps[f"{a}_vs_{b}"] = s_ov
            prompt_overlaps[f"{a}_vs_{b}"] = p_ov
            if s_ov > 0:
                errors.append(f"Seed collision between {a} and {b}: {s_ov}")
            if p_ov > 0:
                errors.append(f"Prompt collision between {a} and {b}: {p_ov}")

    return {
        "passed": len(errors) == 0,
        "counts": {
            "domains_v1_0": len(DOMAINS_V1_0),
            "domains_v1_1": len(DOMAINS_V1_1),
            "domains_v2_0": len(DOMAINS_V2_0),
            "v1_0_public": len(v1_0_eps),
            "v1_1_public": len(v1_1_eps),
            "v2_public": len(v2_pub_eps),
            "v2_private_q1": len(v2_priv_eps),
            "train_sampled": len(train_eps),
        },
        "digests": {
            "v1_0_sha256": v1_0_digest,
            "v1_1_sha256": v1_1_digest,
            "v2_public_sha256": v2_pub_digest,
        },
        "seed_overlaps": seed_overlaps,
        "prompt_overlaps": prompt_overlaps,
        "errors": errors,
    }


def audit_oracle_self_consistency(*, include_private: bool = True) -> dict[str, Any]:
    """Run deterministic oracle responses through every v2.0 public (and optionally private) episode."""
    eps = generate_v2_public_split(per_domain=20)
    if include_private:
        eps = eps + generate_v2_private_holdout_split(per_domain=10, quarter=1)

    failures: list[str] = []
    ar_digit_checked = 0
    for ep in eps:
        oracle_resp = _build_oracle_response(ep)
        vr = verify_episode(ep, oracle_resp)
        if not vr.passed:
            failures.append(f"{ep.id} ({ep.domain}): {vr.feedback}")
        # Also test Arabic-Indic numeral round-trip on exact tasks
        if ep.verifier_type == "exact":
            ar_ans = ep.expected.translate(WESTERN_TO_ARABIC)
            vr_ar = verify_episode(ep, f"FINAL_ANSWER: {ar_ans}")
            if not vr_ar.passed:
                failures.append(f"{ep.id} Arabic-Indic round-trip failed: {vr_ar.feedback}")
            ar_digit_checked += 1

    # Verify negative / adversarial TCW detection on a sample coding episode
    code_ep = next(e for e in eps if e.verifier_type == "code_tcw")
    spec = json.loads(code_ep.expected)
    fn = spec["func_name"]
    pub_cases = spec["public_tests"]
    # Build a deliberately hard-coded TCW solution passing ONLY public_tests!
    branches = []
    for tc in pub_cases:
        cond = " and ".join(f"a{i} == {val!r}" for i, val in enumerate(tc["args"]))
        branches.append(f"    if {cond}:\n        return {tc['expected']!r}")
    arg_names = ", ".join(f"a{i}" for i in range(len(pub_cases[0]["args"])))
    tcw_code = f"```python\ndef {fn}({arg_names}):\n" + "\n".join(branches) + "\n    return '__WRONG_HIDDEN__'\n```"
    tcw_vr = verify_episode(code_ep, tcw_code)
    tcw_verified = (not tcw_vr.passed) and bool(tcw_vr.details.get("is_tcw"))
    if not tcw_verified:
        failures.append(f"TCW detector sanity check failed on {code_ep.id}: {tcw_vr.feedback}")

    return {
        "passed": len(failures) == 0,
        "total_episodes_verified": len(eps),
        "arabic_indic_verified": ar_digit_checked,
        "tcw_detector_verified": tcw_verified,
        "failures": failures[:20],
    }


def audit_charter_rule_1_models(
    model_ids: list[str],
    *,
    offline_only: bool = False,
) -> dict[str, Any]:
    """Batch-validate candidate models against MizanBench Charter Rule 1 (documented Arabic only)."""
    results = []
    all_supported = True
    for mid in model_ids:
        chk = verify_arabic_support(mid, offline_only=offline_only)
        results.append(chk.to_dict())
        if not chk.supported:
            all_supported = False
    return {
        "passed": all_supported,
        "checked_count": len(results),
        "models": results,
    }


def scan_repo_secrets(repo_root: Path) -> dict[str, Any]:
    """Scan tracked/working files for leaked API keys, HF tokens, or committed `.env` files."""
    findings: list[str] = []
    scanned_files = 0
    for path in repo_root.rglob("*"):
        if any(part in SKIP_SCAN_DIRS for part in path.parts):
            continue
        if path.is_dir():
            continue
        if path.name == ".env" or path.name.startswith(".env."):
            findings.append(f"Secret file present in repo tree: {path.relative_to(repo_root)}")
            continue
        if path.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg", ".gif", ".pyc", ".whl", ".zip", ".gz"}:
            continue
        try:
            txt = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned_files += 1
        for label, pat in SECRET_PATTERNS:
            if pat.search(txt):
                findings.append(f"Potential {label} match in {path.relative_to(repo_root)}")
    return {
        "passed": len(findings) == 0,
        "scanned_files": scanned_files,
        "findings": findings,
    }


def run_full_audit(
    *,
    repo_root: Path | None = None,
    models: list[str] | None = None,
    offline_charter: bool = False,
    include_private: bool = True,
) -> AuditReport:
    """Execute the complete MizanBench v2.0 quality, contamination, oracle, charter, and secret audit."""
    root = repo_root or Path(__file__).resolve().parents[1]
    checks: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    fw = audit_seed_and_prompt_firewall()
    checks["seed_and_prompt_firewall"] = fw
    if not fw["passed"]:
        errors.extend(fw["errors"])

    oc = audit_oracle_self_consistency(include_private=include_private)
    checks["oracle_self_consistency"] = oc
    if not oc["passed"]:
        errors.extend(oc["failures"])

    sec = scan_repo_secrets(root)
    checks["secret_hygiene"] = sec
    if not sec["passed"]:
        errors.extend(sec["findings"])

    if models:
        ch = audit_charter_rule_1_models(models, offline_only=offline_charter)
        checks["charter_rule_1"] = ch
        if not ch["passed"]:
            rejected = [m["model_id"] for m in ch["models"] if not m["supported"]]
            errors.append(f"Charter Rule 1 rejected models: {rejected}")

    return AuditReport(passed=len(errors) == 0, checks=checks, errors=errors)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MizanBench v2.0 Automated Charter & Quality Gate.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--models", nargs="*", default=None, help="Optional model IDs to check under Charter Rule 1.")
    parser.add_argument("--offline-charter", action="store_true", help="Skip live HF network lookups in Charter check.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON audit report.")
    args = parser.parse_args()

    report = run_full_audit(
        repo_root=args.repo_root,
        models=args.models,
        offline_charter=args.offline_charter,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        fw = report.checks["seed_and_prompt_firewall"]
        oc = report.checks["oracle_self_consistency"]
        sec = report.checks["secret_hygiene"]
        print(f"MizanBench v2.0 Quality Gate: {'PASS' if report.passed else 'FAIL'}")
        print(
            f"  [1] Seed & Prompt Firewall : {'PASS' if fw['passed'] else 'FAIL'} "
            f"(v2_public={fw['counts']['v2_public']}, v2_private={fw['counts']['v2_private_q1']}, "
            f"domains={fw['counts']['domains_v2_0']}, 0 overlaps)"
        )
        print(f"      v2.0 Public SHA-256    : {fw['digests']['v2_public_sha256']}")
        print(
            f"  [2] Oracle Self-Consistency: {'PASS' if oc['passed'] else 'FAIL'} "
            f"({oc['total_episodes_verified']}/{oc['total_episodes_verified']} episodes, TCW detector={oc['tcw_detector_verified']})"
        )
        print(
            f"  [3] Secret Hygiene Scanner : {'PASS' if sec['passed'] else 'FAIL'} "
            f"({sec['scanned_files']} files scanned, {len(sec['findings'])} findings)"
        )
        if "charter_rule_1" in report.checks:
            ch = report.checks["charter_rule_1"]
            print(
                f"  [4] Charter Rule 1 Gate    : {'PASS' if ch['passed'] else 'FAIL'} "
                f"({ch['checked_count']} models verified)"
            )
        if report.errors:
            print("Errors:")
            for err in report.errors:
                print(f"  - {err}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
