"""Arabic Algorithmic Coding & TCW (Test-Case-Passing Wrong) Resistance Suite (MizanBench v2.0).

Evaluates Arabic-prompted Python algorithmic synthesis in an isolated AST-screened subprocess
sandbox against separate PUBLIC (visible in prompt) and HIDDEN (adversarial edge-case) test
suites, explicitly measuring the **TCW false-positive rate** (`public_passed and not hidden_passed`).

Covers 8 procedurally parameterized algorithmic domains (seed-varying thresholds, moduli,
tie-breaking rules, and boundary rules so static memorization fails):
  0. Arabic/Persian Numeral Normalizer & Safe Exact Integer Parser
  1. Saudi IBAN ISO-7064 Mod-97 Validator with Normalization & Edge-Case Guards
  2. GCC Tiered EOSB Exact Rational Calculator (returning reduced `(num, den)` tuple)
  3. Interval Merger with Seeded Mandatory Cooldown Gap `G`
  4. Constrained Bounded Subarray Maximum Sum (length in `[L, R]`, handles all-negative arrays)
  5. Deterministic Lexicographic DAG Topological Sort with Cycle Detection (`None`)
  6. Arabic Tashkeel-Stripping & Alef-Normalizing Palindrome / Longest-Run Analyzer
  7. Exact Rational Fraction Expression Evaluator (`+`, `-`, `*`, `/` with Arabic-Indic digits)
"""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

from mizanbench.domains._common import (
    Episode,
    compute_saudi_iban_check_digits,
    fmt_num,
    seed_band_v2,
)
from mizanbench.verifiers import VerifyResult

DOMAIN_NAME = "arabic_coding_tcw"

ALLOWED_STDLIB_IMPORTS: frozenset[str] = frozenset(
    {
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "re",
        "string",
        "typing",
        "unicodedata",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_ATTR_PREFIXES: tuple[str, ...] = ("__",)


def _strip_think_for_code(raw_response: str) -> tuple[str, bool]:
    """Return `(visible_text, is_unclosed_think)` strictly outside `<think>...</think>`."""
    text = (raw_response or "").strip()
    if "<think>" not in text.lower():
        return text, False
    if "</think>" not in text.lower():
        return "", True
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    return visible, False


def extract_python_code(raw_response: str) -> str:
    """Extract the last fenced Python code block outside `<think>` tags."""
    visible, unclosed = _strip_think_for_code(raw_response)
    if unclosed or not visible:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", visible, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    # Fallback: if response starts directly with `def ` or `from ` or `import `
    if re.search(r"^\s*(?:def |from |import )", visible, flags=re.MULTILINE):
        return visible.strip()
    return ""


def check_ast_safety(code_src: str) -> tuple[bool, str]:
    """Static AST security audit blocking dangerous imports, builtins, and dunder escapes."""
    try:
        tree = ast.parse(code_src)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_STDLIB_IMPORTS:
                    return False, f"Forbidden import `{alias.name}`."
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level != 0 or mod not in ALLOWED_STDLIB_IMPORTS:
                return False, f"Forbidden relative or unsafe import `{node.module}`."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False, f"Forbidden builtin call `{node.func.id}`."
        elif isinstance(node, ast.Attribute):
            if any(node.attr.startswith(pref) for pref in FORBIDDEN_ATTR_PREFIXES):
                return False, f"Forbidden dunder attribute access `.{node.attr}`."
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__import__", "__loader__", "__spec__"):
            return False, f"Forbidden identifier `{node.id}`."

    return True, "ok"


def verify_code_tcw(raw_response: str, spec_json: str, *, timeout_s: float = 8.0) -> VerifyResult:
    """Execute synthesized Python code in an isolated subprocess sandbox against public & hidden tests.

    Returns a `VerifyResult` with rich `details`:
      - `public_passed`: bool
      - `hidden_passed`: bool
      - `is_tcw`: bool (`public_passed and not hidden_passed`)
      - `public_ok`, `public_total`, `hidden_ok`, `hidden_total`
    """
    spec = json.loads(spec_json)
    func_name = str(spec["func_name"])
    public_tests = list(spec["public_tests"])
    hidden_tests = list(spec["hidden_tests"])

    code_src = extract_python_code(raw_response)
    if not code_src:
        return VerifyResult(
            passed=False,
            extracted="no_code",
            expected=func_name,
            feedback="No Python code block found outside <think> tags.",
            details={
                "public_passed": False,
                "hidden_passed": False,
                "is_tcw": False,
                "public_ok": 0,
                "public_total": len(public_tests),
                "hidden_ok": 0,
                "hidden_total": len(hidden_tests),
            },
        )

    safe, reason = check_ast_safety(code_src)
    if not safe:
        return VerifyResult(
            passed=False,
            extracted="ast_rejected",
            expected=func_name,
            feedback=f"SANDBOX_REJECTED: {reason}",
            details={
                "public_passed": False,
                "hidden_passed": False,
                "is_tcw": False,
                "public_ok": 0,
                "public_total": len(public_tests),
                "hidden_ok": 0,
                "hidden_total": len(hidden_tests),
            },
        )

    runner_src = """
import json, sys, traceback

with open("spec.json", "r", encoding="utf-8") as fh:
    spec = json.load(fh)
with open("solution.py", "r", encoding="utf-8") as fh:
    code_src = fh.read()

ns = {}
try:
    exec(compile(code_src, "solution.py", "exec"), ns, ns)
except Exception as exc:
    print(json.dumps({"error": f"exec_error: {type(exc).__name__}: {exc}"}))
    sys.exit(0)

fn = ns.get(spec["func_name"])
if not callable(fn):
    print(json.dumps({"error": f"missing_function: {spec['func_name']}"}))
    sys.exit(0)

def _norm(val):
    if isinstance(val, tuple):
        return [_norm(x) for x in val]
    if isinstance(val, list):
        return [_norm(x) for x in val]
    return val

def _run_suite(cases):
    ok = 0
    first_err = ""
    for idx, case in enumerate(cases):
        try:
            got = fn(*case["args"])
            if _norm(got) == _norm(case["expected"]):
                ok += 1
            elif not first_err:
                first_err = f"case#{idx}: got={got!r} expected={case['expected']!r}"
        except Exception as exc:
            if not first_err:
                first_err = f"case#{idx}: {type(exc).__name__}: {exc}"
    return ok, len(cases), first_err

pub_ok, pub_tot, pub_err = _run_suite(spec["public_tests"])
hid_ok, hid_tot, hid_err = _run_suite(spec["hidden_tests"])
print(json.dumps({
    "error": "",
    "public_ok": pub_ok,
    "public_total": pub_tot,
    "public_err": pub_err,
    "hidden_ok": hid_ok,
    "hidden_total": hid_tot,
    "hidden_err": hid_err,
}))
""".strip()

    with tempfile.TemporaryDirectory(prefix="mizan_code_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "solution.py").write_text(code_src, encoding="utf-8")
        (tmp / "spec.json").write_text(spec_json, encoding="utf-8")
        (tmp / "runner.py").write_text(runner_src, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp / "runner.py")],
                cwd=tmpdir,
                env={"PYTHONHASHSEED": "0"},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(
                passed=False,
                extracted="timeout",
                expected=func_name,
                feedback=f"SANDBOX_TIMEOUT: Execution exceeded {timeout_s:.1f}s.",
                details={
                    "public_passed": False,
                    "hidden_passed": False,
                    "is_tcw": False,
                    "public_ok": 0,
                    "public_total": len(public_tests),
                    "hidden_ok": 0,
                    "hidden_total": len(hidden_tests),
                },
            )

        out_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if proc.returncode != 0 or not out_lines:
            err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[:300]
            return VerifyResult(
                passed=False,
                extracted="runtime_error",
                expected=func_name,
                feedback=f"SANDBOX_RUNTIME_ERROR: {err_msg}",
                details={
                    "public_passed": False,
                    "hidden_passed": False,
                    "is_tcw": False,
                    "public_ok": 0,
                    "public_total": len(public_tests),
                    "hidden_ok": 0,
                    "hidden_total": len(hidden_tests),
                },
            )

        try:
            res = json.loads(out_lines[-1])
        except json.JSONDecodeError:
            return VerifyResult(
                passed=False,
                extracted="malformed_output",
                expected=func_name,
                feedback="SANDBOX_ERROR: Unexpected stdout from runner.",
                details={
                    "public_passed": False,
                    "hidden_passed": False,
                    "is_tcw": False,
                    "public_ok": 0,
                    "public_total": len(public_tests),
                    "hidden_ok": 0,
                    "hidden_total": len(hidden_tests),
                },
            )

        if res.get("error"):
            return VerifyResult(
                passed=False,
                extracted="exec_error",
                expected=func_name,
                feedback=str(res["error"]),
                details={
                    "public_passed": False,
                    "hidden_passed": False,
                    "is_tcw": False,
                    "public_ok": 0,
                    "public_total": len(public_tests),
                    "hidden_ok": 0,
                    "hidden_total": len(hidden_tests),
                },
            )

        pub_ok = int(res["public_ok"])
        pub_tot = int(res["public_total"])
        hid_ok = int(res["hidden_ok"])
        hid_tot = int(res["hidden_total"])
        pub_pass = pub_ok == pub_tot and pub_tot > 0
        hid_pass = hid_ok == hid_tot and hid_tot > 0
        is_tcw = pub_pass and not hid_pass
        passed = pub_pass and hid_pass

        details = {
            "public_passed": pub_pass,
            "hidden_passed": hid_pass,
            "is_tcw": is_tcw,
            "public_ok": pub_ok,
            "public_total": pub_tot,
            "hidden_ok": hid_ok,
            "hidden_total": hid_tot,
        }
        if passed:
            return VerifyResult(
                passed=True,
                extracted="all_tests_passed",
                expected=func_name,
                feedback=f"Passed all {pub_ok}/{pub_tot} public and {hid_ok}/{hid_tot} hidden unit tests.",
                details=details,
            )
        if is_tcw:
            return VerifyResult(
                passed=False,
                extracted="tcw_false_positive",
                expected=func_name,
                feedback=(
                    f"TCW_DETECTED: Passed {pub_ok}/{pub_tot} public tests but FAILED hidden edge cases "
                    f"({hid_ok}/{hid_tot}): {res.get('hidden_err', '')}"
                ),
                details=details,
            )
        return VerifyResult(
            passed=False,
            extracted="public_fail",
            expected=func_name,
            feedback=(
                f"CODE_FAIL: public={pub_ok}/{pub_tot} ({res.get('public_err', '')}), "
                f"hidden={hid_ok}/{hid_tot}"
            ),
            details=details,
        )


def _format_public_examples(func_name: str, public_tests: list[dict[str, Any]]) -> str:
    lines = []
    for tc in public_tests:
        arg_str = ", ".join(repr(a) for a in tc["args"])
        lines.append(f"- `{func_name}({arg_str}) == {tc['expected']!r}`")
    return "\n".join(lines)


def generate_arabic_coding_tcw(rng: random.Random, seed: int) -> Episode:
    """Generate a procedurally parameterized Arabic algorithmic Python task with public + hidden tests."""
    band = seed_band_v2(seed)
    variant = seed % 8

    if variant == 0:
        # Arabic/Persian numeral parser & clamped exact integer sum over delimited string
        func_name = "parse_arabic_sum"
        min_val = -(4 * rng.randint(2, 10) + band) * 10
        max_val = (4 * rng.randint(5, 25) + band) * 50

        def _oracle(text: str) -> int:
            trans = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹−", "01234567890123456789-")
            norm = text.translate(trans).replace("٬", "").replace(",", "")
            tot = 0
            for raw_tok in re.split(r"[;\s،]+", norm.strip()):
                if not raw_tok:
                    continue
                if re.fullmatch(r"[+-]?\d+", raw_tok):
                    v = int(raw_tok)
                    if min_val <= v <= max_val:
                        tot += v
            return tot

        oracle_code = f"""
import re

def {func_name}(text: str) -> int:
    trans = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹−", "01234567890123456789-")
    norm = text.translate(trans).replace("٬", "").replace(",", "")
    tot = 0
    for raw_tok in re.split(r"[;\\s،]+", norm.strip()):
        if not raw_tok:
            continue
        if re.fullmatch(r"[+-]?\\d+", raw_tok):
            v = int(raw_tok)
            if {min_val} <= v <= {max_val}:
                tot += v
    return tot
""".strip()

        pub_inputs = [
            "١٠ ٢٠ ٣٠",
            "5، 15، 25",
            "٠؛ 100؛ نص",
        ]
        hid_inputs = [
            "",
            "   ",
            f"{max_val} {max_val + 1} {min_val} {min_val - 1}",
            "١٬٢٠٠ −١٥ +٢٥ ۱۲",
            "12.5 10abc ١٠٫٥ 7",
            "−٠ -0 +0008، ٠٠١٢",
            f"نص {fmt_num(max_val, True)}؛ {fmt_num(min_val, True)}؛ 999999",
        ]
        public_tests = [{"args": [s], "expected": _oracle(s)} for s in pub_inputs]
        hidden_tests = [{"args": [s], "expected": _oracle(s)} for s in hid_inputs]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(text: str) -> int` تستقبل نصاً يحتوي على رموز مفصولة بمسافات أو فواصل عربية (`،`) أو فاصلة منقوطة (`;`)، وتقوم بما يلي:\n"
            f"١) تحوّل الأرقام العربية المشرقية (`٠-٩`) والفارسية (`۰-۹`) وعلامة الطرح اليونيكود (`−`) إلى أرقام غربية، وتزيل فواصل الآلاف (`٬` و `,`) داخل الرموز.\n"
            f"٢) تتجاهل تماماً أي رمز ليس عدداً صحيحاً خالصاً (مثل الكلمات أو الأعداد العشرية مثل `12.5` أو النصوص المختلطة مثل `10abc`).\n"
            f"٣) تجمع فقط الأعداد الصحيحة الواقعة ضمن المجال المغلق `[{min_val}, {max_val}]` وتُرجع مجموعها (وتُرجع `0` إذا كان النص فارغاً أو بلا أعداد صالحة).\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط دون استخدام مكتبات خارجية."
        )

    elif variant == 1:
        # Saudi IBAN ISO-7064 Mod-97 Validator + bank code extraction
        func_name = "validate_saudi_iban"
        target_bank = rng.choice(("10", "20", "45", "55", "65", "80"))
        # Generate valid & invalid IBANs for this seed/band
        def _mk_iban(bank2: str, acct16: str) -> str:
            bban = bank2 + acct16
            chk = compute_saudi_iban_check_digits(bban)
            return f"SA{chk}{bban}"

        acct_a = f"{1000000000000000 + seed * 13 + band:016d}"[-16:]
        acct_b = f"{2000000000000000 + seed * 17 + band:016d}"[-16:]
        other_bank = "15" if target_bank != "15" else "30"
        valid_match = _mk_iban(target_bank, acct_a)
        valid_other = _mk_iban(other_bank, acct_b)
        bad_chk = "SA99" + valid_match[4:]
        if bad_chk == valid_match:
            bad_chk = "SA98" + valid_match[4:]
        ar_valid = valid_match[:2] + valid_match[2:].translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))

        def _oracle(raw: str) -> tuple[bool, str]:
            trans = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
            s = raw.translate(trans).replace(" ", "").replace("-", "").upper()
            if len(s) != 24 or not s.startswith("SA") or not s[2:].isdigit():
                return (False, "")
            rearranged = s[4:] + "2810" + s[2:4]
            if int(rearranged) % 97 != 1:
                return (False, "")
            bank = s[4:6]
            return (True, bank)

        oracle_code = f"""
def {func_name}(raw: str):
    trans = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    s = raw.translate(trans).replace(" ", "").replace("-", "").upper()
    if len(s) != 24 or not s.startswith("SA") or not s[2:].isdigit():
        return (False, "")
    rearranged = s[4:] + "2810" + s[2:4]
    if int(rearranged) % 97 != 1:
        return (False, "")
    return (True, s[4:6])
""".strip()

        pub_inputs = [valid_match, bad_chk, "AE070331234567890123456"]
        hid_inputs = [
            f"sa{valid_other[2:6]} {valid_other[6:10]}-{valid_other[10:14]} {valid_other[14:]}",
            ar_valid,
            valid_match[:-1],
            valid_match + "0",
            "SA" + "0" * 22,
            "",
            valid_match[:10] + "X" + valid_match[11:],
        ]
        public_tests = [{"args": [s], "expected": list(_oracle(s))} for s in pub_inputs]
        hidden_tests = [{"args": [s], "expected": list(_oracle(s))} for s in hid_inputs]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(raw: str) -> tuple[bool, str]` تتحقق بدقة من صحة رقم الآيبان السعودي (IBAN) وفق معيار ISO-7064 Mod-97:\n"
            f"١) تحوّل الأرقام العربية (`٠-٩`) إلى غربية، وتزيل المسافات والشرطات (`-`)، وتحوّل الأحرف إلى كبيرة.\n"
            f"٢) يجب أن يبلغ الطول الدقيق ٢٤ خانة ويبدأ بـ `SA` تليها ٢٢ رقماً فقط.\n"
            f"٣) تنقل أول ٤ خانات إلى النهاية، وتستبدل `SA` بـ `2810`، وتتحقق أن باقي القسمة على `97` يساوي `1` بالضبط.\n"
            f"٤) إذا كان الآيبان صالحاً تُرجع `(True, bank_code)` حيث `bank_code` هما الرقمان الخامس والسادس (`s[4:6]`)، وإلا تُرجع `(False, \"\")`.\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    elif variant == 2:
        # GCC Tiered EOSB Exact Rational Calculator (parameterized tier_years, tier1_days, tier2_days, cap_months)
        func_name = "compute_gcc_eosb"
        tier_years = rng.choice((3, 5))
        tier1_days = rng.choice((15, 21))
        tier2_days = 30
        cap_months = rng.choice((18, 24))

        def _oracle(basic_monthly: int, total_days: int, unpaid_days: int) -> list[int]:
            net_days = total_days - unpaid_days
            if net_days < 365 or basic_monthly <= 0:
                return [0, 1]
            net_years = Fraction(net_days, 365)
            first_part = min(net_years, Fraction(tier_years))
            after_part = max(net_years - Fraction(tier_years), Fraction(0))
            daily = Fraction(basic_monthly, 30)
            raw = (first_part * tier1_days + after_part * tier2_days) * daily
            capped = min(raw, Fraction(cap_months * basic_monthly))
            return [capped.numerator, capped.denominator]

        oracle_code = f"""
from fractions import Fraction

def {func_name}(basic_monthly: int, total_days: int, unpaid_days: int):
    net_days = total_days - unpaid_days
    if net_days < 365 or basic_monthly <= 0:
        return (0, 1)
    net_years = Fraction(net_days, 365)
    first_part = min(net_years, Fraction({tier_years}))
    after_part = max(net_years - Fraction({tier_years}), Fraction(0))
    daily = Fraction(basic_monthly, 30)
    raw = (first_part * {tier1_days} + after_part * {tier2_days}) * daily
    capped = min(raw, Fraction({cap_months} * basic_monthly))
    return (capped.numerator, capped.denominator)
""".strip()

        b1 = (4 * rng.randint(15, 40) + band) * 150
        b2 = (4 * rng.randint(20, 50) + band) * 100
        pub_cases = [
            [b1, 365 * 2, 0],
            [b1, 365 * (tier_years + 2), 0],
            [b1, 300, 0],
        ]
        hid_cases = [
            [b1, 380, 20],  # net_days = 360 < 365 -> 0!
            [b2, 365 * tier_years + 10, 25],  # crosses below tier_years via unpaid leave!
            [b2, 365 * 30, 0],  # triggers cap_months!
            [b2, 365, 0],  # exact 1-year boundary
            [b2, 365 * (tier_years + 1) + 17, 4],  # non-terminating /73 or /365 exact Fraction!
            [0, 1000, 0],
            [b1, 500, 600],
        ]
        public_tests = [{"args": c, "expected": _oracle(*c)} for c in pub_cases]
        hidden_tests = [{"args": c, "expected": _oracle(*c)} for c in hid_cases]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(basic_monthly: int, total_days: int, unpaid_days: int) -> tuple[int, int]` "
            f"تحسب مكافأة نهاية الخدمة بدقة كسرية تامة دون تقريب عشري (باستخدام `fractions.Fraction`) وتُرجع `(البسط، المقام)` في أبسط صورة:\n"
            f"١) صافي أيام الخدمة = `total_days - unpaid_days`. إذا كان صافي الأيام أقل من `365` يوماً أو كان `basic_monthly <= 0` تُرجع `(0, 1)`.\n"
            f"٢) صافي السنوات = `Fraction(net_days, 365)`، والأجر اليومي = `Fraction(basic_monthly, 30)`.\n"
            f"٣) يستحق الموظف `{tier1_days}` يوماً عن كل سنة من أول `{tier_years}` سنوات، و`{tier2_days}` يوماً عن كل سنة تليها.\n"
            f"٤) يُطبق سقف نظامي أقصى قدره `{cap_months} * basic_monthly`.\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    elif variant == 3:
        # Interval Merger with Seeded Mandatory Cooldown Gap G (band-disjoint)
        func_name = "merge_with_cooldown"
        gap = 4 * rng.randint(1, 5) + band + 1
        s0 = rng.randint(1, 9)
        s1 = s0 + rng.randint(2, 6)

        def _oracle(intervals: list[list[int]]) -> list[list[int]]:
            if not intervals:
                return []
            ordered = sorted((a, b) for a, b in intervals)
            merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
            for s, e in ordered[1:]:
                if s <= merged[-1][1] + gap:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            return merged

        oracle_code = f"""
def {func_name}(intervals):
    if not intervals:
        return []
    ordered = sorted((a, b) for a, b in intervals)
    merged = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + {gap}:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged
""".strip()

        pub_cases = [
            [[[s0, s1], [s0 + 1, s1 + 4], [s1 + gap + 8, s1 + gap + 12]]],
            [[[s0, s1 + 1], [s1 + 1 + gap, s1 + 5 + gap]]],
            [[[s0, s0 + 2], [s0 + 2 + gap + 2, s0 + 8 + gap]]],
        ]
        hid_cases = [
            [[]],
            [[[10, 12], [1, 5], [5 + gap, 9], [9 + gap + 1, 10]]],  # unsorted + exact gap boundary!
            [[[-20, -15], [-15 + gap, -10], [-10 + gap + 1, -5]]],  # negative coordinates!
            [[[1, 30], [2, 5], [6, 8]]],  # nested intervals!
            [[[3, 3], [3 + gap, 3 + gap], [3 + 2 * gap + 1, 3 + 2 * gap + 1]]],  # zero-length point intervals!
            [[[5, 7], [5, 7], [5, 6]]],  # duplicates!
        ]
        public_tests = [{"args": c, "expected": _oracle(*c)} for c in pub_cases]
        hidden_tests = [{"args": c, "expected": _oracle(*c)} for c in hid_cases]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(intervals: list[list[int]]) -> list[list[int]]` تدمج الفترات الزمنية `[start, end]` "
            f"(حيث `start <= end`) بحيث تُدمج فترتان إذا كانت بداية الثانية أصغر من أو تساوي نهاية الأولى مضافاً إليها فترة تهدئة (Cooldown) مقدارها `{gap}` "
            f"(أي `next_start <= cur_end + {gap}`)، وتُرجع قائمة الفترات المدمجة مرتبة تصاعدياً.\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    elif variant == 4:
        # Bounded-length Maximum Subarray Sum (length in [L, R], band-disjoint examples & bounds)
        func_name = "max_bounded_subarray"
        min_len = 2 + (band % 2)
        max_len = min_len + 2 + ((seed // 8) % 3)
        base_v = 4 * rng.randint(1, 8) + band + 1

        def _oracle(nums: list[int]) -> int | None:
            n = len(nums)
            if n < min_len:
                return None
            pref = [0]
            for x in nums:
                pref.append(pref[-1] + x)
            best: int | None = None
            for r in range(min_len, n + 1):
                lo_l = max(0, r - max_len)
                hi_l = r - min_len
                cand = pref[r] - min(pref[lo_l : hi_l + 1])
                if best is None or cand > best:
                    best = cand
            return best

        oracle_code = f"""
def {func_name}(nums):
    n = len(nums)
    if n < {min_len}:
        return None
    pref = [0]
    for x in nums:
        pref.append(pref[-1] + x)
    best = None
    for r in range({min_len}, n + 1):
        lo_l = max(0, r - {max_len})
        hi_l = r - {min_len}
        cand = pref[r] - min(pref[lo_l : hi_l + 1])
        if best is None or cand > best:
            best = cand
    return best
""".strip()

        pub_cases = [
            [[base_v, base_v + 1, base_v + 2, base_v + 3, base_v + 4]],
            [[base_v + 3, -1, base_v + 2, -2, base_v + 1]],
            [[2, -5, base_v, 2, 1]],
        ]
        hid_cases = [
            [[]],
            [[10] * (min_len - 1)],
            [[-10, -3, -2, -8, -1, -4]],  # all negative (traps initializing best = 0!)
            [[100, -90, 100, -90, 100, -90, 100]],  # must respect max_len!
            [[0, 0, 0, 0, 0]],
            [[-5, -4, -3, -2, -1]],
        ]
        public_tests = [{"args": c, "expected": _oracle(*c)} for c in pub_cases]
        hidden_tests = [{"args": c, "expected": _oracle(*c)} for c in hid_cases]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(nums: list[int]) -> int | None` تُرجع أكبر مجموع ممكن لمصفوفة فرعية متصلة (Contiguous Subarray) "
            f"طولها لا يقل عن `{min_len}` ولا يزيد عن `{max_len}` عنصراً. "
            f"إذا كان طول `nums` أقل من `{min_len}` تُرجع `None`. (انتبه: قد تكون جميع عناصر المصفوفة سالبة!).\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    elif variant == 5:
        # Lexicographic DAG Topological Sort with Cycle Detection (band-disjoint public DAGs)
        func_name = "priority_topo_sort"
        largest_first = ((seed // 8 + band) % 2) == 1
        n_pub = 4 + band  # band 0->4, 1->5, 2->6, 3->7 nodes (strictly band-disjoint!)
        e_extra = rng.randint(1, n_pub - 2)

        def _oracle(n: int, edges: list[list[int]]) -> list[int] | None:
            import heapq

            adj: list[list[int]] = [[] for _ in range(n)]
            indeg = [0] * n
            seen: set[tuple[int, int]] = set()
            for u, v in edges:
                if (u, v) in seen:
                    continue
                seen.add((u, v))
                adj[u].append(v)
                indeg[v] += 1
            heap = [(-i if largest_first else i) for i in range(n) if indeg[i] == 0]
            heapq.heapify(heap)
            out: list[int] = []
            while heap:
                item = heapq.heappop(heap)
                u = -item if largest_first else item
                out.append(u)
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(heap, -v if largest_first else v)
            return out if len(out) == n else None

        oracle_code = f"""
import heapq

def {func_name}(n: int, edges):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    seen = set()
    for u, v in edges:
        if (u, v) in seen:
            continue
        seen.add((u, v))
        adj[u].append(v)
        indeg[v] += 1
    largest = {largest_first!r}
    heap = [(-i if largest else i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        item = heapq.heappop(heap)
        u = -item if largest else item
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, -v if largest else v)
    return out if len(out) == n else None
""".strip()

        tie_txt = "الأكبر رقماً أولاً (Lexicographically Largest)" if largest_first else "الأصغر رقماً أولاً (Lexicographically Smallest)"
        pub_edges = [[0, e_extra], [e_extra, n_pub - 1], [1, n_pub - 1]]
        pub_cases = [
            [n_pub, pub_edges],
            [n_pub, [[i, i + 1] for i in range(n_pub - 1)]],
            [2, [[0, 1], [1, 0]]],
        ]
        hid_cases = [
            [0, []],
            [4, []],  # disconnected graph testing exact tie-break!
            [5, [[0, 3], [0, 3], [1, 3], [3, 4], [2, 4]]],  # duplicate edge trap!
            [4, [[0, 1], [1, 2], [2, 1]]],  # cycle unreachable from node 3 + reachable from 0!
            [3, [[1, 1]]],  # self-loop!
            [6, [[5, 2], [5, 0], [4, 0], [4, 1], [2, 3], [3, 1]]],
        ]
        public_tests = [{"args": c, "expected": _oracle(*c)} for c in pub_cases]
        hidden_tests = [{"args": c, "expected": _oracle(*c)} for c in hid_cases]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(n: int, edges: list[list[int]]) -> list[int] | None` "
            f"تُرجع ترتيباً طوبولوجياً للرسم الموجه المكوّن من العقد `0 .. n-1` وحواف `[u, v]` (تعني أن `u` يجب أن تسبق `v`):\n"
            f"١) عند توفر أكثر من عقدة جاهزة (درجتها الداخلة `0`) يجب دائماً اختيار العقدة **{tie_txt}**.\n"
            f"٢) يجب تجاهل الحواف المكررة (`[u, v]` إذا تكررت) وعدم عدّها مرتين في الدرجة الداخلة.\n"
            f"٣) إذا احتوى الرسم على أي دورة (بما في ذلك حلقة ذاتية `[u, u]`) يجب إرجاع `None`.\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    elif variant == 6:
        # Arabic Tashkeel-Stripping & Alef/Teh-Marbuta Normalizing Palindrome Checker (band-disjoint min_chars & examples)
        func_name = "is_arabic_palindrome"
        norm_ta_marbuta = ((seed // 8 + band) % 2) == 1
        min_chars = 1 + band  # band 0->1, 1->2, 2->3, 3->4 (strictly band-disjoint!)
        non_pal_pool = ("الرياض", "المنامة", "مسقط", "الدوحة", "أبوظبي", "الكويت", "دبي", "الشارقة")
        non_pal = rng.choice(non_pal_pool)

        def _oracle(text: str) -> bool:
            s = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
            s = re.sub(r"[أإآٱ]", "ا", s)
            if norm_ta_marbuta:
                s = s.replace("ة", "ه")
            s = s.replace("ى", "ي")
            chars = [c for c in s if "\u0621" <= c <= "\u064a"]
            return len(chars) >= min_chars and chars == chars[::-1]

        oracle_code = f"""
import re

def {func_name}(text: str) -> bool:
    s = re.sub(r"[\\u064B-\\u065F\\u0670\\u0640]", "", text)
    s = re.sub(r"[أإآٱ]", "ا", s)
    if {norm_ta_marbuta!r}:
        s = s.replace("ة", "ه")
    s = s.replace("ى", "ي")
    chars = [c for c in s if "\\u0621" <= c <= "\\u064a"]
    return len(chars) >= {min_chars} and chars == chars[::-1]
""".strip()

        ta_rule = "توحيد التاء المربوطة `ة` إلى `ه`" if norm_ta_marbuta else "عدم توحيد التاء المربوطة `ة` مع `ه` (تبقى `ة` حرفاً مستقلاً)"
        pub_cases = [
            ["ليبيا"],
            ["سر فلا كبا بك الفرس"],
            [non_pal],
        ]
        hid_cases = [
            [""],
            ["   !!! 123 "],  # zero Arabic letters -> False!
            ["ب"],  # single letter tests min_chars boundary!
            ["باب"],  # 3 letters tests min_chars == 4 boundary!
            ["أَبْجَدٌ دَجْبَا"],  # tashkeel + alef hamza normalization!
            ["هـبـة"],  # tatweel + ta-marbuta rule!
            ["مـعـلـم"],  # tatweel stripping!
            ["يـبـيـبـى"],  # alef-maqsura `ى -> ي`!
            ["إِيمَانُ نَامِي ا"],
        ]
        public_tests = [{"args": c, "expected": _oracle(*c)} for c in pub_cases]
        hidden_tests = [{"args": c, "expected": _oracle(*c)} for c in hid_cases]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(text: str) -> bool` تتحقق مما إذا كان النص العربي يُقرأ طرداً وعكساً (Palindrome) بعد التطبيع التالي:\n"
            f"١) إزالة جميع علامات التشكيل (`\\u064B-\\u065F`, `\\u0670`) والتطويل/الكشيدة (`ـ` / `\\u0640`).\n"
            f"٢) توحيد همزات الألف (`أ، إ، آ، ٱ` -> `ا`) وتوحيد الألف المقصورة (`ى` -> `ي`)، مع **{ta_rule}**.\n"
            f"٣) الإبقاء فقط على الحروف العربية الأساسية في النطاق `\\u0621` إلى `\\u064A` (تجاهل المسافات والأرقام وعلامات الترقيم).\n"
            f"٤) يجب ألا يقل عدد الحروف العربية المتبقية عن `{min_chars}` حروف (وإلا تُرجع `False`).\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    else:
        # Exact Rational Expression Evaluator (+, -, *, /) with precedence and Arabic-Indic digits
        func_name = "eval_arabic_fraction_expr"

        def _oracle(expr: str) -> list[int] | None:
            trans = str.maketrans("٠١٢٣٤٥٦٧٨٩×÷−", "0123456789*/-")
            s = expr.translate(trans).replace(" ", "")
            if not s:
                return None
            # Tokenize integers and operators (+, -, *, /) with unary minus support
            tokens: list[str] = []
            i = 0
            while i < len(s):
                ch = s[i]
                if ch.isdigit():
                    j = i
                    while j < len(s) and s[j].isdigit():
                        j += 1
                    tokens.append(s[i:j])
                    i = j
                elif ch in "+-*/":
                    tokens.append(ch)
                    i += 1
                else:
                    return None
            pos = 0

            def parse_factor() -> Fraction:
                nonlocal pos
                sign = 1
                while pos < len(tokens) and tokens[pos] in "+-":
                    if tokens[pos] == "-":
                        sign = -sign
                    pos += 1
                if pos >= len(tokens) or not tokens[pos].isdigit():
                    raise ValueError("bad factor")
                val = Fraction(int(tokens[pos])) * sign
                pos += 1
                return val

            def parse_term() -> Fraction:
                nonlocal pos
                val = parse_factor()
                while pos < len(tokens) and tokens[pos] in "*/":
                    op = tokens[pos]
                    pos += 1
                    rhs = parse_factor()
                    if op == "*":
                        val *= rhs
                    else:
                        if rhs == 0:
                            raise ZeroDivisionError()
                        val /= rhs
                return val

            def parse_expr() -> Fraction:
                nonlocal pos
                val = parse_term()
                while pos < len(tokens) and tokens[pos] in "+-":
                    op = tokens[pos]
                    pos += 1
                    rhs = parse_term()
                    val = val + rhs if op == "+" else val - rhs
                return val

            try:
                res = parse_expr()
                if pos != len(tokens):
                    return None
                return [res.numerator, res.denominator]
            except (ValueError, ZeroDivisionError):
                return None

        oracle_code = f"""
from fractions import Fraction

def {func_name}(expr: str):
    trans = str.maketrans("٠١٢٣٤٥٦٧٨٩×÷−", "0123456789*/-")
    s = expr.translate(trans).replace(" ", "")
    if not s:
        return None
    tokens = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
        elif ch in "+-*/":
            tokens.append(ch)
            i += 1
        else:
            return None
    pos = 0
    def parse_factor():
        nonlocal pos
        sign = 1
        while pos < len(tokens) and tokens[pos] in "+-":
            if tokens[pos] == "-":
                sign = -sign
            pos += 1
        if pos >= len(tokens) or not tokens[pos].isdigit():
            raise ValueError()
        val = Fraction(int(tokens[pos])) * sign
        pos += 1
        return val
    def parse_term():
        nonlocal pos
        val = parse_factor()
        while pos < len(tokens) and tokens[pos] in "*/":
            op = tokens[pos]
            pos += 1
            rhs = parse_factor()
            if op == "*":
                val *= rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError()
                val /= rhs
        return val
    def parse_expr():
        nonlocal pos
        val = parse_term()
        while pos < len(tokens) and tokens[pos] in "+-":
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val
    try:
        res = parse_expr()
        if pos != len(tokens):
            return None
        return (res.numerator, res.denominator)
    except (ValueError, ZeroDivisionError):
        return None
""".strip()

        k1 = 4 * rng.randint(2, 25) + band
        k2 = rng.randint(3, 19)
        k3 = rng.randint(2, 11)
        pub_cases = [
            [f"{k1} + {k2} * {k3}"],
            [f"{fmt_num(k1 + 2, True)} ÷ ٤ + ١ ÷ ٢"],
            [f"{k2} / 0"],
        ]
        hid_cases = [
            ["١ ÷ ٣ + ١ ÷ ٦ − ١ ÷ ٢"],  # exact 0/1 (catches float inaccuracy!)
            ["−٥ × −٣ + ٢ ÷ ٧"],  # unary minus + Arabic operators + /7 exact fraction!
            ["10 / 3 / 2"],  # left-associative division = 5/3, NOT 20/3!
            ["10 - 3 - 2"],  # left-associative subtraction = 5, NOT 9!
            [""],
            ["3 + + 2"],
            ["2 + abc"],
        ]
        public_tests = [{"args": c, "expected": _oracle(*c)} for c in pub_cases]
        hidden_tests = [{"args": c, "expected": _oracle(*c)} for c in hid_cases]
        prompt = (
            f"اكتب دالة بايثون باسم `{func_name}(expr: str) -> tuple[int, int] | None` تقيّم عبارة حسابية كسرية بدقة تامة (`fractions.Fraction`) دون استخدام `eval`:\n"
            f"١) تدعم الأرقام الغربية والعربية (`٠-٩`) وعمليات `+` و`-`/`−` و`*`/`×` و`/`/`÷` مع أولوية الضرب والقسمة على الجمع والطرح والارتباط من اليسار لليمين، وتدعم الإشارة السالبة الأحادية.\n"
            f"٢) تُرجع `(البسط، المقام)` في أبسط صورة كسرية (بمقام موجب).\n"
            f"٣) إذا حدثت قسمة على صفر أو كانت العبارة فارغة أو تحتوي على رموز غير صالحة تُرجع `None`.\n\n"
            f"أمثلة توضيحية:\n{_format_public_examples(func_name, public_tests)}\n\n"
            f"اكتب الكود الكامل داخل كتلة ```python ... ``` فقط."
        )

    spec = {
        "func_name": func_name,
        "public_tests": public_tests,
        "hidden_tests": hidden_tests,
    }
    return Episode(
        id=f"CT_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=json.dumps(spec, ensure_ascii=False),
        verifier_type="code_tcw",
        meta={"variant": variant, "func_name": func_name, "oracle_code": oracle_code},
    )
