"""Exact zero-float mathematical, Z3, and Lean 4.36.0 kernel verifiers for ArabRLVR."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

ARABIC_DIGITS = str.maketrans(
    {
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٫": ".", "٬": "", "−": "-",
    }
)

FORBIDDEN_LEAN_TOKENS = [
    r"\bsorry\b",
    r"\badmit\b",
    r"\baxiom\b",
    r"\bunsafe\b",
    r"\bimplemented_by\b",
    r"\bpartial\b",
    r"\bextern\b",
]


@dataclass
class VerifyResult:
    passed: bool
    extracted: str
    expected: str
    feedback: str
    details: dict[str, Any] = field(default_factory=dict)


def normalize_num_str(s: str) -> str:
    return s.translate(ARABIC_DIGITS).strip()


def extract_final_answer(raw_response: str) -> str:
    """Extract content inside FINAL_ANSWER: ... or \\boxed{...} (handles Arabic/English)."""
    s = raw_response.strip()
    # 1. Prefer explicit FINAL_ANSWER: marker (take last occurrence)
    fa_matches = re.findall(r"FINAL_ANSWER[\*`_\s]*[:=][\*`_\s]*([^\n]+)", s, flags=re.IGNORECASE)
    if fa_matches:
        ans = fa_matches[-1].strip().strip("`*$ .،")
        # Unwrap nested \boxed{...} if present
        inner_box = re.findall(r"\\boxed\{([^{}]+)\}", ans)
        if inner_box:
            ans = inner_box[-1].strip()
        return normalize_num_str(ans)
    # 2. Check \boxed{...} (take last occurrence)
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if boxed:
        return normalize_num_str(boxed[-1].strip())
    # 3. Check Arabic marker: الإجابة النهائية:
    ar_matches = re.findall(r"(?:الإجابة\s*النهائية|الناتج\s*النهائي)[\*`_\s]*[:=][\*`_\s]*([^\n]+)", s)
    if ar_matches:
        return normalize_num_str(ar_matches[-1].strip().strip("`*$ .،"))
    # 4. Fallback: last fraction or integer token
    nums = re.findall(r"-?\d+(?:/\d+)?", normalize_num_str(s))
    return nums[-1] if nums else ""


def verify_exact_rational(raw_response: str, expected_str: str) -> VerifyResult:
    """Zero-float exact comparison via Python fractions.Fraction."""
    extracted = extract_final_answer(raw_response)
    if not extracted:
        return VerifyResult(
            passed=False,
            extracted="",
            expected=expected_str,
            feedback="No parseable answer found. End your response with `FINAL_ANSWER: <exact integer or p/q>`.",
        )
    # Clean commas, spaces, LaTeX \frac / \dfrac / \tfrac
    cleaned = extracted.replace(",", "").replace(" ", "")
    frac_m = re.search(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if frac_m:
        cleaned = f"{frac_m.group(1)}/{frac_m.group(2)}"
    # Grab leading numeric/fraction token
    tok_m = re.search(r"-?\d+(?:/\d+)?(?:\.\d+)?", cleaned)
    if not tok_m:
        return VerifyResult(
            passed=False,
            extracted=extracted,
            expected=expected_str,
            feedback=f"Could not parse '{extracted}' as an exact integer or fraction p/q.",
        )
    cand_tok = tok_m.group(0)
    try:
        cand_val = Fraction(cand_tok)
        exp_val = Fraction(expected_str)
    except (ValueError, ZeroDivisionError) as exc:
        return VerifyResult(
            passed=False,
            extracted=cand_tok,
            expected=expected_str,
            feedback=f"Invalid rational literal '{cand_tok}': {exc}",
        )

    if cand_val == exp_val:
        return VerifyResult(
            passed=True,
            extracted=str(cand_val),
            expected=str(exp_val),
            feedback="Exact rational match verified (zero-float).",
        )
    # Give RLVR-safe feedback (exact verifier signal WITHOUT leaking the ground-truth answer!)
    return VerifyResult(
        passed=False,
        extracted=str(cand_val),
        expected=str(exp_val),
        feedback=(
            f"VERIFIER_FAIL: Your extracted answer `{cand_val}` failed the exact mathematical check. "
            "Re-verify every arithmetic step, modular reduction, or constraint from scratch and output `FINAL_ANSWER: <exact value>`."
        ),
    )


def extract_lean_code(raw_response: str) -> str:
    """Extract Lean 4 code block from a model response."""
    blocks = re.findall(r"```(?:lean4?|)\s*\n(.*?)```", raw_response, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return raw_response.strip()


def verify_lean4_proof(
    raw_response: str,
    *,
    header_code: str,
    required_signature: str,
    timeout_s: float = 20.0,
) -> VerifyResult:
    """Compile and kernel-verify a Lean 4 proof using local `lean` binary (zero sorry/axioms)."""
    proof_src = extract_lean_code(raw_response)
    if not proof_src:
        return VerifyResult(False, "", required_signature, "No Lean 4 code block found.")

    # Ban cheat tokens
    for pat in FORBIDDEN_LEAN_TOKENS:
        if re.search(pat, proof_src):
            return VerifyResult(
                passed=False,
                extracted=proof_src[:200],
                expected=required_signature,
                feedback=f"LEAN_VERIFIER_FAIL: Forbidden proof shortcut detected matching `{pat}`. Provide a complete kernel-checked proof.",
            )

    # Ensure the exact required theorem signature appears unmodified (allows ASCII <= and /\ aliases)
    def _norm_lean_sig(txt: str) -> str:
        t = txt.replace("<=", "≤").replace("/\\", "∧").replace("->", "→")
        return re.sub(r"\s+", " ", t).strip()

    norm_proof = _norm_lean_sig(proof_src)
    norm_sig = _norm_lean_sig(required_signature)
    if norm_sig not in norm_proof:
        return VerifyResult(
            passed=False,
            extracted=proof_src[:200],
            expected=required_signature,
            feedback=(
                f"LEAN_VERIFIER_FAIL: Your Lean 4 code must prove the exact required theorem signature:\n"
                f"`{required_signature}`\nDo not alter the theorem name or statement."
            ),
        )

    # Prevent definition tampering if header_code defines helper functions (e.g. def oddSum / def fib)
    if header_code.strip():
        norm_header = re.sub(r"\s+", " ", header_code).strip()
        first_line_tok = header_code.strip().splitlines()[0].strip()
        def_match = re.match(r"def\s+([A-Za-z0-9_']+)", first_line_tok)
        if def_match and re.search(rf"\bdef\s+{re.escape(def_match.group(1))}\b", proof_src):
            if norm_header not in norm_proof:
                return VerifyResult(
                    passed=False,
                    extracted=proof_src[:200],
                    expected=required_signature,
                    feedback=(
                        "LEAN_VERIFIER_FAIL: Detected modified helper definition. "
                        "Keep the exact provided `def` unchanged (or omit it so the canonical definition is prepended)."
                    ),
                )
            full_src = proof_src + "\n"
        else:
            full_src = f"{header_code}\n\n{proof_src}\n"
    else:
        full_src = proof_src + "\n"

    lean_bin = shutil.which("lean") or "/Users/rahim/.elan/bin/lean"
    if not Path(lean_bin).exists():
        return VerifyResult(False, "", required_signature, "Local Lean 4 compiler not found.")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", encoding="utf-8", delete=False) as tf:
        tf.write(full_src)
        tmp_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [lean_bin, str(tmp_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return VerifyResult(
                passed=True,
                extracted="lean4_kernel_ok",
                expected=required_signature,
                feedback="Lean 4 kernel accepted proof (exit 0, zero sorry/axioms).",
            )
        err = (proc.stderr or proc.stdout).replace(str(tmp_path), "Solution.lean").strip()[:900]
        return VerifyResult(
            passed=False,
            extracted="lean4_compile_error",
            expected=required_signature,
            feedback=f"LEAN_KERNEL_ERROR (exit {proc.returncode}):\n{err}\nFix the Lean 4 proof and return the complete compilable ```lean code block.",
        )
    except subprocess.TimeoutExpired:
        return VerifyResult(False, "timeout", required_signature, "LEAN_KERNEL_ERROR: Compilation timed out.")
    finally:
        tmp_path.unlink(missing_ok=True)
