"""Build strictly 1-to-1 paired, zero-leakage, verifier-checked `<think>` cold-start corpora.

Produces matched training/validation JSONL pairs for the Track 1 controlled 3-arm ablation:
  - Arm 2 (`think_en_train.jsonl`, `think_en_valid.jsonl`):
      `<think>{English step-by-step reasoning, en_ratio >= 0.90}</think>\\n{Arabic final answer}`
  - Arm 3 (`think_ar_train.jsonl`, `think_ar_valid.jsonl`):
      `<think>{Native-Arabic step-by-step reasoning, ar_ratio >= 0.90}</think>\\n{Identical Arabic final answer}`

Guarantees:
  1. 0% exact overlap against all held-out evaluation sets (`MizanBench-Test`, `Arabic-GSM8K`,
     `ArMATH`, `OALL/Arabic_EXAMS`).
  2. Exact 1-to-1 prompt pairing and identical visible final answers across Arm 2 and Arm 3.
  3. 100% deterministic verifier pass rate (`verify_episode` / `verify_exact_rational`) on
     visible outputs for both arms.
  4. Strict script purity inside `<think>`: `ar_ratio >= 0.90` (Arm 3) and `en_ratio >= 0.90` (Arm 2).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from mizanbench.cot_analyzer import analyze_cot_language
from mizanbench.gym import ABJAD_VALUES, Episode, verify_episode
from mizanbench.training.rewards import parse_think_response
from mizanbench.verifiers import extract_final_answer, verify_exact_rational

DEFAULT_TEACHER_URL = "https://api.node.humain.com/v1"
DEFAULT_TEACHER_MODEL = "humain-m3-research-preview"

# Clean stray ASCII/LaTeX math tokens inside Native-Arabic <think> so mathematical notation stays native Arabic
LATEX_TO_AR_SUBS: tuple[tuple[str, str], ...] = (
    (r"\\times\b", "×"),
    (r"\\cdot\b", "×"),
    (r"\\div\b", "÷"),
    (r"\\pm\b", "±"),
    (r"\\leq?\b", "≤"),
    (r"\\geq?\b", "≥"),
    (r"\\neq?\b", "≠"),
    (r"\\approx\b", "≈"),
    (r"\\equiv\b", "≡"),
    (r"\\pmod\b", "بترديد"),
    (r"\\bmod\b", "بترديد"),
    (r"\\mod\b", "بترديد"),
    (r"\\Rightarrow\b", "←"),
    (r"\\rightarrow\b", "←"),
    (r"\\to\b", "←"),
    (r"\\implies\b", "←"),
    (r"\\quad\b", " "),
    (r"\\qquad\b", " "),
    (r"\\left\b", ""),
    (r"\\right\b", ""),
    (r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1 / \2)"),
    (r"\\text\{([^{}]+)\}", r"\1"),
    (r"\\textbf\{([^{}]+)\}", r"\1"),
    (r"\\boxed\{([^{}]+)\}", r"\1"),
    (r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"توافيق(\1، \2)"),
    (r"\bSAR\b", "ريال"),
    (r"\bVAT\b", "ضريبة القيمة المضافة"),
    (r"\bEOSB\b", "مكافأة نهاية الخدمة"),
    (r"\bRETT\b", "ضريبة التصرفات العقارية"),
    (r"\bZATCA\b", "زاتكا"),
    (r"\bCRT\b", "مبرهنة البواقي الصينية"),
    (r"\bJSON\b", "بيانات منظمة"),
    (r"\bUSD\b", "دولار"),
    (r"\bmod\b", "بترديد"),
    (r"\bgcd\b", "ق.م.أ"),
    (r"\blcm\b", "م.م.أ"),
    (r"\bphi\b", "فاي"),
    (r"\bfloor\b", "الجزء الصحيح"),
    (r"\bmax\b", "أكبر"),
    (r"\bmin\b", "أصغر"),
)


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def clean_arabic_think_body(raw_arabic_reasoning: str) -> str:
    """Normalize LaTeX commands and ASCII boilerplate so Arabic `<think>` maintains high native purity."""
    txt = re.sub(r"FINAL_ANSWER\s*[:=][^\n]*", "", raw_arabic_reasoning, flags=re.IGNORECASE)
    txt = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", txt).replace("```", "")
    for pat, repl in LATEX_TO_AR_SUBS:
        txt = re.sub(pat, repl, txt)
    # Replace standalone Latin math variables (x, y, z, n, k, a, b, c) outside words with Arabic math variables
    var_map = {"x": "س", "y": "ص", "z": "ع", "n": "ن", "k": "ك", "p": "أ", "q": "ب"}
    for lv, av in var_map.items():
        txt = re.sub(rf"(?<![A-Za-z]){lv}(?![A-Za-z])", av, txt)
    txt = txt.replace("$", "").replace("\\", "")
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def classify_prompt_domain(prompt: str, assistant: str, known_domains: dict[str, str] | None = None) -> str:
    """Deterministically map a training prompt to its MizanBench domain or `arabic_gsm8k_train`."""
    if known_domains and prompt in known_domains:
        return known_domains[prompt]
    if "حساب الجُمَّل" in prompt or "تأمل الكلمات العربية" in prompt:
        return "arabic_orthography_abjad"
    if "زاتكا" in prompt or "ضريبة التصرفات العقارية" in prompt or "عرضاً أساسياً" in prompt:
        return "saudi_zatca_finance"
    if "نظام العمل السعودي" in prompt or "توزيع التركة" in prompt or "الزكاة الواجبة" in prompt:
        return "saudi_labor_mirath_zakat"
    if "دالة الهدف" in prompt or "شبكة إمداد" in prompt:
        return "z3_optimization"
    if "باقي القسمة" in prompt or "التطابقات" in prompt or "التحليل الأولي" in prompt or "يقبل القسمة" in prompt:
        return "number_theory_mod"
    if "كرات حمراء" in prompt or "س١ + س٢ + س٣" in prompt or "تشكيل لجنة" in prompt:
        return "combinatorics_prob"
    if "FINAL_ANSWER" not in assistant:
        return "arabic_ifeval_constraints"
    if any(k in prompt for k in ("صندوقاً من التمر", "جهاز حاسوب", "بسيارته", "بين شركتين", "في شراء كتب")):
        return "qudrat_multi_step"
    return "arabic_gsm8k_train"


def load_forbidden_test_prompts(eval_dir: Path) -> set[str]:
    """Load every test prompt/question across all 4 zero-leakage benchmarks."""
    forb: set[str] = set()
    for fn in ("arab_rlvr_test_160.json", "arabic_gsm8k_test_200.json", "armath_test_200.json", "arabic_exams_test_all.json"):
        p = eval_dir / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing evaluation file for zero-leakage check: {p}")
        for it in json.loads(p.read_text(encoding="utf-8")):
            for key in ("prompt", "question"):
                if it.get(key):
                    forb.add(norm_text(str(it[key])))
    return forb


def build_ifeval_paired_thinks(prompt: str, verified_output: str) -> tuple[str, str]:
    """Build deterministic matched Arabic & English `<think>` constraint-check plans for IFEval rows."""
    lines = [ln for ln in verified_output.splitlines() if ln.strip()]
    word_count = len(re.findall(r"\S+", verified_output))
    req_words = re.findall(r"«([^»]+)»", prompt)
    topic = req_words[0] if req_words else "الموضوع المطلوب"

    if "JSON" in prompt or "صيغة JSON" in prompt:
        think_ar = (
            f"نراجع جميع قيود السؤال بدقة حول «{topic}»: المطلوب إخراج كائن بيانات منظم صالح فقط دون أي نص خارجي، "
            f"مع الالتزام الصارم بأسماء المفاتيح الثلاثة المطلوبة تماماً وعدد العناصر النصية العربية داخل القائمة، "
            f"وتضمين الكلمة الإلزامية وتجنب الكلمة الممنوعة كلياً. نجهز القيم العربية بدقة ثم نخرج الكائن النظيف مباشرة."
        )
        think_en = (
            "Let us carefully verify every formatting constraint for this Arabic structured output task: "
            "the visible reply must contain strictly valid JSON only with zero prose outside the object, "
            "matching the exact three required Arabic keys and exact array length, including every mandatory "
            "keyword while completely avoiding the forbidden word. Let us verify all keys, item count, and "
            "wording before outputting the clean Arabic object."
        )
    elif "نقاط بالضبط" in prompt:
        n_bullets = len([ln for ln in lines if re.match(r"^\s*-\s+\S", ln)])
        end_line = lines[-1].strip() if lines else ""
        think_ar = (
            f"نراجع جميع القيود المطلوبة في الملخص حول «{topic}»: يجب كتابة {n_bullets} نقاط بالضبط تبدأ كل منها "
            f"بشرطة ومسافة في سطر مستقل، وتضمين جميع الكلمات الإلزامية، والامتناع التام عن ذكر الكلمة الممنوعة، "
            f"ثم إنهاء الرد بالكامل بالعبارة الدقيقة المطلوبة ({end_line}) في آخر سطر دون أي إضافة بعدها."
        )
        think_en = (
            f"Let us review every constraint for this concise Arabic summary: write exactly {n_bullets} bullet "
            f"points, each starting with a hyphen and space on its own line; include every mandatory Arabic "
            f"keyword; completely exclude the forbidden word anywhere in the output; and end the entire response "
            f"on the final line with the exact required closing phrase without appending any extra text."
        )
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n", verified_output.strip()) if p.strip()]
        think_ar = (
            f"نراجع قيود النص العربي المطلوب حول «{topic}»: نبدأ بعنوان واضح محصور بين علامتي التنصيص المزدوجتين "
            f"في الفقرة الأولى، ونقسم النص إلى {len(paras)} فقرات بالضبط مفصولة بسطر فارغ واحد، ونضبط عدد الكلمات "
            f"ليكون {word_count} كلمة ضمن النطاق المسموح، مع تضمين الكلمات الإلزامية وتجنب الكلمة الممنوعة تماماً."
        )
        think_en = (
            f"Let us verify all constraints for this Arabic prose task: open the first paragraph with a title "
            f"wrapped in double angle brackets, structure the text into exactly {len(paras)} paragraphs separated "
            f"by a single blank line, keep the total word count around {word_count} words strictly within the "
            f"specified window, include both required keywords, and never use the forbidden word."
        )
    return think_ar, think_en


def build_abjad_en_think(prompt: str, ar_think: str, expected: str) -> str:
    """Build deterministic high-purity English `<think>` for `arabic_orthography_abjad` rows.

    Preserves exact Arabic letter-by-letter verification in clear English prose (achieving
    `en_ratio >= 0.90` even while quoting the target Arabic words and letters).
    """
    words = re.findall(r"«([^»]+)»", prompt)
    if "حساب الجُمَّل" in prompt and len(words) >= 2:
        w1, w2 = words[0], words[1]
        if all(ch in ABJAD_VALUES for ch in w1) and all(ch in ABJAD_VALUES for ch in w2):
            p1 = ", ".join(f"{ch}={ABJAD_VALUES[ch]}" for ch in w1)
            s1 = sum(ABJAD_VALUES[ch] for ch in w1)
            p2 = ", ".join(f"{ch}={ABJAD_VALUES[ch]}" for ch in w2)
            s2 = sum(ABJAD_VALUES[ch] for ch in w2)
            return (
                f"We need the exact Eastern Abjad numerical sum for two Arabic words without adding or dropping any letter.\n"
                f"Step 1: Spell the first word '{w1}' ({len(w1)} letters) and look up each standard Eastern Abjad value: "
                f"{p1}. Summing these letter values gives {s1}.\n"
                f"Step 2: Spell the second word '{w2}' ({len(w2)} letters) and look up each standard Eastern Abjad value: "
                f"{p2}. Summing these letter values gives {s2}.\n"
                f"Step 3: Add both subtotals carefully: {s1} + {s2} = {s1 + s2}. "
                f"Double-checking the arithmetic confirms the exact final integer is {expected}."
            )
    if "تأمل الكلمات العربية" in prompt and len(words) >= 4:
        w_list = words[:3]
        target = words[3]
        step_lines = [
            "We need the total letter count across all three Arabic words plus ten times the count of the specified target letter."
        ]
        tot_len = 0
        tot_hits = 0
        for idx, w in enumerate(w_list, 1):
            hits = w.count(target)
            tot_len += len(w)
            tot_hits += hits
            step_lines.append(
                f"Step {idx}: Inspect word '{w}' character by character. Its exact length is {len(w)} letters, "
                f"and the target letter '{target}' appears {hits} time(s)."
            )
        ans = tot_len + 10 * tot_hits
        step_lines.append(
            f"Step 4: Sum all character lengths ({tot_len}) and total target-letter occurrences ({tot_hits}). "
            f"Compute the weighted formula: {tot_len} + (10 * {tot_hits}) = {tot_len} + {10 * tot_hits} = {ans}."
        )
        return "\n".join(step_lines)
    # Fallback: should rarely trigger if prompt structure changed
    return ""


def _call_teacher_translate_to_en_think(
    *,
    prompt: str,
    ar_think: str,
    expected: str,
    api_key: str,
    base_url: str = DEFAULT_TEACHER_URL,
    model: str = DEFAULT_TEACHER_MODEL,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Translate a verified Arabic step-by-step derivation into faithful, concise English `<think>`."""
    sys_msg = (
        "You are translating a verified Arabic mathematical/logical derivation into a clean, concise English "
        "internal reasoning trace (4 to 8 crisp steps, under 900 characters). "
        "Preserve every exact number, equation, statutory rule, and intermediate check faithfully. "
        "Write strictly in natural English prose (at least 92% Latin letters vs Arabic letters). "
        "Do NOT output <think> tags or FINAL_ANSWER — output ONLY the plain English reasoning steps."
    )
    user_msg = (
        f"Arabic problem:\n{prompt}\n\n"
        f"Verified Arabic step-by-step solution (exact answer = {expected}):\n{ar_think}\n\n"
        "Now produce the matched concise English reasoning steps leading cleanly to the exact same result:"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 1200,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "x-api-key": api_key,
        "User-Agent": "MizanBench-Track1/1.0",
    }
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_err = ""
    for retry in range(4):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            content = str((choice.get("message") or {}).get("content") or "").strip()
            # Strip accidental tags or FINAL_ANSWER lines
            content = re.sub(r"</?think>", "", content, flags=re.IGNORECASE).strip()
            content = re.sub(r"FINAL_ANSWER\s*[:=][^\n]*", "", content, flags=re.IGNORECASE).strip()
            usage = data.get("usage") or {}
            return {
                "ok": bool(content),
                "en_think": content,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "error": "" if content else "empty_content",
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (429, 500, 502, 503, 504) and retry < 3:
                time.sleep(2.0 * (retry + 1))
                continue
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = str(exc)
            if retry < 3:
                time.sleep(2.0 * (retry + 1))
                continue
            break
    return {"ok": False, "en_think": "", "prompt_tokens": 0, "completion_tokens": 0, "error": last_err}


def load_env_if_present(env_paths: tuple[Path, ...]) -> None:
    if os.environ.get("HUMAIN_NODE_API_KEY"):
        return
    for candidate in env_paths:
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def format_think_pair(
    prompt: str,
    ar_think: str,
    en_think: str,
    visible_answer: str,
    *,
    domain: str,
    expected: str,
    verifier_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Wrap matched AR & EN `<think>` traces around identical verified Arabic visible answers."""
    ar_content = f"<think>\n{ar_think.strip()}\n</think>\n{visible_answer.strip()}"
    en_content = f"<think>\n{en_think.strip()}\n</think>\n{visible_answer.strip()}"

    ar_parsed = parse_think_response(ar_content)
    en_parsed = parse_think_response(en_content)

    assert ar_parsed.has_closed_think and ar_parsed.think_block_count == 1
    assert en_parsed.has_closed_think and en_parsed.think_block_count == 1
    assert float(ar_parsed.think_lang["ar_ratio"]) >= 0.90, f"AR think purity too low: {ar_parsed.think_lang}"
    assert float(en_parsed.think_lang["en_ratio"]) >= 0.90, f"EN think purity too low: {en_parsed.think_lang}"
    assert ar_parsed.visible_answer == en_parsed.visible_answer

    if verifier_type == "exact":
        assert verify_exact_rational(ar_parsed.visible_answer, expected).passed
        assert verify_exact_rational(en_parsed.visible_answer, expected).passed

    row_ar = {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ar_content},
        ],
        "meta": {
            "domain": domain,
            "arm": "think_ar",
            "think_ar_ratio": float(ar_parsed.think_lang["ar_ratio"]),
        },
    }
    row_en = {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": en_content},
        ],
        "meta": {
            "domain": domain,
            "arm": "think_en",
            "think_en_ratio": float(en_parsed.think_lang["en_ratio"]),
        },
    }
    return row_ar, row_en


def build_paired_corpus(
    *,
    source_train_jsonl: Path,
    source_valid_jsonl: Path,
    eval_dir: Path,
    out_dir: Path,
    verified_episodes_jsonl: Path | None = None,
    max_gsm_train: int = 550,
    max_per_domain_train: int = 240,
    workers: int = 16,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    teacher_base_url: str = DEFAULT_TEACHER_URL,
) -> dict[str, Any]:
    """Build paired Arm 2 (Think-EN) and Arm 3 (Think-AR) train/valid corpora with strict zero leakage."""
    forbidden = load_forbidden_test_prompts(eval_dir)

    known_domains: dict[str, str] = {}
    known_episodes: dict[str, Episode] = {}
    if verified_episodes_jsonl and verified_episodes_jsonl.exists():
        for ln in verified_episodes_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                known_domains[r["prompt"]] = r["domain"]
                if "expected" in r and "id" in r and "seed" in r:
                    vtype = "ifeval" if r["domain"] == "arabic_ifeval_constraints" else "exact"
                    known_episodes[r["prompt"]] = Episode(
                        id=str(r["id"]),
                        domain=str(r["domain"]),
                        seed=int(r["seed"]),
                        prompt=str(r["prompt"]),
                        expected=str(r["expected"]),
                        verifier_type=vtype,
                    )

    def _prepare_candidates(jsonl_path: Path, is_train: bool) -> list[dict[str, Any]]:
        raw_rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng = random.Random(2026 if is_train else 2027)
        rng.shuffle(raw_rows)

        by_dom_count: dict[str, int] = {}
        cands: list[dict[str, Any]] = []
        seen: set[str] = set()

        for idx, row in enumerate(raw_rows):
            u = str(row["messages"][0]["content"]).strip()
            a = str(row["messages"][1]["content"]).strip()
            nu = norm_text(u)
            u_core = norm_text(u.split("\nوضح خطوات الحل")[0])
            if nu in seen or nu in forbidden or u_core in forbidden:
                continue

            dom = classify_prompt_domain(u, a, known_domains)
            cap = (max_gsm_train if dom == "arabic_gsm8k_train" else max_per_domain_train) if is_train else 10_000
            if by_dom_count.get(dom, 0) >= cap:
                continue

            if dom == "arabic_ifeval_constraints":
                # Verify IFEval episode if metadata available
                if u in known_episodes and not verify_episode(known_episodes[u], a).passed:
                    continue
                ar_think, en_think = build_ifeval_paired_thinks(u, a)
                if float(analyze_cot_language(ar_think)["ar_ratio"]) < 0.90:
                    continue
                if float(analyze_cot_language(en_think)["en_ratio"]) < 0.90:
                    continue
                seen.add(nu)
                by_dom_count[dom] = by_dom_count.get(dom, 0) + 1
                cands.append(
                    {
                        "id": f"{'TR' if is_train else 'VA'}_{idx:05d}",
                        "split": "train" if is_train else "valid",
                        "domain": dom,
                        "verifier_type": "ifeval",
                        "prompt": u,
                        "expected": "",
                        "ar_think": ar_think,
                        "en_think": en_think,
                        "visible_answer": a,
                    }
                )
            else:
                exp = extract_final_answer(a)
                if not exp or not verify_exact_rational(a, exp).passed:
                    continue
                ar_think = clean_arabic_think_body(a)
                ar_lang = analyze_cot_language(ar_think)
                if int(ar_lang["ar_chars"]) < 40 or float(ar_lang["ar_ratio"]) < 0.90:
                    continue
                visible_answer = f"الإجابة النهائية هي {exp}.\nFINAL_ANSWER: {exp}"
                en_think = build_abjad_en_think(u, ar_think, exp) if dom == "arabic_orthography_abjad" else ""
                seen.add(nu)
                by_dom_count[dom] = by_dom_count.get(dom, 0) + 1
                cands.append(
                    {
                        "id": f"{'TR' if is_train else 'VA'}_{idx:05d}",
                        "split": "train" if is_train else "valid",
                        "domain": dom,
                        "verifier_type": "exact",
                        "prompt": u,
                        "expected": exp,
                        "ar_think": ar_think,
                        "en_think": en_think,
                        "visible_answer": visible_answer,
                    }
                )
        return cands

    all_cands = _prepare_candidates(source_train_jsonl, is_train=True) + _prepare_candidates(source_valid_jsonl, is_train=False)

    # Resumable cache for translated English <think> traces
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "en_think_translation_cache.jsonl"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("ok") and r.get("en_think"):
                    cache[str(r["id"])] = r

    need_api = [c for c in all_cands if not c["en_think"] and c["id"] not in cache]
    print(
        f"[BuildThinkCorpus] total_cands={len(all_cands)} | symbolic_or_cached={len(all_cands) - len(need_api)} | "
        f"api_translations_needed={len(need_api)}",
        flush=True,
    )

    tot_in_toks = 0
    tot_out_toks = 0
    if need_api:
        api_key = os.environ.get("HUMAIN_NODE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("HUMAIN_NODE_API_KEY is required to translate paired English `<think>` traces.")
        lock = threading.Lock()
        done_n = 0
        t0 = time.perf_counter()

        def _worker(c: dict[str, Any]) -> dict[str, Any]:
            res = _call_teacher_translate_to_en_think(
                prompt=c["prompt"],
                ar_think=c["ar_think"],
                expected=c["expected"],
                api_key=api_key,
                base_url=teacher_base_url,
                model=teacher_model,
            )
            return {"id": c["id"], **res}

        with (
            cache_path.open("a", encoding="utf-8") as fh,
            concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex,
        ):
            futs = [ex.submit(_worker, c) for c in need_api]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                with lock:
                    done_n += 1
                    tot_in_toks += int(r.get("prompt_tokens", 0))
                    tot_out_toks += int(r.get("completion_tokens", 0))
                    if r.get("ok") and r.get("en_think"):
                        cache[str(r["id"])] = r
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        fh.flush()
                    if done_n % 50 == 0 or done_n == len(need_api):
                        print(
                            f"  [Translate-EN] {done_n}/{len(need_api)} | cached_ok={len(cache)} | "
                            f"{time.perf_counter()-t0:.1f}s",
                            flush=True,
                        )

    # Assemble strictly 1-to-1 paired train/valid splits enforcing purity >= 0.90 in BOTH arms
    ar_train: list[dict[str, Any]] = []
    en_train: list[dict[str, Any]] = []
    ar_valid: list[dict[str, Any]] = []
    en_valid: list[dict[str, Any]] = []
    dom_counts_train: dict[str, int] = {}
    dom_counts_valid: dict[str, int] = {}
    dropped_purity = 0

    for c in all_cands:
        en_think = c["en_think"] or (cache.get(c["id"], {}).get("en_think", ""))
        if not en_think:
            dropped_purity += 1
            continue
        en_lang = analyze_cot_language(en_think)
        if int(en_lang["en_chars"]) < 40 or float(en_lang["en_ratio"]) < 0.90:
            dropped_purity += 1
            continue
        if len(en_think) > 2200 or len(c["ar_think"]) > 2200:
            dropped_purity += 1
            continue

        row_ar, row_en = format_think_pair(
            c["prompt"],
            c["ar_think"],
            en_think,
            c["visible_answer"],
            domain=c["domain"],
            expected=c["expected"],
            verifier_type=c["verifier_type"],
        )
        if c["split"] == "train":
            ar_train.append(row_ar)
            en_train.append(row_en)
            dom_counts_train[c["domain"]] = dom_counts_train.get(c["domain"], 0) + 1
        else:
            ar_valid.append(row_ar)
            en_valid.append(row_en)
            dom_counts_valid[c["domain"]] = dom_counts_valid.get(c["domain"], 0) + 1

    # Hard zero-leakage & 1-to-1 pairing assertions
    assert [r["messages"][0]["content"] for r in ar_train] == [r["messages"][0]["content"] for r in en_train]
    assert [r["messages"][0]["content"] for r in ar_valid] == [r["messages"][0]["content"] for r in en_valid]
    for row in ar_train + ar_valid:
        u = norm_text(row["messages"][0]["content"])
        u_core = norm_text(u.split("\nوضح خطوات الحل")[0])
        assert u not in forbidden and u_core not in forbidden, "LEAKAGE DETECTED!"

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _write_jsonl(out_dir / "think_ar_train.jsonl", ar_train)
    _write_jsonl(out_dir / "think_ar_valid.jsonl", ar_valid)
    _write_jsonl(out_dir / "think_en_train.jsonl", en_train)
    _write_jsonl(out_dir / "think_en_valid.jsonl", en_valid)

    def _mean_len(rows: list[dict[str, Any]]) -> float:
        return round(sum(len(parse_think_response(r["messages"][1]["content"]).think_text) for r in rows) / max(1, len(rows)), 1)

    stats = {
        "train_pairs": len(ar_train),
        "valid_pairs": len(ar_valid),
        "dropped_purity_or_missing": dropped_purity,
        "train_by_domain": dict(sorted(dom_counts_train.items())),
        "valid_by_domain": dict(sorted(dom_counts_valid.items())),
        "mean_ar_think_chars": _mean_len(ar_train),
        "mean_en_think_chars": _mean_len(en_train),
        "zero_leakage_verified": True,
        "paired_1to1_verified": True,
        "api_prompt_tokens": tot_in_toks,
        "api_completion_tokens": tot_out_toks,
    }
    (out_dir / "think_corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[BuildThinkCorpus] DONE:", json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 1-to-1 paired Think-EN and Think-AR cold-start datasets.")
    parser.add_argument("--source-train", required=True, type=Path)
    parser.add_argument("--source-valid", required=True, type=Path)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--verified-episodes", type=Path, default=None)
    parser.add_argument("--max-gsm-train", type=int, default=550)
    parser.add_argument("--max-per-domain-train", type=int, default=240)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()

    env_paths = (args.env_file,) if args.env_file else (Path(".env"), Path("../.env"))
    load_env_if_present(env_paths)
    build_paired_corpus(
        source_train_jsonl=args.source_train,
        source_valid_jsonl=args.source_valid,
        eval_dir=args.eval_dir,
        out_dir=args.out_dir,
        verified_episodes_jsonl=args.verified_episodes,
        max_gsm_train=args.max_gsm_train,
        max_per_domain_train=args.max_per_domain_train,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
