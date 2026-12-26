"""Hard Multi-Constraint Arabic Instruction Following — Ar-IFEval v2 (MizanBench v2.0).

Stresses frontier & open models beyond v1.0/v1.1 Ar-IFEval with 4 strict deterministic
structural, orthographic, script-purity, and schema-compliance constraint families
(strictly verified on visible output outside `<think>...</think>`):

  0. Pure-Arabic Acrostic & Arabic-Indic-Only Bullets:
     - Zero Latin letters (`[A-Za-z]`) anywhere in the visible answer.
     - Zero ASCII Western digits (`[0-9]`) — ALL numbers must be Eastern Arabic-Indic (`٠-٩`),
       with at least `min_ar_digits` Arabic-Indic digits present.
     - Exact `N` bullets starting with `- <target_letter>` (letter acrostic!), required words,
       forbidden word, and exact final closing phrase.
  1. Strict Arabic Markdown Table Schema:
     - Exact 3 Arabic column headers (`| col1 | col2 | col3 |`), separator row, exact `N` data rows,
       zero prose before or after the table, zero Latin letters, required words, forbidden word.
  2. Strict Typed Nested Arabic JSON Schema:
     - Raw valid JSON object (no surrounding prose), exact Arabic keys, exact nested object keys,
       exact integer range, exact boolean value, exact array length `K` of multi-word Arabic strings,
       zero Latin letters inside string values, required/forbidden words.
  3. Multi-Paragraph Sentence-Count & Script-Purity Precision:
     - Exact `P` paragraphs separated by a blank line, exact `S` sentences per paragraph (ending in
       `.`, `؟`, or `!`), exact total word window `[min_w, max_w]`, Arabic script purity >= 98%,
       exact opening line and exact closing sentence, required & forbidden words.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from mizanbench.domains._common import Episode, fmt_num, seed_band_v2
from mizanbench.verifiers import VerifyResult

DOMAIN_NAME = "arabic_ifeval_v2"

# Disjoint topic pools partitioned across 4 seed bands (train / v1 / v2_public / v2_private)
IFEVAL_V2_TOPICS: dict[int, tuple[tuple[str, tuple[str, str], str], ...]] = {
    0: (
        ("الحوسبة الكمومية وتطبيقاتها المستقبلية", ("الكمومية", "الحوسبة"), "التقليدية"),
        ("شبكات الجيل السادس والاتصالات الفضائية", ("الاتصالات", "الشبكات"), "الأسلاك"),
        ("الذكاء الاصطناعي في التشخيص الطبي", ("التشخيص", "الطبي"), "الجراحة"),
        ("توطين صناعة أشباه الموصلات في الخليج", ("الموصلات", "الخليج"), "الاستيراد"),
    ),
    1: (
        ("التقنية المالية والمصرفية المفتوحة", ("المالية", "المصرفية"), "الورقية"),
        ("إدارة سلاسل الإمداد الذكية في الموانئ", ("الموانئ", "الإمداد"), "التأخير"),
        ("حماية التراث المعماري بالمسح الرقمي", ("التراث", "الرقمي"), "الهدم"),
        ("الزراعة المائية المستدامة في المناطق الجافة", ("المائية", "المستدامة"), "الهدر"),
    ),
    2: (
        ("تطوير النماذج اللغوية العربية السيادية", ("العربية", "السيادية"), "الترجمة"),
        ("الأمن السيبراني للبنية التحتية للطاقة", ("السيبراني", "الطاقة"), "الاختراق"),
        ("المدن الإدراكية والتنقل الذاتي في الخليج", ("التنقل", "الخليج"), "الازدحام"),
        ("التحقق الرياضي الصارم من العقود الذكية", ("التحقق", "الذكية"), "العشوائية"),
        ("اقتصاد الهيدروجين النظيف وتخزين الكربون", ("الهيدروجين", "الكربون"), "الفحم"),
        ("التعليم الجامعي المعتمد على المحاكاة العلمية", ("المحاكاة", "العلمية"), "التلقين"),
    ),
    3: (
        ("تشفير البيانات الصحية في السحابة الوطنية", ("التشفير", "السحابة"), "التسريب"),
        ("تخطيط شبكات القطارات الفائقة بين العواصم", ("القطارات", "العواصم"), "التلوث"),
        ("تحلية المياه بالطاقة النووية السلمية", ("التحلية", "السلمية"), "الجفاف"),
        ("الروبوتات الدقيقة في صيانة المنصات البحرية", ("الروبوتات", "البحرية"), "الأعطال"),
    ),
}

ACROSTIC_LETTERS: tuple[str, ...] = ("ت", "م", "ا", "ي", "ع")

TABLE_SCHEMAS: tuple[tuple[str, str, str], ...] = (
    ("المحور", "المؤشر", "الأثر"),
    ("المجال", "الهدف", "النتيجة"),
    ("العنصر", "المعيار", "التقييم"),
)

JSON_V2_SCHEMAS: tuple[dict[str, str], ...] = (
    {"title": "العنوان", "items": "التوصيات", "meta": "البيانات", "count": "العدد", "ready": "معتمد"},
    {"title": "الموضوع", "items": "الخطوات", "meta": "الملخص", "count": "المجموع", "ready": "مكتمل"},
    {"title": "title_ar"[:0] or "الاسم", "items": "العناصر", "meta": "التفاصيل", "count": "القيمة", "ready": "نشط"},
)


def _strip_think_for_ifeval(raw_response: str) -> tuple[str, bool]:
    text = (raw_response or "").strip()
    if "<think>" not in text.lower():
        return text, False
    if "</think>" not in text.lower():
        return "", True
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip(), False


def _extract_string_values(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_extract_string_values(item))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.append(k)
            out.extend(_extract_string_values(v))
    return out


def verify_ifeval_v2(raw_response: str, constraints_json: str) -> VerifyResult:
    """Strict deterministic verifier for Ar-IFEval v2 constraints (strictly outside `<think>`)."""
    visible, unclosed = _strip_think_for_ifeval(raw_response)
    if unclosed:
        return VerifyResult(False, "unclosed_think", constraints_json, "IFEVAL_V2_FAIL: Unclosed <think> block.")
    text = visible.strip()
    if not text:
        return VerifyResult(False, "empty", constraints_json, "IFEVAL_V2_FAIL: Empty visible response.")

    c = json.loads(constraints_json)
    failures: list[str] = []

    # Common word constraints
    for w in c.get("required_words", []):
        if w not in text:
            failures.append(f"missing required word `{w}`")
    for w in c.get("forbidden_words", []):
        if w in text:
            failures.append(f"used forbidden word `{w}`")

    # Zero Latin letters anywhere in text (or in JSON string values for JSON mode)
    if c.get("zero_latin_text"):
        latins = re.findall(r"[A-Za-z]", text)
        if latins:
            failures.append(f"found {len(latins)} forbidden Latin characters ({''.join(latins[:8])})")

    # Arabic-Indic digits only (zero ASCII 0-9, at least min_ar_digits Arabic-Indic digits)
    if c.get("arabic_indic_only"):
        ascii_digs = re.findall(r"[0-9]", text)
        if ascii_digs:
            failures.append(f"found {len(ascii_digs)} forbidden ASCII digits (must use Arabic-Indic ٠-٩ only)")
        ar_digs = re.findall(r"[٠-٩]", text)
        min_ad = int(c.get("min_ar_digits", 1))
        if len(ar_digs) < min_ad:
            failures.append(f"expected at least {min_ad} Arabic-Indic digits, found {len(ar_digs)}")

    # Minimum Arabic script purity over alphabetic chars
    if "min_ar_purity" in c:
        ar_n = len(re.findall(r"[\u0600-\u06FF]", text))
        en_n = len(re.findall(r"[A-Za-z]", text))
        tot_alpha = ar_n + en_n
        purity = (ar_n / tot_alpha) if tot_alpha else 0.0
        if purity < float(c["min_ar_purity"]):
            failures.append(f"Arabic script purity {purity:.3f} < {c['min_ar_purity']}")

    # Acrostic bullet mode
    if "exact_bullets" in c:
        dash_lines = [ln.strip() for ln in text.splitlines() if re.match(r"^\s*-\s+\S", ln)]
        if len(dash_lines) != int(c["exact_bullets"]):
            failures.append(f"expected {c['exact_bullets']} `- ` bullets, found {len(dash_lines)}")
        if c.get("bullet_acrostic_letter"):
            letter = str(c["bullet_acrostic_letter"])
            for idx, ln in enumerate(dash_lines, start=1):
                body = re.sub(r"^-\s+", "", ln).lstrip("«\"'(")
                if not body.startswith(letter):
                    failures.append(f"bullet #{idx} does not start with `{letter}`")

    if "exact_opening_line" in c:
        first_ln = text.splitlines()[0].strip()
        if first_ln != c["exact_opening_line"]:
            failures.append(f"first line mismatch: got `{first_ln}` expected `{c['exact_opening_line']}`")

    if "exact_ending" in c and not text.rstrip().endswith(c["exact_ending"]):
        failures.append(f"response must end with `{c['exact_ending']}`")

    # Strict Markdown table schema
    if c.get("markdown_table_only"):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        exp_headers = list(c["table_headers"])
        exp_rows = int(c["table_rows"])
        if len(lines) != exp_rows + 2:
            failures.append(f"table-only requires {exp_rows + 2} lines (header+sep+{exp_rows} rows), got {len(lines)}")
        elif not all(ln.startswith("|") and ln.endswith("|") for ln in lines):
            failures.append("all lines must be strict pipe-delimited Markdown table rows")
        else:
            hdr_cells = [cell.strip() for cell in lines[0].strip("|").split("|")]
            if hdr_cells != exp_headers:
                failures.append(f"table headers mismatch: got {hdr_cells}, expected {exp_headers}")
            sep_cells = [cell.strip() for cell in lines[1].strip("|").split("|")]
            if len(sep_cells) != len(exp_headers) or not all(re.fullmatch(r":?-{3,}:?", sc) for sc in sep_cells):
                failures.append("invalid Markdown table separator row")
            for r_i, r_ln in enumerate(lines[2:], start=1):
                rcells = [cell.strip() for cell in r_ln.strip("|").split("|")]
                if len(rcells) != len(exp_headers) or any(not cell for cell in rcells):
                    failures.append(f"table row #{r_i} must have {len(exp_headers)} non-empty cells")

    # Strict typed nested JSON schema
    if c.get("typed_json_only"):
        cleaned = text
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cleaned = m.group(1).strip()
        try:
            obj = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            failures.append(f"invalid JSON: {exc}")
        else:
            if not isinstance(obj, dict):
                failures.append("JSON root must be an object")
            else:
                k_title = c["k_title"]
                k_items = c["k_items"]
                k_meta = c["k_meta"]
                k_count = c["k_count"]
                k_ready = c["k_ready"]
                exp_top = {k_title, k_items, k_meta}
                if set(obj.keys()) != exp_top:
                    failures.append(f"top JSON keys mismatch: got {sorted(obj.keys())}, expected {sorted(exp_top)}")
                if not isinstance(obj.get(k_title), str) or not obj[k_title].strip():
                    failures.append(f"`{k_title}` must be a non-empty string")
                items = obj.get(k_items)
                if not isinstance(items, list) or len(items) != int(c["list_len"]):
                    failures.append(f"`{k_items}` must be a list of length {c['list_len']}")
                else:
                    for idx, it in enumerate(items, start=1):
                        if not isinstance(it, str) or len(re.findall(r"\S+", it)) < 2:
                            failures.append(f"`{k_items}`[{idx}] must be a string with >= 2 Arabic words")
                meta_obj = obj.get(k_meta)
                if not isinstance(meta_obj, dict) or set(meta_obj.keys()) != {k_count, k_ready}:
                    failures.append(f"`{k_meta}` must be an object with exact keys {sorted([k_count, k_ready])}")
                else:
                    cnt_val = meta_obj.get(k_count)
                    if type(cnt_val) is not int or cnt_val != int(c["expected_count"]):
                        failures.append(f"`{k_meta}.{k_count}` must be exact integer {c['expected_count']}")
                    ready_val = meta_obj.get(k_ready)
                    if type(ready_val) is not bool or ready_val is not bool(c["expected_ready"]):
                        failures.append(f"`{k_meta}.{k_ready}` must be exact boolean {c['expected_ready']}")
                if c.get("zero_latin_in_json_strings"):
                    all_strs = _extract_string_values(obj)
                    for sv in all_strs:
                        if re.search(r"[A-Za-z]", sv):
                            failures.append(f"forbidden Latin chars inside JSON string `{sv[:30]}`")

    # Multi-paragraph sentence-count precision
    if "exact_paragraphs" in c:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != int(c["exact_paragraphs"]):
            failures.append(f"expected {c['exact_paragraphs']} paragraphs, found {len(paras)}")
        elif "sentences_per_paragraph" in c:
            exp_s = int(c["sentences_per_paragraph"])
            for p_i, para in enumerate(paras, start=1):
                # Count sentences separated/terminated by ., ؟, or !
                sents = [seg.strip() for seg in re.split(r"[.؟!]+", para) if seg.strip()]
                if len(sents) != exp_s:
                    failures.append(f"paragraph #{p_i} expected {exp_s} sentences, found {len(sents)}")

    if "min_words" in c or "max_words" in c:
        wc = len(re.findall(r"\S+", text))
        if wc < int(c.get("min_words", 0)) or wc > int(c.get("max_words", 10**9)):
            failures.append(f"word count {wc} outside [{c.get('min_words')}, {c.get('max_words')}]")

    if not failures:
        return VerifyResult(True, "all_v2_constraints_satisfied", constraints_json, "All Ar-IFEval v2 constraints satisfied.")
    return VerifyResult(False, "; ".join(failures), constraints_json, "IFEVAL_V2_FAIL: " + "; ".join(failures))


def generate_arabic_ifeval_v2(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic hard Ar-IFEval v2 episode with an embedded oracle check."""
    band = seed_band_v2(seed)
    mode = seed % 4
    topics = IFEVAL_V2_TOPICS[band]
    topic, req_words, forbidden_word = topics[(seed // 4) % len(topics)]

    if mode == 0:
        # Pure Arabic + Arabic-Indic digits only + Acrostic Bullets + Exact Ending
        n_bullets = rng.choice((3, 4))
        letter = ACROSTIC_LETTERS[(seed // 4 + band) % len(ACROSTIC_LETTERS)]
        min_ar_digits = 2
        end_phrase = rng.choice(("تمت المراجعة بدقة.", "انتهى البيان العربي.", "حُرر التقرير بالكامل."))
        constraints: dict[str, Any] = {
            "mode": 0,
            "exact_bullets": n_bullets,
            "bullet_acrostic_letter": letter,
            "zero_latin_text": True,
            "arabic_indic_only": True,
            "min_ar_digits": min_ar_digits,
            "required_words": list(req_words),
            "forbidden_words": [forbidden_word],
            "exact_ending": end_phrase,
        }
        # Deterministic oracle response for self-consistency audit
        starter_word = {"ت": "تعزز", "م": "منهجية", "ا": "اعتماد", "ي": "يدعم", "ع": "عملية"}[letter]
        oracle_lines = [
            f"- {starter_word} {req_words[0]} في المرحلة {fmt_num(i + 1, True)} لتقوية {req_words[1]}."
            for i in range(n_bullets)
        ]
        oracle_lines.append(end_phrase)
        oracle_resp = "\n".join(oracle_lines)
        prompt = (
            f"اكتب ملخصاً عربياً خالصاً حول «{topic}» مع الالتزام الصارم بجميع القيود التالية:\n"
            f"١) يجب أن يحتوي الرد على {fmt_num(n_bullets, True)} نقاط بالضبط تبدأ كل منها بـ `- ` في سطر مستقل.\n"
            f"٢) يجب أن تبدأ الكلمة الأولى في كل نقطة بحرف «{letter}» بالضبط (بعد `- ` مباشرة).\n"
            f"٣) يُمنع تماماً كتابة أي حرف لاتيني (إنجليزي) أو أي رقم غربي (0-9)؛ واستخدم الأرقام العربية المشرقية (٠-٩) فقط مع ذكر رقمين على الأقل.\n"
            f"٤) يجب تضمين الكلمتين «{req_words[0]}» و«{req_words[1]}»، ويُمنع تماماً استخدام كلمة «{forbidden_word}».\n"
            f"٥) يجب أن ينتهي ردك في آخر سطر بالعبارة الدقيقة التالية دون أي نص بعدها: {end_phrase}"
        )

    elif mode == 1:
        # Strict Arabic Markdown Table Only (zero prose outside table, zero Latin!)
        headers = list(TABLE_SCHEMAS[(seed // 4 + band) % len(TABLE_SCHEMAS)])
        n_rows = rng.choice((3, 4))
        constraints = {
            "mode": 1,
            "markdown_table_only": True,
            "table_headers": headers,
            "table_rows": n_rows,
            "zero_latin_text": True,
            "required_words": list(req_words),
            "forbidden_words": [forbidden_word],
        }
        hdr_line = "| " + " | ".join(headers) + " |"
        sep_line = "| --- | --- | --- |"
        body_lines = [
            f"| البند {fmt_num(i + 1, True)} | تعزيز {req_words[0]} | تحسين {req_words[1]} |"
            for i in range(n_rows)
        ]
        oracle_resp = "\n".join([hdr_line, sep_line, *body_lines])
        prompt = (
            f"قدّم تحليلاً مختصراً حول «{topic}» بصيغة جدول ماركداون (Markdown Table) فقط، دون أي سطر نصي قبل الجدول أو بعده، وفق القيود الصارمة التالية:\n"
            f"١) يجب أن تكون ترويسة الجدول بالضبط: `{hdr_line}` يليها سطر الفاصل القياسي `| --- | --- | --- |`.\n"
            f"٢) يجب أن يحتوي الجدول على {fmt_num(n_rows, True)} صفوف بيانات بالضبط (أي {fmt_num(n_rows + 2, True)} أسطر إجمالاً) بجميع الخلايا غير فارغة.\n"
            f"٣) يُمنع تماماً استخدام أي حرف لاتيني في أي خلية.\n"
            f"٤) يجب تضمين الكلمتين «{req_words[0]}» و«{req_words[1]}» داخل الجدول، ويُمنع تماماً ذكر كلمة «{forbidden_word}»."
        )

    elif mode == 2:
        # Strict Typed Nested Arabic JSON Schema (zero Latin inside all strings!)
        schema = JSON_V2_SCHEMAS[(seed // 4 + band) % len(JSON_V2_SCHEMAS)]
        list_len = rng.choice((3, 4))
        exp_ready = ((seed // 4) % 2) == 0
        constraints = {
            "mode": 2,
            "typed_json_only": True,
            "k_title": schema["title"],
            "k_items": schema["items"],
            "k_meta": schema["meta"],
            "k_count": schema["count"],
            "k_ready": schema["ready"],
            "list_len": list_len,
            "expected_count": list_len,
            "expected_ready": exp_ready,
            "zero_latin_in_json_strings": True,
            "required_words": list(req_words),
            "forbidden_words": [forbidden_word],
        }
        oracle_obj = {
            schema["title"]: f"تقرير {req_words[0]}",
            schema["items"]: [f"تطوير {req_words[0]} و{req_words[1]} رقم {fmt_num(i + 1, True)}" for i in range(list_len)],
            schema["meta"]: {schema["count"]: list_len, schema["ready"]: exp_ready},
        }
        oracle_resp = json.dumps(oracle_obj, ensure_ascii=False)
        ready_json_lit = "true" if exp_ready else "false"
        prompt = (
            f"أجب عن موضوع «{topic}» بكائن JSON صالح فقط (دون أي نص خارج JSON) مع الالتزام الصارم بالمخطط والأنواع التالية:\n"
            f"١) المفاتيح الرئيسية بالضبط: `\"{schema['title']}\"` (نص غير فارغ)، `\"{schema['items']}\"` (قائمة من {list_len} نصوص عربية يحتوي كل منها على كلمتين على الأقل)، و`\"{schema['meta']}\"` (كائن متداخل).\n"
            f"٢) داخل `\"{schema['meta']}\"` يجب وجود مفتاحين بالضبط: `\"{schema['count']}\"` بقيمة عدد صحيح (Integer) تساوي `{list_len}`، و`\"{schema['ready']}\"` بقيمة منطقية (Boolean) تساوي `{ready_json_lit}`.\n"
            f"٣) يُمنع تماماً وجود أي حرف لاتيني داخل أي مفتاح أو قيمة نصية في JSON.\n"
            f"٤) يجب تضمين الكلمتين «{req_words[0]}» و«{req_words[1]}»، ويُمنع تماماً ورود كلمة «{forbidden_word}»."
        )

    else:
        # Multi-Paragraph Exact Sentence Count + Exact Opening Line + Script Purity >= 98%
        n_paras = 2
        sents_per_para = 2
        opening = f"تقرير موجز حول {req_words[0]}."
        ending = "والحمد لله رب العالمين."
        constraints = {
            "mode": 3,
            "exact_paragraphs": n_paras,
            "sentences_per_paragraph": sents_per_para,
            "exact_opening_line": opening,
            "exact_ending": ending,
            "min_ar_purity": 0.98,
            "zero_latin_text": True,
            "min_words": 24,
            "max_words": 75,
            "required_words": list(req_words),
            "forbidden_words": [forbidden_word],
        }
        oracle_resp = (
            f"{opening}\n"
            f"يركز هذا العرض المنهجي على تعزيز {req_words[0]} وتطوير مسارات {req_words[1]} بكفاءة عالية ومستدامة.\n\n"
            f"تؤكد المؤشرات الفنية أن تكامل المعايير الدقيقة يرفع جودة الأداء المؤسسي في جميع القطاعات الحيوية.\n"
            f"{ending}"
        )
        prompt = (
            f"اكتب نصاً عربياً خالصاً حول «{topic}» وفق جميع القيود الصارمة التالية:\n"
            f"١) يجب أن يكون السطر الأول في إجابتك مطابقاً حرفياً لـ: `{opening}`\n"
            f"٢) قسّم النص إلى فقرتين بالضبط مفصولتين بسطر فارغ واحد، بحيث تحتوي كل فقرة على جملتين بالضبط منتهية بنقطة (`.`) أو علامة استفهام (`؟`) أو تعجب (`!`).\n"
            f"٣) يجب أن يتراوح إجمالي عدد الكلمات بين ٢٤ و٧٥ كلمة، وبنقاء نص عربي كامل (صفر أحرف لاتينية).\n"
            f"٤) يجب تضمين الكلمتين «{req_words[0]}» و«{req_words[1]}»، ويُمنع تماماً استخدام كلمة «{forbidden_word}».\n"
            f"٥) يجب أن ينتهي النص بالعبارة الدقيقة التالية في ختام الفقرة الثانية: `{ending}`"
        )

    return Episode(
        id=f"I2_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=json.dumps(constraints, ensure_ascii=False),
        verifier_type="ifeval_v2",
        meta={"mode": mode, "constraints": constraints, "oracle_response": oracle_resp},
    )
