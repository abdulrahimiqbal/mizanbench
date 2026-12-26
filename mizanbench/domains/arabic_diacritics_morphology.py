"""Arabic Diacritics (Tashkeel), Morphological Root/Pattern & Script Precision (MizanBench v2.0).

100% deterministic, zero-ambiguity native Arabic linguistic and orthographic verifiers that
expose English-pivot transliteration failure modes:

  0. Vocalized Tashkeel Audit: exact Unicode diacritic counting (فتحة، ضمة، كسرة، شدة، سكون، تنوين)
     in curated fully-vocalized Modern Standard Arabic sentences.
  1. Dotted vs. Undotted Letter-Dot Sum (إعجام ونقط الحروف): exact sum of orthographic dots and
     undotted (مهمل) letter counts over unambiguous base-letter Arabic words.
  2. Sun vs. Moon Letter Assimilation (اللام الشمسية والقمرية): exact count and 1-based positional
     index checksum over curated Arabic nouns prefixed with `ال`.
  3. Trilateral Root & Morphological Pattern (الجذر الثلاثي والوزن الصرفي): exact pattern-matching
     count and root-matching index checksum over a verified morphological lexicon.
"""

from __future__ import annotations

import random

from mizanbench.domains._common import Episode, fmt_num, seed_band_v2

DOMAIN_NAME = "arabic_diacritics_morphology"

# Exact dot counts for unambiguous base Arabic letters (no ة/ى/أ ambiguity in word pool)
LETTER_DOTS: dict[str, int] = {
    "ا": 0, "ب": 1, "ت": 2, "ث": 3, "ج": 1, "ح": 0, "خ": 1, "د": 0, "ذ": 1,
    "ر": 0, "ز": 1, "س": 0, "ش": 3, "ص": 0, "ض": 1, "ط": 0, "ظ": 1, "ع": 0,
    "غ": 1, "ف": 1, "ق": 2, "ك": 0, "ل": 0, "م": 0, "ن": 1, "ه": 0, "و": 0, "ي": 2,
}

# Unambiguous words (every character strictly in LETTER_DOTS) partitioned cleanly by band
DOT_WORDS_POOL: tuple[str, ...] = (
    # Band 0 (train)
    "بستان", "تنظيم", "ثقيل", "جميل", "حكيم", "خليج", "دليل", "ذهبي", "رشيد", "زيتون",
    "سحاب", "شروق", "صديق", "ضيوف", "طريق", "ظلال",
    # Band 1 / reserved
    "عظيم", "غريب", "فريق", "قريب", "كريم", "لطيف", "محيط", "نخيل", "هلال", "وسيم",
    # Band 2 (v2 public)
    "يقين", "شريف", "توفيق", "تاريخ", "تقديم", "تطوير", "تحقيق", "تشكيل", "تعليم", "تصميم",
    "تقويم", "تنظيم", "تفصيل", "تجديد", "تخزين", "تدقيق",
    # Band 3 (v2 private)
    "مضيق", "منظور", "مشرق", "مفيد", "نفيس", "عريق", "غزير", "فسيح", "قنديل", "كتيب",
    "ميثاق", "تبيين", "تشييد", "تحصين", "توطين", "تضمين",
)
# Deduplicate while preserving deterministic order
DOT_WORDS_CLEAN: tuple[str, ...] = tuple(dict.fromkeys(w for w in DOT_WORDS_POOL if all(c in LETTER_DOTS for c in w)))

# Sun (شمسية) vs Moon (قمرية) letters
SUN_LETTERS: frozenset[str] = frozenset("تثدذرزسشصضطظلن")
MOON_LETTERS: frozenset[str] = frozenset("أبجحخعغفقكمهوي")

SUN_MOON_NOUNS: tuple[tuple[str, bool], ...] = (
    # (noun_with_al, is_sun)
    ("الشمس", True), ("القمر", False), ("التعليم", True), ("العلم", False),
    ("الثقافة", True), ("الكتاب", False), ("الذهب", True), ("البرهان", False),
    ("الرياض", True), ("الجبل", False), ("الزكاة", True), ("الحكمة", False),
    ("السلام", True), ("الخليج", False), ("الصحراء", True), ("الفجر", False),
    ("الضريبة", True), ("الميزان", False), ("الطاقة", True), ("الوطن", False),
    ("الظهران", True), ("الهلال", False), ("اللغة", True), ("اليقين", False),
    ("النخيل", True), ("الكويت", False), ("الدستور", True), ("البحرين", False),
    ("الدرهم", True), ("الغد", False), ("الندوة", True), ("القيادة", False),
)

# Fully vocalized MSA sentences with exact verified Unicode diacritics
TASHKEEL_MAP: dict[str, tuple[str, str]] = {
    "fatha": ("\u064e", "الفتحة (ـَ)"),
    "damma": ("\u064f", "الضمة (ـُ)"),
    "kasra": ("\u0650", "الكسرة (ـِ)"),
    "shadda": ("\u0651", "الشدة (ـّ)"),
    "sukun": ("\u0652", "السكون (ـْ)"),
}

VOCALIZED_SENTENCES: tuple[str, ...] = (
    "يُقَدِّمُ الْمِيزَانُ تَقْيِيماً دَقِيقاً لِلْمَعْرِفَةِ الْعَرَبِيَّةِ.",
    "يَكْتُبُ الْبَاحِثُ بَرْنَامَجاً مُحْكَماً يَتَحَقَّقُ مِنَ النَّتَائِجِ.",
    "تَتَقَدَّمُ الْعُلُومُ بِالتَّجْرِبَةِ الْمُنَظَّمَةِ وَالدِّقَّةِ الرِّيَاضِيَّةِ.",
    "يَقْرَأُ الطَّالِبُ النَّصَّ الْمَشْكُولَ قِرَاءَةً صَحِيحَةً وَمُتْقَنَةً.",
    "يُحَقِّقُ التَّعَاوُنُ الْخَلِيجِيُّ تَنْمِيَةً مُسْتَدَامَةً فِي التِّقْنِيَّةِ.",
    "تَسْتَخْدِمُ النُّظُمُ الْحَدِيثَةُ خَوَارِزْمِيَّاتٍ مَنْطِقِيَّةً صَارِمَةً.",
    "يَحْفَظُ التَّارِيخُ إِسْهَامَاتِ الْعُلَمَاءِ فِي الْجَبْرِ وَالْفَلَكِ.",
    "يَتَطَلَّبُ الْبُرْهَانُ الرِّيَاضِيُّ خُطُوَاتٍ مُتَسَلْسِلَةً وَمُتَرَابِطَةً.",
    "تَبْنِي الْمُؤَسَّسَاتُ بِنْيَةً رَقْمِيَّةً آمِنَةً وَمَوْثُوقَةً.",
    "يُعَزِّزُ التَّفْكِيرُ النَّقْدِيُّ جَوْدَةَ الْحُلُولِ الْهَنْدَسِيَّةِ.",
    "تُشَجِّعُ الْمُبَادَرَاتُ الْعِلْمِيَّةُ ابْتِكَارَ نَمَاذِجَ لُغَوِيَّةٍ رَصِينَةٍ.",
    "يَتَمَيَّزُ اللِّسَانُ الْعَرَبِيُّ بِدِقَّةِ الْاشْتِقَاقِ وَتَنَوُّعِ الْأَوْزَانِ.",
)

# Verified trilateral root & morphological pattern lexicon: (word, root, pattern)
MORPH_LEXICON: tuple[tuple[str, str, str], ...] = (
    ("كاتب", "كتب", "فاعل"),
    ("مكتوب", "كتب", "مفعول"),
    ("عالم", "علم", "فاعل"),
    ("معلوم", "علم", "مفعول"),
    ("تعليم", "علم", "تفعيل"),
    ("استعلام", "علم", "استفعال"),
    ("حافظ", "حفظ", "فاعل"),
    ("محفوظ", "حفظ", "مفعول"),
    ("تحفيظ", "حفظ", "تفعيل"),
    ("صادق", "صدق", "فاعل"),
    ("تصديق", "صدق", "تفعيل"),
    ("ناظر", "نظر", "فاعل"),
    ("منظور", "نظر", "مفعول"),
    ("تنظيم", "نظم", "تفعيل"),
    ("منظوم", "نظم", "مفعول"),
    ("ناظم", "نظم", "فاعل"),
    ("مستخرج", "خرج", "مستفعل"),
    ("استخراج", "خرج", "استفعال"),
    ("مخرج", "خرج", "مفعل"),
    ("خارج", "خرج", "فاعل"),
    ("تحقيق", "حقق", "تفعيل"),
    ("تطوير", "طور", "تفعيل"),
    ("تقييم", "قوم", "تفعيل"),
    ("توثيق", "وثق", "تفعيل"),
    ("موثوق", "وثق", "مفعول"),
    ("واثق", "وثق", "فاعل"),
    ("استثمار", "ثمر", "استفعال"),
    ("استخدام", "خدم", "استفعال"),
    ("خادم", "خدم", "فاعل"),
    ("مخدوم", "خدم", "مفعول"),
    ("استقبال", "قبل", "استفعال"),
    ("مقبول", "قبل", "مفعول"),
    ("قابل", "قبل", "فاعل"),
    ("تفعيل", "فعل", "تفعيل"),
    ("مفعول", "فعل", "مفعول"),
    ("فاعل", "فعل", "فاعل"),
)


def generate_arabic_diacritics_morphology(rng: random.Random, seed: int) -> Episode:
    """Generate a deterministic Arabic diacritics, dot-count, sun/moon, or morphology episode."""
    ar_dig = rng.random() < 0.35

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band_v2(seed)
    variant = seed % 4

    if variant == 0:
        # Vocalized Tashkeel Audit: pick sentence slice by band + 2 distinct diacritics
        band_sents = [s for idx, s in enumerate(VOCALIZED_SENTENCES) if idx % 4 == band]
        sent = rng.choice(band_sents or list(VOCALIZED_SENTENCES))
        k1, k2 = rng.sample(list(TASHKEEL_MAP.keys()), 2)
        ch1, lbl1 = TASHKEEL_MAP[k1]
        ch2, lbl2 = TASHKEEL_MAP[k2]
        c1 = sent.count(ch1)
        c2 = sent.count(ch2)
        w1 = rng.choice((10, 12, 15))
        ans = w1 * c1 + c2
        meta = {
            "variant": variant,
            "regime": "tashkeel_diacritic_audit",
            "mark1": k1,
            "mark2": k2,
            "count1": c1,
            "count2": c2,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"تأمل الجملة العربية المشكولة التالية بدقة حرفاً بحرف وحركةً بحركة:\n"
            f"«{sent}»\n"
            f"احسب عدد مرات ظهور حركة {lbl1} بالضبط (ولنسمّه ع١)، وعدد مرات ظهور حركة {lbl2} بالضبط (ولنسمّه ع٢). "
            f"ثم احسب القيمة الدقيقة: ({fn(w1)} × ع١) + ع٢. "
            f"اذكر مواضع كل حركة بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 1:
        # Dotted vs Undotted letter-dot total sum (إعجام ونقط الحروف)
        band_words = [w for idx, w in enumerate(DOT_WORDS_CLEAN) if idx % 4 == band]
        if len(band_words) < 4:
            band_words = list(DOT_WORDS_CLEAN)
        words = rng.sample(band_words, 3)
        total_dots = sum(LETTER_DOTS[ch] for w in words for ch in w)
        undotted_letters = sum(1 for w in words for ch in w if LETTER_DOTS[ch] == 0)
        mult = rng.choice((10, 100))
        ans = mult * total_dots + undotted_letters
        words_txt = "، ".join(f"«{w}»" for w in words)
        meta = {
            "variant": variant,
            "regime": "arabic_letter_dots_audit",
            "words": words,
            "total_dots": total_dots,
            "undotted_letters": undotted_letters,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"تأمل الكلمات العربية الثلاث التالية (بخط النسخ القياسي حيث للياء نقطتان: ي=٢، ب=١، ت=٢، ث=٣، ج=١، خ=١، ذ=١، ز=١، ش=٣، ض=١، ظ=١، غ=١، ف=١، ق=٢، ن=١، وسائر الحروف مهملة بلا نقط=٠): "
            f"{words_txt}.\n"
            f"احسب أولاً مجموع النقط الكلي في جميع حروف الكلمات الثلاث معاً (ن)، "
            f"واحسب ثانياً عدد الحروف المهملة (التي ليس عليها أي نقطة) في الكلمات الثلاث معاً (م). "
            f"المطلوب حساب القيمة الدقيقة: ({fn(mult)} × ن) + م. "
            f"حلل كل كلمة حرفاً بحرف بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    elif variant == 2:
        # Sun vs Moon letter assimilation count + 1-based index checksum
        band_nouns = [item for idx, item in enumerate(SUN_MOON_NOUNS) if idx % 2 == (band % 2)]
        chosen = rng.sample(band_nouns, 7)
        target_sun = ((seed // 4) % 2) == 0
        hits = [idx + 1 for idx, (_, is_sun) in enumerate(chosen) if is_sun == target_sun]
        ans = 100 * len(hits) + sum(hits)
        target_label = "اللام الشمسية" if target_sun else "اللام القمرية"
        numbered = "\n".join(f"{fn(i + 1)}) {word}" for i, (word, _) in enumerate(chosen))
        meta = {
            "variant": variant,
            "regime": "sun_moon_assimilation",
            "target_sun": target_sun,
            "hit_indices": hits,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"تأمل القائمة المرقمة التالية من الكلمات العربية المعرّفة بـ (ال):\n{numbered}\n"
            f"حدّد بدقة الكلمات التي تحتوي على «{target_label}». "
            f"احسب عددها (ع) ومجموع أرقامها الترتيبية من ١ إلى ٧ (م)، ثم احسب القيمة: (١٠٠ × ع) + م. "
            f"صنّف كل كلمة بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    else:
        # Trilateral root & morphological pattern classification
        target_pattern = rng.choice(("فاعل", "مفعول", "تفعيل", "استفعال"))
        matching = [item for item in MORPH_LEXICON if item[2] == target_pattern]
        non_matching = [item for item in MORPH_LEXICON if item[2] != target_pattern]
        n_match = rng.randint(2, min(4, len(matching)))
        chosen = rng.sample(matching, n_match) + rng.sample(non_matching, 7 - n_match)
        rng.shuffle(chosen)

        # Also pick one root present in chosen to ask for root-count or pattern-index sum
        pat_indices = [idx + 1 for idx, (_, _, pat) in enumerate(chosen) if pat == target_pattern]
        ans = 100 * len(pat_indices) + sum(pat_indices)
        numbered = "\n".join(f"{fn(i + 1)}) {word}" for i, (word, _, _) in enumerate(chosen))
        meta = {
            "variant": variant,
            "regime": "morphological_pattern_audit",
            "target_pattern": target_pattern,
            "pat_indices": pat_indices,
            "arabic_digits": ar_dig,
        }
        prompt = (
            f"تأمل الكلمات العربية السبع المرقمة التالية:\n{numbered}\n"
            f"استخرج الوزن الصرفي القياسي لكل كلمة، وحدّد جميع الكلمات التي تأتي على وزن «{target_pattern}» بالضبط. "
            f"احسب عددها (ع) ومجموع أرقامها الترتيبية من ١ إلى ٧ (م)، ثم احسب القيمة: (١٠٠ × ع) + م. "
            f"وضّح جذر ووزن كل كلمة بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )

    return Episode(
        id=f"DM_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=str(ans),
        verifier_type="exact",
        meta=meta,
    )
