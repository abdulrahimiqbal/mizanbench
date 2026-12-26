"""Arabic Multi-Dialect Formal Logic & Constraint Satisfaction (Z3 SMT-Verified, MizanBench v2.0).

Evaluates formal deductive reasoning across four Arabic registers:
  - MSA (الفصحى الحديثة)
  - Gulf / Khaleeji (الخليجية)
  - Levantine (الشامية)
  - Egyptian (المصرية)

Every episode is constructed and cross-verified at generation time via Z3 SMT (`z3.Solver` /
`z3.Optimize`) to guarantee a provably UNIQUE ground-truth solution (`count_solutions == 1` for
CSP variants, exact global optimum for optimization variants).
"""

from __future__ import annotations

import random

import z3

from mizanbench.domains._common import Episode, fmt_num, seed_band_v2

DOMAIN_NAME = "arabic_dialect_z3_logic"

DIALECTS: tuple[str, ...] = ("msa", "gulf", "levantine", "egyptian")

DIALECT_NAMES: dict[str, tuple[str, ...]] = {
    "msa": ("أحمد", "باسل", "جهاد", "حسام", "رامي", "سالم"),
    "gulf": ("سعود", "فهد", "طلال", "بدر", "ناصر", "جاسم"),
    "levantine": ("كريم", "طارق", "مازن", "وليد", "عمر", "زياد"),
    "egyptian": ("مصطفى", "حسام", "أشرف", "شريف", "هاني", "تامر"),
}


def _has_unique_z3_solution(solver: z3.Solver, vars_list: list[z3.ArithRef]) -> list[int] | None:
    """Return the unique integer assignment if the Z3 system has EXACTLY one solution, else None."""
    if solver.check() != z3.sat:
        return None
    m1 = solver.model()
    sol1 = [m1.evaluate(v, model_completion=True).as_long() for v in vars_list]
    solver.push()
    solver.add(z3.Or([v != val for v, val in zip(vars_list, sol1, strict=True)]))
    is_unique = solver.check() == z3.unsat
    solver.pop()
    return sol1 if is_unique else None


def generate_arabic_dialect_z3_logic(rng: random.Random, seed: int) -> Episode:
    """Generate a Z3-verified multi-dialect Arabic formal logic / CSP episode."""
    ar_dig = rng.random() < 0.45

    def fn(x: int) -> str:
        return fmt_num(x, ar_dig)

    band = seed_band_v2(seed)
    variant = seed % 4
    dialect = DIALECTS[(seed // 4) % 4]
    names = list(rng.sample(DIALECT_NAMES[dialect], 5))

    if variant == 0:
        # 4-person linear + relational CSP guaranteed unique by Z3, expressed in target dialect
        n1, n2, n3, n4 = names[:4]
        # Construct exact integer solution first with band residue, then verify uniqueness in Z3
        x1 = 4 * rng.randint(5, 16) + band + 4
        d12 = rng.randint(4, 15)
        x2 = x1 + d12
        mult3 = rng.choice((2, 3))
        off3 = rng.randint(3, 12)
        x3 = mult3 * x1 - off3
        d34 = rng.randint(5, 18)
        x4 = x3 + d34
        total = x1 + x2 + x3 + x4

        s = z3.Solver()
        v1, v2, v3, v4 = z3.Ints("v1 v2 v3 v4")
        s.add(
            v1 > 0,
            v2 > 0,
            v3 > 0,
            v4 > 0,
            v1 + v2 + v3 + v4 == total,
            v2 - v1 == d12,
            v3 == mult3 * v1 - off3,
            v4 - v3 == d34,
        )
        sol = _has_unique_z3_solution(s, [v1, v2, v3, v4])
        assert sol == [x1, x2, x3, x4]
        ans = x3 + 2 * x4

        if dialect == "gulf":
            prompt = (
                f"يا طويل العمر، عندنا أربعة شباب ({n1}، {n2}، {n3}، {n4}) جمعوا قطّة مجموعها {fn(total)} ريال بالضبط:\n"
                f"- {n2} دفع أكثر من {n1} بـ {fn(d12)} ريال.\n"
                f"- {n3} دفع {fn(mult3)} أضعاف اللي دفعه {n1} ناقص {fn(off3)} ريال.\n"
                f"- {n4} دفع أكثر من {n3} بـ {fn(d34)} ريال.\n"
                f"أبغاك تحسب بدقة قيمة: (اللي دفعه {n3}) + ٢ × (اللي دفعه {n4}). "
                f"وضح خطوات الحل ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )
        elif dialect == "levantine":
            prompt = (
                f"في أربع شباب ({n1}، {n2}، {n3}، {n4}) حطّوا مع بعض مجموع {fn(total)} ليرة بالزبط:\n"
                f"- {n2} دفع أكتر من {n1} بـ {fn(d12)} ليرة.\n"
                f"- {n3} دفع {fn(mult3)} أضعاف يلي دفعه {n1} ناقص {fn(off3)} ليرة.\n"
                f"- {n4} دفع أكتر من {n3} بـ {fn(d34)} ليرة.\n"
                f"احسبلي قديش بيطلع ناتج: (حصة {n3}) + ٢ × (حصة {n4}). "
                f"اشرح الحل خطوة بخطوة واختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )
        elif dialect == "egyptian":
            prompt = (
                f"أربعة صحاب ({n1}، {n2}، {n3}، {n4}) لمّوا مع بعض مبلغ إجماليه {fn(total)} جنيه بالظبط:\n"
                f"- {n2} دفع زيادة عن {n1} بمبلغ {fn(d12)} جنيه.\n"
                f"- {n3} دفع {fn(mult3)} أضعاف اللي دفعه {n1} ناقص {fn(off3)} جنيه.\n"
                f"- {n4} دفع زيادة عن {n3} بمبلغ {fn(d34)} جنيه.\n"
                f"عايزك تحسب بدقة كام يطلع: (اللي دفعه {n3}) + ٢ × (اللي دفعه {n4}). "
                f"وضح خطوات الحل واختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )
        else:
            prompt = (
                f"تشارك أربعة أفراد ({n1}، {n2}، {n3}، {n4}) في مساهمة مالية مجموعها الدقيق {fn(total)} وحدة نقدية وفق الشروط التالية:\n"
                f"- تزيد مساهمة {n2} عن مساهمة {n1} بمقدار {fn(d12)}.\n"
                f"- تساوي مساهمة {n3} مقدار {fn(mult3)} أضعاف مساهمة {n1} مطروحاً منها {fn(off3)}.\n"
                f"- تزيد مساهمة {n4} عن مساهمة {n3} بمقدار {fn(d34)}.\n"
                f"احسب القيمة الدقيقة للمقدار: (مساهمة {n3}) + ٢ × (مساهمة {n4}). "
                f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
            )
        meta = {"variant": variant, "dialect": dialect, "z3_unique": True, "arabic_digits": ar_dig}

    elif variant == 1:
        # 5-entity unique seating / ranking permutation puzzle verified by Z3
        perm = list(names)
        rng.shuffle(perm)
        # Position 1..5 (1 = first, 5 = fifth)
        pos = {person: idx + 1 for idx, person in enumerate(perm)}
        # Build minimal unambiguous clue set verified by Z3 for uniqueness
        role_a, role_b, role_c, role_d, role_e = perm
        anchor_mode = (seed // 4 + band) % 2

        s = z3.Solver()
        zvars = {nm: z3.Int(f"p_{i}") for i, nm in enumerate(names)}
        s.add([z3.And(v >= 1, v <= 5) for v in zvars.values()])
        s.add(z3.Distinct(list(zvars.values())))
        if anchor_mode == 0:
            # p(c) = p(a) + 2, p(b) between a and c, p(d) immediately before e, p(e) = 5, p(d) > p(c)
            s.add(
                zvars[role_c] == zvars[role_a] + 2,
                zvars[role_b] > zvars[role_a],
                zvars[role_b] < zvars[role_c],
                zvars[role_e] == 5,
                zvars[role_d] == zvars[role_c] + 1,
            )
        else:
            # p(a) = 1, p(d) = p(b) + 2, p(c) between b and d, p(e) > p(d)
            s.add(
                zvars[role_a] == 1,
                zvars[role_d] == zvars[role_b] + 2,
                zvars[role_c] > zvars[role_b],
                zvars[role_c] < zvars[role_d],
                zvars[role_e] > zvars[role_d],
            )
        sol = _has_unique_z3_solution(s, [zvars[nm] for nm in names])
        assert sol is not None
        sol_map = {nm: val for nm, val in zip(names, sol, strict=True)}
        assert sol_map == pos

        q1, q2 = rng.sample(names, 2)
        ans = 10 * pos[q1] + pos[q2]

        if anchor_mode == 0:
            clues_by_dialect = {
                "gulf": (
                    f"- {role_c} جاي بعد {role_a} بمقعدين بالضبط (يعني ترتيب {role_c} = ترتيب {role_a} + ٢).\n"
                    f"- {role_b} جالس بين {role_a} و{role_c}.\n"
                    f"- {role_e} جالس في آخر مقعد (رقم ٥).\n"
                    f"- {role_d} جالس مباشرة بعد {role_c}."
                ),
                "levantine": (
                    f"- {role_c} قاعد بعد {role_a} بمقعدين بالزبط (ترتيب {role_c} = ترتيب {role_a} + ٢).\n"
                    f"- {role_b} قاعد بالنص بين {role_a} و{role_c}.\n"
                    f"- {role_e} قاعد بآخر محل (رقم ٥).\n"
                    f"- {role_d} قاعد دغري بعد {role_c}."
                ),
                "egyptian": (
                    f"- {role_c} قاعد بعد {role_a} بكرسيين بالظبط (يعني رقم {role_c} = رقم {role_a} + ٢).\n"
                    f"- {role_b} قاعد ما بين {role_a} و{role_c}.\n"
                    f"- {role_e} قاعد في آخر كرسي (رقم ٥).\n"
                    f"- {role_d} قاعد بعد {role_c} على طول."
                ),
                "msa": (
                    f"- يقع مقعد {role_c} بعد مقعد {role_a} بموضعين بالضبط (رتبة {role_c} = رتبة {role_a} + ٢).\n"
                    f"- يجلس {role_b} بين {role_a} و{role_c}.\n"
                    f"- يجلس {role_e} في المقعد الخامس (الأخير).\n"
                    f"- يجلس {role_d} مباشرةً بعد {role_c}."
                ),
            }
        else:
            clues_by_dialect = {
                "gulf": (
                    f"- {role_a} جالس في أول مقعد (رقم ١).\n"
                    f"- {role_d} جاي بعد {role_b} بمقعدين بالضبط (ترتيب {role_d} = ترتيب {role_b} + ٢).\n"
                    f"- {role_c} جالس بين {role_b} و{role_d}.\n"
                    f"- {role_e} جالس بعد {role_d}."
                ),
                "levantine": (
                    f"- {role_a} قاعد بأول مقعد (رقم ١).\n"
                    f"- {role_d} قاعد بعد {role_b} بمقعدين بالزبط (ترتيب {role_d} = ترتيب {role_b} + ٢).\n"
                    f"- {role_c} قاعد بالنص بين {role_b} و{role_d}.\n"
                    f"- {role_e} قاعد بعد {role_d}."
                ),
                "egyptian": (
                    f"- {role_a} قاعد في أول كرسي (رقم ١).\n"
                    f"- {role_d} قاعد بعد {role_b} بكرسيين بالظبط (رقم {role_d} = رقم {role_b} + ٢).\n"
                    f"- {role_c} قاعد ما بين {role_b} و{role_d}.\n"
                    f"- {role_e} قاعد بعد {role_d}."
                ),
                "msa": (
                    f"- يجلس {role_a} في المقعد الأول (رقم ١).\n"
                    f"- يقع مقعد {role_d} بعد مقعد {role_b} بموضعين بالضبط (رتبة {role_d} = رتبة {role_b} + ٢).\n"
                    f"- يجلس {role_c} بين {role_b} و{role_d}.\n"
                    f"- يجلس {role_e} في مقعد يلي مقعد {role_d}."
                ),
            }

        names_str = "، ".join(names)
        prompt = (
            f"يجلس خمسة أشخاص ({names_str}) في صف واحد على المقاعد المرقمة من ١ إلى ٥ دون تكرار وفق المعطيات التالية:\n"
            f"{clues_by_dialect[dialect]}\n"
            f"أوجد الترتيب الوحيد الصحيح ثم احسب القيمة: (١٠ × رقم مقعد {q1}) + (رقم مقعد {q2}). "
            f"وضح خطوات الاستنتاج ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
        meta = {"variant": variant, "dialect": dialect, "z3_unique": True, "arabic_digits": ar_dig}

    elif variant == 2:
        # Boolean + Integer Z3 SMT Truth-Teller / Ledger Deduction Puzzle
        n1, n2, n3, n4 = names[:4]
        # Exactly K out of 4 statements are TRUE, where each statement constrains an integer secret X in [10, 60]
        # Construct so exactly ONE (X, truth_mask) satisfies the puzzle, verified by Z3!
        base_x = 12 + 4 * rng.randint(1, 9) + band  # 16..51
        # Search deterministically for tight bounds [lo, hi] where Z3 proves EXACTLY ONE integer X
        # satisfies exactly 3 of the 4 statements.
        found_bounds = None
        for delta_lo, delta_hi in ((3, 4), (2, 4), (2, 3), (1, 3)):
            lo_c, hi_c = base_x - delta_lo, base_x + delta_hi
            test_s = z3.Solver()
            tx = z3.Int("tx")
            tb = [z3.Bool(f"tb{i}") for i in range(4)]
            test_s.add(tx >= lo_c, tx <= hi_c)
            test_s.add(tb[0] == ((tx % 2) == (base_x % 2)))
            test_s.add(tb[1] == ((tx % 3) == (base_x % 3)))
            test_s.add(tb[2] == (tx >= base_x))
            test_s.add(tb[3] == (tx <= base_x - 1))
            test_s.add(z3.Sum([z3.If(b, 1, 0) for b in tb]) == 3)
            # Check all distinct tx solutions
            sols_x: set[int] = set()
            while test_s.check() == z3.sat and len(sols_x) <= 2:
                xv = test_s.model().evaluate(tx, model_completion=True).as_long()
                sols_x.add(xv)
                test_s.add(tx != xv)
            if sols_x == {base_x}:
                found_bounds = (lo_c, hi_c)
                break
        assert found_bounds is not None
        lo, hi = found_bounds
        ans = base_x
        parity_txt = "زوجي" if base_x % 2 == 0 else "فردي"
        mod3_r = base_x % 3

        intro_map = {
            "gulf": f"عندنا رقم سري صحيح (س) محصور بين {fn(lo)} و{fn(hi)} (شامل الطرفين). أربعة شباب عطونا هالتصريحات، وثلاثة منهم بس صادقين وواحد كلامه غلط:",
            "levantine": f"في رقم سري صحيح (س) بين {fn(lo)} و{fn(hi)} (داخلين بالعد). أربع شباب حكوا هالكلام، بس تلاتة منن صادقين وواحد غلطان:",
            "egyptian": f"في رقم سري صحيح (س) محصور بين {fn(lo)} و{fn(hi)} (شامل الرقمين). أربعة صحاب قالوا الكلام ده، وتلاتة بس منهم صح وواحد غلط:",
            "msa": f"ليكن (س) عدداً صحيحاً يحقق {fn(lo)} ≤ س ≤ {fn(hi)}. أدلى أربعة أشخاص بالعبارات التالية، علماً أن ثلاث عبارات منها فقط صحيحة وعبارة واحدة خاطئة:",
        }
        prompt = (
            f"{intro_map[dialect]}\n"
            f"١) {n1}: العدد س عدد {parity_txt}.\n"
            f"٢) {n2}: باقي قسمة س على ٣ يساوي {fn(mod3_r)}.\n"
            f"٣) {n3}: العدد س أكبر من أو يساوي {fn(base_x)}.\n"
            f"٤) {n4}: العدد س أصغر من أو يساوي {fn(base_x - 1)}.\n"
            f"أوجد القيمة الوحيدة الممكنة للعدد الصحيح س. "
            f"وضح خطوات التحقق المنطقي بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
        meta = {"variant": variant, "dialect": dialect, "z3_unique": True, "arabic_digits": ar_dig}

    else:
        # 3-variable Z3 Integer Optimization in business dialect (coupled budget + minimum quota + ratio)
        p1 = rng.randint(11, 24)
        p2 = rng.randint(14, 29)
        p3 = rng.randint(17, 35)
        w1, w2, w3 = rng.randint(2, 5), rng.randint(3, 6), rng.randint(4, 7)
        cap = 4 * rng.randint(11, 18) + band  # 44..75
        max_units = rng.randint(10, 16)
        min_z = rng.randint(1, 3)

        opt = z3.Optimize()
        x, y, z = z3.Ints("x y z")
        opt.add(
            x >= 1,
            y >= 0,
            z >= min_z,
            w1 * x + w2 * y + w3 * z <= cap,
            x + y + z <= max_units,
            y <= 2 * x,
        )
        obj = opt.maximize(p1 * x + p2 * y + p3 * z)
        assert opt.check() == z3.sat
        ans = int(str(opt.upper(obj)))

        intro_opt = {
            "gulf": f"تاجر يبغى يجهز شحنة فيها ٣ أصناف (أ، ب، ج) بأعداد صحيحة غير سالبة بحيث يربح أكبر مبلغ ممكن. ربح القطعة من (أ) {fn(p1)}، ومن (ب) {fn(p2)}، ومن (ج) {fn(p3)}:",
            "levantine": f"في تاجر بدّه يشتري ٣ أصناف (أ، ب، ج) بأعداد صحيحة ليجيب أعلى ربح ممكن. ربح القطعة من (أ) {fn(p1)}، ومن (ب) {fn(p2)}، ومن (ج) {fn(p3)}:",
            "egyptian": f"تاجر عايز يشتري ٣ أصناف (أ، ب، ج) بأعداد صحيحة عشان يحقق أعلى مكسب ممكن. مكسب القطعة من (أ) {fn(p1)}، ومن (ب) {fn(p2)}، ومن (ج) {fn(p3)}:",
            "msa": f"يريد مستثمر شراء أعداد صحيحة غير سالبة (أ، ب، ج) من ثلاث سلع لتعظيم إجمالي الربح ({fn(p1)}أ + {fn(p2)}ب + {fn(p3)}ج) وفق القيود التالية:",
        }
        prompt = (
            f"{intro_opt[dialect]}\n"
            f"- قيد الوزن/الميزانية: {fn(w1)}أ + {fn(w2)}ب + {fn(w3)}ج ≤ {fn(cap)}.\n"
            f"- الحد الأقصى للقطع: أ + ب + ج ≤ {fn(max_units)}.\n"
            f"- قيود التوازن: أ ≥ ١، ج ≥ {fn(min_z)}، و ب ≤ ٢أ.\n"
            f"أوجد القيمة العظمى الدقيقة للربح الإجمالي. "
            f"وضح خطوات الحل بالعربية ثم اختم السطر الأخير بـ `FINAL_ANSWER: <integer>`."
        )
        meta = {"variant": variant, "dialect": dialect, "z3_opt": True, "arabic_digits": ar_dig}

    return Episode(
        id=f"DZ_{seed:06d}",
        domain=DOMAIN_NAME,
        seed=seed,
        prompt=prompt,
        expected=str(ans),
        verifier_type="exact",
        meta=meta,
    )
