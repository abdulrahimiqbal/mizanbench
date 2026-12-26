"""Export the public MizanBench v2.0 dataset bundle (`MizanBench/MizanBench-v2`) with SHA-256 checksums.

Strictly enforces the contamination firewall:
  - Exports ONLY public release seeds (`950,000..999,999`, 360 items across 18 domains).
  - Strips internal oracle code/response fields from exported metadata.
  - NEVER touches or exports the quarterly rotating private holdout (`>= 1,100,000`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mizanbench.audit import audit_seed_and_prompt_firewall, split_sha256
from mizanbench.gym import (
    DOMAINS_V2_0,
    V2_PUBLIC_SEED_MAX,
    V2_PUBLIC_SEED_MIN,
    generate_v2_public_split,
)

DATASET_CARD_TMPL = """---
language:
  - ar
license: apache-2.0
task_categories:
  - question-answering
  - text-generation
  - text2text-generation
pretty_name: MizanBench v2.0 (Deterministic Pan-GCC Arabic RLVR, Coding TCW & RTL Agentic Benchmark)
size_categories:
  - n<1K
tags:
  - arabic
  - benchmark
  - rlvr
  - gcc
  - formal-verification
  - coding-tcw
  - cot-audit
  - rtl-agent
  - mizanbench
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test.jsonl
---

# ⚖️ MizanBench v2.0 (`MizanBench/MizanBench-v2`)

**MizanBench v2.0** (*Mizan* / ميزان — "The Scale") is a strictly deterministic, zero-LLM-as-a-judge, contamination-resistant benchmark spanning **18 verifiable domains** and **360 public held-out test items** across all **6 GCC jurisdictions**, multi-dialectal Z3 formal logic, Arabic competition algebra, diacritics & morphology, Arabic algorithmic Python coding (with **Test-Case-Passing Wrong / TCW** false-positive detection), hard `Ar-IFEval v2`, and deterministic **RTL Agentic Tool-Use & Prompt-Injection Defense**.

- **Live Leaderboard & Thought-Language Audit:** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Canonical Code & Verifiers (Apache-2.0):** https://github.com/abdulrahimiqbal/mizanbench
- **Preprint (Open-Access DOI):** https://doi.org/10.5281/zenodo.25425557

## 18 Verifiable Domains (`n = 360` Public Test Items, `20` per Domain)

| # | Domain | Verifier Engine | Scope |
| :-: | :--- | :--- | :--- |
| 1 | `qudrat_multi_step` | Exact `fractions.Fraction` | Multi-step Arabic quantitative reasoning (Qudrat) |
| 2 | `number_theory_mod` | Exact `fractions.Fraction` | Modular exponentiation, 3-modulus CRT, Legendre $v_p$ |
| 3 | `combinatorics_prob` | Exact `fractions.Fraction` | Hypergeometric urns, bounded stars-and-bars, committees |
| 4 | `saudi_zatca_finance` | Exact `fractions.Fraction` | Saudi ZATCA 15% VAT (forward/inverse), 5% RETT first-home cap |
| 5 | `saudi_labor_mirath_zakat` | Exact `fractions.Fraction` | Saudi Labor Law Art. 84–85 EOSB, *Mirath* 1/3 bequest cap, Zakat |
| 6 | `z3_optimization` | Z3 SMT `Optimize` | Integer linear optimization & mandatory-waypoint logistics |
| 7 | `arabic_orthography_abjad` | Exact `fractions.Fraction` | Eastern Abjad (*Hisab al-Jummal*) & exact letter counts |
| 8 | `arabic_ifeval_constraints` | Deterministic Ar-IFEval v1 | Multi-constraint bullets, JSON, paragraph & word windows |
| 9 | `uae_corporate_tax_vat` | Exact `fractions.Fraction` | UAE Decree-Law No. 47 (9% CT, SBR <= 3M, QFZP/De Minimis) & 5% VAT |
| 10 | `uae_labor_eosb` | Exact `fractions.Fraction` | UAE Decree-Law No. 33 Art. 51 (21d/30d, unpaid leave, 2-yr cap) |
| 11 | `qatar_labor_finance` | Exact `fractions.Fraction` | Qatar Law No. 14 EOSB (3-wk floor), Law 24/QFC 10% tax, 5% WHT |
| 12 | `gcc_kuwait_bahrain_oman` | Exact `fractions.Fraction` | Kuwait Art. 51/53 & 15% CT/NLST/KFAS, Bahrain Art. 116 & 10% VAT, Oman RD 53/2023 & 3%/15% CT |
| 13 | `arabic_dialect_z3_logic` | Z3 SMT Unique Proof | Multi-constraint logic in MSA, Gulf, Levantine & Egyptian Arabic |
| 14 | `arabic_competition_algebra` | Exact `fractions.Fraction` | Cubic Vieta power sums, large-$N$ modular recurrences, telescoping series, Pick's theorem, functional eqs |
| 15 | `arabic_diacritics_morphology` | Exact Deterministic | Vocalized *Tashkeel* audit, letter-dot sums, Sun/Moon assimilation, trilateral root/pattern |
| 16 | `arabic_coding_tcw` | Isolated Python AST Sandbox | Arabic algorithmic Python synthesis + public vs. hidden edge-case tests (**TCW rate**) |
| 17 | `arabic_ifeval_v2` | Deterministic Ar-IFEval v2 | Script purity (0 Latin), Arabic-Indic-only digits, Markdown tables, typed nested JSON, acrostics |
| 18 | `rtl_agentic_tool_use` | Deterministic State Machine | RTL structured tool-calling, Mod-97 IBAN/Luhn gates, ApprovalGate & prompt-injection defense |

## Cryptographic Contamination Firewall & Checksums

- **Train band:** `seed <= 799,999` (disjoint from all public & private evaluation bands).
- **`v1.0` / `v1.1` public release:** `seed_offset = 900,000` (even 10k strides, preserved bit-for-bit).
- **`v2.0` public release (this dataset):** `seed in [951,000 .. 985,019]` (odd 2k strides strictly within `950,000..999,999`).
- **`v2.0` quarterly rotating private holdout:** `seed >= 1,101,000` (`180` items/quarter) — **kept strictly offline and NEVER published to Hugging Face or GitHub**.
- **Verified Overlap Audit:** `0` seed overlaps and `0` prompt overlaps across `train`, `v1.0`, `v1.1`, `v2.0 public`, and `v2.0 private`.
- **Canonical Split SHA-256:** `{split_digest}`
- **`data/test.jsonl` SHA-256:** `{file_sha256}`

## Quickstart Evaluation

```bash
pip install git+https://github.com/abdulrahimiqbal/mizanbench.git
mizanbench audit
mizanbench check-model Qwen/Qwen3-8B
mizanbench eval --provider openrouter --model qwen/qwen3-32b --split v2.0
```

## Disclaimer & Governance

Statutory domains encode deterministic textbook mathematical rules of GCC legislation for technical LLM evaluation and do not constitute legal or tax advice. Under **MizanBench Charter Rule 1**, only models with officially documented Arabic (`ar`) support are ranked on the canonical leaderboard.

## Citation

```bibtex
@misc{{iqbal2026mizanbenchv2,
  title        = {{MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3, Coding TCW, Thought-Language, and RTL Agentic Evaluation for Arabic LLMs}},
  author       = {{Iqbal, Rahim and MizanBench Contributors}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/datasets/MizanBench/MizanBench-v2}}}},
  doi          = {{10.5281/zenodo.25425557}}
}}
```
"""


def export_dataset(out_dir: Path) -> dict[str, str]:
    fw = audit_seed_and_prompt_firewall()
    if not fw["passed"]:
        raise RuntimeError(f"Contamination firewall failed: {fw['errors']}")

    episodes = generate_v2_public_split(per_domain=20)
    assert len(episodes) == 360
    assert all(V2_PUBLIC_SEED_MIN <= e.seed <= V2_PUBLIC_SEED_MAX for e in episodes)

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "test.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            row = ep.to_dict()
            clean_meta = {
                k: v for k, v in (row.get("meta") or {}).items() if k not in ("oracle_code", "oracle_response")
            }
            record = {
                "id": row["id"],
                "domain": row["domain"],
                "seed": row["seed"],
                "prompt": row["prompt"],
                "expected": row["expected"],
                "verifier_type": row["verifier_type"],
                "meta_json": json.dumps(clean_meta, ensure_ascii=False, sort_keys=True),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    file_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    canonical_sha = split_sha256(episodes)

    card = DATASET_CARD_TMPL.format(split_digest=canonical_sha, file_sha256=file_sha)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    (out_dir / "SHA256SUMS.txt").write_text(f"{file_sha}  data/test.jsonl\n", encoding="utf-8")
    manifest = {
        "version": "2.0.0",
        "domains": list(DOMAINS_V2_0),
        "item_count": len(episodes),
        "seed_min": min(e.seed for e in episodes),
        "seed_max": max(e.seed for e in episodes),
        "canonical_split_sha256": canonical_sha,
        "test_jsonl_sha256": file_sha,
        "zero_leakage_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MizanBench v2.0 public dataset bundle.")
    parser.add_argument("--out-dir", type=Path, default=Path("dist/MizanBench-v2"))
    args = parser.parse_args()
    manifest = export_dataset(args.out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
