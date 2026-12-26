"""Official `mizanbench` command-line interface (v2.0).

Commands:
  mizanbench audit          Run seed/prompt firewall, oracle self-consistency, and secret hygiene gate.
  mizanbench generate       Emit deterministic MizanBench splits (`v2.0`, `v2.0_new`, `v2.0_private`, `v1.1`, `v1.0`).
  mizanbench check-model    Verify Charter Rule 1 (documented Arabic `ar` support) for any model ID.
  mizanbench eval           Run Charter-verified deterministic evaluation + Thought-Language & TCW audit.
  mizanbench verify-receipt Verify cryptographic SHA-256 seal of a MizanBench evaluation receipt JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mizanbench.audit import run_full_audit
from mizanbench.eval.thought_audit import (
    format_audit_summary_markdown,
    load_env_file,
    load_split_episodes,
    run_api_thought_audit,
    verify_arabic_support,
)
from mizanbench.stats import verify_receipt_signature


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mizanbench",
        description="MizanBench v2.0 — Deterministic Pan-GCC Arabic RLVR, Coding TCW, Thought-Language & RTL Agentic CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. audit
    p_audit = sub.add_parser("audit", help="Run automated seed firewall, oracle self-consistency, and secret gate.")
    p_audit.add_argument("--repo-root", type=Path, default=Path.cwd())
    p_audit.add_argument("--models", nargs="*", default=None)
    p_audit.add_argument("--offline-charter", action="store_true")
    p_audit.add_argument("--json", action="store_true")

    # 2. generate
    p_gen = sub.add_parser("generate", help="Generate a deterministic split to stdout or JSONL file.")
    p_gen.add_argument(
        "--split",
        choices=("v2.0", "v2.0_new", "v2.0_private", "v1.1", "gcc_new", "v1.0"),
        default="v2.0",
    )
    p_gen.add_argument("--per-domain", type=int, default=None)
    p_gen.add_argument("--quarter", type=int, default=1)
    p_gen.add_argument("--out", type=Path, default=None, help="Optional output JSONL path (omits oracle meta on public).")
    p_gen.add_argument("--jsonl", action="store_true")

    # 3. check-model
    p_chk = sub.add_parser("check-model", help="Verify Charter Rule 1 (documented Arabic support) for model ID(s).")
    p_chk.add_argument("models", nargs="+")
    p_chk.add_argument("--offline", action="store_true")

    # 4. eval
    p_eval = sub.add_parser("eval", help="Run Charter-Rule-1-verified MizanBench v2.0 API evaluation.")
    p_eval.add_argument(
        "--provider",
        choices=("humain", "deepseek", "gemini", "openrouter", "tii", "openai_compat"),
        required=True,
    )
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument(
        "--split",
        choices=("v2.0", "v2.0_new", "v2.0_private", "v1.1", "gcc_new", "v1.0"),
        default="v2.0",
    )
    p_eval.add_argument("--out-dir", type=Path, default=Path("results/v2_eval"))
    p_eval.add_argument("--tag", type=str, default=None)
    p_eval.add_argument("--base-url", type=str, default=None)
    p_eval.add_argument("--max-tokens", type=int, default=3072)
    p_eval.add_argument("--workers", type=int, default=8)
    p_eval.add_argument("--per-domain", type=int, default=20)
    p_eval.add_argument("--env-file", type=Path, default=None)

    # 5. verify-receipt
    p_rec = sub.add_parser("verify-receipt", help="Verify SHA-256 signature of a MizanBench receipt JSON file.")
    p_rec.add_argument("receipt_path", type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "audit":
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
            print(f"MizanBench v2.0 Audit: {'PASS' if report.passed else 'FAIL'}")
            print(f"  Seed & Prompt Firewall : {'PASS' if fw['passed'] else 'FAIL'} ({fw['counts']['v2_public']} public, {fw['counts']['v2_private_q1']} private, 0 overlaps)")
            print(f"  v2.0 Public SHA-256    : {fw['digests']['v2_public_sha256']}")
            print(f"  Oracle Consistency     : {'PASS' if oc['passed'] else 'FAIL'} ({oc['total_episodes_verified']} episodes)")
            print(f"  Secret Hygiene         : {'PASS' if sec['passed'] else 'FAIL'} ({sec['scanned_files']} files)")
            for err in report.errors:
                print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if report.passed else 1

    if args.cmd == "generate":
        pd = args.per_domain if args.per_domain is not None else (10 if args.split == "v2.0_private" else 20)
        eps = load_split_episodes(args.split, per_domain=pd, quarter=args.quarter)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as fh:
                for ep in eps:
                    row = ep.to_dict()
                    # Strip internal oracle fields from exported dataset files
                    if isinstance(row.get("meta"), dict):
                        row["meta"] = {
                            k: v for k, v in row["meta"].items() if k not in ("oracle_code", "oracle_response")
                        }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Wrote {len(eps)} episodes to {args.out}")
        elif args.jsonl:
            for ep in eps:
                print(json.dumps(ep.to_dict(), ensure_ascii=False))
        else:
            print(f"Generated {len(eps)} episodes for split={args.split}")
        return 0

    if args.cmd == "check-model":
        all_ok = True
        out_rows = []
        for mid in args.models:
            chk = verify_arabic_support(mid, offline_only=args.offline)
            out_rows.append(chk.to_dict())
            if not chk.supported:
                all_ok = False
        print(json.dumps(out_rows, ensure_ascii=False, indent=2))
        return 0 if all_ok else 2

    if args.cmd == "eval":
        if args.env_file:
            load_env_file(args.env_file)
        res = run_api_thought_audit(
            model_id=args.model,
            provider=args.provider,
            split=args.split,
            out_dir=args.out_dir,
            tag=args.tag,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            workers=args.workers,
            per_domain=args.per_domain,
        )
        print(format_audit_summary_markdown(res["summary"]))
        print(f"Receipt SHA-256: {res['receipt']['receipt_sha256']}")
        return 0

    if args.cmd == "verify-receipt":
        rec = json.loads(args.receipt_path.read_text(encoding="utf-8"))
        ok = verify_receipt_signature(rec)
        print(f"Receipt {args.receipt_path.name}: {'VALID' if ok else 'INVALID'} ({rec.get('receipt_sha256', '')})")
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
