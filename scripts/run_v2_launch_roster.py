"""Run the Charter-Rule-1-verified MizanBench v2.0 API Launch Roster with resumable checkpoints & SHA-256 receipts.

Usage:
    python scripts/run_v2_launch_roster.py --env-file .env --out-dir results_v2_eval
    python scripts/run_v2_launch_roster.py --dry-run   # verifies Charter Rule 1 only (offline)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Any

from mizanbench.eval.thought_audit import (
    assert_arabic_support,
    load_env_file,
    load_split_episodes,
    run_api_thought_audit,
)

# Balanced Launch Roster across Frontier APIs, 10B-40B Open-Weight, and <=10B Open-Weight (all Charter Rule 1 verified!)
API_LAUNCH_ROSTER: tuple[dict[str, Any], ...] = (
    # Frontier & Large MoE Reasoning via OpenRouter
    {
        "tag": "gemini_3_flash_v2",
        "provider": "openrouter",
        "model_id": "google/gemini-3-flash-preview",
        "max_tokens": 3072,
        "workers": 5,
    },
    {
        "tag": "gpt_5_mini_v2",
        "provider": "openrouter",
        "model_id": "openai/gpt-5-mini",
        "max_tokens": 3072,
        "workers": 5,
    },
    {
        "tag": "claude_sonnet_5_6_v2",
        "provider": "openrouter",
        "model_id": "anthropic/claude-sonnet-5.6",
        "max_tokens": 2048,
        "workers": 4,
    },
    {
        "tag": "deepseek_r1_0528_v2",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-r1-0528",
        "max_tokens": 3072,
        "workers": 5,
    },
    {
        "tag": "deepseek_v4_1_flash_v2",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v4.1-flash",
        "max_tokens": 3072,
        "workers": 5,
    },
    {
        "tag": "deepseek_v3_2_v2",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v3.2",
        "max_tokens": 2560,
        "workers": 5,
    },
    {
        "tag": "glm_5_3_flash_v2",
        "provider": "openrouter",
        "model_id": "z-ai/glm-5.3-flash",
        "max_tokens": 3072,
        "workers": 5,
    },
    # 10B-40B Open-Weight Models
    {
        "tag": "qwen3_32b_v2",
        "provider": "openrouter",
        "model_id": "qwen/qwen3-32b",
        "max_tokens": 3072,
        "workers": 5,
    },
    {
        "tag": "mistral_small_3_2_24b_v2",
        "provider": "openrouter",
        "model_id": "mistralai/mistral-small-3.2-24b-instruct",
        "max_tokens": 2048,
        "workers": 5,
    },
    {
        "tag": "qwen3_14b_v2",
        "provider": "openrouter",
        "model_id": "qwen/qwen3-14b",
        "max_tokens": 3072,
        "workers": 5,
    },
    # <=10B Open-Weight Models
    {
        "tag": "qwen3_5_9b_v2",
        "provider": "openrouter",
        "model_id": "qwen/qwen3.5-9b",
        "max_tokens": 3072,
        "workers": 5,
    },
    {
        "tag": "command_r7b_v2",
        "provider": "openrouter",
        "model_id": "cohere/command-r7b-12-2024",
        "max_tokens": 2048,
        "workers": 5,
    },
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MizanBench v2.0 API Launch Roster evaluations.")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results_v2_eval"))
    parser.add_argument("--split", choices=("v2.0", "v2.0_new", "v2.0_private"), default="v2.0")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of tags to run.")
    parser.add_argument("--dry-run", action="store_true", help="Verify Charter Rule 1 only without calling APIs.")
    parser.add_argument("--parallel-models", type=int, default=4, help="Max concurrent models to evaluate.")
    args = parser.parse_args()

    if args.env_file:
        load_env_file(args.env_file)

    selected = [m for m in API_LAUNCH_ROSTER if not args.only or m["tag"] in args.only]
    for item in selected:
        chk = assert_arabic_support(item["model_id"])
        print(f"[Charter Rule 1 OK] {item['tag']:26s} | {item['model_id']:36s} | {chk.source}", flush=True)

    if args.dry_run:
        print(f"Dry-run complete: {len(selected)}/{len(selected)} models passed Charter Rule 1.")
        return 0

    # Pre-generate all episodes ONCE on the main thread (Z3 global context is not thread-safe)
    episodes = load_split_episodes(args.split)
    print(f"Pre-generated {len(episodes)} deterministic episodes for split={args.split}", flush=True)

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        print(f"\n=== Running {item['tag']} ({item['model_id']}) on split={args.split} ===", flush=True)
        try:
            res = run_api_thought_audit(
                model_id=item["model_id"],
                provider=item["provider"],
                split=args.split,
                out_dir=args.out_dir,
                tag=item["tag"],
                max_tokens=item["max_tokens"],
                workers=item["workers"],
                episodes=episodes,
            )
            ov = res["summary"]["overall"]
            ta = res["summary"]["thought_audit"]
            tcw = res["summary"]["tcw_audit"]
            return {
                "tag": item["tag"],
                "model_id": item["model_id"],
                "pct": ov["pct"],
                "wilson_ci_95": ov["wilson_ci_95"],
                "mean_cot_ar_pct": ta["mean_cot_ar_pct"],
                "tcw_count": tcw["tcw_count"],
                "receipt_sha256": res["receipt"]["receipt_sha256"],
                "error": "",
            }
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"[ERROR:{item['tag']}] {type(exc).__name__}: {exc}", flush=True)
            return {"tag": item["tag"], "model_id": item["model_id"], "error": f"{type(exc).__name__}: {exc}"}

    summaries: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.parallel_models)) as ex:
        futs = [ex.submit(_run_one, item) for item in selected]
        for fut in concurrent.futures.as_completed(futs):
            summaries.append(fut.result())

    print("\n=== BATCH SUMMARY ===", flush=True)
    print(json.dumps(summaries, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
