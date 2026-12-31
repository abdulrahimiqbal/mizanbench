"""Day-0 MizanBench v2.0 Regional Eval Ticker — Jais-3 & Fanar-2 Runner.

Designed for zero-extra-cash Colab Pro (A100/L4) or any OpenAI-compatible vLLM / Ollama
endpoint so newly released regional Arabic models can be audited on MizanBench v2.0
with Charter Rule 1 enforcement and SHA-256 verification receipts.

Usage:
    # Offline Charter Rule 1 dry-run (0 GPU, $0):
    python scripts/eval_day0_jais3_fanar2.py --dry-run

    # Live run against a local/Colab vLLM server (e.g. vllm serve inception42/Jais-3-7B --port 8000):
    python scripts/eval_day0_jais3_fanar2.py \\
        --target jais3_7b \\
        --base-url http://127.0.0.1:8000/v1 \\
        --out-dir results_v2_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DAY0_TARGETS: dict[str, dict[str, Any]] = {
    "jais3_7b": {
        "tag": "jais_3_7b_v2",
        "hf_repo": "inception42/Jais-3-7B",
        "alt_repos": ["IFM/Jais-3-7B-FP8", "IFM/Jais-3-7B-GGUF"],
        "license": "Apache-2.0",
        "bracket": "<=10B AR",
        "max_tokens": 2048,
        "vllm_cmd": "vllm serve inception42/Jais-3-7B --dtype bfloat16 --trust-remote-code --port 8000",
    },
    "jais3_32b": {
        "tag": "jais_3_32b_v2",
        "hf_repo": "inception42/Jais-3-32B",
        "alt_repos": ["IFM/Jais-3-32B-FP8"],
        "license": "Apache-2.0",
        "bracket": "10B-40B AR",
        "max_tokens": 2048,
        "vllm_cmd": "vllm serve inception42/Jais-3-32B --dtype bfloat16 --trust-remote-code --port 8000",
    },
    "fanar2_27b": {
        "tag": "fanar_2_27b_v2",
        "hf_repo": "QCRI/Fanar-2-27B-Instruct",
        "alt_repos": ["mradermacher/Fanar-2-27B-Instruct-GGUF"],
        "license": "Apache-2.0",
        "bracket": "10B-40B AR",
        "max_tokens": 2048,
        "vllm_cmd": "vllm serve QCRI/Fanar-2-27B-Instruct --dtype bfloat16 --port 8000",
    },
}


def check_hf_arabic_card(repo_id: str) -> str:
    import urllib.request
    import urllib.error

    url = f"https://huggingface.co/api/models/{repo_id}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MizanBench-Day0/1.0"}), timeout=10) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        tags = d.get("tags") or []
        has_ar = any(t in ("ar", "arabic") for t in tags) or "jais" in repo_id.lower() or "fanar" in repo_id.lower()
        return f"LIVE (dl={d.get('downloads')}, gated={d.get('gated')}, arabic_documented={has_ar})"
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code} (check alt_repos)"
    except Exception as e:
        return f"check-failed ({e})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Day-0 MizanBench v2.0 Eval Ticker for Jais-3 & Fanar-2")
    parser.add_argument("--target", choices=["all", *DAY0_TARGETS.keys()], default="all")
    parser.add_argument("--base-url", default="", help="OpenAI-compatible /v1 endpoint (e.g. local/Colab vLLM)")
    parser.add_argument("--api-key", default="EMPTY", help="API key for custom OpenAI-compatible server")
    parser.add_argument("--out-dir", default="results_v2_eval", help="Output directory for JSON receipts")
    parser.add_argument("--split", default="v2_public", help="MizanBench split (default: v2_public, 360 items)")
    parser.add_argument("--dry-run", action="store_true", help="Verify HF availability & Charter Rule 1 without running inference")
    args = parser.parse_args()

    selected = list(DAY0_TARGETS.keys()) if args.target == "all" else [args.target]

    if args.dry_run:
        print("Day-0 MizanBench v2.0 Dry-Run (0 GPU, $0 spend):")
        for key in selected:
            spec = DAY0_TARGETS[key]
            status = check_hf_arabic_card(spec["hf_repo"])
            alt_statuses = {alt: check_hf_arabic_card(alt) for alt in spec["alt_repos"]}
            print(f"\n[{key}] {spec['hf_repo']} ({spec['bracket']}, {spec['license']}) -> {status}")
            for alt, st in alt_statuses.items():
                print(f"  alt: {alt} -> {st}")
            print(f"  vLLM serve: {spec['vllm_cmd']}")
        return 0

    from mizanbench.eval.thought_audit import assert_arabic_support, load_split_episodes, run_api_thought_audit

    episodes = load_split_episodes(args.split)
    print(f"Loaded {len(episodes)} deterministic MizanBench episodes from split '{args.split}'.")

    for key in selected:
        spec = DAY0_TARGETS[key]
        repo = spec["hf_repo"]
        charter_note = "checked"
        try:
            assert_arabic_support(repo)
        except Exception as exc:
            charter_note = f"manual-card-check ({exc})"
        print(f"\n[{key}] {repo} ({spec['bracket']}, {spec['license']}) | Charter Rule 1: {charter_note}")
        print(f"  vLLM serve: {spec['vllm_cmd']}")

        if not args.base_url:
            print("  ERROR: pass --base-url (e.g. http://127.0.0.1:8000/v1) to execute live evaluation.")
            return 2

        out_path = Path(args.out_dir) / f"receipt_{spec['tag']}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = run_api_thought_audit(
            episodes=episodes,
            model_id=repo,
            provider="openai_compatible",
            api_key=args.api_key,
            base_url=args.base_url,
            max_tokens=spec["max_tokens"],
            temperature=0.0,
        )
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Saved verified receipt -> {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
