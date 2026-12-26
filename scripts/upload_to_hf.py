"""Publish MizanBench v2.0 public artifacts to Hugging Face Hub (`MizanBench/MizanBench-v2` & `MizanBench/Leaderboard`).

Safety invariants:
  - Runs `mizanbench.audit.audit_seed_and_prompt_firewall()` and `scan_repo_secrets()` BEFORE uploading.
  - NEVER uploads `private_holdout/` or any seed >= 1,000,000.
  - Requires `HF_TOKEN` environment variable or active `hf auth login` session.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mizanbench.audit import audit_seed_and_prompt_firewall, scan_repo_secrets


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload MizanBench v2.0 dataset and Space to Hugging Face.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dist/MizanBench-v2"))
    parser.add_argument("--space-dir", type=Path, default=Path("space"))
    parser.add_argument("--dataset-repo", default="MizanBench/MizanBench-v2")
    parser.add_argument("--space-repo", default="MizanBench/Leaderboard")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--skip-space", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    fw = audit_seed_and_prompt_firewall()
    if not fw["passed"]:
        raise RuntimeError(f"Contamination firewall failed: {fw['errors']}")
    sec = scan_repo_secrets(Path.cwd())
    if not sec["passed"]:
        raise RuntimeError(f"Secret hygiene check failed: {sec['findings']}")

    token = os.environ.get("HF_TOKEN", "").strip() or None
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}")

    if not args.skip_dataset:
        if not (args.dataset_dir / "data" / "test.jsonl").exists():
            raise FileNotFoundError(f"Run scripts/export_v2_dataset.py first; missing {args.dataset_dir}")
        api.create_repo(repo_id=args.dataset_repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(args.dataset_dir),
            repo_id=args.dataset_repo,
            repo_type="dataset",
            commit_message="Release MizanBench v2.0 public test split (18 domains, 360 items, seeds 951k-985k)",
        )
        print(f"Uploaded dataset: https://huggingface.co/datasets/{args.dataset_repo}")

    if not args.skip_space:
        api.create_repo(repo_id=args.space_repo, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(
            folder_path=str(args.space_dir),
            repo_id=args.space_repo,
            repo_type="space",
            commit_message="Upgrade MizanBench Leaderboard Space to v2.0 (18 domains, TCW & Thought-Language Audit)",
        )
        print(f"Uploaded Space: https://huggingface.co/spaces/{args.space_repo}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
