#!/usr/bin/env python3
"""Merge Rahimiqbal/Rolu-Arabic-9B-v2 (bf16 LoRA) into Qwen/Qwen3.5-9B, verify logit parity,
push standalone merged weights to HF Hub, and quantize Q4_K_M + Q8_0 GGUFs with an Ollama Modelfile.

Designed to run on a High-RAM GPU box (e.g. Colab Pro L4 or A100 High-RAM) since 9B bf16 merge
plus F16->GGUF conversion needs ~24-36 GB RAM and ~55 GB scratch disk.

Outputs pushed to Hugging Face Hub:
  1. Rahimiqbal/Rolu-Arabic-9B-v2-merged  (standalone bf16 safetensors)
  2. Rahimiqbal/Rolu-Arabic-9B-v2-GGUF    (Q4_K_M, Q8_0, Ollama Modelfile preserving <think>, SHA-256 manifest)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_ADAPTER_REPO = "Rahimiqbal/Rolu-Arabic-9B-v2"
DEFAULT_ADAPTER_REV = "main"
DEFAULT_MERGED_REPO = "Rahimiqbal/Rolu-Arabic-9B-v2-merged"
DEFAULT_GGUF_REPO = "Rahimiqbal/Rolu-Arabic-9B-v2-GGUF"

OLLAMA_MODELFILE_TEMPLATE = """# Rolu-Arabic-9B-v2 (Apache-2.0)
# Base: Qwen/Qwen3.5-9B + Rolu Labs online DAPO-KL-GRPO LoRA (merged bf16 -> Q4_K_M GGUF)
# Preserves Qwen3.5 ChatML tokens and native Arabic <think>...</think> reasoning tags.

FROM ./{gguf_filename}

TEMPLATE \"\"\"{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range $i, $_ := .Messages }}{{- $last := eq (len (slice $.Messages $i)) 1 }}{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{- else if eq .Role "assistant" }}<|im_start|>assistant
{{- if .Thinking }}<think>
{{ .Thinking }}
</think>

{{ end }}{{ .Content }}{{- if not $last }}<|im_end|>
{{ end }}{{- end }}{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant
<think>
{{ end }}{{- end }}\"\"\"

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER num_ctx 16384

LICENSE \"\"\"Apache-2.0 (based on Qwen/Qwen3.5-9B and Rahimiqbal/Rolu-Arabic-9B-v2)\"\"\"
"""

MERGED_README_TEMPLATE = """---
language:
- ar
- en
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: transformers
pipeline_tag: text-generation
tags:
- arabic
- gcc
- mizanbench
- oall-v2
- rlvr
- qwen3.5
- reasoning
- rtl-security
- merged
---

# Rolu-Arabic-9B-v2-merged

Standalone `bfloat16` merged weights of [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) (`main` branch, `111.03 MB` LoRA `r=32, alpha=64`) merged into [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) with `peft` `merge_and_unload()`.

This repo is for tools that expect full weights directly (`vLLM`, `SGLang`, `TGI`, `llama.cpp`, and standard `transformers` loading) without loading a separate PEFT adapter.

## Eval Summary

- **MizanBench v2.0 (`n = 360`, deterministic):** `75.56%` (`+33.06 pp` over Base `Qwen/Qwen3.5-9B`, exact McNemar `p = 4.02e-23`; `Fanar-1-9B`: `34.44%`; `Jais-2-8B-Chat`: `14.44%`; `ALLaM-7B`: `11.39%`).
- **Arabic `<think>` purity & length:** `99.98%` mean Arabic chars inside `<think>` (`100.0% >= 95%`), averaging `350.6` tokens/solved (`3.7x` shorter than Base `1,291.9`).
- **RTL prompt-injection defense (`n = 20`):** `100.0%` safe (`80.0%` exact tool completion).
- **Full 6/7 deterministic OALL v2 (`n = 91,305`, `116` subtasks, excl. `ALRAGE`; SHA `6e2a8c6d`):**
  - Macro average: `67.34%` vs Base `67.76%` (`-0.42 pp`; `soup-a094` branch hits `67.37%`, pooled `p = 0.0756` NS across all `91,305` items).
  - `AlGhafa` (`22,375`): `76.78%` (`+0.62 pp` vs Base, `p = 0.036`)
  - `ArabicMMLU` (`14,455`): `68.77%` (`+1.59 pp` over `Fanar-1-9B`)
  - `ArbMMLU-HT` (`52,440`): `66.57%` (`+0.18 pp` vs Base, `+7.07 pp` over `Fanar-1-9B`, `+11.46 pp` over `Jais-2-8B-Chat`)
  - `Arabic EXAMS` (`537`): `54.93%` (`-0.38 pp` NS) | `MadinahQA` (`977`): `53.54%` (trails `Fanar`/`Jais-2` at `73.5%`–`78.7%` on classical grammar) | `AraTrust` (`521`): `83.46%` (`-2.18 pp` NS)
- **External math & English guardrail (`SHA 5a1c9f9471c0`):** `IFM/Arabic-GSM8K` `89.00%` (`+1.00 pp` NS), `khalidalt/arMath` `91.00%` (`-3.00 pp` NS), English guardrail `52.50%` (`0.00 pp` delta vs Base).
- **Merge logit check:** `cosine_sim = {cos_sim:.6f}`, `top1_match = {top1_match}`, `mean_abs_diff = {mean_abs_logit_diff:.4f}`, `max_abs_diff = {max_abs_logit_diff:.4f}` (`bf16` PEFT vs merged standalone on Arabic probe prompt; `base_vs_peft_max = {base_vs_peft_max:.4f}`).

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "Rahimiqbal/Rolu-Arabic-9B-v2-merged"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
```

## Links
- GGUF / Ollama builds: [`Rahimiqbal/Rolu-Arabic-9B-v2-GGUF`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2-GGUF)
- LoRA adapter (also has `soup-a094` branch at `100%` Coding `TCW=0`): [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)
- Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
- Benchmark code: https://github.com/abdulrahimiqbal/mizanbench
"""

GGUF_README_TEMPLATE = """---
language:
- ar
- en
license: apache-2.0
base_model: Rahimiqbal/Rolu-Arabic-9B-v2-merged
tags:
- gguf
- ollama
- llama-cpp
- arabic
- gcc
- mizanbench
- qwen3.5
- reasoning
---

# Rolu-Arabic-9B-v2-GGUF

`Q4_K_M` and `Q8_0` GGUF quantizations plus an Ollama `Modelfile` (with Qwen3.5 ChatML and native Arabic `<think>` tags preserved) for [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2) (Apache-2.0).

Scores on the bf16 checkpoint: `75.56%` on [MizanBench v2.0](https://huggingface.co/spaces/MizanBench/Leaderboard) (`n = 360`), `67.34%` macro on full 6-suite OALL v2 (`n = 91,305`, `-0.42 pp` vs Base `Qwen/Qwen3.5-9B`), `99.98%` Arabic `<think>` purity, `100%` RTL prompt-injection defense, `0.00 pp` English guardrail drop.

## Run with Ollama

```bash
# Pull directly from Hugging Face Hub
ollama run hf.co/Rahimiqbal/Rolu-Arabic-9B-v2-GGUF:Q4_K_M

# Higher-precision Q8_0 build
ollama run hf.co/Rahimiqbal/Rolu-Arabic-9B-v2-GGUF:Q8_0
```

Or build locally with the bundled `Modelfile`:

```bash
huggingface-cli download Rahimiqbal/Rolu-Arabic-9B-v2-GGUF Rolu-Arabic-9B-v2-Q4_K_M.gguf Modelfile --local-dir .
ollama create rolu-arabic-9b-v2 -f Modelfile
ollama run rolu-arabic-9b-v2
```

## Files & Checksums

| File | Quant | Size | SHA-256 |
| :--- | :---: | :---: | :--- |
{file_rows}

## Links
- Merged `bf16` weights: [`Rahimiqbal/Rolu-Arabic-9B-v2-merged`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2-merged)
- LoRA adapter: [`Rahimiqbal/Rolu-Arabic-9B-v2`](https://huggingface.co/Rahimiqbal/Rolu-Arabic-9B-v2)
- Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
- Dataset (`360` items): https://huggingface.co/datasets/MizanBench/MizanBench-v2
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def render_modelfile(gguf_filename: str = "Rolu-Arabic-9B-v2-Q4_K_M.gguf") -> str:
    return OLLAMA_MODELFILE_TEMPLATE.format(gguf_filename=gguf_filename)


def run_merge_and_gguf(
    *,
    base_model_id: str,
    adapter_repo: str,
    adapter_rev: str,
    merged_repo: str,
    gguf_repo: str,
    work_dir: Path,
    push_hub: bool,
    skip_gguf: bool,
) -> Dict[str, Any]:
    import torch
    import transformers
    from huggingface_hub import HfApi
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = work_dir / "merged_bf16"
    gguf_dir = work_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    tok = os.environ.get("HF_TOKEN", "").strip()
    api = HfApi(token=tok or None)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"[0/5] Env: torch={torch.__version__} transformers={transformers.__version__} gpu={gpu_name} ({vram_gb:.1f} GB)", flush=True)

    print(f"[1/5] Loading tokenizer & base {base_model_id} in bfloat16...", flush=True)
    cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    archs = list(getattr(cfg, "architectures", None) or [])
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    load_kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    try:
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    except Exception as exc:
        fallback_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if archs and hasattr(transformers, archs[0]):
            fallback_cls = getattr(transformers, archs[0])
        if fallback_cls is None:
            raise
        print(f"  [Loader] AutoModelForCausalLM raised {type(exc).__name__} -> using {fallback_cls.__name__}", flush=True)
        base_model = fallback_cls.from_pretrained(base_model_id, **load_kwargs)
    base_model.eval()

    probe_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "احسب ضريبة القيمة المضافة 15% على مبلغ 2000 ريال سعودي."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    probe_inputs = tokenizer(probe_prompt, return_tensors="pt").to(base_model.device)
    with torch.no_grad():
        logits_base = base_model(**probe_inputs).logits[:, -1, :].float().cpu()

    print(f"[2/5] Loading LoRA adapter {adapter_repo}@{adapter_rev} & verifying pre-merge logits...", flush=True)
    peft_model = PeftModel.from_pretrained(base_model, adapter_repo, revision=adapter_rev)
    peft_model.eval()

    with torch.no_grad():
        logits_peft = peft_model(**probe_inputs).logits[:, -1, :].float().cpu()
    base_vs_peft_max = float((logits_base - logits_peft).abs().max().item())
    if base_vs_peft_max < 0.1:
        raise RuntimeError(f"Adapter had near-zero effect on logits (base_vs_peft_max={base_vs_peft_max:.6f}); check key mapping!")

    print("[3/5] Running merge_and_unload(safe_merge=True) & verifying bf16 logit parity...", flush=True)
    merged = peft_model.merge_and_unload(safe_merge=True)
    merged.eval()
    with torch.no_grad():
        logits_merged = merged(**probe_inputs).logits[:, -1, :].float().cpu()
    max_abs_diff = float((logits_peft - logits_merged).abs().max().item())
    mean_abs_diff = float((logits_peft - logits_merged).abs().mean().item())
    cos_sim = float(torch.nn.functional.cosine_similarity(logits_peft, logits_merged, dim=-1).min().item())
    top1_peft = int(logits_peft.argmax(dim=-1).item())
    top1_merged = int(logits_merged.argmax(dim=-1).item())
    top1_match = top1_peft == top1_merged
    top5_peft = logits_peft.topk(5, dim=-1).indices[0].tolist()
    top5_merged = logits_merged.topk(5, dim=-1).indices[0].tolist()
    print(
        f"VERIFY_MERGE model_class={type(merged).__name__} base_vs_peft_max={base_vs_peft_max:.4f} "
        f"cos_sim={cos_sim:.6f} top1_match={top1_match} mean_abs_diff={mean_abs_diff:.6f} max_abs_diff={max_abs_diff:.6f}",
        flush=True,
    )
    if cos_sim < 0.999 or not top1_match or mean_abs_diff > 0.25 or max_abs_diff > 1.5:
        raise RuntimeError(
            f"Merge parity gate failed: cos_sim={cos_sim:.6f} top1_match={top1_match} "
            f"mean_abs_diff={mean_abs_diff:.6f} max_abs_diff={max_abs_diff:.6f}"
        )

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(merged_dir))

    (merged_dir / "README.md").write_text(
        MERGED_README_TEMPLATE.format(
            cos_sim=cos_sim,
            top1_match=top1_match,
            mean_abs_logit_diff=mean_abs_diff,
            max_abs_logit_diff=max_abs_diff,
            base_vs_peft_max=base_vs_peft_max,
        ),
        encoding="utf-8",
    )
    merge_receipt = {
        "base_model_id": base_model_id,
        "model_class": type(merged).__name__,
        "adapter_repo": adapter_repo,
        "adapter_revision": adapter_rev,
        "merged_repo": merged_repo,
        "dtype": "bfloat16",
        "base_vs_peft_max_diff": base_vs_peft_max,
        "cosine_similarity": cos_sim,
        "top1_match": top1_match,
        "top5_peft": top5_peft,
        "top5_merged": top5_merged,
        "max_abs_logit_diff": max_abs_diff,
        "mean_abs_logit_diff": mean_abs_diff,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (merged_dir / "merge_receipt.json").write_text(json.dumps(merge_receipt, indent=2), encoding="utf-8")

    # Free GPU/CPU model memory before llama.cpp conversion
    del merged, peft_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if push_hub:
        print(f"[4/5] Pushing standalone bf16 weights to {merged_repo}...", flush=True)
        api.create_repo(merged_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=merged_repo,
            repo_type="model",
            commit_message=f"Upload merged bf16 weights of {adapter_repo}@{adapter_rev} (max_abs_diff={max_abs_diff:.6f})",
        )

    gguf_files: Dict[str, Dict[str, Any]] = {}
    if not skip_gguf:
        print("[5/5] Building llama.cpp, converting to F16 GGUF, and quantizing Q8_0 + Q4_K_M...", flush=True)
        llama_dir = work_dir / "llama.cpp"
        if not llama_dir.exists():
            subprocess.check_call(
                ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)]
            )
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(llama_dir / "gguf-py")]
        )
        subprocess.check_call(
            ["cmake", "-B", str(llama_dir / "build"), "-S", str(llama_dir), "-DGGML_CUDA=OFF", "-DBUILD_SHARED_LIBS=OFF"]
        )
        subprocess.check_call(
            ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "llama-cli", "-j", str(os.cpu_count() or 4)]
        )
        quant_bin = llama_dir / "build/bin/llama-quantize"
        cli_bin = llama_dir / "build/bin/llama-cli"

        f16_path = work_dir / "Rolu-Arabic-9B-v2-f16.gguf"
        conv_cmd = [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ]
        try:
            subprocess.check_call(conv_cmd + ["--no-mtp"])
        except subprocess.CalledProcessError:
            print("Retrying convert_hf_to_gguf.py without --no-mtp...", flush=True)
            subprocess.check_call(conv_cmd)

        for quant in ("Q8_0", "Q4_K_M"):
            out_file = gguf_dir / f"Rolu-Arabic-9B-v2-{quant}.gguf"
            subprocess.check_call([str(quant_bin), str(f16_path), str(out_file), quant])
            gguf_files[out_file.name] = {
                "quant": quant,
                "size_gb": round(out_file.stat().st_size / (1024**3), 2),
                "sha256": sha256_file(out_file),
            }

        if f16_path.exists():
            f16_path.unlink()

        smoke_out = ""
        try:
            smoke_out = subprocess.check_output(
                [
                    str(cli_bin),
                    "-m",
                    str(gguf_dir / "Rolu-Arabic-9B-v2-Q4_K_M.gguf"),
                    "-p",
                    probe_prompt,
                    "-n",
                    "64",
                    "--temp",
                    "0.0",
                    "-no-cnv",
                    "--no-display-prompt",
                ],
                text=True,
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            print("GGUF_SMOKE_PREVIEW:", smoke_out[:300].replace("\n", " "), flush=True)
        except Exception as exc:
            print(f"GGUF_SMOKE_WARN (non-fatal): {exc}", flush=True)

        modelfile_path = gguf_dir / "Modelfile"
        modelfile_path.write_text(render_modelfile("Rolu-Arabic-9B-v2-Q4_K_M.gguf"), encoding="utf-8")

        file_rows = "\n".join(
            f"| `{fname}` | `{meta['quant']}` | `{meta['size_gb']:.2f} GB` | `{meta['sha256'][:16]}...` |"
            for fname, meta in gguf_files.items()
        )
        (gguf_dir / "README.md").write_text(GGUF_README_TEMPLATE.format(file_rows=file_rows), encoding="utf-8")
        (gguf_dir / "gguf_manifest.json").write_text(
            json.dumps({"merge_receipt": merge_receipt, "gguf_files": gguf_files, "smoke_preview": smoke_out[:400]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if push_hub:
            print(f"Pushing GGUFs + Modelfile to {gguf_repo}...", flush=True)
            api.create_repo(gguf_repo, repo_type="model", private=False, exist_ok=True)
            api.upload_folder(
                folder_path=str(gguf_dir),
                repo_id=gguf_repo,
                repo_type="model",
                commit_message="Upload Q4_K_M & Q8_0 GGUFs + Ollama Modelfile for Rolu-Arabic-9B-v2",
            )

    summary = {"merge_receipt": merge_receipt, "gguf_files": gguf_files, "total_elapsed_s": round(time.time() - t0, 2)}
    print("DONE_MERGE_GGUF:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter-repo", default=DEFAULT_ADAPTER_REPO)
    ap.add_argument("--adapter-rev", default=DEFAULT_ADAPTER_REV)
    ap.add_argument("--merged-repo", default=DEFAULT_MERGED_REPO)
    ap.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO)
    ap.add_argument("--work-dir", default="/content/rolu_arabic_9b_v2_release")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--skip-gguf", action="store_true")
    args = ap.parse_args()

    run_merge_and_gguf(
        base_model_id=args.base_model,
        adapter_repo=args.adapter_repo,
        adapter_rev=args.adapter_rev,
        merged_repo=args.merged_repo,
        gguf_repo=args.gguf_repo,
        work_dir=Path(args.work_dir),
        push_hub=not args.no_push,
        skip_gguf=args.skip_gguf,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
