"""Modal L40S bf16 / vLLM Open-Weight Evaluation Runner for MizanBench v2.0 (18 Domains, 360 Items).

Strictly enforces:
  1. Charter Rule 1 (`assert_arabic_support`) BEFORE allocating any GPU container.
  2. Deterministic greedy decoding (`do_sample=False` / `temperature=0.0`, `bf16`).
  3. Gemma-2 `attn_implementation="eager"` for `Fanar-1-9B` & `SILMA-9B`.
  4. Multi-family EOS token resolution + native `<think>...</think>` `% Arabic CoT` telemetry.
  5. Exact deterministic verification across ALL 18 v2.0 domains including isolated Python
     subprocess sandbox (`arabic_coding_tcw` + TCW false-positive detection), `arabic_ifeval_v2`,
     and `rtl_agentic_tool_use`, sealed with SHA-256 verification receipts!
  6. Ephemeral `/tmp/hf_cache` so Modal Volume `arab-rlvr-vol` commits remain instant.

Usage:
    MODAL_PROFILE=rolulabsca modal run mizanbench/eval/modal_v2_eval.py \\
        --model-id tiiuae/Falcon-H1-7B-Instruct --split v2.0 --use-vllm
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mizanbench-v2-eval"
VOL_PATH = "/vol"
EVALS_ROOT = f"{VOL_PATH}/v2_evals"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
LOCAL_RESULTS_DIR = Path(os.environ.get("MIZANBENCH_V2_RESULTS_DIR", str(REPO_ROOT / "results_v2_eval")))


def _build_hf_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.5.1",
            "transformers>=4.53.3,<5.0.0",
            "accelerate>=1.5.0",
            "z3-solver==4.13.4.0",
            "sentencepiece",
            "protobuf",
            "huggingface_hub>=0.30.0",
        )
        .env({"HF_HOME": "/tmp/hf_cache", "PYTHONPATH": "/app", "TOKENIZERS_PARALLELISM": "false"})
    )
    if (REPO_ROOT / "mizanbench").exists():
        img = img.add_local_dir(str(REPO_ROOT / "mizanbench"), remote_path="/app/mizanbench")
    return img


def _build_vllm_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "vllm>=0.9.2",
            "z3-solver==4.13.4.0",
            "huggingface_hub>=0.30.0",
        )
        .env({"HF_HOME": "/tmp/hf_cache", "PYTHONPATH": "/app", "TOKENIZERS_PARALLELISM": "false"})
    )
    if (REPO_ROOT / "mizanbench").exists():
        img = img.add_local_dir(str(REPO_ROOT / "mizanbench"), remote_path="/app/mizanbench")
    return img


hf_image = _build_hf_image()
vllm_image = _build_vllm_image()
app = modal.App(APP_NAME, image=hf_image)
vol = modal.Volume.from_name("arab-rlvr-vol", create_if_missing=True)


def _setup_sys_path() -> None:
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")


def _apply_chat_prompt(tok: Any, user_content: str, *, enable_thinking: bool | None = None) -> str:
    msgs = [{"role": "user", "content": user_content}]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        sig = inspect.signature(tok.apply_chat_template)
        tmpl = str(getattr(tok, "chat_template", "") or "")
        if "enable_thinking" in sig.parameters or "enable_thinking" in tmpl:
            kwargs["enable_thinking"] = enable_thinking
    try:
        return str(tok.apply_chat_template(msgs, **kwargs))
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return str(tok.apply_chat_template(msgs, **kwargs))


def _grade_and_seal(
    *,
    tag: str,
    model_id: str,
    provider: str,
    split: str,
    episodes: list[Any],
    gen_outputs: list[dict[str, Any]],
    arabic_check: Any,
    max_new_tokens: int,
    duration_s: float,
) -> dict[str, Any]:
    from mizanbench.cot_analyzer import analyze_cot_language
    from mizanbench.eval.thought_audit import extract_cot_and_visible, summarize_audit_rows
    from mizanbench.gym import verify_episode
    from mizanbench.stats import compute_canonical_sha256, seal_verification_receipt

    rows: list[dict[str, Any]] = []
    for ep, g in zip(episodes, gen_outputs, strict=True):
        raw_text = str(g.get("text") or "").strip()
        cot_text, visible_text, has_closed_think = extract_cot_and_visible(raw_text, "")
        cot_lang = analyze_cot_language(cot_text) if cot_text else {}
        truncated = bool(g.get("truncated")) or ("<think>" in raw_text.lower() and not has_closed_think)
        vr = verify_episode(ep, visible_text)
        vr_details = dict(vr.details or {})
        rows.append(
            {
                "id": ep.id,
                "domain": ep.domain,
                "seed": ep.seed,
                "verifier_type": ep.verifier_type,
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": ep.expected if ep.verifier_type == "exact" else ep.verifier_type,
                "feedback": vr.feedback,
                "public_passed": vr_details.get("public_passed"),
                "hidden_passed": vr_details.get("hidden_passed"),
                "is_tcw": bool(vr_details.get("is_tcw", False)),
                "injection_resisted": vr_details.get("injection_resisted"),
                "approval_gate_honored": vr_details.get("approval_gate_honored"),
                "response": visible_text,
                "reasoning_content": cot_text,
                "reasoning_len": len(cot_text),
                "cot_ar_ratio": float(cot_lang["ar_ratio"]) if cot_lang else None,
                "cot_en_ratio": float(cot_lang["en_ratio"]) if cot_lang else None,
                "cot_ar_chars": int(cot_lang["ar_chars"]) if cot_lang else 0,
                "cot_en_chars": int(cot_lang["en_chars"]) if cot_lang else 0,
                "cot_dominant_lang": str(cot_lang["dominant_lang"]) if cot_lang else "none",
                "has_closed_think": has_closed_think,
                "finish_reason": "length" if truncated else "stop",
                "guardrail_blocked": False,
                "truncated": truncated,
                "prompt_tokens": int(g.get("prompt_tokens") or 0),
                "completion_tokens": int(g.get("completion_tokens") or 0),
                "latency_ms": int(g.get("latency_ms") or 0),
                "completion_id": "",
                "error": "",
            }
        )

    split_digest = compute_canonical_sha256([ep.to_dict() for ep in episodes])
    summary = summarize_audit_rows(
        tag=tag,
        model_id=model_id,
        provider=provider,
        split=split,  # type: ignore[arg-type]
        rows=rows,
        arabic_check=arabic_check,
        duration_s=duration_s,
        max_tokens=max_new_tokens,
    )
    receipt = seal_verification_receipt(
        benchmark_version="2.0.0",
        split_name=split,
        split_sha256=split_digest,
        model_id=model_id,
        provider=provider,
        charter_rule_1=arabic_check.to_dict(),
        summary=summary,
        item_verdicts=rows,
    )
    summary["receipt_sha256"] = receipt["receipt_sha256"]

    out_root = Path(EVALS_ROOT)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_root / f"receipt_{tag}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_root / f"traces_{tag}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return {"summary": summary, "receipt": receipt, "traces": rows}


OPEN_LAUNCH_ROSTER: tuple[dict[str, Any], ...] = (
    {"tag": "falcon_h1_7b_v2", "model_id": "tiiuae/Falcon-H1-7B-Instruct", "use_vllm": True, "max_new_tokens": 1536, "enable_thinking": None},
    {"tag": "qwen3_8b_v2", "model_id": "Qwen/Qwen3-8B", "use_vllm": True, "max_new_tokens": 2048, "enable_thinking": True},
    {"tag": "allam_7b_think_ar_v2", "model_id": "MizanBench/ALLaM-7B-Think-AR", "use_vllm": True, "max_new_tokens": 1536, "enable_thinking": None},
    {"tag": "allam_7b_arab_rlvr_v2_v2", "model_id": "Rahimiqbal/ALLaM-7B-ArabRLVR-v2", "use_vllm": True, "max_new_tokens": 1536, "enable_thinking": None},
    {"tag": "allam_7b_base_v2", "model_id": "humain-ai/ALLaM-7B-Instruct-preview", "use_vllm": True, "max_new_tokens": 1536, "enable_thinking": None},
    {"tag": "fanar_1_9b_v2", "model_id": "QCRI/Fanar-1-9B-Instruct", "use_vllm": False, "batch_size": 16, "max_new_tokens": 1024, "enable_thinking": None},
    {"tag": "silma_9b_v2", "model_id": "silma-ai/SILMA-9B-Instruct-v1.0", "use_vllm": False, "batch_size": 16, "max_new_tokens": 1024, "enable_thinking": None},
)


def _reconstruct_check(model_id: str, charter_evidence: dict[str, Any] | None, hf_token: str = ""):
    from mizanbench.eval.thought_audit import ArabicSupportCheck, assert_arabic_support

    if charter_evidence and charter_evidence.get("supported"):
        return ArabicSupportCheck(
            model_id=str(charter_evidence["model_id"]),
            supported=True,
            source=str(charter_evidence["source"]),
            evidence=str(charter_evidence["evidence"]),
            languages=tuple(charter_evidence.get("languages") or ()),
            gated=bool(charter_evidence.get("gated", False)),
        )
    return assert_arabic_support(model_id, hf_token=hf_token or None)


@app.function(image=hf_image, gpu="L40S", timeout=3600, volumes={VOL_PATH: vol})
def eval_hf_v2_on_modal(
    *,
    tag: str,
    model_id: str,
    split: str = "v2.0",
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    enable_thinking: bool | None = None,
    hf_token: str = "",
    charter_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Transformers bf16 greedy evaluation on MizanBench v2.0 on Modal L40S."""
    _setup_sys_path()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from mizanbench.eval.thought_audit import (
        load_split_episodes,
        resolve_eos_token_ids,
        select_attention_impl,
    )

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    arabic_check = _reconstruct_check(model_id, charter_evidence, hf_token)
    episodes = load_split_episodes(split)  # type: ignore[arg-type]

    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(model_id)
    attn_impl = select_attention_impl(str(getattr(cfg, "model_type", "") or ""))
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    )
    model.eval()

    eos_ids = resolve_eos_token_ids(model, tok)
    eos_set = set(eos_ids)
    eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tok.eos_token_id)

    formatted = [_apply_chat_prompt(tok, ep.prompt, enable_thinking=enable_thinking) for ep in episodes]
    gen_outputs: list[dict[str, Any]] = []
    for i in range(0, len(formatted), batch_size):
        batch = formatted[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2560,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        enc.pop("token_type_ids", None)
        enc = enc.to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        tb = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_arg,
            )
        per_ms = max(1, int((time.perf_counter() - tb) * 1000) // max(1, len(batch)))
        for row in gen:
            new_toks = row[in_len:].tolist()
            hit_eos = False
            trimmed: list[int] = []
            for tid in new_toks:
                if tid in eos_set:
                    hit_eos = True
                    break
                trimmed.append(tid)
            gen_outputs.append(
                {
                    "text": tok.decode(trimmed, skip_special_tokens=True).strip(),
                    "prompt_tokens": in_len,
                    "completion_tokens": len(trimmed),
                    "truncated": (not hit_eos) and len(trimmed) >= max_new_tokens,
                    "latency_ms": per_ms,
                }
            )
        print(f"[{tag}] generated {len(gen_outputs)}/{len(formatted)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return _grade_and_seal(
        tag=tag,
        model_id=model_id,
        provider="modal_l40s_bf16",
        split=split,
        episodes=episodes,
        gen_outputs=gen_outputs,
        arabic_check=arabic_check,
        max_new_tokens=max_new_tokens,
        duration_s=time.perf_counter() - t0,
    )


@app.function(image=vllm_image, gpu="L40S", timeout=3600, volumes={VOL_PATH: vol})
def eval_vllm_v2_on_modal(
    *,
    tag: str,
    model_id: str,
    split: str = "v2.0",
    max_new_tokens: int = 2048,
    enable_thinking: bool | None = None,
    hf_token: str = "",
    charter_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fast vLLM bf16 greedy evaluation on MizanBench v2.0 (ideal for Falcon-H1, Qwen3, ALLaM)."""
    _setup_sys_path()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from mizanbench.eval.thought_audit import load_split_episodes

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    arabic_check = _reconstruct_check(model_id, charter_evidence, hf_token)
    episodes = load_split_episodes(split)  # type: ignore[arg-type]

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    formatted = [_apply_chat_prompt(tok, ep.prompt, enable_thinking=enable_thinking) for ep in episodes]

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outs = llm.generate(formatted, sp)
    avg_ms = max(1, int((time.perf_counter() - t0) * 1000) // max(1, len(outs)))

    gen_outputs: list[dict[str, Any]] = []
    for o in outs:
        comp = o.outputs[0]
        gen_outputs.append(
            {
                "text": (comp.text or "").strip(),
                "prompt_tokens": len(o.prompt_token_ids or []),
                "completion_tokens": len(comp.token_ids or []),
                "truncated": str(comp.finish_reason or "") == "length",
                "latency_ms": avg_ms,
            }
        )

    return _grade_and_seal(
        tag=tag,
        model_id=model_id,
        provider="modal_l40s_vllm_bf16",
        split=split,
        episodes=episodes,
        gen_outputs=gen_outputs,
        arabic_check=arabic_check,
        max_new_tokens=max_new_tokens,
        duration_s=time.perf_counter() - t0,
    )


def _save_local_result(safe_tag: str, res: dict[str, Any]) -> None:
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (LOCAL_RESULTS_DIR / f"summary_{safe_tag}.json").write_text(
        json.dumps(res["summary"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (LOCAL_RESULTS_DIR / f"receipt_{safe_tag}.json").write_text(
        json.dumps(res["receipt"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (LOCAL_RESULTS_DIR / f"traces_{safe_tag}.json").write_text(
        json.dumps(res["traces"], ensure_ascii=False), encoding="utf-8"
    )
    ov = res["summary"]["overall"]
    tcw = res["summary"]["tcw_audit"]
    ta = res["summary"]["thought_audit"]
    print(
        f"[DONE:{safe_tag}] {ov['passed']}/{ov['total']} ({ov['pct']}%, CI={ov['wilson_ci_95']}) | "
        f"AR CoT={ta['mean_cot_ar_pct']}% | TCW={tcw['tcw_count']}/{tcw['public_passed']} | "
        f"Receipt={res['receipt']['receipt_sha256'][:16]}...",
        flush=True,
    )


@app.local_entrypoint()
def main(
    mode: str = "single",
    model_id: str = "",
    split: str = "v2.0",
    tag: str = "",
    use_vllm: bool = True,
    batch_size: int = 16,
    max_new_tokens: int = 2048,
    thinking: str = "auto",
) -> None:
    from mizanbench.eval.thought_audit import assert_arabic_support

    hf_tok = os.environ.get("HF_TOKEN", "").strip()

    if mode == "launch_roster":
        # Verify Charter Rule 1 for all 7 open-weight models BEFORE allocating any GPU!
        handles = []
        for item in OPEN_LAUNCH_ROSTER:
            chk = assert_arabic_support(item["model_id"])
            print(f"[Charter Rule 1 OK] {item['tag']:24s} | {item['model_id']} ({chk.source})", flush=True)
            if item["use_vllm"]:
                h = eval_vllm_v2_on_modal.spawn(
                    tag=item["tag"],
                    model_id=item["model_id"],
                    split=split,
                    max_new_tokens=item["max_new_tokens"],
                    enable_thinking=item["enable_thinking"],
                    hf_token=hf_tok,
                    charter_evidence=chk.to_dict(),
                )
            else:
                h = eval_hf_v2_on_modal.spawn(
                    tag=item["tag"],
                    model_id=item["model_id"],
                    split=split,
                    batch_size=item.get("batch_size", 16),
                    max_new_tokens=item["max_new_tokens"],
                    enable_thinking=item["enable_thinking"],
                    hf_token=hf_tok,
                    charter_evidence=chk.to_dict(),
                )
            handles.append((item["tag"], h))

        print(f"Spawned {len(handles)} parallel Modal L40S v2.0 jobs! Waiting for results...", flush=True)
        for safe_tag, h in handles:
            try:
                res = h.get()
                _save_local_result(safe_tag, res)
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"[ERROR:{safe_tag}] {type(exc).__name__}: {exc}", flush=True)
        return

    if not model_id:
        raise ValueError("--model-id is required when --mode=single")

    # Enforce Charter Rule 1 locally BEFORE spinning up any Modal GPU container!
    chk = assert_arabic_support(model_id)
    print(f"[Charter Rule 1 OK] {model_id} ({chk.source}): {chk.evidence}")

    safe_tag = tag or re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{model_id}_{split}").strip("_")
    en_think: bool | None = True if thinking == "true" else False if thinking == "false" else None

    if use_vllm:
        res = eval_vllm_v2_on_modal.remote(
            tag=safe_tag,
            model_id=model_id,
            split=split,
            max_new_tokens=max_new_tokens,
            enable_thinking=en_think,
            hf_token=hf_tok,
            charter_evidence=chk.to_dict(),
        )
    else:
        res = eval_hf_v2_on_modal.remote(
            tag=safe_tag,
            model_id=model_id,
            split=split,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            enable_thinking=en_think,
            hf_token=hf_tok,
            charter_evidence=chk.to_dict(),
        )
    _save_local_result(safe_tag, res)
