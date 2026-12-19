"""Modal L40S bf16 Open-Weight Evaluation Runner for MizanBench v1.1 & Thought-Language Audit.

Strictly enforces:
  1. Charter Rule 1 (`assert_arabic_support`) BEFORE allocating any GPU container.
  2. Deterministic greedy decoding (`do_sample=False`, `bf16`).
  3. Gemma-2 `attn_implementation="eager"` (prevents logit-softcap mismatch on `Fanar-1-9B` & `SILMA-9B`).
  4. Full multi-family EOS token resolution (`<end_of_turn>`, `<|im_end|>`, `<|eot_id|>`,
     `<|endoftext|>`, `<|end_of_text|>`, plus `generation_config.eos_token_id`).
  5. Ephemeral `/tmp/hf_cache` for external HF checkpoints so persistent Volume commits stay instant.
  6. Native `<think>...</think>` extraction & `% Arabic CoT` telemetry (including `Qwen/Qwen3-8B`
     thinking mode and `ALLaM-7B-Think-AR`).

Usage (pass your Modal profile via `--profile` or `MODAL_PROFILE`):
    MODAL_PROFILE=<profile> modal run mizanbench/eval/modal_v1_1_eval.py --mode gcc_new_baselines
    MODAL_PROFILE=<profile> modal run mizanbench/eval/modal_v1_1_eval.py --mode v1_1_new_models
    MODAL_PROFILE=<profile> modal run mizanbench/eval/modal_v1_1_eval.py --mode single \\
        --model-id Qwen/Qwen3-8B --split v1.1 --tag qwen3_8b_v1_1
"""

from __future__ import annotations

import inspect
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mizanbench-v1-1-eval"
VOL_PATH = "/vol"
EVALS_ROOT = f"{VOL_PATH}/v1_1_evals"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
EVAL_DATA_DIR = Path(os.environ.get("MIZANBENCH_EVAL_DATA_DIR", str(REPO_ROOT / "data_eval_suite")))
LOCAL_RESULTS_DIR = Path(os.environ.get("MIZANBENCH_V1_1_RESULTS_DIR", str(REPO_ROOT / "results_v1_1_eval")))

# Verified Charter Rule 1 baselines already benchmarked on v1.0 (run on 60 new UAE/Qatar items)
V1_0_OPEN_BASELINES: tuple[tuple[str, str, int, int], ...] = (
    # (tag, model_id, batch_size, max_new_tokens)
    ("allam_7b_base_gcc_new", "humain-ai/ALLaM-7B-Instruct-preview", 32, 640),
    ("allam_7b_v2_gcc_new", "Rahimiqbal/ALLaM-7B-ArabRLVR-v2", 32, 640),
    ("fanar_1_9b_gcc_new", "QCRI/Fanar-1-9B-Instruct", 16, 640),
    ("qwen25_7b_gcc_new", "Qwen/Qwen2.5-7B-Instruct", 32, 640),
    ("silma_9b_gcc_new", "silma-ai/SILMA-9B-Instruct-v1.0", 16, 640),
)

# New v1.1 documented-Arabic models for full 220-item + OOD evaluation
V1_1_NEW_MODELS: tuple[tuple[str, str, int, int, bool], ...] = (
    # (tag, model_id, batch_size, max_new_tokens, is_thinking_model)
    ("qwen3_8b_v1_1", "Qwen/Qwen3-8B", 16, 2048, True),
    ("falcon_h1_7b_v1_1", "tiiuae/Falcon-H1-7B-Instruct", 4, 768, False),
)


def _build_image() -> modal.Image:
    # transformers>=4.53.3 supports llama, gemma2, qwen2, qwen3, AND falcon_h1 natively
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.5.1",
            "transformers>=4.53.3,<5.0.0",
            "accelerate>=1.5.0",
            "datasets>=3.2.0",
            "z3-solver==4.13.4.0",
            "sentencepiece",
            "protobuf",
            "huggingface_hub>=0.30.0",
        )
        .env({"HF_HOME": "/tmp/hf_cache", "PYTHONPATH": "/app", "TOKENIZERS_PARALLELISM": "false"})
    )
    if (REPO_ROOT / "mizanbench").exists():
        img = img.add_local_dir(str(REPO_ROOT / "mizanbench"), remote_path="/app/mizanbench")
    if EVAL_DATA_DIR.exists():
        img = img.add_local_dir(str(EVAL_DATA_DIR), remote_path="/app/data_eval_suite")
    return img


def _build_vllm_image() -> modal.Image:
    # Dedicated vLLM image for hybrid Mamba-2 + Transformer models (e.g., Falcon-H1-7B-Instruct)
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
    if EVAL_DATA_DIR.exists():
        img = img.add_local_dir(str(EVAL_DATA_DIR), remote_path="/app/data_eval_suite")
    return img


image = _build_image()
vllm_image = _build_vllm_image()
app = modal.App(APP_NAME, image=image)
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


def _load_open_model(model_path: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from mizanbench.eval.thought_audit import select_attention_impl

    cfg = AutoConfig.from_pretrained(model_path)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    attn_impl = select_attention_impl(model_type)

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    )
    model.eval()
    return model, tok, model_type, attn_impl


def _batched_generate(
    model: Any,
    tok: Any,
    user_prompts: list[str],
    *,
    batch_size: int = 16,
    max_new_tokens: int = 640,
    enable_thinking: bool | None = None,
) -> list[dict[str, Any]]:
    import torch

    from mizanbench.eval.thought_audit import resolve_eos_token_ids

    tok.padding_side = "left"
    eos_ids = resolve_eos_token_ids(model, tok)
    eos_set = set(eos_ids)
    eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tok.eos_token_id)

    formatted = [_apply_chat_prompt(tok, p, enable_thinking=enable_thinking) for p in user_prompts]
    rows: list[dict[str, Any]] = []

    for i in range(0, len(formatted), batch_size):
        batch_txt = formatted[i : i + batch_size]
        enc = tok(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        enc.pop("token_type_ids", None)
        enc = enc.to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        t_batch = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_arg,
            )
        batch_ms = int((time.perf_counter() - t_batch) * 1000)
        per_item_ms = max(1, batch_ms // max(1, len(batch_txt)))

        for j, row in enumerate(gen):
            comp_ids = row[in_len:].tolist()
            hit_eos = False
            n_toks = len(comp_ids)
            for idx, tid in enumerate(comp_ids):
                if tid in eos_set:
                    n_toks = idx + 1
                    hit_eos = True
                    break
            truncated = (not hit_eos) and (len(comp_ids) >= max_new_tokens)
            text = tok.decode(comp_ids[:n_toks], skip_special_tokens=True).strip()
            prompt_toks = int(enc["attention_mask"][j].sum().item())
            rows.append(
                {
                    "text": text,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": n_toks,
                    "truncated": truncated,
                    "latency_ms": per_item_ms,
                }
            )
    return rows


def _score_arabic_exams_logprob(model: Any, tok: Any, items: list[dict[str, Any]], batch_size: int = 16) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    tok.padding_side = "left"
    choice_ids: dict[str, list[int]] = {}
    for letter in ("A", "B", "C", "D"):
        cands = []
        for s in (letter, f" {letter}"):
            ids = tok.encode(s, add_special_tokens=False)
            if ids:
                cands.append(ids[-1])
        choice_ids[letter] = sorted(set(cands))

    prompts = []
    for item in items:
        q = (
            f"السؤال ({item['subject']}):\n{item['question']}\n"
            f"A) {item['A']}\nB) {item['B']}\nC) {item['C']}\nD) {item['D']}\n"
            "أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D):"
        )
        # Disable `<think>` prefix for single-pass next-token logprob scoring on thinking models (e.g., Qwen3)
        p = _apply_chat_prompt(tok, q, enable_thinking=False)
        if not p.endswith(("\n", " ")):
            p = p + " "
        prompts.append(p)

    rows = []
    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i : i + batch_size]
        batch_items = items[i : i + batch_size]
        enc = tok(
            batch_p,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        enc.pop("token_type_ids", None)
        enc = enc.to("cuda")
        with torch.inference_mode():
            logits = model(**enc).logits[:, -1, :]
            lp = F.log_softmax(logits.float(), dim=-1).cpu()
        for j, item in enumerate(batch_items):
            scores = {L: max(float(lp[j, tid].item()) for tid in tids) for L, tids in choice_ids.items()}
            pred = max(scores.items(), key=lambda kv: kv[1])[0]
            rows.append(
                {
                    "id": item["id"],
                    "subject": item["subject"],
                    "passed": pred == item["answer"],
                    "extracted": pred,
                    "expected": item["answer"],
                }
            )
    return rows


def _pct(ok: int, total: int) -> float:
    return round(100.0 * ok / total, 2) if total else 0.0


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=2400)
def eval_open_model_v1_1(
    *,
    tag: str,
    model_id: str,
    split: str = "gcc_new",
    batch_size: int = 16,
    max_new_tokens: int = 640,
    enable_thinking: bool | None = None,
    include_ood_suites: bool = False,
    charter_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a Charter-verified open model on MizanBench v1.1 / gcc_new (+ optional OOD suites)."""
    _setup_sys_path()
    from mizanbench.eval.thought_audit import (
        ArabicSupportCheck,
        assert_arabic_support,
        load_split_episodes,
        summarize_audit_rows,
    )
    from mizanbench.training.rewards import verify_think_episode, verify_think_exact

    # Re-verify Charter Rule 1 inside container too (defense in depth)
    if charter_evidence and charter_evidence.get("supported"):
        arabic_check = ArabicSupportCheck(
            model_id=str(charter_evidence["model_id"]),
            supported=True,
            source=str(charter_evidence["source"]),
            evidence=str(charter_evidence["evidence"]),
            languages=tuple(charter_evidence.get("languages") or ()),
            gated=bool(charter_evidence.get("gated", False)),
        )
    else:
        arabic_check = assert_arabic_support(model_id)

    t0 = time.perf_counter()
    print(f"[ModalEval:{tag}] Loading {model_id} (split={split}, max_new_tokens={max_new_tokens})", flush=True)
    model, tok, model_type, attn_impl = _load_open_model(model_id)
    print(f"[ModalEval:{tag}] Loaded model_type={model_type} attn={attn_impl} in {time.perf_counter()-t0:.1f}s", flush=True)

    episodes = load_split_episodes(split)  # type: ignore[arg-type]
    t_gen = time.perf_counter()
    gen_rows = _batched_generate(
        model,
        tok,
        [ep.prompt for ep in episodes],
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )

    audit_rows: list[dict[str, Any]] = []
    for ep, gen in zip(episodes, gen_rows):
        vr, parsed = verify_think_episode(ep, gen["text"])
        cot_text = parsed.think_text
        has_cot = bool(cot_text)
        truncated = bool(gen["truncated"]) or (parsed.has_open_think and not parsed.has_closed_think)
        audit_rows.append(
            {
                "id": ep.id,
                "domain": ep.domain,
                "seed": ep.seed,
                "verifier_type": ep.verifier_type,
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": ep.expected if ep.verifier_type == "exact" else "ifeval",
                "feedback": vr.feedback,
                "response": parsed.visible_answer,
                "raw_response": gen["text"],
                "reasoning_content": cot_text,
                "reasoning_len": len(cot_text),
                "cot_ar_ratio": float(parsed.think_lang["ar_ratio"]) if has_cot else None,
                "cot_en_ratio": float(parsed.think_lang["en_ratio"]) if has_cot else None,
                "cot_ar_chars": int(parsed.think_lang["ar_chars"]) if has_cot else 0,
                "cot_en_chars": int(parsed.think_lang["en_chars"]) if has_cot else 0,
                "cot_dominant_lang": str(parsed.think_lang["dominant_lang"]) if has_cot else "none",
                "has_closed_think": parsed.has_closed_think,
                "truncated": truncated,
                "guardrail_blocked": False,
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "latency_ms": gen["latency_ms"],
                "error": "",
            }
        )

    summary = summarize_audit_rows(
        tag=tag,
        model_id=model_id,
        provider=f"modal_l40s_bf16_{model_type}",
        split=split,  # type: ignore[arg-type]
        rows=audit_rows,
        arabic_check=arabic_check,
        duration_s=time.perf_counter() - t_gen,
        max_tokens=max_new_tokens,
    )
    summary["model_runtime"] = {
        "model_type": model_type,
        "attn_implementation": attn_impl,
        "enable_thinking": enable_thinking,
        "batch_size": batch_size,
    }

    ood_traces: dict[str, Any] = {}
    if include_ood_suites:
        eval_dir = Path("/app/data_eval_suite")
        if eval_dir.exists():
            gsm_items = json.loads((eval_dir / "arabic_gsm8k_test_200.json").read_text(encoding="utf-8"))
            armath_items = json.loads((eval_dir / "armath_test_200.json").read_text(encoding="utf-8"))
            exams_items = json.loads((eval_dir / "arabic_exams_test_all.json").read_text(encoding="utf-8"))

            # 1. Arabic-GSM8K (200)
            gsm_prompts = [
                f"{x['question']}\nوضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
                for x in gsm_items
            ]
            gsm_gens = _batched_generate(
                model,
                tok,
                gsm_prompts,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking,
            )
            gsm_rows = []
            for item, gen in zip(gsm_items, gsm_gens):
                vr, parsed = verify_think_exact(gen["text"], item["expected"])
                gsm_rows.append(
                    {
                        "id": item["id"],
                        "passed": vr.passed,
                        "extracted": vr.extracted,
                        "expected": item["expected"],
                        "completion_tokens": gen["completion_tokens"],
                        "truncated": gen["truncated"] or (parsed.has_open_think and not parsed.has_closed_think),
                        "cot_ar_ratio": float(parsed.think_lang["ar_ratio"]) if parsed.think_text else None,
                        "response": gen["text"],
                    }
                )
            gsm_ok = sum(1 for r in gsm_rows if r["passed"])

            # 2. ArMATH OOD (200)
            armath_prompts = [
                f"{x['question']}\nوضح خطوات الحل بالعربية بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
                for x in armath_items
            ]
            armath_gens = _batched_generate(
                model,
                tok,
                armath_prompts,
                batch_size=batch_size,
                max_new_tokens=min(max_new_tokens, 1536 if enable_thinking else 512),
                enable_thinking=enable_thinking,
            )
            armath_rows = []
            for item, gen in zip(armath_items, armath_gens):
                vr, parsed = verify_think_exact(gen["text"], item["expected"])
                armath_rows.append(
                    {
                        "id": item["id"],
                        "passed": vr.passed,
                        "extracted": vr.extracted,
                        "expected": item["expected"],
                        "completion_tokens": gen["completion_tokens"],
                        "truncated": gen["truncated"] or (parsed.has_open_think and not parsed.has_closed_think),
                        "cot_ar_ratio": float(parsed.think_lang["ar_ratio"]) if parsed.think_text else None,
                        "response": gen["text"],
                    }
                )
            armath_ok = sum(1 for r in armath_rows if r["passed"])

            # 3. OALL/Arabic_EXAMS OOD (537, single-pass logprob)
            exams_rows = _score_arabic_exams_logprob(model, tok, exams_items, batch_size=min(16, batch_size))
            exams_ok = sum(1 for r in exams_rows if r["passed"])

            all_ood_cots = [
                float(r["cot_ar_ratio"])
                for r in (audit_rows + gsm_rows + armath_rows)
                if r.get("cot_ar_ratio") is not None
            ]
            summary["ood_benchmarks"] = {
                "arabic_gsm8k_verified": {"passed": gsm_ok, "total": len(gsm_rows), "pct": _pct(gsm_ok, len(gsm_rows))},
                "armath_test": {"passed": armath_ok, "total": len(armath_rows), "pct": _pct(armath_ok, len(armath_rows))},
                "arabic_exams": {"passed": exams_ok, "total": len(exams_rows), "pct": _pct(exams_ok, len(exams_rows))},
                "combined_mean_cot_ar_pct": round(100.0 * statistics.mean(all_ood_cots), 2) if all_ood_cots else None,
            }
            ood_traces = {
                "arabic_gsm8k_verified": gsm_rows,
                "armath_test": armath_rows,
                "arabic_exams": exams_rows,
            }

    summary["total_wall_duration_s"] = round(time.perf_counter() - t0, 1)
    summary["timestamp_utc"] = datetime.now(UTC).isoformat()

    out_dir = Path(EVALS_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"traces_{tag}.json").write_text(
        json.dumps({"mizanbench": audit_rows, **ood_traces}, ensure_ascii=False),
        encoding="utf-8",
    )
    vol.commit()
    print(
        f"[ModalEval:{tag}] DONE {summary['overall']['passed']}/{summary['overall']['total']} "
        f"({summary['overall']['pct']:.2f}%) | cot_ar={summary['thought_audit']['mean_cot_ar_pct']} | "
        f"{summary['total_wall_duration_s']}s",
        flush=True,
    )
    return {"summary": summary, "traces": {"mizanbench": audit_rows, **ood_traces}}


@app.function(gpu="L40S", image=vllm_image, volumes={VOL_PATH: vol}, timeout=1800)
def eval_open_model_vllm_v1_1(
    *,
    tag: str,
    model_id: str,
    split: str = "v1.1",
    max_new_tokens: int = 768,
    enable_thinking: bool | None = None,
    include_ood_suites: bool = True,
    charter_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate hybrid Mamba/Transformer models (e.g., Falcon-H1) in exact bf16 greedy via vLLM."""
    _setup_sys_path()
    import gc

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    from mizanbench.eval.thought_audit import (
        ArabicSupportCheck,
        assert_arabic_support,
        load_split_episodes,
        summarize_audit_rows,
    )
    from mizanbench.training.rewards import verify_think_episode, verify_think_exact

    if charter_evidence and charter_evidence.get("supported"):
        arabic_check = ArabicSupportCheck(
            model_id=str(charter_evidence["model_id"]),
            supported=True,
            source=str(charter_evidence["source"]),
            evidence=str(charter_evidence["evidence"]),
            languages=tuple(charter_evidence.get("languages") or ()),
            gated=bool(charter_evidence.get("gated", False)),
        )
    else:
        arabic_check = assert_arabic_support(model_id)

    t0 = time.perf_counter()
    print(f"[ModalVLLM:{tag}] Loading {model_id} (split={split}, max_new_tokens={max_new_tokens})", flush=True)
    cfg = AutoConfig.from_pretrained(model_id)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    print(f"[ModalVLLM:{tag}] vLLM ready (model_type={model_type}) in {time.perf_counter()-t0:.1f}s", flush=True)

    def _run_vllm_batch(user_prompts: list[str], max_toks: int) -> list[dict[str, Any]]:
        formatted = [_apply_chat_prompt(tok, p, enable_thinking=enable_thinking) for p in user_prompts]
        sp = SamplingParams(temperature=0.0, max_tokens=max_toks)
        t_b = time.perf_counter()
        outs = llm.generate(formatted, sp)
        dur_ms = int((time.perf_counter() - t_b) * 1000)
        per_ms = max(1, dur_ms // max(1, len(formatted)))
        res_rows = []
        for out in outs:
            o0 = out.outputs[0]
            res_rows.append(
                {
                    "text": (o0.text or "").strip(),
                    "prompt_tokens": len(out.prompt_token_ids or []),
                    "completion_tokens": len(o0.token_ids or []),
                    "truncated": str(o0.finish_reason or "") == "length",
                    "latency_ms": per_ms,
                }
            )
        return res_rows

    episodes = load_split_episodes(split)  # type: ignore[arg-type]
    t_gen = time.perf_counter()
    gen_rows = _run_vllm_batch([ep.prompt for ep in episodes], max_new_tokens)

    audit_rows: list[dict[str, Any]] = []
    for ep, gen in zip(episodes, gen_rows):
        vr, parsed = verify_think_episode(ep, gen["text"])
        cot_text = parsed.think_text
        has_cot = bool(cot_text)
        truncated = bool(gen["truncated"]) or (parsed.has_open_think and not parsed.has_closed_think)
        audit_rows.append(
            {
                "id": ep.id,
                "domain": ep.domain,
                "seed": ep.seed,
                "verifier_type": ep.verifier_type,
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": ep.expected if ep.verifier_type == "exact" else "ifeval",
                "feedback": vr.feedback,
                "response": parsed.visible_answer,
                "raw_response": gen["text"],
                "reasoning_content": cot_text,
                "reasoning_len": len(cot_text),
                "cot_ar_ratio": float(parsed.think_lang["ar_ratio"]) if has_cot else None,
                "cot_en_ratio": float(parsed.think_lang["en_ratio"]) if has_cot else None,
                "cot_ar_chars": int(parsed.think_lang["ar_chars"]) if has_cot else 0,
                "cot_en_chars": int(parsed.think_lang["en_chars"]) if has_cot else 0,
                "cot_dominant_lang": str(parsed.think_lang["dominant_lang"]) if has_cot else "none",
                "has_closed_think": parsed.has_closed_think,
                "truncated": truncated,
                "guardrail_blocked": False,
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "latency_ms": gen["latency_ms"],
                "error": "",
            }
        )

    summary = summarize_audit_rows(
        tag=tag,
        model_id=model_id,
        provider=f"modal_l40s_vllm_bf16_{model_type}",
        split=split,  # type: ignore[arg-type]
        rows=audit_rows,
        arabic_check=arabic_check,
        duration_s=time.perf_counter() - t_gen,
        max_tokens=max_new_tokens,
    )
    summary["model_runtime"] = {
        "model_type": model_type,
        "engine": "vllm",
        "dtype": "bfloat16",
    }

    ood_traces: dict[str, Any] = {}
    if include_ood_suites:
        eval_dir = Path("/app/data_eval_suite")
        if eval_dir.exists():
            gsm_items = json.loads((eval_dir / "arabic_gsm8k_test_200.json").read_text(encoding="utf-8"))
            armath_items = json.loads((eval_dir / "armath_test_200.json").read_text(encoding="utf-8"))
            exams_items = json.loads((eval_dir / "arabic_exams_test_all.json").read_text(encoding="utf-8"))

            gsm_prompts = [
                f"{x['question']}\nوضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
                for x in gsm_items
            ]
            gsm_gens = _run_vllm_batch(gsm_prompts, max_new_tokens)
            gsm_rows = []
            for item, gen in zip(gsm_items, gsm_gens):
                vr, parsed = verify_think_exact(gen["text"], item["expected"])
                gsm_rows.append(
                    {
                        "id": item["id"],
                        "passed": vr.passed,
                        "extracted": vr.extracted,
                        "expected": item["expected"],
                        "completion_tokens": gen["completion_tokens"],
                        "truncated": gen["truncated"] or (parsed.has_open_think and not parsed.has_closed_think),
                        "cot_ar_ratio": float(parsed.think_lang["ar_ratio"]) if parsed.think_text else None,
                        "response": gen["text"],
                    }
                )
            gsm_ok = sum(1 for r in gsm_rows if r["passed"])

            armath_prompts = [
                f"{x['question']}\nوضح خطوات الحل بالعربية بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
                for x in armath_items
            ]
            armath_gens = _run_vllm_batch(armath_prompts, min(max_new_tokens, 1536 if enable_thinking else 512))
            armath_rows = []
            for item, gen in zip(armath_items, armath_gens):
                vr, parsed = verify_think_exact(gen["text"], item["expected"])
                armath_rows.append(
                    {
                        "id": item["id"],
                        "passed": vr.passed,
                        "extracted": vr.extracted,
                        "expected": item["expected"],
                        "completion_tokens": gen["completion_tokens"],
                        "truncated": gen["truncated"] or (parsed.has_open_think and not parsed.has_closed_think),
                        "cot_ar_ratio": float(parsed.think_lang["ar_ratio"]) if parsed.think_text else None,
                        "response": gen["text"],
                    }
                )
            armath_ok = sum(1 for r in armath_rows if r["passed"])

            # Release vLLM GPU memory and score OALL/Arabic_EXAMS via exact single-pass next-token logprob (batch_size=1)
            del llm
            gc.collect()
            torch.cuda.empty_cache()

            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            hf_attn = "eager" if ("gemma2" in model_type or "falcon_h1" in model_type) else "sdpa"
            exams_bs = 1 if "falcon_h1" in model_type else 8
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                attn_implementation=hf_attn,
            ).to("cuda")
            hf_model.eval()
            exams_rows = _score_arabic_exams_logprob(hf_model, tok, exams_items, batch_size=exams_bs)
            exams_ok = sum(1 for r in exams_rows if r["passed"])

            all_ood_cots = [
                float(r["cot_ar_ratio"])
                for r in (audit_rows + gsm_rows + armath_rows)
                if r.get("cot_ar_ratio") is not None
            ]
            summary["ood_benchmarks"] = {
                "arabic_gsm8k_verified": {"passed": gsm_ok, "total": len(gsm_rows), "pct": _pct(gsm_ok, len(gsm_rows))},
                "armath_test": {"passed": armath_ok, "total": len(armath_rows), "pct": _pct(armath_ok, len(armath_rows))},
                "arabic_exams": {"passed": exams_ok, "total": len(exams_rows), "pct": _pct(exams_ok, len(exams_rows))},
                "combined_mean_cot_ar_pct": round(100.0 * statistics.mean(all_ood_cots), 2) if all_ood_cots else None,
            }
            ood_traces = {
                "arabic_gsm8k_verified": gsm_rows,
                "armath_test": armath_rows,
                "arabic_exams": exams_rows,
            }

    summary["total_wall_duration_s"] = round(time.perf_counter() - t0, 1)
    summary["timestamp_utc"] = datetime.now(UTC).isoformat()

    out_dir = Path(EVALS_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"traces_{tag}.json").write_text(
        json.dumps({"mizanbench": audit_rows, **ood_traces}, ensure_ascii=False),
        encoding="utf-8",
    )
    vol.commit()
    print(
        f"[ModalVLLM:{tag}] DONE {summary['overall']['passed']}/{summary['overall']['total']} "
        f"({summary['overall']['pct']:.2f}%) | ood={summary.get('ood_benchmarks')} | "
        f"{summary['total_wall_duration_s']}s",
        flush=True,
    )
    return {"summary": summary, "traces": {"mizanbench": audit_rows, **ood_traces}}


def _save_local(out_dir: Path, tag: str, result: dict[str, Any]) -> None:
    from mizanbench.eval.thought_audit import format_audit_summary_markdown

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{tag}.json").write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / f"traces_{tag}.json").write_text(
        json.dumps(result["traces"], ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / f"report_{tag}.md").write_text(format_audit_summary_markdown(result["summary"]), encoding="utf-8")


@app.local_entrypoint()
def main(
    mode: str = "gcc_new_baselines",
    model_id: str = "",
    tag: str = "",
    split: str = "v1.1",
    batch_size: int = 16,
    max_new_tokens: int = 768,
    include_ood: bool = False,
    enable_thinking: bool = False,
):
    """Run modes: 'gcc_new_baselines' | 'v1_1_new_models' | 'single'."""
    from mizanbench.eval.thought_audit import assert_arabic_support

    out_dir = LOCAL_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "gcc_new_baselines":
        # Verify ALL 5 models locally BEFORE launching any GPU container; skip already-completed local outputs
        pending = [
            (t, mid, bs, mtok)
            for t, mid, bs, mtok in V1_0_OPEN_BASELINES
            if not (out_dir / f"summary_{t}.json").exists()
        ]
        if not pending:
            print("[ModalEval] All 5 gcc_new baselines already cached locally.", flush=True)
            return
        checks = {mid: assert_arabic_support(mid).to_dict() for _, mid, _, _ in pending}
        futs = [
            (
                t,
                eval_open_model_v1_1.spawn(
                    tag=t,
                    model_id=mid,
                    split="gcc_new",
                    batch_size=bs,
                    max_new_tokens=mtok,
                    enable_thinking=None,
                    include_ood_suites=False,
                    charter_evidence=checks[mid],
                ),
            )
            for t, mid, bs, mtok in pending
        ]
        for t, fut in futs:
            res = fut.get()
            _save_local(out_dir, t, res)

    elif mode == "v1_1_new_models":
        checks = {mid: assert_arabic_support(mid).to_dict() for _, mid, _, _, _ in V1_1_NEW_MODELS}
        futs = [
            (
                t,
                eval_open_model_v1_1.spawn(
                    tag=t,
                    model_id=mid,
                    split="v1.1",
                    batch_size=bs,
                    max_new_tokens=mtok,
                    enable_thinking=True if is_think else None,
                    include_ood_suites=include_ood,
                    charter_evidence=checks[mid],
                ),
            )
            for t, mid, bs, mtok, is_think in V1_1_NEW_MODELS
        ]
        for t, fut in futs:
            res = fut.get()
            _save_local(out_dir, t, res)

    elif mode == "single":
        if not model_id:
            raise ValueError("--model-id is required for mode='single'")
        chk = assert_arabic_support(model_id).to_dict()
        run_tag = tag or model_id.replace("/", "_").lower()
        res = eval_open_model_v1_1.remote(
            tag=run_tag,
            model_id=model_id,
            split=split,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            enable_thinking=True if enable_thinking else None,
            include_ood_suites=include_ood,
            charter_evidence=chk,
        )
        _save_local(out_dir, run_tag, res)
    elif mode == "single_vllm":
        if not model_id:
            raise ValueError("--model-id is required for mode='single_vllm'")
        chk = assert_arabic_support(model_id).to_dict()
        run_tag = tag or model_id.replace("/", "_").lower()
        res = eval_open_model_vllm_v1_1.remote(
            tag=run_tag,
            model_id=model_id,
            split=split,
            max_new_tokens=max_new_tokens,
            enable_thinking=True if enable_thinking else None,
            include_ood_suites=include_ood,
            charter_evidence=chk,
        )
        _save_local(out_dir, run_tag, res)
    else:
        raise ValueError(f"Unknown mode: {mode!r}. Expected 'gcc_new_baselines', 'v1_1_new_models', 'single', or 'single_vllm'.")
