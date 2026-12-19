"""Modal L40S bf16 controlled 3-arm ablation pipeline for Track 1 ("Thinking in Arabic").

Evaluates the causal effect of internal `<think>` reasoning language on `humain-ai/ALLaM-7B-Instruct-preview`:
  - Arm 1 (`arm1_base`): Base `ALLaM-7B-Instruct-preview`
  - Arm 2 (`arm2_think_en_*`): English-Pivot `<think>` cold-start SFT + Online GRPO (`en_ratio >= 0.90`)
  - Arm 3 (`arm3_think_ar_*` / `ALLaM-7B-Think-AR`): Native-Arabic `<think>` cold-start SFT + Online GRPO
    with joint exact verifier + Arabic `<think>` purity reward (`ar_ratio >= 0.90`).

Every merged checkpoint exports a verified `PreTrainedTokenizerFast` config for Hugging Face & OALL.

Usage (always specify your Modal profile via `--profile` or `MODAL_PROFILE`):
    MIZANBENCH_THINK_DATA_DIR=/path/to/think_data \\
    MIZANBENCH_EVAL_DATA_DIR=/path/to/data_eval_suite \\
    MODAL_PROFILE=<profile> modal run mizanbench/training/modal_think_ablation.py --mode <mode>
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mizanbench-think-ar-ablation"
BASE_MODEL_ID = "humain-ai/ALLaM-7B-Instruct-preview"
VOL_PATH = "/vol"
RUNS_ROOT = f"{VOL_PATH}/think_ablation/runs"
EVALS_ROOT = f"{VOL_PATH}/think_ablation/evals"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
THINK_DATA_DIR = Path(os.environ.get("MIZANBENCH_THINK_DATA_DIR", str(REPO_ROOT / "data_think_ablation")))
EVAL_DATA_DIR = Path(os.environ.get("MIZANBENCH_EVAL_DATA_DIR", str(REPO_ROOT / "data_eval_suite")))
LOCAL_RESULTS_DIR = Path(os.environ.get("MIZANBENCH_THINK_RESULTS_DIR", str(REPO_ROOT / "results_think_ablation")))


def _build_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.5.1",
            "transformers==4.47.1",
            "peft==0.14.0",
            "accelerate==1.2.1",
            "datasets==3.2.0",
            "z3-solver==4.13.4.0",
            "sentencepiece",
            "protobuf",
            "huggingface_hub>=0.26.0",
        )
        .env({"HF_HOME": f"{VOL_PATH}/hf_cache", "PYTHONPATH": "/app", "TOKENIZERS_PARALLELISM": "false"})
    )
    if (REPO_ROOT / "mizanbench").exists():
        img = img.add_local_dir(str(REPO_ROOT / "mizanbench"), remote_path="/app/mizanbench")
    if THINK_DATA_DIR.exists():
        img = img.add_local_dir(str(THINK_DATA_DIR), remote_path="/app/data_think_ablation")
    if EVAL_DATA_DIR.exists():
        img = img.add_local_dir(str(EVAL_DATA_DIR), remote_path="/app/data_eval_suite")
    return img


image = _build_image()
app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name("arab-rlvr-vol", create_if_missing=True)


def _setup_sys_path() -> None:
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")


def _resolve_eos_token_ids(model: Any, tok: Any) -> list[int]:
    eos_ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for cand in (gen_eos, tok.eos_token_id):
        if isinstance(cand, int) and cand >= 0:
            eos_ids.append(cand)
        elif isinstance(cand, (list, tuple)):
            eos_ids.extend(int(x) for x in cand if isinstance(x, int) and x >= 0)
    for special in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(special)
        if isinstance(sid, int) and sid >= 0 and sid != tok.unk_token_id:
            eos_ids.append(sid)
    return sorted(set(eos_ids)) or ([int(tok.eos_token_id)] if tok.eos_token_id is not None else [])


def _load_model_and_tok(model_path: str, adapter_path: str | None = None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tok


def _count_tokens(tok: Any, text: str) -> int:
    if not text:
        return 0
    return len(tok.encode(text, add_special_tokens=False))


def _batched_generate_with_stats(
    model: Any,
    tok: Any,
    user_prompts: list[str],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 640,
) -> list[dict[str, Any]]:
    """Deterministic greedy generation returning decoded text, exact token counts, and truncation flags."""
    import torch

    tok.padding_side = "left"
    eos_ids = _resolve_eos_token_ids(model, tok)
    eos_set = set(eos_ids)
    eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tok.eos_token_id)

    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in user_prompts
    ]
    rows: list[dict[str, Any]] = []
    for i in range(0, len(formatted), batch_size):
        batch_txt = formatted[i : i + batch_size]
        enc = tok(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        enc.pop("token_type_ids", None)
        enc = enc.to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_arg,
            )
        for row in gen:
            comp_ids = row[in_len:].tolist()
            # Measure exact generated length up to first EOS (inclusive)
            hit_eos = False
            n_toks = len(comp_ids)
            for idx, tid in enumerate(comp_ids):
                if tid in eos_set:
                    n_toks = idx + 1
                    hit_eos = True
                    break
            truncated = (not hit_eos) and (len(comp_ids) >= max_new_tokens)
            text = tok.decode(comp_ids[:n_toks], skip_special_tokens=True).strip()
            rows.append(
                {
                    "text": text,
                    "completion_tokens": n_toks,
                    "truncated": truncated,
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
        p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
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


def _pct(ok: int, n: int) -> float:
    return round(100.0 * ok / n, 2) if n else 0.0


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=1500)
def eval_think_suite(
    tag: str,
    model_path: str = BASE_MODEL_ID,
    adapter_path: str | None = None,
    gen_batch_size: int = 32,
    max_new_tokens_long: int = 640,
    max_new_tokens_armath: int = 448,
    include_gcc_new: bool = False,
) -> dict[str, Any]:
    """Evaluate any arm across all 1,097 zero-leakage items (+ optional 60 UAE/Qatar items)."""
    _setup_sys_path()
    from mizanbench.gym import DOMAINS, Episode, generate_gcc_new_split
    from mizanbench.training.rewards import verify_think_episode, verify_think_exact

    t0 = time.perf_counter()
    vol.reload()
    print(f"[ThinkEval:{tag}] Loading model={model_path} adapter={adapter_path}", flush=True)
    model, tok = _load_model_and_tok(model_path, adapter_path)

    eval_dir = Path("/app/data_eval_suite")
    exams_items = json.loads((eval_dir / "arabic_exams_test_all.json").read_text(encoding="utf-8"))
    rlvr_items = json.loads((eval_dir / "arab_rlvr_test_160.json").read_text(encoding="utf-8"))
    gsm_items = json.loads((eval_dir / "arabic_gsm8k_test_200.json").read_text(encoding="utf-8"))
    armath_items = json.loads((eval_dir / "armath_test_200.json").read_text(encoding="utf-8"))

    # 1. OALL/Arabic_EXAMS (537 official test rows, exact single-pass logprob)
    t1 = time.perf_counter()
    exams_rows = _score_arabic_exams_logprob(model, tok, exams_items, batch_size=min(16, gen_batch_size))
    exams_ok = sum(1 for r in exams_rows if r["passed"])
    exams_dur = round(time.perf_counter() - t1, 1)
    print(f"[ThinkEval:{tag}] 1/4 Arabic_EXAMS: {exams_ok}/{len(exams_rows)} ({_pct(exams_ok, len(exams_rows))}%) in {exams_dur}s", flush=True)

    # 2. MizanBench-Test (160 unseen procedural items across 8 domains)
    t_gen_start = time.perf_counter()
    t2 = time.perf_counter()
    rlvr_outs = _batched_generate_with_stats(
        model,
        tok,
        [x["prompt"] for x in rlvr_items],
        batch_size=gen_batch_size,
        max_new_tokens=max_new_tokens_long,
    )
    rlvr_rows = []
    present_domains = {str(x["domain"]) for x in rlvr_items}
    by_dom: dict[str, list[bool]] = {d: [] for d in DOMAINS if d in present_domains}
    for item, gen in zip(rlvr_items, rlvr_outs):
        ep = Episode(**item)
        vr, parsed = verify_think_episode(ep, gen["text"])
        by_dom.setdefault(ep.domain, []).append(vr.passed)
        rlvr_rows.append(
            {
                "id": ep.id,
                "domain": ep.domain,
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": ep.expected if ep.verifier_type == "exact" else "ifeval",
                "completion_tokens": gen["completion_tokens"],
                "think_tokens": _count_tokens(tok, parsed.think_text),
                "visible_tokens": _count_tokens(tok, parsed.visible_answer),
                "truncated": gen["truncated"],
                "has_closed_think": parsed.has_closed_think,
                "think_ar_ratio": float(parsed.think_lang["ar_ratio"]),
                "think_en_ratio": float(parsed.think_lang["en_ratio"]),
                "response": gen["text"],
            }
        )
    rlvr_ok = sum(1 for r in rlvr_rows if r["passed"])
    print(f"[ThinkEval:{tag}] 2/4 MizanBench-Test: {rlvr_ok}/{len(rlvr_rows)} ({_pct(rlvr_ok, len(rlvr_rows))}%) in {time.perf_counter()-t2:.1f}s", flush=True)

    # 3. IFM/Arabic-gsm8k_verified (200 main_test)
    t3 = time.perf_counter()
    gsm_prompts = [
        f"{x['question']}\nوضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
        for x in gsm_items
    ]
    gsm_outs = _batched_generate_with_stats(
        model,
        tok,
        gsm_prompts,
        batch_size=gen_batch_size,
        max_new_tokens=max_new_tokens_long,
    )
    gsm_rows = []
    for item, gen in zip(gsm_items, gsm_outs):
        vr, parsed = verify_think_exact(gen["text"], item["expected"])
        gsm_rows.append(
            {
                "id": item["id"],
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": item["expected"],
                "completion_tokens": gen["completion_tokens"],
                "think_tokens": _count_tokens(tok, parsed.think_text),
                "visible_tokens": _count_tokens(tok, parsed.visible_answer),
                "truncated": gen["truncated"],
                "has_closed_think": parsed.has_closed_think,
                "think_ar_ratio": float(parsed.think_lang["ar_ratio"]),
                "think_en_ratio": float(parsed.think_lang["en_ratio"]),
                "response": gen["text"],
            }
        )
    gsm_ok = sum(1 for r in gsm_rows if r["passed"])
    print(f"[ThinkEval:{tag}] 3/4 Arabic-GSM8K: {gsm_ok}/{len(gsm_rows)} ({_pct(gsm_ok, len(gsm_rows))}%) in {time.perf_counter()-t3:.1f}s", flush=True)

    # 4. khalidalt/arMath (200 test, 100% OOD)
    t4 = time.perf_counter()
    armath_prompts = [
        f"{x['question']}\nوضح خطوات الحل بالعربية بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
        for x in armath_items
    ]
    armath_outs = _batched_generate_with_stats(
        model,
        tok,
        armath_prompts,
        batch_size=gen_batch_size,
        max_new_tokens=max_new_tokens_armath,
    )
    armath_rows = []
    for item, gen in zip(armath_items, armath_outs):
        vr, parsed = verify_think_exact(gen["text"], item["expected"])
        armath_rows.append(
            {
                "id": item["id"],
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": item["expected"],
                "completion_tokens": gen["completion_tokens"],
                "think_tokens": _count_tokens(tok, parsed.think_text),
                "visible_tokens": _count_tokens(tok, parsed.visible_answer),
                "truncated": gen["truncated"],
                "has_closed_think": parsed.has_closed_think,
                "think_ar_ratio": float(parsed.think_lang["ar_ratio"]),
                "think_en_ratio": float(parsed.think_lang["en_ratio"]),
                "response": gen["text"],
            }
        )
    armath_ok = sum(1 for r in armath_rows if r["passed"])
    print(f"[ThinkEval:{tag}] 4/4 ArMATH: {armath_ok}/{len(armath_rows)} ({_pct(armath_ok, len(armath_rows))}%) in {time.perf_counter()-t4:.1f}s", flush=True)

    gcc_new_rows: list[dict[str, Any]] = []
    gcc_by_dom: dict[str, list[bool]] = {}
    if include_gcc_new:
        t5 = time.perf_counter()
        gcc_eps = generate_gcc_new_split()
        gcc_outs = _batched_generate_with_stats(
            model,
            tok,
            [ep.prompt for ep in gcc_eps],
            batch_size=gen_batch_size,
            max_new_tokens=max_new_tokens_long,
        )
        for ep, gen in zip(gcc_eps, gcc_outs):
            vr, parsed = verify_think_episode(ep, gen["text"])
            gcc_by_dom.setdefault(ep.domain, []).append(vr.passed)
            gcc_new_rows.append(
                {
                    "id": ep.id,
                    "domain": ep.domain,
                    "passed": vr.passed,
                    "extracted": vr.extracted,
                    "expected": ep.expected,
                    "completion_tokens": gen["completion_tokens"],
                    "think_tokens": _count_tokens(tok, parsed.think_text),
                    "visible_tokens": _count_tokens(tok, parsed.visible_answer),
                    "truncated": gen["truncated"],
                    "has_closed_think": parsed.has_closed_think,
                    "think_ar_ratio": float(parsed.think_lang["ar_ratio"]),
                    "think_en_ratio": float(parsed.think_lang["en_ratio"]),
                    "response": gen["text"],
                }
            )
        gcc_ok = sum(1 for r in gcc_new_rows if r["passed"])
        print(f"[ThinkEval:{tag}] 5/5 GCC-New (UAE+Qatar): {gcc_ok}/{len(gcc_new_rows)} ({_pct(gcc_ok, len(gcc_new_rows))}%) in {time.perf_counter()-t5:.1f}s", flush=True)

    gen_duration_s = round(time.perf_counter() - t_gen_start, 1)
    duration_s = round(time.perf_counter() - t0, 1)

    exams_by_subj: dict[str, list[bool]] = {}
    for r in exams_rows:
        exams_by_subj.setdefault(r["subject"], []).append(r["passed"])

    summary = {
        "tag": tag,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_path": model_path,
        "adapter_path": adapter_path,
        "decoding": {
            "do_sample": False,
            "dtype": "bfloat16",
            "max_new_tokens_long": max_new_tokens_long,
            "max_new_tokens_armath": max_new_tokens_armath,
            "gen_batch_size": gen_batch_size,
        },
        "duration_s": duration_s,
        "gen_duration_s": gen_duration_s,
        "exams_duration_s": exams_dur,
        "benchmarks": {
            "arab_rlvr_test": {
                "passed": rlvr_ok,
                "total": len(rlvr_rows),
                "pct": _pct(rlvr_ok, len(rlvr_rows)),
                "by_domain": {
                    d: {"passed": sum(v), "total": len(v), "pct": _pct(sum(v), len(v))}
                    for d, v in by_dom.items()
                },
            },
            "arabic_gsm8k_verified": {
                "passed": gsm_ok,
                "total": len(gsm_rows),
                "pct": _pct(gsm_ok, len(gsm_rows)),
            },
            "armath_test": {
                "passed": armath_ok,
                "total": len(armath_rows),
                "pct": _pct(armath_ok, len(armath_rows)),
            },
            "arabic_exams": {
                "passed": exams_ok,
                "total": len(exams_rows),
                "pct": _pct(exams_ok, len(exams_rows)),
                "by_subject": {
                    s: {"passed": sum(v), "total": len(v), "pct": _pct(sum(v), len(v))}
                    for s, v in sorted(exams_by_subj.items())
                },
            },
        },
    }

    if gcc_new_rows:
        gcc_ok = sum(1 for r in gcc_new_rows if r["passed"])
        summary["gcc_new"] = {
            "passed": gcc_ok,
            "total": len(gcc_new_rows),
            "pct": _pct(gcc_ok, len(gcc_new_rows)),
            "by_domain": {
                d: {"passed": sum(v), "total": len(v), "pct": _pct(sum(v), len(v))}
                for d, v in gcc_by_dom.items()
            },
        }

    traces = {
        "arab_rlvr_test": rlvr_rows,
        "arabic_gsm8k_verified": gsm_rows,
        "armath_test": armath_rows,
        "arabic_exams": exams_rows,
    }
    if gcc_new_rows:
        traces["gcc_new"] = gcc_new_rows

    out_dir = Path(EVALS_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"traces_{tag}.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"[ThinkEval:{tag}] DONE in {duration_s}s", flush=True)
    return {"summary": summary, "traces": traces}


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=2400)
def train_think_sft(
    *,
    run_name: str,
    train_file: str,
    valid_file: str,
    epochs: int = 2,
    lr: float = 8.0e-5,
    lora_r: int = 32,
    max_len: int = 1408,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 1: Assistant-only masked bf16 LoRA cold-start SFT for Arm 2 (Think-EN) or Arm 3 (Think-AR)."""
    _setup_sys_path()
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    from mizanbench.training.tokenizer_export import save_fast_oall_tokenizer

    t0 = time.perf_counter()
    vol.reload()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def _load_masked(jsonl_path: Path) -> list[dict[str, list[int]]]:
        items = []
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            msgs = json.loads(ln)["messages"]
            prompt_str = tok.apply_chat_template([msgs[0]], tokenize=False, add_generation_prompt=True)
            full_str = tok.apply_chat_template(msgs, tokenize=False)
            p_ids = tok.encode(prompt_str, add_special_tokens=False)
            f_ids = tok.encode(full_str, add_special_tokens=False)
            if len(f_ids) <= len(p_ids):
                continue
            if len(f_ids) > max_len:
                f_ids = f_ids[:max_len]
            mask_len = min(len(p_ids), len(f_ids))
            labels = [-100] * mask_len + f_ids[mask_len:]
            if all(x == -100 for x in labels):
                continue
            items.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels})
        return items

    data_dir = Path("/app/data_think_ablation")
    train_items = _load_masked(data_dir / train_file)
    valid_items = _load_masked(data_dir / valid_file)
    print(f"[ThinkSFT:{run_name}] train={len(train_items)}, valid={len(valid_items)}, lr={lr}, ep={epochs}", flush=True)

    class ListDS(Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return self.data[idx]

    def collate_fn(batch):
        max_l = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        pad_id = tok.pad_token_id
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    run_dir = Path(RUNS_ROOT) / run_name
    adapter_dir = Path(RUNS_ROOT) / f"{run_name}_adapter"
    merged_dir = Path(RUNS_ROOT) / f"{run_name}_merged"
    run_dir.mkdir(parents=True, exist_ok=True)

    targs = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=lr,
        warmup_ratio=0.06,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=seed,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ListDS(train_items),
        eval_dataset=ListDS(valid_items),
        data_collator=collate_fn,
    )
    train_res = trainer.train()
    eval_res = trainer.evaluate()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    save_fast_oall_tokenizer(tok, adapter_dir, reference_model_id=BASE_MODEL_ID, verify=True)

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok_report = save_fast_oall_tokenizer(tok, merged_dir, reference_model_id=BASE_MODEL_ID, verify=True)

    duration_s = round(time.perf_counter() - t0, 1)
    out = {
        "stage": run_name,
        "train_file": train_file,
        "train_examples": len(train_items),
        "valid_examples": len(valid_items),
        "duration_s": duration_s,
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(eval_res["eval_loss"]), 4),
        "adapter_path": str(adapter_dir),
        "merged_path": str(merged_dir),
        "tokenizer_export": tok_report,
    }
    (Path(RUNS_ROOT) / f"{run_name}_meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[ThinkSFT:{run_name}] DONE in {duration_s}s: loss={out['train_loss']} eval={out['eval_loss']}", flush=True)
    return out


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=3000)
def train_think_grpo(
    *,
    run_name: str,
    base_merged_path: str,
    target_think_lang: str,
    grpo_prompts_file: str = "grpo_prompts_mixed.json",
    num_steps: int = 50,
    prompts_per_step: int = 4,
    group_size: int = 4,
    ppo_epochs: int = 2,
    lr: float = 2.0e-5,
    beta_kl: float = 0.04,
    clip_eps: float = 0.2,
    max_new_tokens: int = 512,
    purity_threshold: float = 0.90,
    seed: int = 1337,
) -> dict[str, Any]:
    """Stage 2: Online Clipped-Surrogate GRPO + K3 KL with joint exact verifier & `<think>` purity reward."""
    _setup_sys_path()
    import random

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mizanbench.gym import Episode
    from mizanbench.training.rewards import compute_think_reward
    from mizanbench.training.tokenizer_export import save_fast_oall_tokenizer

    assert target_think_lang in ("ar", "en"), f"Invalid target_think_lang: {target_think_lang}"

    t0 = time.perf_counter()
    vol.reload()
    torch.manual_seed(seed)
    grpo_adapter_dir = Path(RUNS_ROOT) / f"{run_name}_adapter"
    grpo_final_merged_dir = Path(RUNS_ROOT) / f"{run_name}_merged"

    tok = AutoTokenizer.from_pretrained(base_merged_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_merged_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    eos_ids = _resolve_eos_token_ids(model, tok)
    eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tok.eos_token_id)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    raw_eps = json.loads((Path("/app/data_think_ablation") / grpo_prompts_file).read_text(encoding="utf-8"))
    episodes = [Episode(**x) for x in raw_eps]
    rng = random.Random(seed)
    rng.shuffle(episodes)

    def _per_token_logps(mdl: Any, full_ids: torch.Tensor, attn_mask: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = mdl(input_ids=full_ids, attention_mask=attn_mask).logits
        comp_logits = logits[:, prompt_len - 1 : -1, :]
        comp_targets = full_ids[:, prompt_len:]
        lp = F.log_softmax(comp_logits.float(), dim=-1)
        return torch.gather(lp, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)

    metrics_log: list[dict[str, Any]] = []
    ep_cursor = 0

    for step in range(1, num_steps + 1):
        batch_eps = []
        for _ in range(prompts_per_step):
            batch_eps.append(episodes[ep_cursor % len(episodes)])
            ep_cursor += 1

        expanded_prompts = []
        for ep in batch_eps:
            p_str = tok.apply_chat_template([{"role": "user", "content": ep.prompt}], tokenize=False, add_generation_prompt=True)
            expanded_prompts.extend([p_str] * group_size)

        tok.padding_side = "left"
        enc = tok(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        enc.pop("token_type_ids", None)
        enc = enc.to("cuda")
        prompt_len = int(enc["input_ids"].shape[1])

        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_arg,
            ).clone()

        comp_ids = gen_ids[:, prompt_len:]
        is_eos = comp_ids == tok.eos_token_id
        for eid in eos_ids:
            if eid != tok.eos_token_id:
                is_eos = is_eos | (comp_ids == eid)
        eos_cumsum = torch.cumsum(is_eos.int(), dim=1)
        comp_mask = ((eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))).float()
        full_attn = torch.cat([enc["attention_mask"], comp_mask.long()], dim=1)

        completions = [tok.decode(comp_ids[i], skip_special_tokens=True).strip() for i in range(gen_ids.shape[0])]

        breakdowns = [
            compute_think_reward(
                batch_eps[idx // group_size],
                comp,
                target_think_lang=target_think_lang,  # type: ignore[arg-type]
                purity_threshold=purity_threshold,
            )
            for idx, comp in enumerate(completions)
        ]
        rewards = [b.total for b in breakdowns]

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device="cuda").view(prompts_per_step, group_size)
        g_mean = r_tensor.mean(dim=1, keepdim=True)
        g_std = r_tensor.std(dim=1, keepdim=True)
        active_groups = int((g_std.squeeze(-1) > 1e-5).sum().item())
        adv = ((r_tensor - g_mean) / (g_std + 1e-6)).view(-1)
        flat_mask = (g_std > 1e-5).expand_as(r_tensor).reshape(-1).float()
        adv = adv * flat_mask

        step_kl = 0.0
        step_loss = 0.0
        if active_groups > 0:
            with torch.no_grad():
                logp_old = _per_token_logps(model, gen_ids, full_attn, prompt_len).detach().clone()
                with model.disable_adapter():
                    logp_ref = _per_token_logps(model, gen_ids, full_attn, prompt_len).detach().clone()

            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False

            mb = 4
            total_active = max(1, int(gen_ids.shape[0]))
            acc_loss = 0.0
            acc_kl = 0.0
            for _ep in range(ppo_epochs):
                optimizer.zero_grad()
                ep_loss = 0.0
                ep_kl = 0.0
                for start in range(0, gen_ids.shape[0], mb):
                    end = min(start + mb, gen_ids.shape[0])
                    mb_adv = adv[start:end]
                    if torch.all(mb_adv == 0):
                        continue
                    mb_mask = comp_mask[start:end]
                    lp_new = _per_token_logps(model, gen_ids[start:end], full_attn[start:end], prompt_len)
                    lp_old_mb = logp_old[start:end]
                    lp_ref_mb = logp_ref[start:end]

                    ratio = torch.exp(torch.clamp(lp_new - lp_old_mb, -5.0, 5.0))
                    surr1 = ratio * mb_adv.unsqueeze(1)
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv.unsqueeze(1)
                    pg_loss = -torch.minimum(surr1, surr2)

                    # Unbiased K3 KL penalty
                    log_r = torch.clamp(lp_ref_mb - lp_new, -10.0, 10.0)
                    kl_tok = torch.exp(log_r) - log_r - 1.0

                    tok_loss = (pg_loss + beta_kl * kl_tok) * mb_mask
                    denom = mb_mask.sum(dim=1).clamp_min(1.0)
                    seq_loss = (tok_loss.sum(dim=1) / denom).sum() / total_active
                    seq_loss.backward()

                    ep_loss += float(seq_loss.item())
                    ep_kl += float(((kl_tok * mb_mask).sum() / mb_mask.sum().clamp_min(1.0)).item()) * ((end - start) / total_active)

                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                acc_loss = ep_loss
                acc_kl = ep_kl
            step_loss = round(acc_loss, 5)
            step_kl = round(acc_kl, 5)

        rec = {
            "step": step,
            "verifier_pass_rate": round(sum(1 for b in breakdowns if b.passed) / len(breakdowns), 3),
            "purity_rate": round(sum(1 for b in breakdowns if b.purity_met) / len(breakdowns), 3),
            "closed_think_rate": round(sum(1 for b in breakdowns if b.has_closed_think) / len(breakdowns), 3),
            "mean_think_ar_ratio": round(sum(b.think_ar_ratio for b in breakdowns) / len(breakdowns), 3),
            "mean_think_en_ratio": round(sum(b.think_en_ratio for b in breakdowns) / len(breakdowns), 3),
            "mean_reward": round(sum(rewards) / len(rewards), 3),
            "active_groups": active_groups,
            "kl": step_kl,
            "loss": step_loss,
            "avg_comp_toks": round(float(comp_mask.sum(dim=1).mean().item()), 1),
        }
        metrics_log.append(rec)
        if step == 1 or step % 5 == 0 or step == num_steps:
            print(
                f"[ThinkGRPO:{run_name}] step {step:02d}/{num_steps:02d} | pass={rec['verifier_pass_rate']:.2f} "
                f"purity={rec['purity_rate']:.2f} ar={rec['mean_think_ar_ratio']:.2f} "
                f"rew={rec['mean_reward']:.3f} active={active_groups}/{prompts_per_step} "
                f"kl={step_kl:.4f} toks={rec['avg_comp_toks']}",
                flush=True,
            )
        if step % 15 == 0 and step < num_steps:
            grpo_adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(grpo_adapter_dir))
            vol.commit()

    grpo_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(grpo_adapter_dir))
    save_fast_oall_tokenizer(tok, grpo_adapter_dir, reference_model_id=BASE_MODEL_ID, verify=True)

    final_merged = model.merge_and_unload()
    final_merged.config.use_cache = True
    grpo_final_merged_dir.mkdir(parents=True, exist_ok=True)
    final_merged.save_pretrained(str(grpo_final_merged_dir), safe_serialization=True)
    tok_report = save_fast_oall_tokenizer(tok, grpo_final_merged_dir, reference_model_id=BASE_MODEL_ID, verify=True)

    metrics_path = Path(RUNS_ROOT) / f"{run_name}_metrics.jsonl"
    metrics_path.write_text("\n".join(json.dumps(m) for m in metrics_log) + "\n", encoding="utf-8")

    duration_s = round(time.perf_counter() - t0, 1)
    first10 = metrics_log[:10]
    last10 = metrics_log[-10:]
    summary = {
        "stage": run_name,
        "target_think_lang": target_think_lang,
        "base_merged_path": base_merged_path,
        "duration_s": duration_s,
        "num_steps": num_steps,
        "total_rollouts": num_steps * prompts_per_step * group_size,
        "early10_pass_rate": round(sum(x["verifier_pass_rate"] for x in first10) / len(first10), 3),
        "late10_pass_rate": round(sum(x["verifier_pass_rate"] for x in last10) / len(last10), 3),
        "early10_purity_rate": round(sum(x["purity_rate"] for x in first10) / len(first10), 3),
        "late10_purity_rate": round(sum(x["purity_rate"] for x in last10) / len(last10), 3),
        "avg_kl": round(sum(x["kl"] for x in metrics_log) / len(metrics_log), 5),
        "adapter_path": str(grpo_adapter_dir),
        "final_merged_path": str(grpo_final_merged_dir),
        "tokenizer_export": tok_report,
    }
    (Path(RUNS_ROOT) / f"{run_name}_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[ThinkGRPO:{run_name}] DONE in {duration_s}s", flush=True)
    return summary


@app.function(cpu=4, memory=8192, volumes={VOL_PATH: vol}, timeout=1200)
def publish_checkpoint_to_hf(
    *,
    run_merged_dir: str,
    repo_id: str,
    model_card_md: str,
    hf_token: str,
) -> dict[str, Any]:
    """Verify OALL-ready `PreTrainedTokenizerFast` integrity and upload checkpoint to Hugging Face Hub."""
    _setup_sys_path()
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    from mizanbench.training.tokenizer_export import save_fast_oall_tokenizer

    vol.reload()
    ckpt_dir = Path(run_merged_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found on volume: {ckpt_dir}")

    # Re-verify PreTrainedTokenizerFast config cleanly before pushing
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=True)
    tok_report = save_fast_oall_tokenizer(tok, ckpt_dir, reference_model_id=BASE_MODEL_ID, verify=True)

    (ckpt_dir / "README.md").write_text(model_card_md, encoding="utf-8")
    vol.commit()

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Publish {repo_id} (PreTrainedTokenizerFast verified, Track 1 Thinking in Arabic)",
    )
    return {
        "repo_url": f"https://huggingface.co/{repo_id}",
        "tokenizer_export": tok_report,
    }


def _save_local_eval(local_out: Path, tag: str, result: dict[str, Any]) -> None:
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / f"summary_{tag}.json").write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (local_out / f"traces_{tag}.json").write_text(
        json.dumps(result["traces"], ensure_ascii=False),
        encoding="utf-8",
    )


@app.local_entrypoint()
def main(
    mode: str = "all",
    epochs: int = 2,
    sft_lr: float = 8.0e-5,
    grpo_steps: int = 50,
    grpo_lr: float = 2.0e-5,
    beta_kl: float = 0.04,
):
    """Run modes: 'arm1_base' | 'arm2_en' | 'arm3_ar' | 'all' | 'analyze'."""
    local_out = LOCAL_RESULTS_DIR
    local_out.mkdir(parents=True, exist_ok=True)

    if mode in ("arm1_base", "all"):
        print("\n=== [ARM 1] BASE ALLaM-7B-Instruct-preview (1,097 zero-leakage items) ===", flush=True)
        res = eval_think_suite.remote(tag="arm1_base", model_path=BASE_MODEL_ID)
        _save_local_eval(local_out, "arm1_base", res)

    if mode in ("arm2_en", "all"):
        print("\n=== [ARM 2a] ENGLISH-PIVOT <think> COLD-START SFT ===", flush=True)
        sft_en = train_think_sft.remote(
            run_name="arm2_think_en_sft",
            train_file="think_en_train.jsonl",
            valid_file="think_en_valid.jsonl",
            epochs=epochs,
            lr=sft_lr,
        )
        (local_out / "arm2_think_en_sft_meta.json").write_text(json.dumps(sft_en, indent=2), encoding="utf-8")

        res_2a = eval_think_suite.remote(tag="arm2_think_en_sft", model_path=sft_en["merged_path"])
        _save_local_eval(local_out, "arm2_think_en_sft", res_2a)

        print("\n=== [ARM 2] ENGLISH-PIVOT <think> ONLINE GRPO (en_ratio >= 0.90) ===", flush=True)
        grpo_en = train_think_grpo.remote(
            run_name="arm2_think_en_grpo",
            base_merged_path=sft_en["merged_path"],
            target_think_lang="en",
            num_steps=grpo_steps,
            lr=grpo_lr,
            beta_kl=beta_kl,
        )
        (local_out / "arm2_think_en_grpo_meta.json").write_text(json.dumps(grpo_en, indent=2), encoding="utf-8")

        res_2b = eval_think_suite.remote(tag="arm2_think_en_grpo", model_path=grpo_en["final_merged_path"])
        _save_local_eval(local_out, "arm2_think_en_grpo", res_2b)

    if mode in ("arm3_ar", "all"):
        print("\n=== [ARM 3a] NATIVE-ARABIC <think> COLD-START SFT ===", flush=True)
        sft_ar = train_think_sft.remote(
            run_name="arm3_think_ar_sft",
            train_file="think_ar_train.jsonl",
            valid_file="think_ar_valid.jsonl",
            epochs=epochs,
            lr=sft_lr,
        )
        (local_out / "arm3_think_ar_sft_meta.json").write_text(json.dumps(sft_ar, indent=2), encoding="utf-8")

        res_3a = eval_think_suite.remote(tag="arm3_think_ar_sft", model_path=sft_ar["merged_path"])
        _save_local_eval(local_out, "arm3_think_ar_sft", res_3a)

        print("\n=== [ARM 3] ALLaM-7B-Think-AR ONLINE GRPO (ar_ratio >= 0.90) ===", flush=True)
        grpo_ar = train_think_grpo.remote(
            run_name="arm3_think_ar_grpo",
            base_merged_path=sft_ar["merged_path"],
            target_think_lang="ar",
            num_steps=grpo_steps,
            lr=grpo_lr,
            beta_kl=beta_kl,
        )
        (local_out / "arm3_think_ar_grpo_meta.json").write_text(json.dumps(grpo_ar, indent=2), encoding="utf-8")

        res_3b = eval_think_suite.remote(tag="arm3_think_ar_grpo", model_path=grpo_ar["final_merged_path"])
        _save_local_eval(local_out, "arm3_think_ar_grpo", res_3b)

    if mode == "arm2_en_from_sft":
        sft_merged = f"{RUNS_ROOT}/arm2_think_en_sft_merged"
        print(f"\n=== [ARM 2 RESUME] EVAL SFT + ONLINE GRPO FROM {sft_merged} ===", flush=True)
        res_2a = eval_think_suite.remote(tag="arm2_think_en_sft", model_path=sft_merged)
        _save_local_eval(local_out, "arm2_think_en_sft", res_2a)

        grpo_en = train_think_grpo.remote(
            run_name="arm2_think_en_grpo",
            base_merged_path=sft_merged,
            target_think_lang="en",
            num_steps=grpo_steps,
            lr=grpo_lr,
            beta_kl=beta_kl,
        )
        (local_out / "arm2_think_en_grpo_meta.json").write_text(json.dumps(grpo_en, indent=2), encoding="utf-8")

        res_2b = eval_think_suite.remote(tag="arm2_think_en_grpo", model_path=grpo_en["final_merged_path"])
        _save_local_eval(local_out, "arm2_think_en_grpo", res_2b)

    if mode == "arm3_ar_from_sft":
        sft_merged = f"{RUNS_ROOT}/arm3_think_ar_sft_merged"
        print(f"\n=== [ARM 3 RESUME] EVAL SFT + ONLINE GRPO FROM {sft_merged} ===", flush=True)
        res_3a = eval_think_suite.remote(tag="arm3_think_ar_sft", model_path=sft_merged)
        _save_local_eval(local_out, "arm3_think_ar_sft", res_3a)

        grpo_ar = train_think_grpo.remote(
            run_name="arm3_think_ar_grpo",
            base_merged_path=sft_merged,
            target_think_lang="ar",
            num_steps=grpo_steps,
            lr=grpo_lr,
            beta_kl=beta_kl,
        )
        (local_out / "arm3_think_ar_grpo_meta.json").write_text(json.dumps(grpo_ar, indent=2), encoding="utf-8")

        res_3b = eval_think_suite.remote(tag="arm3_think_ar_grpo", model_path=grpo_ar["final_merged_path"])
        _save_local_eval(local_out, "arm3_think_ar_grpo", res_3b)

    if mode == "arm2_grpo_only":
        sft_merged = f"{RUNS_ROOT}/arm2_think_en_sft_merged"
        print(f"\n=== [ARM 2 GRPO ONLY] ONLINE GRPO ({grpo_steps} steps) + FINAL EVAL ===", flush=True)
        grpo_en = train_think_grpo.remote(
            run_name="arm2_think_en_grpo",
            base_merged_path=sft_merged,
            target_think_lang="en",
            num_steps=grpo_steps,
            lr=grpo_lr,
            beta_kl=beta_kl,
        )
        (local_out / "arm2_think_en_grpo_meta.json").write_text(json.dumps(grpo_en, indent=2), encoding="utf-8")
        res_2b = eval_think_suite.remote(
            tag="arm2_think_en_grpo",
            model_path=grpo_en["final_merged_path"],
            include_gcc_new=True,
        )
        _save_local_eval(local_out, "arm2_think_en_grpo", res_2b)

    if mode == "arm3_grpo_only":
        sft_merged = f"{RUNS_ROOT}/arm3_think_ar_sft_merged"
        print(f"\n=== [ARM 3 GRPO ONLY] ONLINE GRPO ({grpo_steps} steps) + FINAL EVAL ===", flush=True)
        grpo_ar = train_think_grpo.remote(
            run_name="arm3_think_ar_grpo",
            base_merged_path=sft_merged,
            target_think_lang="ar",
            num_steps=grpo_steps,
            lr=grpo_lr,
            beta_kl=beta_kl,
        )
        (local_out / "arm3_think_ar_grpo_meta.json").write_text(json.dumps(grpo_ar, indent=2), encoding="utf-8")
        res_3b = eval_think_suite.remote(
            tag="arm3_think_ar_grpo",
            model_path=grpo_ar["final_merged_path"],
            include_gcc_new=True,
        )
        _save_local_eval(local_out, "arm3_think_ar_grpo", res_3b)

    if mode in ("all", "analyze"):
        from mizanbench.training.ablation_analysis import build_full_ablation_report

        arm_specs = [
            ("arm1_base", "Arm 1: Base `ALLaM-7B`"),
            ("arm2_think_en_sft", "Arm 2a: EN-Pivot `<think>` (SFT)"),
            ("arm2_think_en_grpo", "Arm 2: EN-Pivot `<think>` (SFT+GRPO)"),
            ("arm3_think_ar_sft", "Arm 3a: Native-AR `<think>` (SFT)"),
            ("arm3_think_ar_grpo", "Arm 3: `ALLaM-7B-Think-AR` (SFT+GRPO)"),
        ]
        build_full_ablation_report(
            local_out,
            arm_specs,
            out_md=local_out / "THINK_AR_ABLATION_REPORT.md",
            out_json=local_out / "think_ar_ablation_report.json",
        )
        print(f"\nReport written to {local_out / 'THINK_AR_ABLATION_REPORT.md'}", flush=True)
