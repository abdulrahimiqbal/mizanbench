"""OALL-compatible `PreTrainedTokenizerFast` export & bit-for-bit verification utilities.

Ensures exported ALLaM checkpoints save a clean `PreTrainedTokenizerFast` config
(no `sp_model_kwargs`, valid `chat_template`, identical token IDs to base SentencePiece)
so models load directly on Hugging Face and official OALL evaluation pipelines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VERIFY_PROBE_STRINGS: tuple[str, ...] = (
    "اشترى خالد ١٢ صندوقاً من التمر بسعر ٣٥ ريالاً.",
    "حساب الجُمَّل المشرقي لكلمة «الرياض».",
    "<think>\nنحسب ضريبة القيمة المضافة بنسبة ١٥٪ خطوة بخطوة.\n</think>\nFINAL_ANSWER: 1150",
    "<think>\nCompute 15% VAT on 1000 SAR = 150 SAR.\n</think>\nFINAL_ANSWER: 1150",
)


def clean_fast_tokenizer_config(config_path: str | Path) -> dict[str, Any]:
    """Rewrite `tokenizer_config.json` in place for strict `PreTrainedTokenizerFast` compatibility."""
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg["model_input_names"] = ["input_ids", "attention_mask"]
    cfg.pop("sp_model_kwargs", None)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg


def save_fast_oall_tokenizer(
    tokenizer: Any,
    output_dir: str | Path,
    *,
    reference_model_id: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Save a fast tokenizer cleanly for OALL submission and verify bit-for-bit parity.

    Args:
        tokenizer: Loaded Hugging Face fast tokenizer (`use_fast=True`).
        output_dir: Destination checkpoint directory.
        reference_model_id: Optional base model ID to check bit-for-bit token parity against
            (both slow/fast encoding and `apply_chat_template`).
        verify: If True, reloads `output_dir` via `AutoTokenizer.from_pretrained(..., use_fast=True)`
            and asserts `PreTrainedTokenizerFast` class and token-ID identity.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_path))

    cfg_path = out_path / "tokenizer_config.json"
    cfg = clean_fast_tokenizer_config(cfg_path)
    tok_json_exists = (out_path / "tokenizer.json").exists()
    if not tok_json_exists:
        raise RuntimeError(f"Expected fast tokenizer file missing at {out_path / 'tokenizer.json'}")

    report: dict[str, Any] = {
        "output_dir": str(out_path),
        "tokenizer_class": cfg.get("tokenizer_class"),
        "has_sp_model_kwargs": "sp_model_kwargs" in cfg,
        "has_chat_template": bool(cfg.get("chat_template")),
        "has_tokenizer_json": tok_json_exists,
        "verified_reload": False,
        "verified_reference_parity": False,
    }

    if not verify:
        return report

    from transformers import AutoTokenizer

    reloaded = AutoTokenizer.from_pretrained(str(out_path), use_fast=True)
    if type(reloaded).__name__ != "PreTrainedTokenizerFast":
        raise RuntimeError(
            f"Reloaded tokenizer class is {type(reloaded).__name__!r}, expected 'PreTrainedTokenizerFast'."
        )
    if not reloaded.chat_template:
        raise RuntimeError("Reloaded tokenizer is missing `chat_template`.")

    for probe in VERIFY_PROBE_STRINGS:
        ids_orig = tokenizer.encode(probe, add_special_tokens=False)
        ids_new = reloaded.encode(probe, add_special_tokens=False)
        if ids_orig != ids_new:
            raise RuntimeError(f"Token ID mismatch after fast save on probe {probe!r}: {ids_orig} != {ids_new}")

    report["verified_reload"] = True

    if reference_model_id:
        ref_slow = AutoTokenizer.from_pretrained(reference_model_id, use_fast=False)
        for probe in VERIFY_PROBE_STRINGS:
            ids_ref = ref_slow.encode(probe, add_special_tokens=False)
            ids_new = reloaded.encode(probe, add_special_tokens=False)
            if ids_ref != ids_new:
                raise RuntimeError(
                    f"Reference slow/fast token mismatch on {probe!r}: ref={ids_ref} vs fast={ids_new}"
                )
        msg = [{"role": "user", "content": VERIFY_PROBE_STRINGS[0]}]
        p_ref = ref_slow.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        p_new = reloaded.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        if p_ref != p_new:
            raise RuntimeError(f"Chat template mismatch vs {reference_model_id}: {p_ref!r} != {p_new!r}")
        report["verified_reference_parity"] = True

    return report
