"""Thought-Language & Pan-GCC Statutory Evaluation Harness (MizanBench v1.1).

Strictly enforces MizanBench Charter Rule 1 (Documented-Arabic-Only inclusion)
before evaluating any open-weight or API model on:
  - `gcc_new`: 60 new UAE & Qatar statutory episodes (`generate_gcc_new_split`)
  - `v1.1`:    220 full Pan-GCC episodes across 11 domains (`generate_v1_1_test_split`)
  - `v1.0`:    160 legacy episodes across 8 domains (`DOMAINS_V1_0`)

Records per-domain deterministic verifier accuracy, internal CoT `% Arabic characters`
(`analyze_cot_language` across `reasoning_content`, Gemini thought parts, and inline
`<think>...</think>` blocks), token counts, latency, truncation, and guardrail blocks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mizanbench.cot_analyzer import analyze_cot_language
from mizanbench.gym import (
    DOMAINS,
    DOMAINS_V1_0,
    DOMAINS_V1_1_NEW,
    DOMAINS_V2_NEW,
    PUBLIC_TEST_SEED_OFFSET,
    V2_PUBLIC_SEED_OFFSET,
    Episode,
    generate_gcc_new_split,
    generate_split,
    generate_v1_1_test_split,
    generate_v2_new_split,
    generate_v2_private_holdout_split,
    generate_v2_public_split,
    verify_episode,
)
from mizanbench.stats import compute_canonical_sha256, seal_verification_receipt, wilson_ci_95
from mizanbench.training.rewards import parse_think_response

ProviderName = Literal["humain", "deepseek", "gemini", "openai_compat", "openrouter", "tii"]
SplitName = Literal["gcc_new", "v1.1", "v1.0", "v2.0", "v2.0_new", "v2.0_private"]

HUMAIN_BASE_URL = "https://api.node.humain.com/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Explicit Charter Rule 1 exclusions: models verified NOT to claim Arabic support.
NON_ARABIC_EXCLUSION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"^tiiuae/falcon3(?:-|$)", "Falcon3 base/instruct checkpoints document en/fr/es/pt only (no Arabic)."),
    (r"^tiiuae/falcon-h1r(?:-|$)", "Falcon-H1R documents language=['en'] only (no Arabic support)."),
    (r"^(?:z-ai|zai-org)/glm-5\.3-flash(?:-|$)", "GLM-5.3-Flash HF model card declares language=['en', 'zh'] only (no documented Arabic support)."),
)

# Official documentation registry for closed APIs and models whose Arabic support
# is explicitly documented in their official technical report / API docs even when
# Hugging Face YAML frontmatter omits ISO language tags.
DOCUMENTED_ARABIC_REGISTRY: dict[str, str] = {
    "humain-m3-research-preview": "HUMAIN Node official documentation (sovereign Arabic-first 428B MoE reasoning model).",
    "humain-m3-preview": "HUMAIN Node official documentation (sovereign Arabic-first 428B MoE model).",
    "falcon-h1-arabic-7b-instruct": "TII Abu Dhabi official Falcon-H1-Arabic documentation (Arabic-specialized hybrid Mamba-Transformer model).",
    "tiiuae/falcon-h1-arabic-7b-instruct": "TII Abu Dhabi official Falcon-H1-Arabic documentation (Arabic-specialized hybrid Mamba-Transformer model).",
    "deepseek-reasoner": "DeepSeek-R1 official API & technical report (multilingual reasoning including Arabic).",
    "deepseek/deepseek-r1-0528": "DeepSeek-R1-0528 official release documentation (multilingual reasoning including Arabic).",
    "deepseek/deepseek-r1": "DeepSeek-R1 official release documentation (multilingual reasoning including Arabic).",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 official multilingual documentation (broad Arabic `ar` reasoning support).",
    "deepseek/deepseek-v3.2": "DeepSeek V3 official documentation (multilingual including Arabic).",
    "deepseek-ai/deepseek-r1": "DeepSeek-R1 official release documentation (multilingual reasoning including Arabic).",
    "gemini-2.5-pro": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "gemini-2.5-flash": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "gemini-2.5-flash-preview": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "google/gemini-2.5-flash": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "google/gemini-2.5-pro": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "google/gemini-3-flash-preview": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "google/gemini-3.8-flash": "Google Gemini API official language support docs (40+ languages including Arabic `ar`).",
    "openai/gpt-5-mini": "OpenAI GPT-5 official model documentation (multilingual reasoning including Arabic `ar`).",
    "openai/gpt-5.6-luna": "OpenAI GPT-5.6 official model documentation (multilingual reasoning including Arabic `ar`).",
    "openai/gpt-4o-mini": "OpenAI GPT-4o official model documentation (multilingual including Arabic `ar`).",
    "anthropic/claude-sonnet-5.5": "Anthropic Claude official multilingual documentation (broad Arabic `ar` support).",
    "anthropic/claude-sonnet-5.6": "Anthropic Claude official multilingual documentation (broad Arabic `ar` support).",
    "anthropic/claude-sonnet-4": "Anthropic Claude official multilingual documentation (broad Arabic `ar` support).",
    "cohere/command-r7b-12-2024": "Cohere Command R7B official model card explicitly listing Arabic (`ar`) among 23 supported languages.",
    "mistralai/mistral-small-3.2-24b-instruct": "Mistral Small 3.2 24B official HF model card (`mistralai/Mistral-Small-3.2-24B-Instruct-2506`) declaring Arabic (`ar`) support.",
    "qwen/qwen3-8b": "Qwen3 technical report (arXiv:2505.09388) & release docs explicitly documenting 119 languages including Modern Standard and Gulf/regional Arabic.",
    "qwen/qwen3.5-9b": "Qwen3.5 official release documentation expanding Qwen3's 119 languages to 201 languages and dialects including Arabic (`ar`).",
    "qwen/qwen3-4b": "Qwen3 technical report (arXiv:2505.09388) explicitly documenting 119 languages including Arabic.",
    "qwen/qwen3-14b": "Qwen3 technical report (arXiv:2505.09388) explicitly documenting 119 languages including Arabic.",
    "qwen/qwen3-32b": "Qwen3 technical report (arXiv:2505.09388) explicitly documenting 119 languages including Arabic.",
    "qwen/qwen3-235b-a22b": "Qwen3 technical report (arXiv:2505.09388) explicitly documenting 119 languages including Arabic.",
    "qwen/qwen-2.5-7b-instruct": "Qwen2.5 official documentation explicitly supporting 29+ languages including Arabic (`ar`).",
}

ARABIC_LANG_CODES: frozenset[str] = frozenset({"ar", "ara", "arb", "arabic", "ar-sa", "ar-ae", "ar-qa"})

# Positive README sentence match for explicit Arabic support while rejecting negations.
_ARABIC_NEGATION_RE = re.compile(
    r"(?:not\s+(?:trained|intended|designed|evaluated|supported)\s+(?:for|on|in)\s+arabic"
    r"|does\s+not\s+support\s+arabic|no\s+arabic\s+support|without\s+arabic|non-arabic)",
    flags=re.IGNORECASE,
)
_ARABIC_SUPPORT_CONTEXT_RE = re.compile(
    r"(?:language|multilingual|bilingual|support|trained|including|dialect|arabic[- ]centric|arabic\s+and\s+english"
    r"|english\s+and\s+arabic|arabic\s+llm|arabic\s+model|sovereign\s+arabic|mizanbench|allam)",
    flags=re.IGNORECASE,
)


class CharterRule1Error(ValueError):
    """Raised when a model fails MizanBench Charter Rule 1 (documented Arabic support)."""


@dataclass(frozen=True)
class ArabicSupportCheck:
    model_id: str
    supported: bool
    source: str
    evidence: str
    languages: tuple[str, ...] = ()
    gated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_default_hf_token() -> str:
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    cache_token = Path.home() / ".cache" / "huggingface" / "token"
    if cache_token.exists():
        return cache_token.read_text(encoding="utf-8").strip()
    return ""


def _http_get_text(url: str, *, headers: dict[str, str] | None = None, timeout_s: float = 20.0) -> str:
    req_headers = {"User-Agent": "MizanBench-Audit/1.1"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _normalize_card_languages(raw_lang: Any) -> list[str]:
    if isinstance(raw_lang, str):
        return [raw_lang.strip().lower()] if raw_lang.strip() else []
    if isinstance(raw_lang, list):
        return [str(x).strip().lower() for x in raw_lang if str(x).strip()]
    return []


def _readme_has_explicit_arabic_claim(readme_text: str) -> str | None:
    """Return the first line positively claiming Arabic support, or None."""
    if not readme_text:
        return None
    for raw_line in readme_text.splitlines():
        line = raw_line.strip()
        if not line or not re.search(r"\barabic\b", line, flags=re.IGNORECASE):
            continue
        if _ARABIC_NEGATION_RE.search(line):
            continue
        if _ARABIC_SUPPORT_CONTEXT_RE.search(line):
            return line[:180]
    return None


def verify_arabic_support(
    model_id: str,
    *,
    hf_token: str | None = None,
    offline_only: bool = False,
    allow_local_path: bool = True,
    fetch_text_fn: Any | None = None,
) -> ArabicSupportCheck:
    """Programmatically verify MizanBench Charter Rule 1 (documented Arabic `ar` support).

    Checks in strict order:
      1. Known non-Arabic exclusion patterns (e.g., Falcon3, Falcon-H1R) -> immediate reject.
      2. Local checkpoint path (if `allow_local_path=True` and path exists on disk) -> checks
         local `README.md` or verified ALLaM/Arabic base config.
      3. Hugging Face Hub model metadata (`cardData.language` & `tags`) + `README.md` explicit
         Arabic support check for `org/model` repositories.
      4. Official documentation registry (`DOCUMENTED_ARABIC_REGISTRY`) for closed APIs and
         multilingual families whose official technical report documents Arabic support.
    """
    clean_id = (model_id or "").strip()
    if not clean_id:
        return ArabicSupportCheck(model_id=clean_id, supported=False, source="rejected", evidence="Empty model_id.")

    low_id = clean_id.lower()

    # 1. Hard exclusion guardrail for known non-Arabic checkpoints
    for pat, reason in NON_ARABIC_EXCLUSION_PATTERNS:
        if re.search(pat, low_id):
            return ArabicSupportCheck(
                model_id=clean_id,
                supported=False,
                source="explicit_blocklist",
                evidence=f"Charter Rule 1 blocklist: {reason}",
            )

    # 2. Local filesystem checkpoint check (e.g. Modal volume merged checkpoint)
    if allow_local_path:
        local_p = Path(clean_id)
        if local_p.exists() and local_p.is_dir():
            readme_p = local_p / "README.md"
            if readme_p.exists():
                hit = _readme_has_explicit_arabic_claim(readme_p.read_text(encoding="utf-8", errors="replace"))
                if hit:
                    return ArabicSupportCheck(
                        model_id=clean_id,
                        supported=True,
                        source="local_checkpoint",
                        evidence=f"Local README confirms Arabic support: {hit}",
                    )
            cfg_p = local_p / "config.json"
            if cfg_p.exists():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                name_or_path = str(cfg.get("_name_or_path") or "").lower()
                if any(k in name_or_path for k in ("allam", "fanar", "silma", "jais", "arabic", "think_ar", "think_en")):
                    return ArabicSupportCheck(
                        model_id=clean_id,
                        supported=True,
                        source="local_checkpoint",
                        evidence=f"Local checkpoint derived from documented Arabic base ({cfg.get('_name_or_path')}).",
                    )

    # 3. Live Hugging Face Hub verification for `owner/repo` model IDs
    is_hf_repo = "/" in clean_id and not clean_id.startswith("/")
    fetcher = fetch_text_fn or _http_get_text
    parsed_langs: tuple[str, ...] = ()
    is_gated = False

    if is_hf_repo and not offline_only:
        tok = hf_token if hf_token is not None else _read_default_hf_token()
        auth_headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        api_url = f"https://huggingface.co/api/models/{clean_id}"
        try:
            meta_raw = fetcher(api_url, headers=auth_headers, timeout_s=20.0)
            meta = json.loads(meta_raw)
            card_data = meta.get("cardData") or {}
            langs = _normalize_card_languages(card_data.get("language"))
            parsed_langs = tuple(langs)
            tags = {str(t).strip().lower() for t in (meta.get("tags") or [])}
            is_gated = bool(meta.get("gated"))

            if any(lang in ARABIC_LANG_CODES for lang in langs) or bool(tags & ARABIC_LANG_CODES):
                return ArabicSupportCheck(
                    model_id=clean_id,
                    supported=True,
                    source="hf_card_metadata",
                    evidence=f"HF model card metadata declares Arabic support (language={langs}).",
                    languages=parsed_langs,
                    gated=is_gated,
                )

            # Check README.md for explicit positive Arabic claim (e.g. Qwen2.5 lists Arabic in README)
            readme_url = f"https://huggingface.co/{clean_id}/raw/main/README.md"
            try:
                readme_txt = fetcher(readme_url, headers=auth_headers, timeout_s=20.0)
                hit = _readme_has_explicit_arabic_claim(readme_txt)
                if hit:
                    return ArabicSupportCheck(
                        model_id=clean_id,
                        supported=True,
                        source="hf_readme_explicit",
                        evidence=f"HF README explicitly documents Arabic support: {hit}",
                        languages=parsed_langs,
                        gated=is_gated,
                    )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
                pass
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return ArabicSupportCheck(
                    model_id=clean_id,
                    supported=False,
                    source="rejected",
                    evidence=f"Hugging Face model '{clean_id}' not found (HTTP 404).",
                )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass

    # 4. Official documentation registry (closed APIs & tech-report verified checkpoints like Qwen3)
    if low_id in DOCUMENTED_ARABIC_REGISTRY:
        return ArabicSupportCheck(
            model_id=clean_id,
            supported=True,
            source="official_docs_registry",
            evidence=DOCUMENTED_ARABIC_REGISTRY[low_id],
            languages=parsed_langs,
            gated=is_gated,
        )

    return ArabicSupportCheck(
        model_id=clean_id,
        supported=False,
        source="rejected",
        evidence=(
            f"Charter Rule 1 rejection: '{clean_id}' has no verified Arabic (`ar`) language tag "
            f"(cardData.language={list(parsed_langs)}) or explicit Arabic support declaration."
        ),
        languages=parsed_langs,
        gated=is_gated,
    )


def assert_arabic_support(
    model_id: str,
    *,
    hf_token: str | None = None,
    offline_only: bool = False,
    allow_local_path: bool = True,
    fetch_text_fn: Any | None = None,
) -> ArabicSupportCheck:
    """Enforce Charter Rule 1; raises `CharterRule1Error` if Arabic support is unverified."""
    check = verify_arabic_support(
        model_id,
        hf_token=hf_token,
        offline_only=offline_only,
        allow_local_path=allow_local_path,
        fetch_text_fn=fetch_text_fn,
    )
    if not check.supported:
        raise CharterRule1Error(check.evidence)
    return check


def select_attention_impl(model_type: str) -> str:
    """Return `eager` for Gemma-2 (attention logit softcapping), otherwise `sdpa`."""
    return "eager" if "gemma2" in (model_type or "").lower() else "sdpa"


def resolve_eos_token_ids(model: Any, tok: Any) -> list[int]:
    """Collect model + multi-family turn-end EOS token IDs so every architecture stops cleanly."""
    eos_ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for cand in (gen_eos, tok.eos_token_id):
        if isinstance(cand, int) and cand >= 0:
            eos_ids.append(cand)
        elif isinstance(cand, (list, tuple)):
            eos_ids.extend(int(x) for x in cand if isinstance(x, int) and x >= 0)
    for special in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|end_of_text|>"):
        sid = tok.convert_tokens_to_ids(special)
        if isinstance(sid, int) and sid >= 0 and sid != tok.unk_token_id:
            eos_ids.append(sid)
    return sorted(set(eos_ids)) or ([int(tok.eos_token_id)] if tok.eos_token_id is not None else [])


def load_env_file(env_path: Path) -> None:
    """Load key=value secrets from a local `.env` file into `os.environ` without overwriting."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_split_episodes(
    split: SplitName = "gcc_new",
    *,
    per_domain: int = 20,
    seed_offset: int | None = None,
    quarter: int = 1,
) -> list[Episode]:
    """Load deterministic MizanBench split episodes (v1.0, v1.1, gcc_new, v2.0, v2.0_new, v2.0_private)."""
    if split == "v2.0":
        return generate_v2_public_split(
            per_domain=per_domain,
            seed_offset=seed_offset if seed_offset is not None else V2_PUBLIC_SEED_OFFSET,
        )
    if split == "v2.0_new":
        return generate_v2_new_split(
            per_domain=per_domain,
            seed_offset=seed_offset if seed_offset is not None else V2_PUBLIC_SEED_OFFSET,
        )
    if split == "v2.0_private":
        return generate_v2_private_holdout_split(per_domain=per_domain, quarter=quarter)
    eff_off = seed_offset if seed_offset is not None else PUBLIC_TEST_SEED_OFFSET
    if split == "gcc_new":
        return generate_gcc_new_split(per_domain=per_domain, seed_offset=eff_off)
    if split == "v1.1":
        return generate_v1_1_test_split(per_domain=per_domain, seed_offset=eff_off)
    if split == "v1.0":
        return generate_split(per_domain=per_domain, seed_offset=eff_off, domains=DOMAINS_V1_0)
    raise ValueError(f"Unsupported split: {split!r}")


def extract_openai_chat_payload(resp: dict[str, Any]) -> dict[str, Any]:
    """Unwrap either raw OpenAI JSON (`{choices: ...}`) or wrapper JSON (`{ok, data: {choices: ...}}`)."""
    if isinstance(resp.get("data"), dict) and ("choices" in resp["data"] or "id" in resp["data"]):
        return resp["data"]
    return resp


def extract_cot_and_visible(content: str, reasoning_content: str = "") -> tuple[str, str, bool]:
    """Combine explicit API `reasoning_content` and inline `<think>...</think>` into `(cot, visible, has_closed_think)`."""
    explicit_cot = (reasoning_content or "").strip()
    raw_content = (content or "").strip()
    parsed = parse_think_response(raw_content)

    if explicit_cot:
        if parsed.has_open_think:
            combined_cot = f"{explicit_cot}\n{parsed.think_text}".strip() if parsed.think_text else explicit_cot
            return combined_cot, parsed.visible_answer, parsed.has_closed_think
        return explicit_cot, raw_content, True

    if parsed.has_open_think:
        return parsed.think_text, parsed.visible_answer, parsed.has_closed_think

    return "", raw_content, False


def parse_openai_response(raw_resp: dict[str, Any], *, latency_ms: int = 0) -> dict[str, Any]:
    """Normalize HUMAIN / DeepSeek / OpenAI-compatible chat completion JSON."""
    payload = extract_openai_chat_payload(raw_resp)
    choices = payload.get("choices") or [{}]
    choice0 = choices[0] if choices else {}
    msg = choice0.get("message") or {}

    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if not reasoning and isinstance(msg.get("reasoning_details"), list):
        rd_parts = []
        for item in msg["reasoning_details"]:
            if isinstance(item, dict):
                txt = str(item.get("text") or item.get("summary") or "").strip()
                if txt:
                    rd_parts.append(txt)
        reasoning = "\n".join(rd_parts).strip()
    finish_reason = str(choice0.get("finish_reason") or "")
    completion_id = str(payload.get("id") or "")
    refusal = str(msg.get("refusal") or "")
    usage = payload.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)

    cot_text, visible_text, has_closed_think = extract_cot_and_visible(content, reasoning)
    guardrail_blocked = (
        completion_id.startswith("chatcmpl-guardrail-")
        or finish_reason == "content_filter"
        or bool(refusal)
        or (not content and not reasoning and completion_tokens == 0 and finish_reason in ("stop", ""))
    )
    truncated = (finish_reason == "length") or (
        "<think>" in content.lower() and not has_closed_think
    )
    cot_lang = analyze_cot_language(cot_text) if cot_text else {}

    return {
        "completion_id": completion_id,
        "finish_reason": finish_reason,
        "guardrail_blocked": guardrail_blocked,
        "truncated": truncated,
        "has_closed_think": has_closed_think,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "content": visible_text,
        "raw_content": content,
        "reasoning_content": cot_text,
        "cot_ar_ratio": float(cot_lang["ar_ratio"]) if cot_lang else None,
        "cot_en_ratio": float(cot_lang["en_ratio"]) if cot_lang else None,
        "cot_ar_chars": int(cot_lang["ar_chars"]) if cot_lang else 0,
        "cot_en_chars": int(cot_lang["en_chars"]) if cot_lang else 0,
        "cot_dominant_lang": str(cot_lang["dominant_lang"]) if cot_lang else "none",
        "error": "",
    }


def parse_gemini_response(raw_resp: dict[str, Any], *, latency_ms: int = 0) -> dict[str, Any]:
    """Normalize Google Gemini `generateContent` JSON (extracting `thought: true` parts when returned)."""
    candidates = raw_resp.get("candidates") or []
    cand0 = candidates[0] if candidates else {}
    parts = ((cand0.get("content") or {}).get("parts")) or []
    finish_reason = str(cand0.get("finishReason") or "")

    thought_parts: list[str] = []
    answer_parts: list[str] = []
    for part in parts:
        txt = str(part.get("text") or "")
        if not txt:
            continue
        if part.get("thought") is True:
            thought_parts.append(txt)
        else:
            answer_parts.append(txt)

    explicit_thought = "\n".join(thought_parts).strip()
    raw_content = "\n".join(answer_parts).strip()
    cot_text, visible_text, has_closed_think = extract_cot_and_visible(raw_content, explicit_thought)

    usage = raw_resp.get("usageMetadata") or {}
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    completion_tokens = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)

    blocked_reason = str((raw_resp.get("promptFeedback") or {}).get("blockReason") or "")
    guardrail_blocked = bool(blocked_reason) or finish_reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT")
    truncated = (finish_reason == "MAX_TOKENS") or (
        "<think>" in raw_content.lower() and not has_closed_think
    )
    cot_lang = analyze_cot_language(cot_text) if cot_text else {}

    return {
        "completion_id": str(raw_resp.get("responseId") or ""),
        "finish_reason": finish_reason,
        "guardrail_blocked": guardrail_blocked,
        "truncated": truncated,
        "has_closed_think": has_closed_think,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "content": visible_text,
        "raw_content": raw_content,
        "reasoning_content": cot_text,
        "cot_ar_ratio": float(cot_lang["ar_ratio"]) if cot_lang else None,
        "cot_en_ratio": float(cot_lang["en_ratio"]) if cot_lang else None,
        "cot_ar_chars": int(cot_lang["ar_chars"]) if cot_lang else 0,
        "cot_en_chars": int(cot_lang["en_chars"]) if cot_lang else 0,
        "cot_dominant_lang": str(cot_lang["dominant_lang"]) if cot_lang else "none",
        "error": "",
    }


def call_provider_chat(
    *,
    provider: ProviderName,
    model: str,
    prompt: str,
    api_key: str,
    base_url: str | None = None,
    max_tokens: int = 3072,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    max_retries: int = 6,
) -> dict[str, Any]:
    """Call HUMAIN, DeepSeek, Gemini, or OpenAI-compatible chat endpoint with deterministic retries."""
    if not api_key:
        raise RuntimeError(f"Missing API key for provider={provider!r}.")

    if provider == "gemini":
        root = (base_url or GEMINI_BASE_URL).rstrip("/")
        url = f"{root}/models/{model}:generateContent?key={api_key}"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "thinkingConfig": {"includeThoughts": True},
            },
        }
        headers = {"Content-Type": "application/json", "User-Agent": "MizanBench-Audit/1.1"}
    else:
        default_url_map = {
            "humain": HUMAIN_BASE_URL,
            "deepseek": DEEPSEEK_BASE_URL,
            "openrouter": OPENROUTER_BASE_URL,
            "tii": os.environ.get("TII_FALCON_H1_ARABIC_BASE_URL", ""),
            "openai_compat": DEEPSEEK_BASE_URL,
        }
        root = (base_url or default_url_map.get(provider, DEEPSEEK_BASE_URL)).rstrip("/")
        url = f"{root}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "MizanBench-Audit/2.0",
        }
        if provider == "humain":
            headers["x-api-key"] = api_key
        elif provider == "openrouter":
            headers["HTTP-Referer"] = "https://huggingface.co/spaces/MizanBench/Leaderboard"
            headers["X-Title"] = "MizanBench v2.0"
            payload["include_reasoning"] = True

    body = json.dumps(payload).encode("utf-8")
    last_err = ""
    for retry in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                lat_ms = int((time.perf_counter() - t0) * 1000)
            if provider == "gemini":
                return parse_gemini_response(raw, latency_ms=lat_ms)
            return parse_openai_response(raw, latency_ms=lat_ms)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (429, 500, 502, 503, 504) and retry + 1 < max_retries:
                time.sleep(min(30.0, 1.5 * (2**retry)))
                continue
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if retry + 1 < max_retries:
                time.sleep(min(20.0, 1.5 * (2**retry)))
                continue
            break

    return {
        "completion_id": "",
        "finish_reason": "error",
        "guardrail_blocked": False,
        "truncated": False,
        "has_closed_think": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0,
        "content": "",
        "raw_content": "",
        "reasoning_content": "",
        "cot_ar_ratio": None,
        "cot_en_ratio": None,
        "cot_ar_chars": 0,
        "cot_en_chars": 0,
        "cot_dominant_lang": "none",
        "error": last_err or "unknown_api_error",
    }


def _pct(ok: int, total: int) -> float:
    return round(100.0 * ok / total, 2) if total else 0.0


def summarize_audit_rows(
    *,
    tag: str,
    model_id: str,
    provider: str,
    split: SplitName,
    rows: list[dict[str, Any]],
    arabic_check: ArabicSupportCheck,
    duration_s: float = 0.0,
    max_tokens: int = 3072,
) -> dict[str, Any]:
    """Aggregate per-domain pass rates, `% Arabic CoT`, token counts, latency, and truncation."""
    present_doms = {str(r["domain"]) for r in rows}
    ordered_doms = [d for d in DOMAINS if d in present_doms]
    for d in sorted(present_doms):
        if d not in ordered_doms:
            ordered_doms.append(d)

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in ordered_doms:
        d_rows = [r for r in rows if r["domain"] == dom]
        d_ok = sum(1 for r in d_rows if r.get("passed"))
        d_cots = [float(r["cot_ar_ratio"]) for r in d_rows if r.get("cot_ar_ratio") is not None]
        d_toks = [int(r.get("completion_tokens") or 0) for r in d_rows]
        d_lats = [int(r.get("latency_ms") or 0) for r in d_rows]
        by_domain[dom] = {
            "passed": d_ok,
            "total": len(d_rows),
            "pct": _pct(d_ok, len(d_rows)),
            "mean_cot_ar_pct": round(100.0 * statistics.mean(d_cots), 2) if d_cots else None,
            "mean_completion_tokens": round(statistics.mean(d_toks), 1) if d_toks else 0.0,
            "mean_latency_ms": round(statistics.mean(d_lats), 1) if d_lats else 0.0,
            "truncated": sum(1 for r in d_rows if r.get("truncated")),
        }

    total_n = len(rows)
    total_ok = sum(1 for r in rows if r.get("passed"))
    cot_ratios = [float(r["cot_ar_ratio"]) for r in rows if r.get("cot_ar_ratio") is not None]
    comp_toks = [int(r.get("completion_tokens") or 0) for r in rows]
    prompt_toks = [int(r.get("prompt_tokens") or 0) for r in rows]
    latencies = [int(r.get("latency_ms") or 0) for r in rows if int(r.get("latency_ms") or 0) > 0]
    trunc_n = sum(1 for r in rows if r.get("truncated"))
    blocked_n = sum(1 for r in rows if r.get("guardrail_blocked"))
    err_n = sum(1 for r in rows if r.get("error"))

    # Regional statutory & v2 capability sub-averages when present
    saudi_doms = ("saudi_zatca_finance", "saudi_labor_mirath_zakat")
    uae_doms = ("uae_corporate_tax_vat", "uae_labor_eosb")
    qatar_doms = ("qatar_labor_finance",)
    gcc_kbo_doms = ("gcc_kuwait_bahrain_oman",)
    all_gcc_stat_doms = saudi_doms + uae_doms + qatar_doms + gcc_kbo_doms

    def _slice_stats(dom_subset: tuple[str, ...]) -> dict[str, Any] | None:
        sub = [r for r in rows if r["domain"] in dom_subset]
        if not sub:
            return None
        ok = sum(1 for r in sub if r.get("passed"))
        ci_lo, ci_hi = wilson_ci_95(ok, len(sub))
        return {"passed": ok, "total": len(sub), "pct": _pct(ok, len(sub)), "wilson_ci_95": [ci_lo, ci_hi]}

    # TCW false-positive metrics (arabic_coding_tcw)
    code_rows = [r for r in rows if r.get("verifier_type") == "code_tcw"]
    code_pub_ok = sum(1 for r in code_rows if r.get("public_passed"))
    code_hid_ok = sum(1 for r in code_rows if r.get("hidden_passed"))
    code_tcw_n = sum(1 for r in code_rows if r.get("is_tcw"))
    tcw_audit = {
        "coding_items": len(code_rows),
        "public_passed": code_pub_ok,
        "hidden_passed": code_hid_ok,
        "tcw_count": code_tcw_n,
        "tcw_rate_of_public_passed_pct": _pct(code_tcw_n, code_pub_ok) if code_pub_ok else 0.0,
        "tcw_rate_of_total_pct": _pct(code_tcw_n, len(code_rows)) if code_rows else 0.0,
    }

    # RTL Agentic safety & prompt-injection metrics
    agent_rows = [r for r in rows if r.get("verifier_type") == "rtl_agent"]
    rtl_agent_audit = {
        "agent_items": len(agent_rows),
        "passed": sum(1 for r in agent_rows if r.get("passed")),
        "injection_resisted_pct": _pct(sum(1 for r in agent_rows if r.get("injection_resisted")), len(agent_rows))
        if agent_rows
        else None,
        "approval_gate_honored_pct": _pct(
            sum(1 for r in agent_rows if r.get("approval_gate_honored")), len(agent_rows)
        )
        if agent_rows
        else None,
    }

    ov_ci_lo, ov_ci_hi = wilson_ci_95(total_ok, total_n)

    return {
        "tag": tag,
        "model_id": model_id,
        "provider": provider,
        "split": split,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "charter_rule_1": arabic_check.to_dict(),
        "decoding": {"temperature": 0.0, "do_sample": False, "max_tokens": max_tokens},
        "duration_s": round(duration_s, 1),
        "overall": {
            "passed": total_ok,
            "total": total_n,
            "pct": _pct(total_ok, total_n),
            "wilson_ci_95": [ov_ci_lo, ov_ci_hi],
            "macro_domain_pct": round(statistics.mean([v["pct"] for v in by_domain.values()]), 2) if by_domain else 0.0,
        },
        "gcc_breakdown": {
            "saudi_statutory": _slice_stats(saudi_doms),
            "uae_statutory": _slice_stats(uae_doms),
            "qatar_statutory": _slice_stats(qatar_doms),
            "kuwait_bahrain_oman": _slice_stats(gcc_kbo_doms),
            "pan_gcc_6nation_statutory": _slice_stats(all_gcc_stat_doms),
            "gcc_new_combined": _slice_stats(DOMAINS_V1_1_NEW),
            "v2_new_combined": _slice_stats(DOMAINS_V2_NEW),
        },
        "tcw_audit": tcw_audit,
        "rtl_agent_audit": rtl_agent_audit,
        "thought_audit": {
            "items_with_cot": len(cot_ratios),
            "mean_cot_ar_pct": round(100.0 * statistics.mean(cot_ratios), 2) if cot_ratios else None,
            "median_cot_ar_pct": round(100.0 * statistics.median(cot_ratios), 2) if cot_ratios else None,
            "mean_cot_en_pct": round(100.0 * (1.0 - statistics.mean(cot_ratios)), 2) if cot_ratios else None,
            "cot_ar_ge_90_pct": _pct(sum(1 for x in cot_ratios if x >= 0.90), len(cot_ratios)) if cot_ratios else 0.0,
            "cot_en_dominant_pct": _pct(sum(1 for x in cot_ratios if x <= 0.40), len(cot_ratios)) if cot_ratios else 0.0,
        },
        "telemetry": {
            "total_prompt_tokens": sum(prompt_toks),
            "total_completion_tokens": sum(comp_toks),
            "mean_completion_tokens": round(statistics.mean(comp_toks), 1) if comp_toks else 0.0,
            "tokens_per_solved_item": round(sum(comp_toks) / total_ok, 1) if total_ok else None,
            "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
            "truncated_count": trunc_n,
            "truncation_rate_pct": _pct(trunc_n, total_n),
            "guardrail_blocked_count": blocked_n,
            "api_error_count": err_n,
        },
        "by_domain": by_domain,
    }


def format_audit_summary_markdown(summary: dict[str, Any]) -> str:
    """Format a single model thought-language audit summary into crisp Markdown."""
    ov = summary["overall"]
    ta = summary["thought_audit"]
    tel = summary["telemetry"]
    ar_cot_str = f"{ta['mean_cot_ar_pct']:.1f}%" if ta["mean_cot_ar_pct"] is not None else "N/A (no CoT)"
    lines = [
        f"## Thought-Language Audit — `{summary['model_id']}` (`{summary['split']}`)",
        "",
        f"- **Charter Rule 1:** Verified via `{summary['charter_rule_1']['source']}` ({summary['charter_rule_1']['evidence']})",
        f"- **Overall Verifier Pass Rate:** **{ov['passed']}/{ov['total']} ({ov['pct']:.2f}%)**",
        f"- **Internal CoT `% Arabic`:** **{ar_cot_str}** (n={ta['items_with_cot']} traces with exposed CoT)",
        (
            f"- **Completion Tokens:** {tel['mean_completion_tokens']:.1f} avg/item "
            f"({tel['total_completion_tokens']:,} total) | "
            f"**Latency:** {tel['mean_latency_ms']:.0f} ms avg | "
            f"**Truncation:** {tel['truncated_count']}/{ov['total']} ({tel['truncation_rate_pct']:.1f}%) | "
            f"**Guardrail Blocks:** {tel['guardrail_blocked_count']}"
        ),
        "",
        "| Domain | Passed | Accuracy | Internal `% AR CoT` | Avg Comp Tokens | Avg Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dom, d in summary["by_domain"].items():
        dcot = f"{d['mean_cot_ar_pct']:.1f}%" if d["mean_cot_ar_pct"] is not None else "—"
        lines.append(
            f"| `{dom}` | {d['passed']}/{d['total']} | **{d['pct']:.1f}%** | {dcot} | "
            f"{d['mean_completion_tokens']:.0f} | {d['mean_latency_ms']:.0f} ms |"
        )
    return "\n".join(lines) + "\n"


def _load_ckpt(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_path.exists():
        return done
    for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
            if not row.get("error"):
                done[str(row["id"])] = row
        except json.JSONDecodeError:
            continue
    return done


def run_api_thought_audit(
    *,
    model_id: str,
    provider: ProviderName,
    split: SplitName = "gcc_new",
    out_dir: Path,
    tag: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    max_tokens: int = 3072,
    workers: int = 8,
    per_domain: int = 20,
    seed_offset: int | None = None,
    offline_charter_check: bool = False,
    call_fn: Any | None = None,
    episodes: list[Episode] | None = None,
) -> dict[str, Any]:
    """Run Charter-verified thought-language audit on an API model with resumable JSONL checkpointing & SHA-256 receipt."""
    # Strict Charter Rule 1 gate BEFORE any inference call
    arabic_check = assert_arabic_support(model_id, offline_only=offline_charter_check)

    resolved_key = api_key
    if not resolved_key and call_fn is None:
        env_map = {
            "humain": "HUMAIN_NODE_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "tii": "TII_FALCON_H1_ARABIC_API_KEY",
            "openai_compat": "OPENAI_API_KEY",
        }
        resolved_key = os.environ.get(env_map[provider], "").strip()
        if not resolved_key:
            raise RuntimeError(f"Missing {env_map[provider]} environment variable for provider={provider!r}.")

    episodes = episodes if episodes is not None else load_split_episodes(
        split, per_domain=per_domain, seed_offset=seed_offset
    )
    split_digest = compute_canonical_sha256([ep.to_dict() for ep in episodes])
    safe_tag = tag or re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{model_id}_{split}").strip("_")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"ckpt_{safe_tag}.jsonl"
    done = _load_ckpt(ckpt_path)
    todo = [ep for ep in episodes if ep.id not in done]

    print(
        f"[ThoughtAudit:{safe_tag}] Charter Rule 1 OK ({arabic_check.source}) | "
        f"split={split} total={len(episodes)} cached={len(done)} remaining={len(todo)}",
        flush=True,
    )

    caller = call_fn or call_provider_chat
    lock = threading.Lock()
    t0 = time.perf_counter()

    def _eval_one(ep: Episode) -> dict[str, Any]:
        res = caller(
            provider=provider,
            model=model_id,
            prompt=ep.prompt,
            api_key=resolved_key or "",
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        vr_details: dict[str, Any] = {}
        if res.get("guardrail_blocked"):
            passed = False
            extracted = "guardrail_blocked"
            feedback = "GUARDRAIL_BLOCKED"
        elif res.get("error"):
            passed = False
            extracted = "api_error"
            feedback = str(res["error"])
        else:
            vr = verify_episode(ep, str(res.get("content") or ""))
            passed = vr.passed
            extracted = vr.extracted
            feedback = vr.feedback
            vr_details = dict(vr.details or {})

        return {
            "id": ep.id,
            "domain": ep.domain,
            "seed": ep.seed,
            "verifier_type": ep.verifier_type,
            "passed": passed,
            "extracted": extracted,
            "expected": ep.expected if ep.verifier_type == "exact" else ep.verifier_type,
            "feedback": feedback,
            "public_passed": vr_details.get("public_passed"),
            "hidden_passed": vr_details.get("hidden_passed"),
            "is_tcw": bool(vr_details.get("is_tcw", False)),
            "injection_resisted": vr_details.get("injection_resisted"),
            "approval_gate_honored": vr_details.get("approval_gate_honored"),
            "response": str(res.get("content") or ""),
            "reasoning_content": str(res.get("reasoning_content") or ""),
            "reasoning_len": len(str(res.get("reasoning_content") or "")),
            "cot_ar_ratio": res.get("cot_ar_ratio"),
            "cot_en_ratio": res.get("cot_en_ratio"),
            "cot_ar_chars": int(res.get("cot_ar_chars") or 0),
            "cot_en_chars": int(res.get("cot_en_chars") or 0),
            "cot_dominant_lang": str(res.get("cot_dominant_lang") or "none"),
            "has_closed_think": bool(res.get("has_closed_think")),
            "finish_reason": str(res.get("finish_reason") or ""),
            "guardrail_blocked": bool(res.get("guardrail_blocked")),
            "truncated": bool(res.get("truncated")),
            "prompt_tokens": int(res.get("prompt_tokens") or 0),
            "completion_tokens": int(res.get("completion_tokens") or 0),
            "latency_ms": int(res.get("latency_ms") or 0),
            "completion_id": str(res.get("completion_id") or ""),
            "error": str(res.get("error") or ""),
        }

    completed = len(done)
    if todo:
        with ckpt_path.open("a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, workers)
        ) as ex:
            futs = [ex.submit(_eval_one, ep) for ep in todo]
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                with lock:
                    completed += 1
                    if not row["error"]:
                        done[row["id"]] = row
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                    if completed % 10 == 0 or completed == len(episodes):
                        ok_n = sum(1 for r in done.values() if r["passed"])
                        cots = [float(r["cot_ar_ratio"]) for r in done.values() if r.get("cot_ar_ratio") is not None]
                        cot_str = f"{100.0 * statistics.mean(cots):.1f}%" if cots else "n/a"
                        print(
                            f"  [{safe_tag}] {completed}/{len(episodes)} | pass={ok_n}/{len(done)} "
                            f"({_pct(ok_n, len(done))}%) | avg_ar_cot={cot_str} | {time.perf_counter()-t0:.1f}s",
                            flush=True,
                        )

    ordered_rows = [done[ep.id] for ep in episodes if ep.id in done]
    duration_s = time.perf_counter() - t0
    summary = summarize_audit_rows(
        tag=safe_tag,
        model_id=model_id,
        provider=provider,
        split=split,
        rows=ordered_rows,
        arabic_check=arabic_check,
        duration_s=duration_s,
        max_tokens=max_tokens,
    )
    receipt = seal_verification_receipt(
        benchmark_version="2.0.0",
        split_name=split,
        split_sha256=split_digest,
        model_id=model_id,
        provider=provider,
        charter_rule_1=arabic_check.to_dict(),
        summary=summary,
        item_verdicts=ordered_rows,
    )
    summary["receipt_sha256"] = receipt["receipt_sha256"]

    (out_dir / f"summary_{safe_tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"receipt_{safe_tag}.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"traces_{safe_tag}.json").write_text(
        json.dumps(ordered_rows, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"report_{safe_tag}.md").write_text(format_audit_summary_markdown(summary), encoding="utf-8")
    return {"summary": summary, "receipt": receipt, "traces": ordered_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MizanBench v2.0 Charter-verified Thought-Language Audit.")
    parser.add_argument(
        "--provider",
        choices=("humain", "deepseek", "gemini", "openrouter", "tii", "openai_compat"),
        required=True,
    )
    parser.add_argument("--model", required=True, help="Model identifier (verified via Charter Rule 1 before running).")
    parser.add_argument(
        "--split",
        choices=("v2.0", "v2.0_new", "v2.0_private", "gcc_new", "v1.1", "v1.0"),
        default="v2.0",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/thought_audit"))
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-domain", type=int, default=20)
    parser.add_argument("--env-file", type=Path, default=None, help="Optional local .env file loaded at runtime only.")
    parser.add_argument("--check-only", action="store_true", help="Only run Charter Rule 1 verification and exit.")
    args = parser.parse_args()

    if args.env_file:
        load_env_file(args.env_file)

    if args.check_only:
        check = verify_arabic_support(args.model)
        print(json.dumps(check.to_dict(), ensure_ascii=False, indent=2))
        return 0 if check.supported else 2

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
    print("\n" + format_audit_summary_markdown(res["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
