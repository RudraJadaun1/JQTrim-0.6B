"""Canonical prompt templates & completion parsing for JQTrim-0.6B."""

from __future__ import annotations

import re
from typing import Any

from jqtrim.schema_extractor import extract_schema_context

SYSTEM_PROMPT = (
    "You are JQTrim, an expert jq 1.7 program synthesizer. "
    "Given MODE, INTENT, and either RAW_JSON or a SCHEMA+SAMPLE skeleton, "
    "output ONLY a single valid jq 1.7 filter expression with zero markdown fences, "
    "zero explanation, and no surrounding quotes. "
    "Use defensive null-safe access (e.g. // [], ?, // null) on optional/nullable fields. "
    "In MODE=trim_strict, return only the minimal fields required by INTENT. "
    "In MODE=trim_safe, keep the fields required by INTENT plus primary identifiers "
    "(such as id, name, title, url, status, error when present). "
    "In MODE=exact, return the exact transformed JSON value requested by INTENT."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:jq|bash|sh|json|text)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def build_user_prompt(
    intent: str,
    data: Any = None,
    *,
    mode: str = "exact",
    schema_context: str | None = None,
    raw_char_threshold: int = 1200,
) -> str:
    """Build canonical user prompt text from intent, mode, and JSON payload or precomputed schema."""
    if mode not in {"exact", "trim_strict", "trim_safe"}:
        raise ValueError(f"Unsupported mode: {mode!r}")
    ctx = schema_context if schema_context is not None else extract_schema_context(data, raw_char_threshold=raw_char_threshold)
    return f"MODE: {mode}\nINTENT: {intent.strip()}\n{ctx}"


def build_messages(
    intent: str,
    data: Any = None,
    *,
    mode: str = "exact",
    schema_context: str | None = None,
    raw_char_threshold: int = 1200,
) -> list[dict[str, str]]:
    """Build chat messages list for tokenizer.apply_chat_template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                intent=intent,
                data=data,
                mode=mode,
                schema_context=schema_context,
                raw_char_threshold=raw_char_threshold,
            ),
        },
    ]


def extract_jq_from_completion(text: str) -> str:
    """Strip accidental thinking tags, code fences, or leading labels from model output."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text).strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    # Strip common accidental prefixes like "jq:" or "Filter:"
    for prefix in ("jq program:", "jq:", "filter:", "program:", "answer:"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    # Remove matching outer single quotes only if the entire output was wrapped like jq '...'
    if len(cleaned) >= 2 and cleaned[0] == "'" and cleaned[-1] == "'":
        inner = cleaned[1:-1]
        if inner.count("'") == 0:
            cleaned = inner.strip()
    # Strip stray leading "jq " CLI invocation
    if cleaned.startswith("jq -c '") and cleaned.endswith("'"):
        cleaned = cleaned[len("jq -c '") : -1].strip()
    elif cleaned.startswith("jq '") and cleaned.endswith("'"):
        cleaned = cleaned[len("jq '") : -1].strip()
    return cleaned.strip()
