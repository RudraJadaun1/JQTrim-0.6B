"""JQTrim: Zero-hallucination local MCP/API JSON payload compressor & jq model."""

from jqtrim.jq_runner import (
    JQResult,
    batch_run_jq,
    compute_value_f1,
    extract_leaf_values,
    find_jq_binary,
    get_jq_version,
    mutate_adversarial,
    outputs_equal,
    run_jq,
)
from jqtrim.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    build_user_prompt,
    extract_jq_from_completion,
)
from jqtrim.schema_extractor import extract_schema_context

__all__ = [
    "JQResult",
    "SYSTEM_PROMPT",
    "batch_run_jq",
    "build_messages",
    "build_user_prompt",
    "compute_value_f1",
    "extract_jq_from_completion",
    "extract_leaf_values",
    "extract_schema_context",
    "find_jq_binary",
    "get_jq_version",
    "mutate_adversarial",
    "outputs_equal",
    "run_jq",
]
