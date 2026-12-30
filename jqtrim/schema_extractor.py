"""Deterministic sub-millisecond JSON schema skeleton & sample extractor."""

from __future__ import annotations

import json
import re
from typing import Any

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _format_key(key: str) -> str:
    if _IDENT_RE.match(key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _scalar_type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "num"
    if isinstance(val, str):
        return "str"
    return type(val).__name__


def _infer_schema(
    items: list[Any],
    depth: int,
    max_depth: int,
    max_array_scan: int,
    max_keys: int,
) -> str:
    if not items:
        return "empty"
    if depth >= max_depth:
        types = sorted({("obj" if isinstance(x, dict) else "list" if isinstance(x, list) else _scalar_type_name(x)) for x in items})
        return "|".join(types) + "(...)"

    types_seen: set[str] = set()
    dicts: list[dict[str, Any]] = []
    lists: list[list[Any]] = []
    for x in items:
        if isinstance(x, dict):
            types_seen.add("obj")
            dicts.append(x)
        elif isinstance(x, list):
            types_seen.add("list")
            lists.append(x)
        else:
            types_seen.add(_scalar_type_name(x))

    parts: list[str] = []
    for t in ("null", "bool", "int", "num", "str"):
        if t in types_seen:
            parts.append(t)

    if lists:
        lengths = [len(lst) for lst in lists]
        elem_pool: list[Any] = []
        per_list = max(1, max_array_scan // max(1, len(lists)))
        for lst in lists[:max_array_scan]:
            elem_pool.extend(lst[:per_list])
            if len(elem_pool) >= max_array_scan:
                break
        if len(lengths) == 1:
            len_tag = f"N={lengths[0]}"
        else:
            lo, hi = min(lengths), max(lengths)
            len_tag = f"N={lo}" if lo == hi else f"N={lo}..{hi}"
        if not elem_pool:
            parts.append(f"list[{len_tag}: empty]")
        else:
            elem_schema = _infer_schema(
                elem_pool[:max_array_scan],
                depth=depth + 1,
                max_depth=max_depth,
                max_array_scan=max_array_scan,
                max_keys=max_keys,
            )
            parts.append(f"list[{len_tag}: {elem_schema}]")

    if dicts:
        key_counts: dict[str, int] = {}
        key_vals: dict[str, list[Any]] = {}
        ordered_keys: list[str] = []
        n_dicts = len(dicts)
        for d in dicts[:max_array_scan]:
            for k, v in d.items():
                if k not in key_counts:
                    key_counts[k] = 0
                    key_vals[k] = []
                    ordered_keys.append(k)
                key_counts[k] += 1
                if len(key_vals[k]) < max_array_scan:
                    key_vals[k].append(v)

        # Keep first max_keys keys; preserve full presence count for optionality tags
        omitted = max(0, len(ordered_keys) - max_keys)
        shown_keys = ordered_keys[:max_keys]
        field_strs: list[str] = []
        denom = min(n_dicts, max_array_scan)
        for k in shown_keys:
            opt = "?" if key_counts[k] < denom else ""
            sub = _infer_schema(
                key_vals[k],
                depth=depth + 1,
                max_depth=max_depth,
                max_array_scan=max_array_scan,
                max_keys=max(6, max_keys // 2 if depth >= 3 else max_keys),
            )
            field_strs.append(f"{_format_key(k)}{opt}: {sub}")
        if omitted > 0:
            field_strs.append(f"...+{omitted}keys")
        parts.append("{" + ", ".join(field_strs) + "}")

    return "|".join(parts)


def _truncate_sample(
    obj: Any,
    depth: int,
    max_depth: int,
    max_str_len: int,
    max_list_items: int,
    max_dict_keys: int,
) -> Any:
    if isinstance(obj, str):
        if len(obj) > max_str_len:
            return obj[:max_str_len] + "…"
        return obj
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    if depth >= max_depth:
        return "…"
    if isinstance(obj, list):
        return [
            _truncate_sample(x, depth + 1, max_depth, max_str_len, max_list_items, max_dict_keys)
            for x in obj[:max_list_items]
        ]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(obj.items()):
            if idx >= max_dict_keys:
                break
            out[k] = _truncate_sample(v, depth + 1, max_depth, max_str_len, max_list_items, max_dict_keys)
        return out
    return str(obj)[:max_str_len]


def extract_schema_context(
    data: Any,
    raw_char_threshold: int = 1200,
    max_array_scan: int = 25,
    max_depth: int = 7,
    max_keys: int = 40,
    max_str_len: int = 48,
    max_output_chars: int = 3200,
) -> str:
    """Return compact RAW_JSON for small inputs or SCHEMA+SAMPLE skeleton for large payloads."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= raw_char_threshold:
        return f"RAW_JSON:\n{raw}"

    schema_str = _infer_schema(
        [data],
        depth=0,
        max_depth=max_depth,
        max_array_scan=max_array_scan,
        max_keys=max_keys,
    )
    sample_obj = _truncate_sample(
        data,
        depth=0,
        max_depth=min(4, max_depth),
        max_str_len=max_str_len,
        max_list_items=2,
        max_dict_keys=min(20, max_keys),
    )
    sample_str = json.dumps(sample_obj, ensure_ascii=False, separators=(",", ":"))

    if len(schema_str) > int(max_output_chars * 0.72):
        # Retry with tighter depth & key cap to keep total skeleton crisp
        schema_str = _infer_schema(
            [data],
            depth=0,
            max_depth=max(3, max_depth - 2),
            max_array_scan=min(12, max_array_scan),
            max_keys=max(16, max_keys // 2),
        )
    if len(schema_str) > int(max_output_chars * 0.78):
        schema_str = schema_str[: int(max_output_chars * 0.78)] + "..."

    remaining = max(120, max_output_chars - len(schema_str) - 32)
    if len(sample_str) > remaining:
        sample_str = sample_str[:remaining] + "..."

    return f"BYTES: {len(raw)}\nSCHEMA:\n{schema_str}\nSAMPLE:\n{sample_str}"
