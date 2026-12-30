"""Unit tests for JQTrim core modules."""

from __future__ import annotations

import time

from jqtrim.jq_runner import (
    batch_run_jq,
    compute_value_f1,
    find_jq_binary,
    get_jq_version,
    mutate_adversarial,
    outputs_equal,
    run_jq,
)
from jqtrim.prompts import build_messages, extract_jq_from_completion
from jqtrim.schema_extractor import extract_schema_context


def test_jq_version_is_pinned() -> None:
    binary = find_jq_binary()
    assert binary
    ver = get_jq_version(binary)
    assert ver.startswith("jq-1.7"), f"Expected jq-1.7.x, got {ver}"


def test_run_jq_valid_and_errors() -> None:
    data = {"items": [{"id": 1, "price": 10}, {"id": 2, "price": 25}]}
    ok = run_jq("[.items[] | select(.price > 12) | .id]", data)
    assert ok.ok
    assert ok.outputs == [[2]]
    assert ok.error_type == "none"

    bad_syntax = run_jq(".items[ |", data)
    assert not bad_syntax.ok
    assert bad_syntax.error_type == "compile"

    bad_runtime = run_jq(".missing[]", data)
    assert not bad_runtime.ok
    assert bad_runtime.error_type == "runtime"

    defensive = run_jq("(.missing // [])[]", data)
    assert defensive.ok
    assert defensive.outputs == []


def test_outputs_equal_and_f1() -> None:
    assert outputs_equal([{"b": 2, "a": 1.0000001}], [{"a": 1, "b": 2}])
    assert outputs_equal([[1, 2, 3]], [[3, 1, 2]], order_insensitive=True)
    assert not outputs_equal([[1, 2, 3]], [[3, 1, 2]], order_insensitive=False)
    assert outputs_equal([{"ID": 5}], [{"id": 5}], keys_insensitive=True)
    assert compute_value_f1([{"a": 1, "b": 2}], [{"a": 1, "b": 3}]) == 0.5


def test_batch_and_adversarial_mutation() -> None:
    data = {"user": {"id": 7, "name": "alice", "tags": ["a", "b"], "bio": "hi"}, "items": [{"id": 1, "score": 9}]}
    mut = mutate_adversarial(data, seed=42)
    assert mut != data
    res = batch_run_jq([(".items | length", data), (".user.id", mut)], max_workers=2)
    assert len(res) == 2
    assert res[0].ok and res[0].outputs == [1]
    assert res[1].ok and res[1].outputs == [7]


def test_schema_extractor_small_and_large_perf() -> None:
    small = {"a": 1, "b": "hello"}
    small_ctx = extract_schema_context(small, raw_char_threshold=1200)
    assert small_ctx.startswith("RAW_JSON:")
    assert '"hello"' in small_ctx

    # Build ~500 KB nested payload with special keys & mixed types
    big = {
        "@odata.id": "urn:root:123",
        "headers": {"content-type": "application/json", "x-request-id": "req-001"},
        "records": [
            {
                "id": f"rec-{i}",
                "status": "open" if i % 2 == 0 else "closed",
                "score": i * 1.5 if i % 3 else None,
                "optional_note": f"note-{i}" if i % 2 == 0 else None,
                "payload": "x" * 200,
                "nested": {"meta": {"tags": ["alpha", "beta", "gamma"], "priority": i % 5}},
                **({"extra_field": True} if i % 4 == 0 else {}),
            }
            for i in range(1200)
        ],
    }
    t0 = time.perf_counter()
    big_ctx = extract_schema_context(big, raw_char_threshold=1200, max_output_chars=3000)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0, f"Schema extraction too slow: {dt_ms:.1f} ms"
    assert len(big_ctx) <= 3200
    assert "SCHEMA:" in big_ctx and "SAMPLE:" in big_ctx
    assert '"@odata.id"' in big_ctx
    assert '"content-type"' in big_ctx
    assert "null" in big_ctx
    assert "extra_field?" in big_ctx


def test_prompt_and_extraction() -> None:
    msgs = build_messages("get ids", {"items": [{"id": 1}]}, mode="trim_safe")
    assert len(msgs) == 2
    assert "MODE: trim_safe" in msgs[1]["content"]
    assert extract_jq_from_completion("<think>hmm</think>\n```jq\n[.items[].id]\n```") == "[.items[].id]"
    assert extract_jq_from_completion("jq: .a // []") == ".a // []"
    assert extract_jq_from_completion("jq -c '.items | length'") == ".items | length"
