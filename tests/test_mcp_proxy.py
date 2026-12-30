"""End-to-end tests for the drop-in JQTrim MCP proxy middleware."""

from __future__ import annotations

import json

from jqtrim.mcp_proxy import LocalJQTrimEngine, compress_mcp_tool_response


def test_mcp_proxy_compresses_large_json_zero_hallucination() -> None:
    payload = {
        "results": [
            {
                "id": f"iss-{i}",
                "status": "open" if i % 2 == 0 else "closed",
                "title": f"Fix latency spike #{i}",
                "huge_body": "lorem ipsum dolor sit amet " * 25,
                "avatar_url": "https://example.com/avatar/" + "a" * 80,
            }
            for i in range(40)
        ]
    }
    raw_text = json.dumps(payload)
    engine = LocalJQTrimEngine(
        generator_fn=lambda intent, ctx, mode: '[(.results // [])[] | select(.status == "open") | {id, title, status}]'
    )
    res = engine.compress_payload(raw_text, "open issues with id and title", mode="trim_safe", min_tokens=500)
    assert res.applied
    assert res.reduction_pct >= 85.0
    parsed = json.loads(res.output_text)
    assert len(parsed) == 20
    assert all(row["status"] == "open" and "iss-" in row["id"] for row in parsed)


def test_mcp_proxy_fallbacks_cleanly() -> None:
    engine = LocalJQTrimEngine(generator_fn=lambda i, c, m: "INVALID_JQ [[[")
    big_json = json.dumps({"items": [{"id": i, "txt": "x" * 200} for i in range(40)]})
    # Broken jq -> safe fallback to original payload
    r1 = engine.compress_payload(big_json, "anything", min_tokens=100)
    assert not r1.applied
    assert r1.output_text == big_json

    # Non-JSON plain text -> safe passthrough
    plain = "ERROR: Connection refused\n" * 400
    r2 = engine.compress_payload(plain, "errors", min_tokens=100)
    assert not r2.applied
    assert r2.output_text == plain

    # Small payload below threshold -> untouched
    small = json.dumps({"ok": True})
    r3 = engine.compress_payload(small, "status", min_tokens=500)
    assert not r3.applied

    # Content block wrapper
    blocks = [{"type": "text", "text": plain}]
    out_blocks = compress_mcp_tool_response(engine, "read_log", {}, blocks, min_tokens=100)
    assert out_blocks == blocks
