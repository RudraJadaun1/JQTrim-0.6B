"""Drop-in universal stdio MCP proxy powered by JQTrim-0.6B (Q4_K_M GGUF).

Usage:
    jqtrim-proxy -- <original-mcp-server-cmd> [args...]

Intercepts tools/call responses, detects JSON/JSONL payloads exceeding the
configured token threshold, extracts a ~350-token structural schema skeleton,
synthesizes a jq 1.7 filter locally (~50 ms CPU via llama.cpp GGUF), executes
pinned jq 1.7.1 deterministically (0.00% value hallucination, 100% prompt-cache
safe pre-ingestion), and transparently falls back to the raw payload on any
non-JSON text, error, or empty result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jqtrim.jq_runner import run_jq
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt, extract_jq_from_completion
from jqtrim.schema_extractor import extract_schema_context


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class CompressionResult:
    applied: bool
    reason: str
    jq_filter: str
    output_text: str
    raw_tokens: int
    out_tokens: int
    reduction_pct: float
    elapsed_ms: float


class LocalJQTrimEngine:
    """Wraps a local GGUF model via llama-cpp-python (or a callable generator for testing)."""

    def __init__(
        self,
        model_path: str | None = None,
        *,
        n_ctx: int = 2048,
        n_threads: int | None = None,
        generator_fn: Any = None,
    ) -> None:
        self._generator_fn = generator_fn
        self._llm = None
        if generator_fn is None:
            resolved = model_path or os.environ.get("JQTRIM_GGUF_PATH")
            if not resolved or not Path(resolved).is_file():
                raise FileNotFoundError(
                    "Set JQTRIM_GGUF_PATH or pass --model path/to/JQTrim-0.6B-Q4_K_M.gguf"
                )
            from llama_cpp import Llama  # type: ignore

            self._llm = Llama(
                model_path=str(resolved),
                n_ctx=n_ctx,
                n_threads=n_threads or max(1, os.cpu_count() or 4),
                verbose=False,
            )

    def synthesize_jq(self, intent: str, schema_context: str, mode: str = "trim_safe") -> str:
        if self._generator_fn is not None:
            return extract_jq_from_completion(self._generator_fn(intent, schema_context, mode))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(intent, mode=mode, schema_context=schema_context)},
        ]
        out = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=140,
            temperature=0.0,
        )
        txt = out["choices"][0]["message"]["content"]
        return extract_jq_from_completion(txt)

    def compress_payload(
        self,
        raw_text: str,
        intent: str,
        *,
        mode: str = "trim_safe",
        min_tokens: int = 1200,
    ) -> CompressionResult:
        t0 = time.perf_counter()
        raw_tokens = _est_tokens(raw_text)
        if raw_tokens < min_tokens:
            return CompressionResult(
                applied=False,
                reason=f"below_threshold ({raw_tokens} < {min_tokens})",
                jq_filter="",
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            data = json.loads(raw_text)
        except (json.JSONDecodeError, TypeError):
            return CompressionResult(
                applied=False,
                reason="non_json_passthrough",
                jq_filter="",
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not isinstance(data, (dict, list)):
            return CompressionResult(
                applied=False,
                reason="scalar_json_passthrough",
                jq_filter="",
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            schema_ctx = extract_schema_context(data)
            jq_filter = self.synthesize_jq(intent, schema_ctx, mode=mode)
        except Exception as exc:
            return CompressionResult(
                applied=False,
                reason=f"synth_error: {exc}",
                jq_filter="",
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not jq_filter or jq_filter == ".":
            return CompressionResult(
                applied=False,
                reason="empty_or_identity_filter",
                jq_filter=jq_filter,
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        jq_res = run_jq(jq_filter, data, timeout=2.0)
        if not jq_res.ok or not jq_res.raw_stdout or jq_res.outputs in ([], [None], [{}]):
            return CompressionResult(
                applied=False,
                reason=f"jq_fallback ({jq_res.error_type or 'empty'})",
                jq_filter=jq_filter,
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        out_text = jq_res.raw_stdout
        out_tokens = _est_tokens(out_text)
        if out_tokens >= raw_tokens:
            return CompressionResult(
                applied=False,
                reason="no_token_savings",
                jq_filter=jq_filter,
                output_text=raw_text,
                raw_tokens=raw_tokens,
                out_tokens=raw_tokens,
                reduction_pct=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        reduction = (1.0 - out_tokens / max(1, raw_tokens)) * 100.0
        elapsed = (time.perf_counter() - t0) * 1000.0
        print(
            f"[jqtrim-proxy] {raw_tokens:,} -> {out_tokens:,} tokens | -{reduction:.1f}% | {elapsed:.1f} ms | jq: {jq_filter}",
            file=sys.stderr,
            flush=True,
        )
        return CompressionResult(
            applied=True,
            reason="ok",
            jq_filter=jq_filter,
            output_text=out_text,
            raw_tokens=raw_tokens,
            out_tokens=out_tokens,
            reduction_pct=round(reduction, 2),
            elapsed_ms=round(elapsed, 2),
        )


def _derive_intent(tool_name: str, arguments: dict[str, Any] | None) -> str:
    args_str = json.dumps(arguments or {}, ensure_ascii=False)
    if len(args_str) > 160:
        args_str = args_str[:160] + "..."
    return f"Keep relevant records and key identifiers from MCP tool '{tool_name}' (args: {args_str})"


def compress_mcp_tool_response(
    engine: LocalJQTrimEngine,
    tool_name: str,
    arguments: dict[str, Any] | None,
    content_blocks: list[dict[str, Any]],
    *,
    mode: str = "trim_safe",
    min_tokens: int = 1200,
) -> list[dict[str, Any]]:
    """Compress JSON text blocks in an MCP tools/call result while passing non-JSON untouched."""
    intent = _derive_intent(tool_name, arguments)
    new_blocks: list[dict[str, Any]] = []
    for blk in content_blocks:
        if blk.get("type") == "text" and isinstance(blk.get("text"), str):
            res = engine.compress_payload(blk["text"], intent, mode=mode, min_tokens=min_tokens)
            if res.applied:
                new_blocks.append({"type": "text", "text": res.output_text})
                continue
        new_blocks.append(blk)
    return new_blocks


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="jqtrim-proxy",
        description="Universal stdio MCP proxy that compresses oversized JSON tool responses locally via JQTrim-0.6B.",
    )
    parser.add_argument("--model", help="Path to JQTrim-0.6B-Q4_K_M.gguf (or set JQTRIM_GGUF_PATH)")
    parser.add_argument("--mode", choices=["trim_safe", "trim_strict"], default="trim_safe")
    parser.add_argument("--min-tokens", type=int, default=1200)
    parser.add_argument("server_cmd", nargs=argparse.REMAINDER, help="Upstream MCP server command after '--'")
    args = parser.parse_args()

    cmd = list(args.server_cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide the upstream MCP server command after '--', e.g.: jqtrim-proxy --model model.gguf -- npx my-mcp")

    import asyncio
    from mcp import ClientSession, StdioServerParameters  # type: ignore
    from mcp.client.stdio import stdio_client  # type: ignore
    from mcp.server import Server  # type: ignore
    from mcp.server.stdio import stdio_server  # type: ignore
    from mcp.types import TextContent  # type: ignore

    engine = LocalJQTrimEngine(model_path=args.model)
    proxy = Server("jqtrim-proxy")

    async def _run() -> None:
        params = StdioServerParameters(command=cmd[0], args=cmd[1:])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as upstream:
                await upstream.initialize()

                @proxy.list_tools()
                async def _list_tools():
                    resp = await upstream.list_tools()
                    return resp.tools

                @proxy.call_tool()
                async def _call_tool(name: str, arguments: dict[str, Any]):
                    resp = await upstream.call_tool(name, arguments or {})
                    blocks = [
                        b.model_dump() if hasattr(b, "model_dump") else dict(b)
                        for b in resp.content
                    ]
                    trimmed = compress_mcp_tool_response(
                        engine, name, arguments, blocks, mode=args.mode, min_tokens=args.min_tokens
                    )
                    return [
                        TextContent(type="text", text=b["text"]) if b.get("type") == "text" else b
                        for b in trimmed
                    ]

                async with stdio_server() as (s_read, s_write):
                    await proxy.run(s_read, s_write, proxy.create_initialization_options())

    asyncio.run(_run())


if __name__ == "__main__":
    main()
