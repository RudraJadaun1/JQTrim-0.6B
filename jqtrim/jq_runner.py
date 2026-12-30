"""Pinned jq 1.7.1 execution runner, equivalence checker, and adversarial mutator."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHED_JQ_BIN: str | None = None
_CACHED_JQ_VERSION: str | None = None


@dataclass(frozen=True)
class JQResult:
    ok: bool
    outputs: list[Any]
    raw_stdout: str
    stderr: str
    error_type: str  # "none" | "compile" | "runtime" | "timeout" | "output_limit" | "json_parse"
    elapsed_ms: float


def find_jq_binary() -> str:
    """Locate pinned jq binary (env JQTRIM_JQ_BIN, repo bin/, or PATH)."""
    global _CACHED_JQ_BIN
    if _CACHED_JQ_BIN and Path(_CACHED_JQ_BIN).exists():
        return _CACHED_JQ_BIN

    candidates: list[str] = []
    env_bin = os.environ.get("JQTRIM_JQ_BIN")
    if env_bin:
        candidates.append(env_bin)

    candidates.extend(
        [
            str(REPO_ROOT / "bin" / "jq.exe"),
            str(REPO_ROOT / "bin" / "jq"),
            "/usr/local/bin/jq",
        ]
    )
    sys_jq = shutil.which("jq")
    if sys_jq:
        candidates.append(sys_jq)

    for cand in candidates:
        if cand and Path(cand).is_file():
            _CACHED_JQ_BIN = str(Path(cand).resolve())
            return _CACHED_JQ_BIN

    raise FileNotFoundError(
        "Could not find jq binary. Set JQTRIM_JQ_BIN or place jq 1.7.1 in jqtrim/bin/."
    )


def get_jq_version(jq_bin: str | None = None) -> str:
    """Return jq version string (e.g. 'jq-1.7.1')."""
    global _CACHED_JQ_VERSION
    if jq_bin is None and _CACHED_JQ_VERSION:
        return _CACHED_JQ_VERSION
    binary = jq_bin or find_jq_binary()
    proc = subprocess.run(
        [binary, "--version"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    ver = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else "unknown"
    if jq_bin is None:
        _CACHED_JQ_VERSION = ver
    return ver


def _parse_jq_stdout(raw: str) -> list[Any]:
    """Parse newline-delimited / concatenated JSON values from jq stdout."""
    text = raw.strip()
    if not text:
        return []
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)
    values: list[Any] = []
    while idx < length:
        while idx < length and text[idx] in " \t\r\n":
            idx += 1
        if idx >= length:
            break
        val, next_idx = decoder.raw_decode(text, idx)
        values.append(val)
        idx = next_idx
    return values


def _classify_jq_error(stderr: str) -> str:
    low = stderr.lower()
    if "compile error" in low or "syntax error" in low or "not defined" in low or "unexpected" in low:
        return "compile"
    return "runtime"


def run_jq(
    program: str,
    data: Any,
    timeout: float = 2.0,
    max_output_bytes: int = 2_000_000,
    compact: bool = True,
    jq_bin: str | None = None,
) -> JQResult:
    """Execute a jq program against JSON data with strict timeout and size limits."""
    prog = (program or "").strip()
    if not prog:
        return JQResult(False, [], "", "Empty jq program", "compile", 0.0)

    binary = jq_bin or find_jq_binary()
    input_bytes = (
        data.encode("utf-8")
        if isinstance(data, str)
        else json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )

    cmd = [binary]
    if compact:
        cmd.append("-c")
    cmd.append(prog)

    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_b, stderr_b = proc.communicate(input=input_bytes, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.communicate(timeout=1.0)
        except Exception:
            pass
        elapsed = (time.perf_counter() - t0) * 1000.0
        return JQResult(False, [], "", f"Timeout after {timeout}s", "timeout", elapsed)
    except OSError as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return JQResult(False, [], "", str(exc), "runtime", elapsed)

    elapsed = (time.perf_counter() - t0) * 1000.0
    stderr_s = stderr_b.decode("utf-8", errors="replace").strip()

    if len(stdout_b) > max_output_bytes:
        return JQResult(
            False,
            [],
            "",
            f"Output exceeded {max_output_bytes} bytes ({len(stdout_b)})",
            "output_limit",
            elapsed,
        )

    raw_stdout = stdout_b.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        return JQResult(False, [], raw_stdout, stderr_s, _classify_jq_error(stderr_s), elapsed)

    try:
        outputs = _parse_jq_stdout(raw_stdout)
    except json.JSONDecodeError as exc:
        return JQResult(False, [], raw_stdout, f"JSON parse error: {exc}", "json_parse", elapsed)

    return JQResult(True, outputs, raw_stdout.strip(), stderr_s, "none", elapsed)


def _canonicalize(
    obj: Any,
    keys_insensitive: bool = False,
    order_insensitive: bool = False,
    float_digits: int = 6,
) -> Any:
    """Normalize JSON value for stable equality checking."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        rounded = round(obj, float_digits)
        if abs(rounded - round(rounded)) < 10 ** (-float_digits):
            return int(round(rounded))
        return rounded
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        items = [
            _canonicalize(
                v,
                keys_insensitive=keys_insensitive,
                order_insensitive=order_insensitive,
                float_digits=float_digits,
            )
            for v in obj
        ]
        if order_insensitive:
            items.sort(key=_json_key)
        return items
    if isinstance(obj, dict):
        items = (
            (
                k.lower() if keys_insensitive else k,
                _canonicalize(
                    v,
                    keys_insensitive=keys_insensitive,
                    order_insensitive=order_insensitive,
                    float_digits=float_digits,
                ),
            )
            for k, v in obj.items()
        )
        return dict(sorted(items, key=lambda kv: kv[0]))
    return obj


def _json_key(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _values_close(a: Any, b: Any, tol: float = 1e-6, order_insensitive: bool = False, keys_insensitive: bool = False) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        if order_insensitive:
            ca = Counter(_json_key(_canonicalize(x, keys_insensitive=keys_insensitive, order_insensitive=True)) for x in a)
            cb = Counter(_json_key(_canonicalize(x, keys_insensitive=keys_insensitive, order_insensitive=True)) for x in b)
            return ca == cb
        return all(_values_close(x, y, tol=tol, order_insensitive=order_insensitive, keys_insensitive=keys_insensitive) for x, y in zip(a, b))
    if isinstance(a, dict):
        if keys_insensitive:
            da = {k.lower(): v for k, v in a.items()}
            db = {k.lower(): v for k, v in b.items()}
        else:
            da, db = a, b
        if set(da.keys()) != set(db.keys()):
            return False
        return all(_values_close(da[k], db[k], tol=tol, order_insensitive=order_insensitive, keys_insensitive=keys_insensitive) for k in da)
    return a == b


def outputs_equal(
    actual: Sequence[Any],
    expected: Sequence[Any],
    order_insensitive: bool = False,
    keys_insensitive: bool = False,
    tol: float = 1e-6,
) -> bool:
    """Check whether two jq output streams are semantically equal."""
    if len(actual) != len(expected):
        return False
    if not order_insensitive:
        return all(
            _values_close(a, b, tol=tol, order_insensitive=False, keys_insensitive=keys_insensitive)
            for a, b in zip(actual, expected)
        )
    ca = Counter(_json_key(_canonicalize(x, keys_insensitive=keys_insensitive, order_insensitive=True)) for x in actual)
    cb = Counter(_json_key(_canonicalize(x, keys_insensitive=keys_insensitive, order_insensitive=True)) for x in expected)
    return ca == cb


def extract_leaf_values(obj: Any, max_items: int = 5000) -> set[str]:
    """Extract normalized scalar leaf strings for dense F1 reward shaping & entity recall."""
    leaves: set[str] = set()
    stack = [obj]
    seen = 0
    while stack and seen < max_items:
        cur = stack.pop()
        seen += 1
        if cur is None:
            continue
        if isinstance(cur, bool):
            leaves.add("true" if cur else "false")
        elif isinstance(cur, (int, float)):
            if isinstance(cur, float) and (math.isnan(cur) or math.isinf(cur)):
                leaves.add(str(cur))
            elif isinstance(cur, float) and abs(cur - round(cur)) < 1e-6:
                leaves.add(str(int(round(cur))))
            else:
                leaves.add(str(round(cur, 4)) if isinstance(cur, float) else str(cur))
        elif isinstance(cur, str):
            s = cur.strip()
            if s:
                leaves.add(s)
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.values())
    return leaves


def compute_value_f1(actual: Any, expected: Any) -> float:
    """Leaf-value F1 between actual and expected jq outputs (0.0 to 1.0)."""
    sa = extract_leaf_values(actual)
    sb = extract_leaf_values(expected)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    prec = inter / len(sa)
    rec = inter / len(sb)
    return 2.0 * prec * rec / (prec + rec)


def _batch_worker(args: tuple[str, Any, float, int, bool, str | None]) -> JQResult:
    program, data, timeout, max_output_bytes, compact, jq_bin = args
    return run_jq(
        program=program,
        data=data,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
        compact=compact,
        jq_bin=jq_bin,
    )


def batch_run_jq(
    pairs: Sequence[tuple[str, Any]],
    timeout: float = 2.0,
    max_output_bytes: int = 2_000_000,
    compact: bool = True,
    max_workers: int | None = None,
    jq_bin: str | None = None,
) -> list[JQResult]:
    """Execute many (program, data) pairs in parallel across CPU cores."""
    if not pairs:
        return []
    binary = jq_bin or find_jq_binary()
    if len(pairs) <= 4 or max_workers == 1:
        return [
            run_jq(p, d, timeout=timeout, max_output_bytes=max_output_bytes, compact=compact, jq_bin=binary)
            for p, d in pairs
        ]
    workers = max_workers or min(os.cpu_count() or 4, 8, len(pairs))
    tasks = [(p, d, timeout, max_output_bytes, compact, binary) for p, d in pairs]
    results: list[JQResult | None] = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_to_idx = {ex.submit(_batch_worker, t): idx for idx, t in enumerate(tasks)}
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                results[idx] = JQResult(False, [], "", f"Worker error: {exc}", "runtime", 0.0)
    return [r for r in results if r is not None]


def mutate_adversarial(data: Any, seed: int = 0) -> Any:
    """Create a deterministic stress copy with nulls, dropped optional keys, and empty lists."""
    rng = random.Random(seed)
    mutated = copy.deepcopy(data)

    def _mutate(node: Any, depth: int) -> Any:
        if depth > 5:
            return node
        if isinstance(node, list):
            if not node:
                return node
            if len(node) >= 2:
                # Mutate one item in the array to test defensive null/missing handling
                target_idx = rng.randrange(len(node))
                node[target_idx] = _mutate(node[target_idx], depth + 1)
                if depth >= 1 and rng.random() < 0.25 and isinstance(node[0], dict):
                    # Occasionally inject an empty list inside a nested record
                    list_keys = [k for k, v in node[0].items() if isinstance(v, list)]
                    if list_keys:
                        node[target_idx][rng.choice(list_keys)] = []
            else:
                node[0] = _mutate(node[0], depth + 1)
            return node
        if isinstance(node, dict) and len(node) >= 2:
            keys = list(node.keys())
            # Prefer mutating non-primary-key optional fields first
            non_id_keys = [k for k in keys if k.lower() not in {"id", "_id", "uuid", "key"}]
            pool = non_id_keys if non_id_keys else keys
            k = rng.choice(pool)
            val = node[k]
            if isinstance(val, list) and rng.random() < 0.5:
                node[k] = []
            elif isinstance(val, dict) and rng.random() < 0.5:
                node[k] = _mutate(val, depth + 1)
            else:
                if rng.random() < 0.65:
                    node[k] = None
                else:
                    del node[k]
            return node
        return node

    return _mutate(mutated, 0)
