"""Assemble Corpora A–E (~48K–55K execution-verified rows) + val_internal.jsonl.

Designed to run fast on Colab CPU (or local machine) using pinned jq 1.7.1.
Outputs:
  artifacts/datasets/sft_train.jsonl
  artifacts/datasets/grpo_train.jsonl
  artifacts/datasets/val_internal.jsonl
  artifacts/datasets/dataset_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

# Ensure repo root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jqtrim.jq_runner import (
    extract_leaf_values,
    get_jq_version,
    mutate_adversarial,
    run_jq,
)
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt
from jqtrim.schema_extractor import extract_schema_context
from scripts.t5_synth import build_all_synthetic

DATA_DIR = ROOT / "artifacts" / "datasets"
RAW_APIS_PATH = ROOT / "artifacts" / "raw_apis" / "train_api_payloads.jsonl"

# Keep a strict subset of APIs reserved ONLY for val_internal (never in train!)
VAL_RESERVED_PREFIXES = (
    "github_releases",
    "dockerhub_python",
    "crates_axum",
    "tvmaze_search",
    "openlibrary_subject",
    "k8s_pods_5",
    "stripe_charges_5",
    "jira_search_5",
    "es_logs_4",
)

ID_KEY_CANDIDATES = {"id", "_id", "uid", "uuid", "key", "sid", "sha", "slug", "name", "title", "url", "html_url", "permalink", "status", "state", "error", "conclusion", "instanceid"}


def _est_tokens(obj_or_str: Any) -> int:
    s = obj_or_str if isinstance(obj_or_str, str) else json.dumps(obj_or_str, ensure_ascii=False, separators=(",", ":"))
    return max(1, len(s) // 4)


def _program_skeleton(prog: str) -> str:
    """Coarse AST-like skeleton for deduplicating repetitive templates."""
    s = re.sub(r'"[^"]*"', '"S"', prog)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "N", s)
    s = re.sub(r"\.[A-Za-z_][A-Za-z0-9_]*", ".F", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:120]


def _quote_key(k: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
        return f".{k}"
    return f'.{json.dumps(k)}'


def _field_out_key(k: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
        return k
    return json.dumps(k)


def _collect_flat_leaf_paths(obj: dict[str, Any], prefix: str = "", depth: int = 0) -> list[tuple[str, str, str]]:
    """Return list of (jq_expr_relative, friendly_name, type_name) for scalar leaf paths."""
    out: list[tuple[str, str, str]] = []
    if depth > 2:
        return out
    for k, v in obj.items():
        if v is None:
            continue
        expr = f"{prefix}{_quote_key(k)}" if prefix else _quote_key(k)
        label = f"{prefix.lstrip('.')}.{k}" if prefix else k
        if isinstance(v, (str, int, float, bool)):
            if isinstance(v, str) and len(v) > 120:
                continue  # skip huge blobs when building crisp projections
            tname = "bool" if isinstance(v, bool) else ("num" if isinstance(v, (int, float)) else "str")
            out.append((expr, label.strip("."), tname))
        elif isinstance(v, dict) and len(out) < 40:
            sub = _collect_flat_leaf_paths(v, prefix=f"{expr}?", depth=depth + 1)
            out.extend(sub)
    return out


def _find_array_targets(data: Any) -> list[tuple[str, list[dict[str, Any]]]]:
    """Locate primary list-of-dicts containers inside a real API JSON payload."""
    targets: list[tuple[str, list[dict[str, Any]]]] = []
    if isinstance(data, list) and len(data) >= 3 and sum(1 for x in data[:10] if isinstance(x, dict)) >= 3:
        targets.append((".", [x for x in data if isinstance(x, dict)]))
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and len(v) >= 3 and sum(1 for x in v[:10] if isinstance(x, dict)) >= 3:
                targets.append((f"({_quote_key(k)} // [])", [x for x in v if isinstance(x, dict)]))
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, list) and len(v2) >= 3 and sum(1 for x in v2[:10] if isinstance(x, dict)) >= 3:
                        targets.append((f"({_quote_key(k)}?.{_quote_key(k2).lstrip('.')} // [])", [x for x in v2 if isinstance(x, dict)]))
    return targets[:3]


def _make_safe_key_expr(k: str) -> str:
    return f'.{k}' if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k) else f'.{json.dumps(k)}'


def _generate_tasks_for_payload(
    rec: dict[str, Any],
    rng: random.Random,
    max_tasks: int = 120,
    is_val: bool = False,
) -> list[dict[str, Any]]:
    """Auto-synthesize diverse, execution-verified trim_strict / trim_safe / exact tasks from a real payload."""
    data = rec["data"]
    name = rec["name"]
    domain = rec.get("source", "live_api")
    if domain == "live_api":
        domain = name.split("_")[0]
    raw_bytes = len(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    raw_tokens = _est_tokens(data)
    schema_ctx = extract_schema_context(data)
    targets = _find_array_targets(data)
    out: list[dict[str, Any]] = []

    def _try_add(intent: str, mode: str, prog: str, tier: int, require_compression: bool = False) -> None:
        if len(out) >= max_tasks:
            return
        res = run_jq(prog, data, timeout=1.5)
        if not res.ok or not res.outputs:
            return
        out_tokens = _est_tokens(res.raw_stdout)
        if mode != "exact" and require_compression:
            comp_ratio = 1.0 - (out_tokens / max(1, raw_tokens))
            if comp_ratio < 0.35:
                return
        # Check non-empty / informative output
        if res.outputs in ([], [None], [{}], [0]):
            return
        # Check adversarial null-safety copy!
        mut = mutate_adversarial(data, seed=abs(hash((name, intent))) % 100000)
        res_m = run_jq(prog, mut, timeout=1.5)
        if not res_m.ok:
            return
        leaves = sorted(extract_leaf_values(res.outputs))[:180]
        out.append({
            "id": f"api-{name}-{len(out)}",
            "corpus": "real_api",
            "domain": domain,
            "tier": tier,
            "mode": mode,
            "intent": intent,
            "program": prog,
            "schema_context": schema_ctx,
            "input": data if (is_val or len(out) < 40) else None,
            "keep_input_for_grpo": (len(out) < 45) and (raw_bytes <= 180_000),
            "expected_output": res.outputs if is_val else None,
            "required_entities": leaves,
            "raw_tokens": raw_tokens,
            "ref_output_tokens": out_tokens,
            "order_insensitive": (mode != "exact" and "sort_by" not in prog),
        })

    if not targets:
        # Dict/object payload: extract keys, leaf projections, counts
        if isinstance(data, dict) and len(data) >= 3:
            _try_add("List all top-level keys", "exact", "keys", tier=1)
            leaves = _collect_flat_leaf_paths(data)
            if len(leaves) >= 3:
                for _ in range(min(10, max_tasks)):
                    chosen = rng.sample(leaves, k=min(len(leaves), rng.randint(2, 4)))
                    proj = ", ".join(
                        f'{_field_out_key(lbl.split(".")[-1])}: ({expr} // null)'
                        for expr, lbl, _ in chosen
                    )
                    lbls = ", ".join(lbl for _, lbl, _ in chosen)
                    _try_add(f"Extract only {lbls} from the response", "trim_strict", "{" + proj + "}", tier=2, require_compression=True)
        return out

    # Array-of-objects payloads (vast majority of real MCP/REST APIs!)
    for arr_expr, rows in targets:
        base_iter = ".[]" if arr_expr == "." else f"{arr_expr}[]"
        base_arr = "." if arr_expr == "." else arr_expr
        sample_row = rows[0]
        # Gather union of keys across first 12 rows
        merged_leaf_map: dict[str, tuple[str, str, str]] = {}
        for r in rows[:12]:
            for expr, lbl, tname in _collect_flat_leaf_paths(r):
                if lbl not in merged_leaf_map:
                    merged_leaf_map[lbl] = (expr, lbl, tname)
        all_leaves = list(merged_leaf_map.values())
        if len(all_leaves) < 2:
            continue

        # Identify candidate id/name/status keys for trim_safe
        safe_leaves = [lf for lf in all_leaves if lf[1].split(".")[-1].lower() in ID_KEY_CANDIDATES][:3]
        str_leaves = [lf for lf in all_leaves if lf[2] == "str"]
        num_leaves = [lf for lf in all_leaves if lf[2] == "num"]
        bool_leaves = [lf for lf in all_leaves if lf[2] == "bool"]

        # 1. Exact count
        _try_add(
            f"Count total items in {'the array' if arr_expr == '.' else arr_expr}",
            "exact",
            f"{base_arr} | length",
            tier=1,
        )

        # 2. Diverse trim_strict projections (2 to 5 fields)
        n_proj = 18 if not is_val else 4
        for _ in range(n_proj):
            k_pick = min(len(all_leaves), rng.randint(2, 5))
            chosen = rng.sample(all_leaves, k=k_pick)
            seen_names: set[str] = set()
            proj_parts = []
            lbls = []
            for expr, lbl, _ in chosen:
                ok_key = lbl.replace(".", "_")
                if ok_key in seen_names:
                    continue
                seen_names.add(ok_key)
                proj_parts.append(f'{_field_out_key(ok_key)}: ({expr} // null)')
                lbls.append(lbl)
            if len(proj_parts) < 2:
                continue
            prog = f"[{base_iter} | {{{', '.join(proj_parts)}}}]"
            _try_add(
                f"Project each item keeping only {', '.join(lbls)}",
                "trim_strict",
                prog,
                tier=2,
                require_compression=True,
            )

        # 3. trim_safe projections (intent fields + primary ids)
        n_safe = 14 if not is_val else 4
        for _ in range(n_safe):
            intent_picks = rng.sample(all_leaves, k=min(len(all_leaves), rng.randint(1, 3)))
            combined = list({lf[1]: lf for lf in (safe_leaves + intent_picks)}.values())[:6]
            seen_names = set()
            proj_parts = []
            for expr, lbl, _ in combined:
                ok_key = lbl.replace(".", "_")
                if ok_key in seen_names:
                    continue
                seen_names.add(ok_key)
                proj_parts.append(f'{_field_out_key(ok_key)}: ({expr} // null)')
            if len(proj_parts) < 2:
                continue
            prog = f"[{base_iter} | {{{', '.join(proj_parts)}}}]"
            lbls = ", ".join(lf[1] for lf in intent_picks)
            _try_add(
                f"Safely trim the payload focusing on {lbls} while keeping key identifiers",
                "trim_safe",
                prog,
                tier=2,
                require_compression=True,
            )

        # 4. Equality filter + projection on string / bool / categorical fields
        for expr, lbl, _ in str_leaves[:10]:
            vals = []
            for r in rows[:20]:
                vr = run_jq(f"{expr} // empty", r, timeout=0.5)
                if vr.ok and vr.outputs and isinstance(vr.outputs[0], str) and 1 <= len(vr.outputs[0]) <= 36:
                    vals.append(vr.outputs[0])
            uniq = Counter(vals)
            if not (2 <= len(uniq) <= 15):
                continue
            val = uniq.most_common(2)[-1][0]
            val_j = json.dumps(val)
            picks = rng.sample(all_leaves, k=min(len(all_leaves), 3))
            proj = ", ".join(f'{_field_out_key(l.replace(".","_"))}: ({e} // null)' for e, l, _ in picks)
            plbls = ", ".join(l for _, l, _ in picks)
            mode = rng.choice(["trim_strict", "trim_safe"])
            _try_add(
                f"Filter items where {lbl} is {val_j} and keep {plbls}",
                mode,
                f"[{base_iter} | select(({expr} // null) == {val_j}) | {{{proj}}}]",
                tier=3,
                require_compression=True,
            )
            # Group-by count!
            _try_add(
                f"Count items grouped by {lbl}",
                "exact",
                f"{base_arr} | group_by({expr} // null) | map({{value: (.[0] | {expr} // null), count: length}})",
                tier=3,
            )

        # 5. Bool filter + projection
        for expr, lbl, _ in bool_leaves[:6]:
            target_b = rng.choice(["true", "false"])
            picks = rng.sample(all_leaves, k=min(len(all_leaves), 3))
            proj = ", ".join(f'{_field_out_key(l.replace(".","_"))}: ({e} // null)' for e, l, _ in picks)
            plbls = ", ".join(l for _, l, _ in picks)
            _try_add(
                f"Return items where {lbl} is {target_b} with {plbls}",
                "trim_strict",
                f"[{base_iter} | select(({expr} // false) == {target_b}) | {{{proj}}}]",
                tier=3,
                require_compression=True,
            )

        # 6. Numeric comparisons & Top-K sorting
        for expr, lbl, _ in num_leaves[:8]:
            vals = []
            for r in rows[:20]:
                vr = run_jq(f"{expr} // empty", r, timeout=0.5)
                if vr.ok and vr.outputs and isinstance(vr.outputs[0], (int, float)) and not isinstance(vr.outputs[0], bool):
                    vals.append(vr.outputs[0])
            if len(vals) < 4:
                continue
            vals_s = sorted(vals)
            med = vals_s[len(vals_s) // 2]
            top_k = rng.choice([3, 5, 10])
            picks = rng.sample(all_leaves, k=min(len(all_leaves), 3))
            proj = ", ".join(f'{_field_out_key(l.replace(".","_"))}: ({e} // null)' for e, l, _ in picks)
            plbls = ", ".join(l for _, l, _ in picks)
            _try_add(
                f"Return items where {lbl} > {med} with {plbls}",
                "trim_strict",
                f"[{base_iter} | select((({expr} // 0) | if type == \"number\" then . else 0 end) > {med}) | {{{proj}}}]",
                tier=3,
                require_compression=True,
            )
            _try_add(
                f"Top {top_k} items sorted by {lbl} descending keeping {plbls}",
                "trim_strict",
                f"{base_arr} | sort_by(-(({expr} // 0) | if type == \"number\" then . else 0 end))[:{top_k}] | map({{{proj}}})",
                tier=4,
                require_compression=True,
            )
            _try_add(
                f"Sum all numeric {lbl} values",
                "exact",
                f"[ {base_iter} | {expr} | numbers ] | add // 0",
                tier=3,
            )

        # 7. Substring / null-check filtering
        for expr, lbl, _ in str_leaves[:4]:
            picks = (safe_leaves[:2] + [(expr, lbl, "str")])[:3]
            proj = ", ".join(f'{_field_out_key(l.replace(".","_"))}: ({e} // null)' for e, l, _ in picks)
            _try_add(
                f"Keep only items where {lbl} is non-null",
                "trim_safe",
                f"[{base_iter} | select(({expr} // null) != null) | {{{proj}}}]",
                tier=3,
                require_compression=True,
            )

        # 8. Unique values & reduce histogram (T5)
        for expr, lbl, _ in str_leaves[:4]:
            _try_add(
                f"Return sorted unique non-null values of {lbl}",
                "exact",
                f"[{base_iter} | {expr} | strings] | unique",
                tier=3,
            )
            _try_add(
                f"Build a frequency object counting occurrences of each {lbl} using reduce",
                "exact",
                f'reduce ({base_iter} | {expr} | strings) as $k ({{}}; .[$k] += 1)',
                tier=5,
            )

    return out


def build_corpus_a(target_total: int = 18000, seed: int = 2026001) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream & aggressively stratify gauthierpiarrette/nl2jq (CC-BY-4.0)."""
    rng = random.Random(seed)
    caps = {1: int(target_total * 0.10), 2: int(target_total * 0.25), 3: int(target_total * 0.35), 4: int(target_total * 0.30)}
    by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)
    skel_counts: Counter[tuple[str, str]] = Counter()
    val_candidates: list[dict[str, Any]] = []
    seen_val_domains: set[str] = set()

    print("[corpus A] Streaming gauthierpiarrette/nl2jq...")
    ds = load_dataset("gauthierpiarrette/nl2jq", split="train", streaming=True)
    scanned = 0
    max_scan = 260_000

    for row in ds:
        scanned += 1
        if scanned > max_scan:
            break
        if all(len(by_tier[t]) >= caps[t] for t in caps) and len(val_candidates) >= 240:
            break

        tier = int(row.get("tier") or 2)
        if tier not in caps:
            continue
        prog = (row.get("program") or "").strip()
        req = (row.get("request") or "").strip()
        doc = row.get("input_doc")
        dom = str(row.get("domain") or "misc")
        if not prog or not req or doc is None:
            continue
        if len(prog) > 260:
            continue

        # Reserve 240 diverse items from held-out families for internal val
        fam = str(row.get("family") or "")
        if len(val_candidates) < 240 and fam and int(hashlib.md5(fam.encode()).hexdigest()[:4], 16) % 25 == 0:
            res_v = run_jq(prog, doc, timeout=1.0)
            if res_v.ok and res_v.outputs:
                val_candidates.append({
                    "id": f"val-nl2jq-{len(val_candidates)}",
                    "corpus": "nl2jq",
                    "domain": dom,
                    "tier": tier,
                    "mode": "exact",
                    "intent": req,
                    "program": prog,
                    "input": doc,
                    "expected_output": res_v.outputs,
                    "order_insensitive": False,
                })
                seen_val_domains.add(fam)
            continue

        if fam in seen_val_domains:
            continue
        if len(by_tier[tier]) >= caps[tier]:
            continue

        skel = (_program_skeleton(prog), dom)
        if skel_counts[skel] >= 18:
            continue

        res = run_jq(prog, doc, timeout=1.0)
        if not res.ok or not res.outputs:
            continue

        skel_counts[skel] += 1
        by_tier[tier].append({
            "id": f"nl2jq-t{tier}-{len(by_tier[tier])}",
            "corpus": "nl2jq",
            "domain": dom,
            "tier": tier,
            "mode": "exact",
            "intent": req,
            "program": prog,
            "input": doc,
            "expected_output": res.outputs,
            "order_insensitive": False,
        })

        if scanned % 40000 == 0:
            counts = {t: len(by_tier[t]) for t in sorted(caps)}
            print(f"[corpus A] scanned={scanned} counts={counts} val={len(val_candidates)}")

    train_a = []
    for t in sorted(caps):
        train_a.extend(by_tier[t])
    rng.shuffle(train_a)
    print(f"[corpus A] done: train={len(train_a)} val={len(val_candidates)} scanned={scanned}")
    return train_a, val_candidates


def build_corpus_b(target_train: int = 14000, seed: int = 2026002) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate execution-verified tasks from scraped live REST APIs & enterprise fixtures."""
    rng = random.Random(seed)
    if not RAW_APIS_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_APIS_PATH}. Run scripts/scrape_real_apis.py first.")

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    payloads = [json.loads(line) for line in RAW_APIS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng.shuffle(payloads)

    train_payloads = [p for p in payloads if not any(p["name"].startswith(pref) for pref in VAL_RESERVED_PREFIXES)]
    val_payloads = [p for p in payloads if any(p["name"].startswith(pref) for pref in VAL_RESERVED_PREFIXES)]

    print(f"[corpus B] Processing {len(train_payloads)} train payloads & {len(val_payloads)} val-reserved payloads...")
    per_payload_cap = max(90, (target_train // max(1, len(train_payloads))) + 45)
    for p in train_payloads:
        tasks = _generate_tasks_for_payload(p, rng, max_tasks=per_payload_cap, is_val=False)
        train_recs.extend(tasks)

    for p in val_payloads:
        tasks = _generate_tasks_for_payload(p, rng, max_tasks=45, is_val=True)
        val_recs.extend(tasks)

    rng.shuffle(train_recs)
    train_recs = train_recs[:target_train]
    rng.shuffle(val_recs)
    val_recs = [r for r in val_recs if r["mode"] != "exact"][:300]
    print(f"[corpus B] done: train={len(train_recs)} val_trim={len(val_recs)}")
    return train_recs, val_recs


def _to_sft_row(rec: dict[str, Any]) -> dict[str, Any]:
    ctx = rec.get("schema_context")
    if ctx is None:
        ctx = extract_schema_context(rec["input"])
    user_prompt = build_user_prompt(
        intent=rec["intent"],
        mode=rec["mode"],
        schema_context=ctx,
    )
    return {
        "id": rec["id"],
        "corpus": rec["corpus"],
        "domain": rec.get("domain", ""),
        "tier": rec.get("tier", 3),
        "mode": rec["mode"],
        "intent": rec["intent"],
        "program": rec["program"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": rec["program"]},
        ],
    }


def _to_grpo_row(rec: dict[str, Any]) -> dict[str, Any] | None:
    if rec.get("input") is None:
        return None
    ctx = rec.get("schema_context")
    if ctx is None:
        ctx = extract_schema_context(rec["input"])
    user_prompt = build_user_prompt(
        intent=rec["intent"],
        mode=rec["mode"],
        schema_context=ctx,
    )
    expected = rec.get("expected_output")
    if expected is None and rec["mode"] == "exact":
        r = run_jq(rec["program"], rec["input"], timeout=1.5)
        if not r.ok:
            return None
        expected = r.outputs
    leaves = rec.get("required_entities")
    if leaves is None and expected is not None:
        leaves = sorted(extract_leaf_values(expected))[:160]
    raw_tokens = rec.get("raw_tokens") or _est_tokens(rec["input"])
    return {
        "id": rec["id"],
        "corpus": rec["corpus"],
        "domain": rec.get("domain", ""),
        "tier": rec.get("tier", 3),
        "mode": rec["mode"],
        "intent": rec["intent"],
        "reference_program": rec["program"],
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "input": rec["input"],
        "expected_output": expected,
        "required_entities": leaves or [],
        "raw_tokens": raw_tokens,
        "order_insensitive": bool(rec.get("order_insensitive", False)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-a", type=int, default=18000)
    parser.add_argument("--target-b", type=int, default=14000)
    parser.add_argument("--grpo-max", type=int, default=16000)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[build] Using jq version: {get_jq_version()}")

    a_train, a_val = build_corpus_a(target_total=args.target_a)
    b_train, b_val = build_corpus_b(target_train=args.target_b)
    print("[corpus C/D/E] Generating beyond-grammar T5, jq idioms, and adversarial defensive-jq...")
    c_train, d_train, e_train = build_all_synthetic()
    print(f"[corpus C/D/E] done: C={len(c_train)} D={len(d_train)} E={len(e_train)}")

    # Split 60 T5 items strictly into val_internal
    rng = random.Random(20261229)
    rng.shuffle(c_train)
    c_val = c_train[:60]
    c_train = c_train[60:]

    # Build val_internal (600 items: 240 nl2jq T1-T4 + 60 T5 synth + 300 real-API trim)
    val_internal = a_val[:240] + c_val + b_val[:300]
    val_final: list[dict[str, Any]] = []
    for rec in val_internal:
        gr = _to_grpo_row(rec)
        if gr is not None:
            val_final.append(gr)

    all_sft_source = a_train + b_train + c_train + d_train + e_train
    rng.shuffle(all_sft_source)

    sft_path = DATA_DIR / "sft_train.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in all_sft_source:
            f.write(json.dumps(_to_sft_row(rec), ensure_ascii=False) + "\n")

    # Build GRPO pool focusing on HARD items (T2-T5 + real API compression + adversarial)
    grpo_candidates = [
        r for r in (
            [x for x in a_train if x.get("tier", 1) >= 2]
            + [x for x in b_train if x.get("keep_input_for_grpo")]
            + c_train
            + d_train
            + e_train
        )
        if r.get("input") is not None
    ]
    rng.shuffle(grpo_candidates)
    grpo_rows: list[dict[str, Any]] = []
    for rec in grpo_candidates:
        if len(grpo_rows) >= args.grpo_max:
            break
        gr = _to_grpo_row(rec)
        if gr is not None:
            grpo_rows.append(gr)

    grpo_path = DATA_DIR / "grpo_train.jsonl"
    with grpo_path.open("w", encoding="utf-8") as f:
        for gr in grpo_rows:
            f.write(json.dumps(gr, ensure_ascii=False) + "\n")

    val_path = DATA_DIR / "val_internal.jsonl"
    with val_path.open("w", encoding="utf-8") as f:
        for vr in val_final:
            f.write(json.dumps(vr, ensure_ascii=False) + "\n")

    summary = {
        "jq_version": get_jq_version(),
        "corpus_counts": {
            "A_nl2jq": len(a_train),
            "B_real_api": len(b_train),
            "C_t5_synth": len(c_train),
            "D_idioms": len(d_train),
            "E_adversarial": len(e_train),
        },
        "sft_train_rows": len(all_sft_source),
        "grpo_train_rows": len(grpo_rows),
        "val_internal_rows": len(val_final),
        "sft_tier_dist": dict(sorted(Counter(r.get("tier") for r in all_sft_source).items())),
        "sft_mode_dist": dict(sorted(Counter(r.get("mode") for r in all_sft_source).items())),
        "grpo_corpus_dist": dict(sorted(Counter(r["corpus"] for r in grpo_rows).items())),
        "grpo_mode_dist": dict(sorted(Counter(r["mode"] for r in grpo_rows).items())),
        "val_mode_dist": dict(sorted(Counter(r["mode"] for r in val_final).items())),
    }
    (DATA_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
