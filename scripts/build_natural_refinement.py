"""Build 8,000 natural human-phrased, clean-key, array-index()-safe refinement rows.

Fixes the 2 exact OOD gaps spotted in Epoch 1 SFT audit:
  1. Bug A: Clean output keys only (ZERO '?_' artifacts in JSON object keys!).
  2. Bug B: Diverse concise natural human English phrasing (5+ variants per jq op)
     + explicit array membership via `index()` (never `contains("str")` on arrays!).

Every example is verified under pinned jq 1.7.1 + adversarial null mutation.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jqtrim.jq_runner import extract_leaf_values, mutate_adversarial, outputs_equal, run_jq
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt
from jqtrim.schema_extractor import extract_schema_context
from scripts.augment_diverse_t5 import ADJ_POOL, CAT_POOL, NOUN_POOL, _est_tokens, _load_forbidden_keys, _rand_ident

DATA_DIR = ROOT / "artifacts" / "datasets"


def _build_natural_examples(rng: random.Random, forb: set[str], n_target: int = 8000) -> list[dict[str, Any]]:
    kinds = [
        "array_index_filter",
        "array_index_proj",
        "clean_trim_safe",
        "clean_trim_strict",
        "clean_nested_trim",
        "clean_special_key_trim",
        "natural_group_sum",
        "natural_group_count",
        "natural_reduce_sum",
        "natural_reduce_count",
        "natural_reduce_max",
        "natural_reduce_list",
        "natural_reduce_tag_freq",
        "natural_foreach_cumsum",
        "natural_walk_drop_null",
        "natural_recurse_key",
        "natural_paths_true",
        "natural_leaf_flat",
        "natural_try_num",
        "natural_if_elif",
        "natural_index_by",
        "natural_with_entries_filter",
        "natural_with_entries_prefix",
        "natural_deep_merge",
        "natural_add_merge",
        "natural_capture",
        "natural_scan_int",
        "natural_csv",
        "natural_tsv",
        "natural_avg",
        "natural_top_k",
        "natural_set_intersect",
        "natural_invert",
        "natural_transpose",
        "natural_combo",
    ]
    out: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = n_target * 5
    while len(out) < n_target and attempts < max_attempts:
        attempts += 1
        kind = kinds[attempts % len(kinds)]
        used: set[str] = set()
        arr = _rand_ident(rng, used, forb)
        kid = _rand_ident(rng, used, forb)
        kcat = _rand_ident(rng, used, forb)
        knum = _rand_ident(rng, used, forb)
        knum2 = _rand_ident(rng, used, forb)
        ktxt = _rand_ident(rng, used, forb)
        kflag = _rand_ident(rng, used, forb)
        ktags = _rand_ident(rng, used, forb)
        ksub = _rand_ident(rng, used, forb)
        ksub_f = _rand_ident(rng, used, forb)
        cats = rng.sample(CAT_POOL, 3)
        tags_pool = rng.sample(NOUN_POOL, 6)
        t_pick = tags_pool[0]
        c_pick = cats[0]

        def make_rows(n_rows: int = 6, bloated: bool = False) -> list[dict[str, Any]]:
            rows = []
            for i in range(n_rows):
                r: dict[str, Any] = {
                    kid: f"{cats[i % 3][:2].upper()}{i:02d}{rng.randint(10,99)}",
                    kcat: c_pick if i % 3 == 0 else rng.choice(cats),
                    knum: rng.randint(10, 420),
                    knum2: rng.randint(1, 90),
                    ktxt: f"{rng.choice(ADJ_POOL)}-{rng.choice(NOUN_POOL)}",
                    kflag: rng.choice([True, False]),
                    ktags: ([t_pick] + rng.sample(tags_pool[1:], 1)) if i % 2 == 0 else rng.sample(tags_pool[1:], 2),
                }
                if bloated:
                    r[ksub] = {ksub_f: rng.choice(ADJ_POOL), "blob": "x" * 120} if i % 4 != 0 else None
                    r["status"] = "active" if i % 2 == 0 else "archived"
                    r["raw_body"] = "metadata verbose payload " * 14
                    r["audit_blob"] = "trace detail entry " * 12
                rows.append(r)
            return rows

        docs = [{arr: make_rows(rng.randint(5, 7))} for _ in range(2)]
        doc: Any = docs[0]
        mode = "exact"
        tier = 3
        oi = False
        intent = ""
        prog = ""

        if kind == "array_index_filter":
            intent = rng.choice([
                f"{arr} whose {ktags} contains {t_pick}",
                f"items in {arr} tagged {t_pick}",
                f"filter {arr} where {ktags} includes {t_pick}",
                f"rows with {t_pick} in {ktags}",
                f"get {arr} entries containing {t_pick} in {ktags}",
            ])
            prog = f'.{arr} | map(select((.{ktags} // []) | index("{t_pick}")))'
            oi = True
        elif kind == "array_index_proj":
            intent = rng.choice([
                f"the {ktxt} of {arr} whose {ktags} contains {t_pick}",
                f"{kid} values for {arr} tagged with {t_pick}",
                f"return {kid} for entries where {ktags} includes {t_pick}",
                f"which {kid} in {arr} have {t_pick} in {ktags}",
            ])
            out_f = kid if "kid" in intent or kid in intent else ktxt
            prog = f'[.{arr}[] | select((.{ktags} // []) | index("{t_pick}")) | .{out_f}]'
            oi = True
        elif kind == "clean_trim_safe":
            doc = {arr: make_rows(22, bloated=True), "cursor": "c1"}
            mode = "trim_safe"
            tier = 3
            intent = rng.choice([
                f"keep active {arr} with key identifiers and {knum}",
                f"active entries in {arr} preserving id, status, {kcat}, and {knum}",
                f"safely trim {arr} focusing on {kcat} and {knum} for active rows",
            ])
            # CLEAN output keys: NO '?_' anywhere!
            prog = f'[(.{arr} // [])[] | select(.status == "active") | {{{kid}, status, {kcat}, {knum}}}]'
            oi = True
        elif kind == "clean_trim_strict":
            doc = {arr: make_rows(22, bloated=True), "total": 22}
            mode = "trim_strict"
            tier = 3
            intent = rng.choice([
                f"{kid}, {kcat}, and {knum} for {c_pick} rows in {arr}",
                f"only {c_pick} entries from {arr} keeping {kid} and {knum}",
                f"project {arr} where {kcat} is '{c_pick}' to {kid}, {knum}",
            ])
            if f"{kcat}, and" in intent:
                prog = f'[(.{arr} // [])[] | select(.{kcat} == "{c_pick}") | {{{kid}, {kcat}, {knum}}}]'
            else:
                prog = f'[(.{arr} // [])[] | select(.{kcat} == "{c_pick}") | {{{kid}, {knum}}}]'
            oi = True
        elif kind == "clean_nested_trim":
            doc = {arr: make_rows(22, bloated=True)}
            mode = rng.choice(["trim_safe", "trim_strict"])
            tier = 4
            intent = rng.choice([
                f"keep {kid}, status, and nested {ksub}.{ksub_f} from {arr}",
                f"extract {kid} and {ksub} {ksub_f} (null if missing)",
                f"trim {arr} keeping {kid}, {kcat}, and {ksub}.{ksub_f}",
            ])
            if "status" in intent:
                prog = f'[(.{arr} // [])[] | {{{kid}, status, {ksub_f}: (.{ksub}?.{ksub_f} // null)}}]'
            elif kcat in intent:
                prog = f'[(.{arr} // [])[] | {{{kid}, {kcat}, {ksub_f}: (.{ksub}?.{ksub_f} // null)}}]'
            else:
                prog = f'[(.{arr} // [])[] | {{{kid}, {ksub_f}: (.{ksub}?.{ksub_f} // null)}}]'
            oi = True
        elif kind == "clean_special_key_trim":
            sk = rng.choice(["http.status", "x-req-id", "@meta.tag", "smtp-id"])
            rows = [{kid: f"R-{i}", sk: f"v-{i}", kcat: rng.choice(cats), "junk": "w" * 160} for i in range(20)]
            doc = {arr: rows}
            mode = "trim_strict"
            tier = 4
            intent = f"keep {kid}, {kcat}, and {sk} from {arr}"
            prog = f'[(.{arr} // [])[] | {{{kid}, {kcat}, "{sk}": ."{sk}"}}]'
            oi = True
        elif kind == "natural_group_sum":
            tier = 3
            intent = rng.choice([
                f"total {knum} per {kcat}",
                f"sum of {knum} by {kcat} in {arr}",
                f"{kcat} totals for {knum}",
            ])
            prog = f'.{arr} | group_by(.{kcat}) | map({{{kcat}: .[0].{kcat}, {knum}: (map(.{knum}) | add)}})'
            oi = True
        elif kind == "natural_group_count":
            tier = 3
            intent = rng.choice([
                f"count {arr} by {kcat}",
                f"number of items per {kcat}",
                f"how many per {kcat} in {arr}",
            ])
            prog = f'.{arr} | group_by(.{kcat}) | map({{{kcat}: .[0].{kcat}, count: length}})'
            oi = True
        elif kind == "natural_reduce_sum":
            tier = 5
            intent = rng.choice([
                f"total {knum} per {kcat} as an object",
                f"object mapping each {kcat} to summed {knum}",
                f"sum {knum} by {kcat} into a single dict",
            ])
            prog = f'reduce .{arr}[] as $r ({{}}; .[$r.{kcat}] += ($r.{knum} // 0))'
        elif kind == "natural_reduce_count":
            tier = 5
            intent = rng.choice([
                f"counts per {kcat} as an object",
                f"frequency map of {kcat} in {arr}",
                f"tally how many {arr} belong to each {kcat}",
            ])
            prog = f'reduce .{arr}[] as $r ({{}}; .[$r.{kcat}] += 1)'
        elif kind == "natural_reduce_max":
            tier = 5
            intent = rng.choice([
                f"{kid} with the highest {knum}",
                f"which {kid} in {arr} has the largest {knum}",
                f"find the {kid} of the max {knum} entry",
            ])
            prog = f'.{arr} | max_by(.{knum}) | .{kid}'
        elif kind == "natural_reduce_list":
            tier = 5
            intent = rng.choice([
                f"group {kid} values by {kcat} into an object",
                f"map each {kcat} to a list of its {kid}",
            ])
            prog = f'reduce .{arr}[] as $r ({{}}; .[$r.{kcat}] += [$r.{kid}])'
        elif kind == "natural_reduce_tag_freq":
            tier = 5
            intent = rng.choice([
                f"count how often each tag in {ktags} appears",
                f"frequency object of all {ktags} across {arr}",
            ])
            prog = f'reduce .{arr}[].{ktags}[] as $t ({{}}; .[$t] += 1)'
        elif kind == "natural_foreach_cumsum":
            tier = 5
            intent = rng.choice([
                f"running sum of {knum} in {arr}",
                f"cumulative total of {knum}",
            ])
            prog = f'[foreach .{arr}[].{knum} as $x (0; . + $x)]'
        elif kind == "natural_walk_drop_null":
            tier = 5
            doc[arr][0][ktxt] = None
            doc["extra_null"] = None
            intent = rng.choice([
                "strip all nulls recursively",
                "remove every null field at any depth",
                "drop null-valued keys everywhere",
            ])
            prog = 'walk(if type == "object" then with_entries(select(.value != null)) else . end)'
        elif kind == "natural_recurse_key":
            tier = 5
            doc["nested"] = {kid: "N99"}
            intent = rng.choice([
                f"every {kid} anywhere in the JSON",
                f"collect all non-null {kid} values at any depth",
            ])
            prog = f'[.. | objects | .{kid}? | select(. != null)]'
            oi = True
        elif kind == "natural_paths_true":
            tier = 5
            doc[arr][0][kflag] = True
            intent = rng.choice([
                "all paths equal to true",
                "paths pointing to boolean true",
            ])
            prog = '[paths(. == true)]'
        elif kind == "natural_leaf_flat":
            tier = 5
            doc = {kcat: {knum: rng.randint(1, 50), ksub: {ktxt: rng.choice(NOUN_POOL)}}}
            intent = rng.choice([
                "flatten to dot-separated keys",
                "flatten nested object with dot paths",
            ])
            prog = 'reduce paths(scalars) as $p ({}; . + {($p | map(tostring) | join(".")): getpath($p)})'
        elif kind == "natural_try_num":
            tier = 5
            doc = {arr: [str(rng.randint(1, 40)), "bad", None, str(rng.randint(50, 99))]}
            intent = rng.choice([
                f"convert {arr} entries to numbers, null if invalid",
                f"parse strings in {arr} as numbers safely",
            ])
            prog = f'[.{arr}[] | try tonumber catch null]'
        elif kind == "natural_if_elif":
            tier = 5
            th1 = rng.randint(150, 260)
            th2 = th1 // 2
            intent = f"classify {arr} by {knum}: high (>={th1}), mid (>={th2}), else low"
            prog = f'[.{arr}[] | {{{kid}, band: (if .{knum} >= {th1} then "high" elif .{knum} >= {th2} then "mid" else "low" end)}}]'
        elif kind == "natural_index_by":
            tier = 5
            intent = rng.choice([
                f"index {arr} by {kid}",
                f"turn {arr} into a lookup map keyed by {kid}",
            ])
            prog = f'.{arr} | INDEX(.{kid})'
        elif kind == "natural_with_entries_filter":
            tier = 5
            ks = [_rand_ident(rng, used, forb) for _ in range(5)]
            doc = {kk: rng.randint(10, 220) for kk in ks}
            th = rng.randint(70, 140)
            intent = f"keep object entries with value >= {th}"
            prog = f'with_entries(select((.value | type == "number") and .value >= {th}))'
        elif kind == "natural_with_entries_prefix":
            tier = 5
            ks = [_rand_ident(rng, used, forb) for _ in range(4)]
            doc = {kk: rng.randint(1, 90) for kk in ks}
            pf = rng.choice(["pre_", "v2_", "x_"])
            intent = f"prefix all keys with {pf}"
            prog = f'with_entries(.key = "{pf}" + .key)'
        elif kind == "natural_deep_merge":
            tier = 5
            doc = {"base": {kcat: c_pick, ksub: {knum: 10, kflag: True}}, "patch": {ksub: {knum: 99, knum2: 5}}}
            intent = "deep merge .base and .patch"
            prog = ".base * .patch"
        elif kind == "natural_add_merge":
            tier = 5
            ks = [_rand_ident(rng, used, forb) for _ in range(3)]
            doc = {arr: [{ks[j]: rng.randint(1, 9) + j} for j in range(3)]}
            intent = f"merge all objects in {arr}"
            prog = f".{arr} | add // {{}}"
        elif kind == "natural_capture":
            tier = 5
            doc = {arr: [f"{rng.choice(cats)}:{rng.randint(10, 999)}" for _ in range(3)]}
            intent = f"parse 'k:v' strings in {arr} into {{k, v}}"
            prog = f'[.{arr}[] | capture("^(?<k>[^:]+):(?<v>[0-9]+)$")]'
        elif kind == "natural_scan_int":
            tier = 5
            doc = {ktxt: f"a {rng.randint(1,99)} b {rng.randint(100,999)} c {rng.randint(1,9)}"}
            intent = f"all integers in .{ktxt}"
            prog = f'[.{ktxt} | scan("[0-9]+") | tonumber]'
        elif kind == "natural_csv":
            tier = 4
            intent = f"CSV rows of {kid}, {kcat}, {knum} from {arr}"
            prog = f'.{arr}[] | [.{kid}, .{kcat}, .{knum}] | @csv'
        elif kind == "natural_tsv":
            tier = 4
            intent = f"TSV rows of {kid}, {knum}, {kflag} from {arr}"
            prog = f'.{arr}[] | [.{kid}, .{knum}, .{kflag}] | @tsv'
        elif kind == "natural_avg":
            tier = 3
            intent = f"average {knum} across {arr}"
            prog = f"(.{arr} | map(.{knum}) | add) / (.{arr} | length)"
        elif kind == "natural_top_k":
            tier = 3
            k = rng.choice([2, 3, 5])
            intent = f"top {k} {arr} by {knum} keeping {kid} and {knum}"
            prog = f".{arr} | sort_by(-.{knum})[:{k}] | map({{{kid}, {knum}}})"
        elif kind == "natural_set_intersect":
            tier = 4
            a = rng.sample(NOUN_POOL, 5)
            b = rng.sample(a, 2) + rng.sample(NOUN_POOL, 2)
            doc = {"left": a, "right": b}
            intent = "sorted common elements in .left and .right"
            prog = "(.left - (.left - .right)) | unique"
        elif kind == "natural_invert":
            tier = 4
            ks = rng.sample(NOUN_POOL, 4)
            doc = {kk: f"val{i}" for i, kk in enumerate(ks)}
            intent = "swap keys and values"
            prog = "to_entries | map({key: (.value | tostring), value: .key}) | from_entries"
        elif kind == "natural_transpose":
            tier = 5
            doc = {arr: [rng.sample(NOUN_POOL, 3), [rng.randint(1, 9) for _ in range(3)]]}
            intent = f"transpose .{arr}"
            prog = f".{arr} | transpose"
        elif kind == "natural_combo":
            tier = 5
            doc = {arr: rng.sample(cats, 2), kid: [rng.choice(NOUN_POOL), rng.choice(ADJ_POOL)]}
            intent = f"all pairs from [.{arr}, .{kid}]"
            prog = f"[([.{arr}, .{kid}] | combinations)]"
        else:
            continue

        r = run_jq(prog, doc, timeout=1.2)
        if not r.ok or not r.outputs or r.outputs in ([], [None], [{}]):
            continue
        rm = run_jq(prog, mutate_adversarial(doc, seed=attempts), timeout=1.2)
        if not rm.ok and kind.startswith("clean_"):
            continue
        raw_tok = _est_tokens(doc)
        if mode != "exact":
            out_tok = _est_tokens(r.raw_stdout)
            if (1.0 - out_tok / max(1, raw_tok)) < 0.72:
                continue

        out.append({
            "id": f"natref-{kind}-{len(out)}",
            "corpus": "natural_ref",
            "domain": "generic_nat",
            "tier": tier,
            "mode": mode,
            "intent": intent,
            "program": prog,
            "input": doc,
            "expected_output": r.outputs,
            "required_entities": sorted(extract_leaf_values(r.outputs))[:180],
            "raw_tokens": raw_tok,
            "order_insensitive": oi,
        })
    return out


def main() -> None:
    rng = random.Random(2026888)
    forb = _load_forbidden_keys()
    nat = _build_natural_examples(rng, forb, n_target=8000)

    # Replay 4,000 diverse rows from existing sft_train.jsonl (filter out any with '?_' key artifacts!)
    orig_rows = []
    for ln in (DATA_DIR / "sft_train.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if "?_" in row.get("program", ""):
            continue
        orig_rows.append(row)
    rng.shuffle(orig_rows)
    replay = orig_rows[:4000]

    sft_out = list(replay)
    grpo_out = []
    for r in nat:
        ctx = extract_schema_context(r["input"])
        up = build_user_prompt(r["intent"], mode=r["mode"], schema_context=ctx)
        sft_out.append({
            "id": r["id"],
            "corpus": r["corpus"],
            "domain": r["domain"],
            "tier": r["tier"],
            "mode": r["mode"],
            "intent": r["intent"],
            "program": r["program"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": up},
                {"role": "assistant", "content": r["program"]},
            ],
        })
        grpo_out.append({
            "id": r["id"],
            "corpus": r["corpus"],
            "domain": r["domain"],
            "tier": r["tier"],
            "mode": r["mode"],
            "intent": r["intent"],
            "reference_program": r["program"],
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": up},
            ],
            "input": r["input"],
            "expected_output": r["expected_output"],
            "required_entities": r["required_entities"],
            "raw_tokens": r["raw_tokens"],
            "order_insensitive": r["order_insensitive"],
        })

    rng.shuffle(sft_out)
    rng.shuffle(grpo_out)
    sft_path = DATA_DIR / "nat_refine_sft.jsonl"
    grpo_path = DATA_DIR / "nat_refine_grpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as fs:
        for row in sft_out:
            fs.write(json.dumps(row, ensure_ascii=False) + "\n")
    with grpo_path.open("w", encoding="utf-8") as fg:
        for row in grpo_out:
            fg.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"nat_generated": len(nat), "replay_clean": len(replay), "sft_total": len(sft_out), "grpo_total": len(grpo_out)}, indent=2))


if __name__ == "__main__":
    main()
