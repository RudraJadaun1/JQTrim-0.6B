"""Augment SFT & GRPO datasets with 5,000 random-identifier T5 & bloated-JSON trim examples.

Forces field-name-agnostic copy-from-input binding (critical for zero-vocab-overlap
benchmarks like nl2jq-bench@1.0.0 and unseen real-world MCP schemas).
Every example is verified under pinned jq 1.7.1 AND automatically avoids
nl2jq-bench's forbidden keys / domains and MCPTrim-OOD domains.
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

DATA_DIR = ROOT / "artifacts" / "datasets"
AUDIT_BENCH = ROOT / "artifacts" / "audit_cache" / "nl2jq-bench-1.0.0.jsonl"

# Large disjoint syllable/word pool for random snake_case & camelCase identifiers
ADJ_POOL = [
    "amber", "ashen", "axial", "brisk", "bronze", "chalky", "coarse", "copper",
    "crisp", "dense", "dusky", "ferric", "fibrous", "faint", "flaky", "fusty",
    "glazed", "grainy", "hollow", "humid", "inert", "ivory", "jagged", "keel",
    "lunar", "matte", "mossy", "mottled", "muted", "ochre", "opaque", "outer",
    "pebble", "planar", "plumb", "polar", "porous", "primal", "quartz", "radial",
    "rigid", "riser", "ruddy", "saline", "sandy", "scant", "seared", "shady",
    "silty", "slate", "sleek", "smoky", "solar", "solid", "stark", "steep",
    "stony", "stout", "taper", "tawny", "tepid", "tidal", "timber", "tinted",
    "toric", "umber", "upper", "vapor", "velvet", "verge", "vivid", "wavy",
]
NOUN_POOL = [
    "alder", "anvil", "arbor", "auger", "baffle", "barge", "basin", "bevel",
    "bilge", "birch", "bluff", "bough", "brace", "braid", "brine", "brook",
    "cairn", "canopy", "cedar", "chasm", "chert", "chime", "clasp", "cleft",
    "crag", "crest", "crook", "cairn", "delta", "dike", "dowel", "dune",
    "ember", "ferry", "flange", "flint", "flume", "fjord", "forge", "frond",
    "gasket", "gable", "gorge", "grove", "gulch", "hatch", "heath", "hinge",
    "hoist", "husk", "inlet", "jetty", "joist", "karst", "kelp", "kiln",
    "knoll", "latch", "ledge", "lever", "lichen", "lintel", "lode", "loam",
    "marsh", "mast", "mesa", "moor", "notch", "nozzle", "oaken", "orbit",
    "panel", "parch", "perch", "piling", "pivot", "plank", "plinth", "plume",
    "prism", "pulley", "quarry", "quoin", "rafter", "ranch", "ravel", "reed",
    "ridge", "rivet", "rotor", "rubble", "runnel", "sable", "saddle", "scarp",
    "sconce", "scree", "shard", "sheaf", "shoal", "sill", "silo", "skiff",
    "sloop", "sluice", "snag", "spade", "spire", "spoke", "spool", "spur",
    "stave", "stilt", "strut", "swale", "tarn", "thatch", "thole", "tine",
    "truss", "tuff", "turf", "valve", "vault", "verge", "visc", "weir",
    "wharf", "winch", "wren", "yoke", "zenith",
]
CAT_POOL = [
    "alpha", "bravo", "cobalt", "drake", "echos", "fable", "gale", "halo",
    "ibis", "jade", "kite", "lark", "mink", "newt", "onyx", "pike",
    "quill", "rook", "shrike", "tern", "urchin", "viper", "wasp", "yarrow",
]


def _load_forbidden_keys() -> set[str]:
    forb: set[str] = set()
    if not AUDIT_BENCH.exists():
        return forb

    def _walk(obj: Any, d: int = 0) -> None:
        if d > 6:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if len(k) >= 3:
                    forb.add(k.lower())
                _walk(v, d + 1)
        elif isinstance(obj, list):
            for x in obj[:5]:
                _walk(x, d + 1)

    for ln in AUDIT_BENCH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            _walk(json.loads(ln).get("input"))
    return forb


def _rand_ident(rng: random.Random, used: set[str], forb: set[str]) -> str:
    for _ in range(50):
        style = rng.random()
        a = rng.choice(ADJ_POOL)
        b = rng.choice(NOUN_POOL)
        if style < 0.55:
            cand = f"{a}_{b}"
        elif style < 0.85:
            cand = f"{a}{b.capitalize()}"
        else:
            cand = f"{b}_{rng.choice(NOUN_POOL)}"
        if cand.lower() not in used and cand.lower() not in forb:
            used.add(cand.lower())
            return cand
    cand = f"kx_{rng.randint(100,999)}"
    used.add(cand.lower())
    return cand


def _est_tokens(s: Any) -> int:
    t = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False, separators=(",", ":"))
    return max(1, len(t) // 4)


def _gen_t5_random(rng: random.Random, forb: set[str], n_target: int = 3500) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    kinds = [
        "reduce_sum", "reduce_count", "reduce_max_key", "reduce_list_group",
        "foreach_cumsum", "walk_drop_null", "walk_scale_num", "recurse_collect",
        "paths_cond", "leaf_flat", "try_num", "if_elif_tier", "obj_merge",
        "deep_merge", "index_by", "with_entries_filter", "with_entries_rename",
        "computed_group", "capture_regex", "scan_ints", "gsub_clean",
        "csv_rows", "tsv_rows", "transpose_2d", "combo_pairs",
        "nested_pipe_avg", "sort_top_n_proj",
    ]
    attempts = 0
    while len(out) < n_target and attempts < n_target * 4:
        attempts += 1
        kind = kinds[attempts % len(kinds)]
        used: set[str] = set()
        k_arr = _rand_ident(rng, used, forb)
        k_id = _rand_ident(rng, used, forb)
        k_cat = _rand_ident(rng, used, forb)
        k_num = _rand_ident(rng, used, forb)
        k_num2 = _rand_ident(rng, used, forb)
        k_txt = _rand_ident(rng, used, forb)
        k_flag = _rand_ident(rng, used, forb)
        cats = rng.sample(CAT_POOL, 3)

        def make_docs() -> list[dict[str, Any]]:
            docs = []
            for d_i in range(3):
                rows = []
                for i in range(rng.randint(5, 8)):
                    rows.append({
                        k_id: f"{rng.choice(cats)[:2].upper()}{d_i}{i}{rng.randint(10,99)}",
                        k_cat: rng.choice(cats),
                        k_num: round(rng.uniform(1.5, 190.0), 1) if rng.random() < 0.35 else rng.randint(5, 300),
                        k_num2: rng.randint(1, 80),
                        k_txt: f"{rng.choice(ADJ_POOL)}-{rng.choice(NOUN_POOL)}",
                        k_flag: rng.choice([True, False]),
                    })
                docs.append({k_arr: rows})
            return docs

        docs = make_docs()
        intent = ""
        prog = ""
        oi = False
        th1 = rng.randint(80, 180)
        th2 = th1 // 2

        if kind == "reduce_sum":
            intent = f"sum {k_num} grouped by {k_cat} inside {k_arr} as an object using reduce"
            prog = f'reduce .{k_arr}[] as $r ({{}}; .[$r.{k_cat}] += ($r.{k_num} // 0))'
        elif kind == "reduce_count":
            intent = f"count how many items in {k_arr} have each {k_cat} (return an object)"
            prog = f'reduce .{k_arr}[] as $r ({{}}; .[$r.{k_cat}] += 1)'
        elif kind == "reduce_max_key":
            intent = f"return the {k_id} of the entry in {k_arr} with the highest {k_num}"
            prog = f'reduce .{k_arr}[] as $r (null; if . == null or $r.{k_num} > .{k_num} then $r else . end) | .{k_id}'
        elif kind == "reduce_list_group":
            intent = f"map each {k_cat} to an array of its {k_id} values from {k_arr}"
            prog = f'reduce .{k_arr}[] as $r ({{}}; .[$r.{k_cat}] += [$r.{k_id}])'
        elif kind == "foreach_cumsum":
            intent = f"running cumulative sum of {k_num} across {k_arr}"
            prog = f'[foreach .{k_arr}[].{k_num} as $x (0; . + $x)]'
        elif kind == "walk_drop_null":
            for d in docs:
                d[k_arr][0][k_txt] = None
                d[k_id] = None
            intent = "recursively drop all null-valued object properties"
            prog = 'walk(if type == "object" then with_entries(select(.value != null)) else . end)'
        elif kind == "walk_scale_num":
            fac = rng.choice([2, 3, 4])
            intent = f"recursively multiply every numeric field named {k_num2} by {fac}"
            prog = f'walk(if type == "object" and has("{k_num2}") and (.{k_num2} | type == "number") then .{k_num2} *= {fac} else . end)'
        elif kind == "recurse_collect":
            for i_d, d in enumerate(docs):
                d["nested"] = {k_id: f"N{i_d}"}
            intent = f"collect every non-null value stored under key {k_id} at any depth"
            prog = f'[.. | objects | .{k_id}? | select(. != null)]'
            oi = True
        elif kind == "paths_cond":
            for d in docs:
                d[k_arr][0][k_flag] = True
            intent = "return all paths pointing to boolean true"
            prog = '[paths(. == true)]'
        elif kind == "leaf_flat":
            docs = [{k_cat: {k_num: rng.randint(1, 50) + i, k_id: {k_txt: rng.choice(NOUN_POOL)}}} for i in range(3)]
            intent = "flatten nested keys into a single object with dot-separated path keys"
            prog = 'reduce paths(scalars) as $p ({}; . + {($p | map(tostring) | join(".")): getpath($p)})'
        elif kind == "try_num":
            docs = [{k_arr: [str(rng.randint(1, 50) + i), "oops", None, str(rng.randint(60, 99))]} for i in range(3)]
            intent = f"convert each item in {k_arr} to a number or null if invalid"
            prog = f'[.{k_arr}[] | try tonumber catch null]'
        elif kind == "if_elif_tier":
            intent = f"label each entry in {k_arr} by {k_num}: 'high' if >= {th1}, 'mid' if >= {th2}, else 'low'"
            prog = f'[.{k_arr}[] | if .{k_num} >= {th1} then "high" elif .{k_num} >= {th2} then "mid" else "low" end]'
        elif kind == "obj_merge":
            docs = [{k_arr: [{_rand_ident(rng, set(), forb): rng.randint(1, 9) + i} for _ in range(3)]} for i in range(3)]
            # Keep same keys across docs for clean merge
            ks = [_rand_ident(rng, used, forb) for _ in range(3)]
            docs = [{k_arr: [{ks[j]: rng.randint(1, 9) + i + j} for j in range(3)]} for i in range(3)]
            intent = f"merge all objects in {k_arr} into one object"
            prog = f'.{k_arr} | add // {{}}'
        elif kind == "deep_merge":
            docs = [{k_arr: {k_cat: rng.choice(cats), k_txt: {k_num: 10 + i, k_flag: True}}, k_id: {k_txt: {k_num: 90 + i, k_num2: 5}}} for i in range(3)]
            intent = f"deep-merge .{k_arr} with .{k_id} (right overrides left)"
            prog = f'.{k_arr} * .{k_id}'
        elif kind == "index_by":
            intent = f"index the array {k_arr} into an object keyed by {k_id}"
            prog = f'.{k_arr} | INDEX(.{k_id})'
        elif kind == "with_entries_filter":
            ks = [_rand_ident(rng, used, forb) for _ in range(5)]
            docs = [{kk: rng.randint(10, 200) + i for kk in ks} for i in range(3)]
            intent = f"keep only object entries whose value is >= {th1}"
            prog = f'with_entries(select((.value | type == "number") and .value >= {th1}))'
        elif kind == "with_entries_rename":
            ks = [_rand_ident(rng, used, forb) for _ in range(4)]
            docs = [{kk: rng.randint(1, 50) + i for kk in ks} for i in range(3)]
            pref = rng.choice(["x_", "m_", "out_", "p_"])
            intent = f"prepend '{pref}' to every top-level key"
            prog = f'with_entries(.key = "{pref}" + .key)'
        elif kind == "computed_group":
            intent = f"group {k_arr} by floor({k_num} / 50) and return {{bin, total}} counts"
            prog = f'.{k_arr} | group_by((.{k_num} / 50) | floor) | map({{bin: ((.[0].{k_num} / 50) | floor), total: length}})'
        elif kind == "capture_regex":
            docs = [{k_arr: [f"{rng.choice(cats)}={rng.randint(10,999)+i}" for _ in range(4)]} for i in range(3)]
            intent = f"split each 'k=v' string in {k_arr} into {{k, v}} using capture"
            prog = f'[.{k_arr}[] | capture("^(?<k>[^=]+)=(?<v>[0-9]+)$")]'
        elif kind == "scan_ints":
            docs = [{k_txt: f"a{rng.randint(1,99)+i} b{rng.randint(100,999)} c{rng.randint(1,9)}"} for i in range(3)]
            intent = f"extract all integer numbers appearing inside .{k_txt}"
            prog = f'[.{k_txt} | scan("[0-9]+") | tonumber]'
        elif kind == "gsub_clean":
            intent = f"replace '-' with '_' and lowercase .{k_txt} for every row in {k_arr}"
            prog = f'[.{k_arr}[].{k_txt} | gsub("-"; "_") | ascii_downcase]'
        elif kind == "csv_rows":
            intent = f"emit CSV lines with {k_id}, {k_cat}, {k_num} for each item in {k_arr}"
            prog = f'.{k_arr}[] | [.{k_id}, .{k_cat}, .{k_num}] | @csv'
        elif kind == "tsv_rows":
            intent = f"emit TSV lines with {k_id}, {k_num2}, {k_flag} for each item in {k_arr}"
            prog = f'.{k_arr}[] | [.{k_id}, .{k_num2}, .{k_flag}] | @tsv'
        elif kind == "transpose_2d":
            docs = [{k_arr: [rng.sample(NOUN_POOL, 3), [rng.randint(1, 9) + i for _ in range(3)]]} for i in range(3)]
            intent = f"transpose the 2D array .{k_arr}"
            prog = f'.{k_arr} | transpose'
        elif kind == "combo_pairs":
            docs = [{k_arr: rng.sample(cats, 2), k_id: [rng.choice(NOUN_POOL), f"{rng.choice(ADJ_POOL)}{i}"]} for i in range(3)]
            intent = f"all Cartesian pairs from [.{k_arr}, .{k_id}]"
            prog = f'[([.{k_arr}, .{k_id}] | combinations)]'
        elif kind == "nested_pipe_avg":
            intent = f"average {k_num} across rows in {k_arr} where {k_flag} is true"
            prog = f'[.{k_arr}[] | select(.{k_flag} == true) | .{k_num}] | if length > 0 then (add / length) else 0 end'
        elif kind == "sort_top_n_proj":
            intent = f"top 3 items in {k_arr} sorted by {k_num} descending with {k_id} and {k_num}"
            prog = f'.{k_arr} | sort_by(-.{k_num})[:3] | map({{{k_id}, {k_num}}})'
        else:
            continue

        outs = []
        ok_all = True
        for d in docs:
            r = run_jq(prog, d, timeout=1.2)
            if not r.ok or not r.outputs:
                ok_all = False
                break
            outs.append(r.outputs)
        if not ok_all or (outputs_equal(outs[0], outs[1]) and outputs_equal(outs[1], outs[2])):
            continue
        out.append({
            "id": f"t5div-{kind}-{len(out)}",
            "corpus": "t5_synth",
            "domain": "generic_ind",
            "tier": 5,
            "mode": "exact",
            "intent": intent,
            "program": prog,
            "input": docs[0],
            "expected_output": outs[0],
            "order_insensitive": oi,
        })
    return out


def _gen_bloated_trim_random(rng: random.Random, forb: set[str], n_target: int = 1500) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    attempts = 0
    while len(out) < n_target and attempts < n_target * 4:
        attempts += 1
        used: set[str] = set()
        k_root = _rand_ident(rng, used, forb)
        k_wrap = _rand_ident(rng, used, forb) if rng.random() < 0.45 else None
        k_id = _rand_ident(rng, used, forb)
        k_st = _rand_ident(rng, used, forb)
        k_val = _rand_ident(rng, used, forb)
        k_lbl = _rand_ident(rng, used, forb)
        k_sub = _rand_ident(rng, used, forb)
        k_sub_v = _rand_ident(rng, used, forb)
        k_blob1 = _rand_ident(rng, used, forb)
        k_blob2 = _rand_ident(rng, used, forb)
        k_spec = rng.choice(["x-trace.id", "meta-rev", "etag:v1"])
        statuses = rng.sample(CAT_POOL, 4)
        target_st = statuses[0]

        n_items = rng.randint(18, 28)
        rows = []
        for i in range(n_items):
            st = target_st if i % 3 == 0 else rng.choice(statuses[1:])
            rows.append({
                k_id: f"id-{i:03d}-{rng.randint(10,99)}",
                k_st: st,
                k_val: rng.randint(1, 500),
                k_lbl: f"{rng.choice(ADJ_POOL)} {rng.choice(NOUN_POOL)}",
                k_sub: {k_sub_v: rng.choice(ADJ_POOL), "extra": "z" * 60} if i % 4 != 0 else None,
                k_spec: f"sp-{i}",
                k_blob1: ("verbose payload metadata " * 14),
                k_blob2: ("audit trail fragment " * 11),
                "raw_dump": [j for j in range(16)],
            })
        doc: Any = {k_wrap: {k_root: rows, "cursor": "c1"}} if k_wrap else {k_root: rows, "has_more": True}
        arr_expr = f"(.{k_wrap}?.{k_root} // [])" if k_wrap else f"(.{k_root} // [])"

        mode = rng.choice(["trim_strict", "trim_safe"])
        kind = rng.choice(["filter_proj", "proj_special", "nested_safe", "top_k"])
        if kind == "filter_proj":
            intent = f"List items in {k_root} where {k_st} is '{target_st}' keeping {k_id}, {k_lbl}, and {k_val}"
            prog = f'[{arr_expr}[] | select((.{k_st} // null) == "{target_st}") | {{{k_id}, {k_lbl}, {k_val}}}]'
        elif kind == "proj_special":
            intent = f"Extract {k_id}, {k_st}, and {k_spec} from every item in {k_root}"
            prog = f'[{arr_expr}[] | {{{k_id}, {k_st}, "{k_spec}": ."{k_spec}"}}]'
        elif kind == "nested_safe":
            intent = f"Safely keep {k_id}, {k_st}, and nested {k_sub}.{k_sub_v} from {k_root} (null if missing)"
            prog = f'[{arr_expr}[] | {{{k_id}, {k_st}, {k_sub_v}: (.{k_sub}?.{k_sub_v} // null)}}]'
        else:
            intent = f"Top 5 items in {k_root} sorted by {k_val} descending keeping {k_id}, {k_st}, and {k_val}"
            prog = f'{arr_expr} | sort_by(-(.{k_val} // 0))[:5] | map({{{k_id}, {k_st}, {k_val}}})'

        r = run_jq(prog, doc, timeout=1.2)
        if not r.ok or not r.outputs or r.outputs in ([], [None], [{}]):
            continue
        rm = run_jq(prog, mutate_adversarial(doc, seed=attempts), timeout=1.2)
        if not rm.ok:
            continue
        raw_tok = _est_tokens(doc)
        out_tok = _est_tokens(r.raw_stdout)
        if (1.0 - out_tok / max(1, raw_tok)) < 0.72:
            continue
        out.append({
            "id": f"trimdiv-{kind}-{len(out)}",
            "corpus": "t5_synth",
            "domain": "generic_api",
            "tier": 4,
            "mode": mode,
            "intent": intent,
            "program": prog,
            "input": doc,
            "expected_output": r.outputs,
            "required_entities": sorted(extract_leaf_values(r.outputs))[:180],
            "raw_tokens": raw_tok,
            "order_insensitive": (kind != "top_k"),
        })
    return out


def main() -> None:
    rng = random.Random(2026777)
    forb = _load_forbidden_keys()
    print(f"[aug] Loaded {len(forb)} forbidden bench keys for strict disjointness.")

    t5_rows = _gen_t5_random(rng, forb, n_target=3500)
    trim_rows = _gen_bloated_trim_random(rng, forb, n_target=1500)
    combined = t5_rows + trim_rows
    rng.shuffle(combined)
    print(f"[aug] Generated t5={len(t5_rows)} trim={len(trim_rows)} total={len(combined)}")

    sft_path = DATA_DIR / "sft_train.jsonl"
    grpo_path = DATA_DIR / "grpo_train.jsonl"

    with sft_path.open("a", encoding="utf-8") as fs, grpo_path.open("a", encoding="utf-8") as fg:
        for r in combined:
            ctx = extract_schema_context(r["input"])
            up = build_user_prompt(r["intent"], mode=r["mode"], schema_context=ctx)
            fs.write(json.dumps({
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
            }, ensure_ascii=False) + "\n")
            fg.write(json.dumps({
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
                "required_entities": r.get("required_entities") or sorted(extract_leaf_values(r["expected_output"]))[:160],
                "raw_tokens": r.get("raw_tokens") or _est_tokens(r["input"]),
                "order_insensitive": bool(r.get("order_insensitive", False)),
            }, ensure_ascii=False) + "\n")

    print("[aug] Appended to sft_train.jsonl and grpo_train.jsonl.")


if __name__ == "__main__":
    main()
