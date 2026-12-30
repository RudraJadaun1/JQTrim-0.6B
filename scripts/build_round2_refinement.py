"""Build Round 2 targeted refinement datasets addressing all 6 diagnosed val_hard_ood gaps.

Zero-leak design:
  - Loads ALL keys from nl2jq-bench@1.0.0 AND val_hard_ood.jsonl into the forbidden
    identifier set so Round 2 teaches purely universal jq 1.7 semantics.
  - Verifies every generated row under pinned jq 1.7.1 (and adversarial null mutations
    for trim rows).
  - Purges & asserts 0 hits via scripts.audit_contamination against nl2jq-bench@1.0.0,
    jqBench (jqStack/jqStackEasy/jqSpider), and MCPTrim-OOD.

Failure families addressed (10 diverse generators, varied natural English phrasings):
  1. bool_adj_filter_proj   : positive/negated boolean adjective filters + projection
  2. array_index_proj       : array membership via index() + concise scalar/object projection
  3. adj_trim_bloated       : adjective/enum/array-filtered trim_strict & trim_safe on bloated JSON
  4. group_argmax_argmin    : group_by(...) | map(max_by/min_by(...) | {...})
  5. nested_array_freq      : reduce .arr[].tags[] as $t ({}; .[$t] += 1)
  6. direct_if_elif_bucket  : direct conditional labeling WITHOUT spurious group_by
  7. regex_capture          : capture("^(?<a1>...):(?<a2>...)$") on delimited strings
  8. path_builtins          : delpaths([paths(...)]), setpath with `as $v`, getpath, paths(...)
  9. format_builtins        : @uri, @base64, @base64d, @html, @sh, @csv, @tsv
 10. recurse_descent        : [.. | strings | select(contains(...))] | unique, numbers, objects
"""

from __future__ import annotations

import json
import random
import sys
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jqtrim.jq_runner import extract_leaf_values, mutate_adversarial, run_jq
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt
from jqtrim.schema_extractor import extract_schema_context
from scripts.audit_contamination import audit_file, load_forbidden_sets
from scripts.augment_diverse_t5 import (
    ADJ_POOL,
    CAT_POOL,
    NOUN_POOL,
    _est_tokens,
    _load_forbidden_keys,
    _rand_ident,
)

DATA_DIR = ROOT / "artifacts" / "datasets"

EXTRA_VAL_HARD_OOD_WORDS = {
    "podcast", "bakery", "astronomy", "botany",
    "episodes", "loaves", "batches", "objects", "catalog_items",
    "specimens", "readings", "labels", "explicit", "vegan", "binary",
    "perennial", "allergens", "bands", "traits", "topics", "ep_code",
    "constellation", "oven", "weight_cls", "length_band", "height_cm",
    "acc", "loaf", "sku", "mag", "minutes", "grams", "guest", "show",
}

OUT_BAND_KEYS = ["band", "tier", "bucket", "level", "label", "class_name", "grade", "size_cls", "rank_bin", "group_lbl"]


def _load_all_forbidden_keys() -> set[str]:
    forb = _load_forbidden_keys()
    forb.update(EXTRA_VAL_HARD_OOD_WORDS)
    vh = DATA_DIR / "val_hard_ood.jsonl"
    if vh.exists():
        def _walk(obj: Any, d: int = 0) -> None:
            if d > 6:
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if len(k) >= 2:
                        forb.add(k.lower())
                    _walk(v, d + 1)
            elif isinstance(obj, list):
                for x in obj[:5]:
                    _walk(x, d + 1)
        for ln in vh.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                _walk(json.loads(ln).get("input"))
    return forb


def _make_records(
    rng: random.Random,
    n_rows: int,
    kid: str,
    kname: str,
    kcat: str,
    knum: str,
    knum2: str,
    kflag: str,
    ktags: str,
    ksub: str,
    ksub_f: str,
    cats: list[str],
    c_pick: str,
    tags_pool: list[str],
    t_pick: str,
    bloated: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for i in range(n_rows):
        has_flag = (i % 2 == 0) if i < 2 else rng.choice([True, False])
        cat_val = c_pick if i in (0, 3) else rng.choice(cats)
        tag_val = ([t_pick] + rng.sample(tags_pool[1:], 1)) if i % 2 == 0 else rng.sample(tags_pool[1:], 2)
        r: dict[str, Any] = {
            kid: f"{cats[i % len(cats)][:2].upper()}{i:02d}{rng.randint(10, 99)}",
            kname: f"{rng.choice(ADJ_POOL)}-{rng.choice(NOUN_POOL)}",
            kcat: cat_val,
            knum: rng.randint(5, 850),
            knum2: rng.randint(1, 120),
            kflag: has_flag,
            ktags: tag_val,
            "status": "ready" if i % 2 == 0 else rng.choice(["pending", "closed", "paused"]),
        }
        if bloated:
            r[ksub] = {ksub_f: f"@{rng.choice(NOUN_POOL)}", "raw_meta": "x" * 160} if i % 3 != 0 else None
            r["debug_trace"] = "verbose telemetry payload chunk " * 16
            r["audit_log"] = "extended immutable event history " * 14
            r["raw_body"] = "unparsed upstream response blob " * 15
        rows.append(r)
    return rows


def generate_round2_rows(rng: random.Random, forb: set[str], n_target: int, id_prefix: str = "r2") -> list[dict[str, Any]]:
    families = [
        "bool_adj_filter_proj",
        "bool_adj_filter_proj",
        "array_index_proj",
        "adj_trim_bloated",
        "adj_trim_bloated",
        "group_argmax_argmin",
        "nested_array_freq",
        "direct_if_elif_bucket",
        "regex_capture",
        "path_builtins",
        "format_builtins",
        "recurse_descent",
    ]
    out: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = n_target * 6

    while len(out) < n_target and attempts < max_attempts:
        attempts += 1
        fam = families[attempts % len(families)]
        used: set[str] = set()
        arr = _rand_ident(rng, used, forb)
        kid = _rand_ident(rng, used, forb)
        kname = _rand_ident(rng, used, forb)
        kcat = _rand_ident(rng, used, forb)
        knum = _rand_ident(rng, used, forb)
        knum2 = _rand_ident(rng, used, forb)
        kflag = _rand_ident(rng, used, forb)
        ktags = _rand_ident(rng, used, forb)
        ksub = _rand_ident(rng, used, forb)
        ksub_f = _rand_ident(rng, used, forb)
        kptr = _rand_ident(rng, used, forb)
        knew = _rand_ident(rng, used, forb)
        kcfg = _rand_ident(rng, used, forb)
        ksub_cfg = _rand_ident(rng, used, forb)
        cats = rng.sample(CAT_POOL, 3)
        c_pick = cats[0]
        tags_pool = rng.sample(NOUN_POOL, 6)
        t_pick = tags_pool[0]

        mode = "exact"
        tier = 3
        oi = False
        intent = ""
        prog = ""
        doc: Any = None

        if fam == "bool_adj_filter_proj":
            tier = 2
            rows = _make_records(rng, rng.randint(5, 7), kid, kname, kcat, knum, knum2, kflag, ktags, ksub, ksub_f, cats, c_pick, tags_pool, t_pick, bloated=False)
            doc = {arr: rows}
            sub = rng.choice(["pos_pair", "neg_num_pair", "pos_scalar", "neg_scalar", "pos_num_scalar", "pos_and_cat"])
            thr = rng.randint(100, 450)
            if sub == "pos_pair":
                intent = rng.choice([
                    f"{kflag} {arr} (return {kid} and {kname})",
                    f"only {kflag} {arr}, return {kid} and {kname}",
                    f"get {kid} and {kname} for {kflag} {arr}",
                    f"filter {arr} where {kflag} is true (keep {kid} and {kname})",
                ])
                prog = f"[.{arr}[] | select(.{kflag} == true) | {{{kid}, {kname}}}]"
            elif sub == "neg_num_pair":
                op = rng.choice([">", ">=", "<"])
                intent = rng.choice([
                    f"non-{kflag} {arr} with {knum} {op} {thr} (return {kcat} and {kid})",
                    f"{arr} where {kflag} is false and {knum} {op} {thr} (return {kcat} and {kid})",
                    f"not {kflag} {arr} having {knum} {op} {thr}, keeping {kcat} and {kid}",
                ])
                prog = f"[.{arr}[] | select(.{kflag} == false and .{knum} {op} {thr}) | {{{kcat}, {kid}}}]"
            elif sub == "pos_scalar":
                intent = rng.choice([
                    f"{kflag} {arr} returning {kid} codes",
                    f"{kflag} {arr} ({kid} only)",
                    f"just the {kid} values of {kflag} {arr}",
                    f"list {kid} for every {kflag} entry in {arr}",
                ])
                prog = f"[.{arr}[] | select(.{kflag} == true) | .{kid}]"
            elif sub == "neg_scalar":
                intent = rng.choice([
                    f"non-{kflag} {arr} ({kname} only)",
                    f"names of {arr} that are not {kflag} (return {kname})",
                ])
                prog = f"[.{arr}[] | select(.{kflag} == false) | .{kname}]"
            elif sub == "pos_num_scalar":
                op = rng.choice([">=", ">", "<="])
                intent = rng.choice([
                    f"{kflag} {arr} with {knum} {op} {thr} ({kid} only)",
                    f"return {kid} for {kflag} {arr} whose {knum} is {op} {thr}",
                ])
                prog = f"[.{arr}[] | select(.{kflag} == true and .{knum} {op} {thr}) | .{kid}]"
            else:
                intent = rng.choice([
                    f"{kflag} {c_pick} {arr} (return {kid} and {knum})",
                    f"{kflag} {arr} in {kcat} {c_pick} (return {kid} and {knum})",
                ])
                prog = f'[.{arr}[] | select(.{kflag} == true and .{kcat} == "{c_pick}") | {{{kid}, {knum}}}]'

        elif fam == "array_index_proj":
            tier = 2
            rows = _make_records(rng, rng.randint(5, 7), kid, kname, kcat, knum, knum2, kflag, ktags, ksub, ksub_f, cats, c_pick, tags_pool, t_pick, bloated=False)
            doc = {arr: rows}
            sub = rng.choice(["scalar_name", "scalar_id", "pair", "with_flag"])
            if sub == "scalar_name":
                intent = rng.choice([
                    f"{arr} containing {t_pick} in {ktags} (return {kname} names)",
                    f"{arr} tagged {t_pick} ({kname} only)",
                    f"return {kname} for {arr} whose {ktags} includes {t_pick}",
                ])
                prog = f'[.{arr}[] | select(.{ktags} | index("{t_pick}")) | .{kname}]'
            elif sub == "scalar_id":
                intent = rng.choice([
                    f"{arr} with {t_pick} in {ktags} ({kid} only)",
                    f"get {kid} codes for {arr} having {ktags} {t_pick}",
                    f"{arr} tagged {t_pick} returning {kid} only",
                ])
                prog = f'[.{arr}[] | select(.{ktags} | index("{t_pick}")) | .{kid}]'
            elif sub == "pair":
                intent = rng.choice([
                    f"{arr} tagged {t_pick} (return {kid} and {knum})",
                    f"find {arr} whose {ktags} contains {t_pick}, keep {kid} and {knum}",
                ])
                prog = f'[.{arr}[] | select(.{ktags} | index("{t_pick}")) | {{{kid}, {knum}}}]'
            else:
                intent = rng.choice([
                    f"{kflag} {arr} tagged {t_pick} ({kid} only)",
                    f"non-{kflag} {arr} with {t_pick} in {ktags} (return {kid})",
                ])
                val = "false" if intent.startswith("non-") else "true"
                prog = f'[.{arr}[] | select(.{kflag} == {val} and (.{ktags} | index("{t_pick}"))) | .{kid}]'

        elif fam == "adj_trim_bloated":
            tier = 3
            rows = _make_records(rng, rng.randint(6, 9), kid, kname, kcat, knum, knum2, kflag, ktags, ksub, ksub_f, cats, c_pick, tags_pool, t_pick, bloated=True)
            doc = {arr: rows}
            sub = rng.choice(["strict_flag_status", "strict_cat", "strict_neg_nested", "safe_tag", "safe_status", "safe_cat", "strict_flag_only"])
            if sub == "strict_flag_status":
                mode = "trim_strict"
                intent = rng.choice([
                    f"{kflag} ready {arr} with {kid}, {kname}, and {knum}",
                    f"only {kflag} {arr} with status ready keeping {kid}, {kname}, {knum}",
                ])
                prog = f'[(.{arr} // [])[] | select(.{kflag} == true and .status == "ready") | {{{kid}, {kname}, {knum}}}]'
            elif sub == "strict_cat":
                mode = "trim_strict"
                intent = rng.choice([
                    f"{c_pick} {arr} keeping {kid} and status",
                    f"{arr} in {kcat} {c_pick} with {kid} and {knum}",
                ])
                if "status" in intent:
                    prog = f'[(.{arr} // [])[] | select(.{kcat} == "{c_pick}") | {{{kid}, status}}]'
                else:
                    prog = f'[(.{arr} // [])[] | select(.{kcat} == "{c_pick}") | {{{kid}, {knum}}}]'
            elif sub == "strict_neg_nested":
                mode = "trim_strict"
                intent = f"non-{kflag} {c_pick} {arr} keeping {kid} and {ksub} {ksub_f}"
                prog = f'[(.{arr} // [])[] | select(.{kflag} == false and .{kcat} == "{c_pick}") | {{{kid}, {ksub}: (.{ksub}?.{ksub_f} // null)}}]'
            elif sub == "safe_tag":
                mode = "trim_safe"
                intent = rng.choice([
                    f"{arr} tagged {t_pick} while keeping key identifiers",
                    f"{arr} containing {t_pick} in {ktags} with key identifiers",
                ])
                prog = f'[(.{arr} // [])[] | select((.{ktags} // []) | index("{t_pick}")) | {{{kid}, {kname}, status, {kcat}, {ktags}}}]'
            elif sub == "safe_status":
                mode = "trim_safe"
                st = rows[0]["status"]
                intent = rng.choice([
                    f"{st} {arr} keeping {kid}, {kname}, status, {kcat}",
                    f"{arr} with status {st} keeping {kid}, {kname}, status, {kcat}",
                ])
                prog = f'[(.{arr} // [])[] | select(.status == "{st}") | {{{kid}, {kname}, status, {kcat}}}]'
            elif sub == "safe_cat":
                mode = "trim_safe"
                intent = f"{c_pick} {arr} keeping {kid}, {kname}, {kcat}, {knum}"
                prog = f'[(.{arr} // [])[] | select(.{kcat} == "{c_pick}") | {{{kid}, {kname}, {kcat}, {knum}}}]'
            else:
                mode = "trim_strict"
                intent = rng.choice([
                    f"{kflag} {arr} keeping {kid}, {kname}, and {knum}",
                    f"only {kflag} {arr} returning {kid}, {kname}, {knum}",
                ])
                prog = f'[(.{arr} // [])[] | select(.{kflag} == true) | {{{kid}, {kname}, {knum}}}]'

        elif fam == "group_argmax_argmin":
            tier = 3
            rows = _make_records(rng, rng.randint(6, 9), kid, kname, kcat, knum, knum2, kflag, ktags, ksub, ksub_f, cats, c_pick, tags_pool, t_pick, bloated=False)
            doc = {arr: rows}
            is_max = rng.random() < 0.65
            fn = "max_by" if is_max else "min_by"
            adj = rng.choice(["highest", "largest", "biggest", "tallest", "top", "maximum"]) if is_max else rng.choice(["lowest", "smallest", "shortest", "cheapest", "minimum"])
            intent = rng.choice([
                f"{adj} {knum} item {kid} in each {kcat}",
                f"for each {kcat}, return {kcat} and {kid} with the {adj} {knum}",
                f"per {kcat}, find the {kid} having {adj} {knum}",
                f"group {arr} by {kcat} and pick the entry with {adj} {knum} (keep {kcat} and {kid})",
            ])
            prog = f".{arr} | group_by(.{kcat}) | map({fn}(.{knum}) | {{{kcat}: .{kcat}, {kid}: .{kid}}})"

        elif fam == "nested_array_freq":
            tier = 5
            rows = _make_records(rng, rng.randint(5, 8), kid, kname, kcat, knum, knum2, kflag, ktags, ksub, ksub_f, cats, c_pick, tags_pool, t_pick, bloated=False)
            doc = {arr: rows}
            intent = rng.choice([
                f"count how many {arr} have each value in {ktags} as an object",
                f"build a frequency map of all {ktags} across {arr}",
                f"tally occurrences of every element in .{arr}[].{ktags}[]",
                f"count each tag in {ktags} across all {arr} into a key-value object",
            ])
            prog = f"reduce .{arr}[].{ktags}[] as $t ({{}}; .[$t] += 1)"

        elif fam == "direct_if_elif_bucket":
            tier = 5
            rows = _make_records(rng, rng.randint(5, 7), kid, kname, kcat, knum, knum2, kflag, ktags, ksub, ksub_f, cats, c_pick, tags_pool, t_pick, bloated=False)
            doc = {arr: rows}
            out_k = rng.choice(OUT_BAND_KEYS)
            l1, l2, l3 = rng.choice([
                ("high", "mid", "low"),
                ("heavy", "medium", "light"),
                ("long", "medium", "short"),
                ("large", "normal", "small"),
                ("fast", "moderate", "slow"),
            ])
            t2 = rng.randint(150, 350)
            t1 = t2 + rng.randint(150, 300)
            intent = rng.choice([
                f"label each item in {arr} as {out_k}: {l1} (>={t1}), {l2} (>={t2}), {l3} (keep {kid})",
                f"bucket {arr} into {out_k} {l1} (>={t1}), {l2} (>={t2}), or {l3} based on {knum}, returning {kid} and {out_k}",
                f"for each element of {arr}, return {kid} and {out_k} set to {l1} if {knum}>={t1}, {l2} if {knum}>={t2}, else {l3}",
            ])
            prog = f'[.{arr}[] | {{{kid}, {out_k}: (if .{knum} >= {t1} then "{l1}" elif .{knum} >= {t2} then "{l2}" else "{l3}" end)}}]'

        elif fam == "regex_capture":
            tier = 4
            delim = rng.choice([":", "=", "/", "-"])
            a1 = _rand_ident(rng, used, forb)
            a2 = _rand_ident(rng, used, forb)
            is_num = rng.random() < 0.7
            entries = [
                f"{rng.choice(cats)}{delim}{rng.randint(10, 999)}" if is_num else f"{rng.choice(cats)}{delim}{rng.choice(NOUN_POOL)}"
                for _ in range(rng.randint(3, 5))
            ]
            doc = {arr: entries}
            pat_rhs = "[0-9]+" if is_num else f"[^{delim}]+"
            intent = rng.choice([
                f"parse each '{a1}{delim}{a2}' string in {arr} into {{{a1}, {a2}}}",
                f"use capture on .{arr} to split '{a1}{delim}{a2}' into {{{a1}, {a2}}} objects",
                f"extract named groups {a1} and {a2} separated by '{delim}' from {arr}",
            ])
            prog = f'[.{arr}[] | capture("^(?<{a1}>[^{delim}]+){delim}(?<{a2}>{pat_rhs})$")]'

        elif fam == "path_builtins":
            tier = 5
            sub = rng.choice(["del_null", "del_empty", "setpath_var", "getpath_ptr", "paths_num", "paths_scalars"])
            if sub == "del_null":
                doc = {kcat: c_pick, kname: None, kcfg: {knum: 12, ksub: None, kflag: True}, arr: [1, None, 3]}
                intent = rng.choice([
                    "delete all paths whose value is null",
                    "remove every key or element equal to null using delpaths",
                    "strip all null-valued paths recursively with delpaths and paths",
                ])
                prog = "delpaths([paths(. == null)])"
            elif sub == "del_empty":
                doc = {kcat: c_pick, kname: "", kcfg: {knum: 12, ksub: "", kflag: False}}
                intent = "delete all paths whose value is an empty string using delpaths"
                prog = 'delpaths([paths(. == "")])'
            elif sub == "setpath_var":
                val = rng.randint(2, 99)
                doc = {kcfg: {ksub_cfg: rng.randint(1, 5), kflag: True}, knew: val}
                intent = rng.choice([
                    f"update {kcfg}.{ksub_cfg} to .{knew} using setpath",
                    f"set path [{kcfg}, {ksub_cfg}] to the value of .{knew} with setpath",
                    f"bind .{knew} to a variable and write it to {kcfg}.{ksub_cfg} using setpath",
                ])
                prog = f'.{knew} as $v | setpath(["{kcfg}","{ksub_cfg}"]; $v)'
            elif sub == "getpath_ptr":
                inner_val = rng.randint(10, 999)
                doc = {kcfg: {ksub_cfg: {knum: inner_val}}, kptr: [kcfg, ksub_cfg, knum]}
                intent = rng.choice([
                    f"read the value located at path .{kptr}",
                    f"look up the nested value referenced by path array .{kptr} using getpath",
                    f"get value at path .{kptr}",
                ])
                prog = f"getpath(.{kptr})"
            elif sub == "paths_num":
                doc = {kcfg: {knum: 7, kname: "abc", ksub_cfg: [1, "x", 9]}}
                intent = "list all paths pointing to numbers"
                prog = '[paths(type == "number")]'
            else:
                doc = {kcfg: {knum: 7, kflag: False, ksub_cfg: [1, 2]}}
                intent = "list all scalar leaf paths"
                prog = "[paths(scalars)]"

        elif fam == "format_builtins":
            tier = 5
            sub = rng.choice(["uri", "base64", "base64d", "html", "sh", "csv", "tsv"])
            if sub == "uri":
                doc = {arr: [f"{rng.choice(ADJ_POOL)} {rng.choice(NOUN_POOL)}/{i}" for i in range(3)]}
                intent = rng.choice([
                    f"URL-encode each item in {arr}",
                    f"percent-encode every string in {arr} using @uri",
                    f"apply @uri encoding to each element of .{arr}",
                ])
                prog = f"[.{arr}[] | @uri]"
            elif sub == "base64":
                doc = {arr: [f"{rng.choice(NOUN_POOL)}-{i}" for i in range(3)]}
                intent = rng.choice([f"base64-encode each string in {arr}", f"encode every entry in {arr} with @base64"])
                prog = f"[.{arr}[] | @base64]"
            elif sub == "base64d":
                import base64
                doc = {arr: [base64.b64encode(f"{rng.choice(NOUN_POOL)}-{i}".encode()).decode() for i in range(3)]}
                intent = rng.choice([f"base64-decode each string in {arr}", f"decode every base64 entry in {arr} with @base64d"])
                prog = f"[.{arr}[] | @base64d]"
            elif sub == "html":
                doc = {arr: [f"<b>{rng.choice(NOUN_POOL)} & {rng.choice(ADJ_POOL)}</b>", "<a href='x'>ok</a>"]}
                intent = f"HTML-escape each string in {arr}"
                prog = f"[.{arr}[] | @html]"
            elif sub == "sh":
                doc = {arr: [f"it's {rng.choice(NOUN_POOL)}", "a b c"]}
                intent = f"shell-quote each string in {arr} using @sh"
                prog = f"[.{arr}[] | @sh]"
            elif sub == "csv":
                rows = [{kid: f"K{i}", knum: rng.randint(1, 99)} for i in range(3)]
                doc = {arr: rows}
                intent = f"format {arr} rows as CSV lines using {kid} and {knum}"
                prog = f".{arr}[] | [.{kid}, .{knum}] | @csv"
            else:
                rows = [{kid: f"K{i}", knum: rng.randint(1, 99)} for i in range(3)]
                doc = {arr: rows}
                intent = f"format {arr} rows as TSV lines using {kid} and {knum}"
                prog = f".{arr}[] | [.{kid}, .{knum}] | @tsv"

        elif fam == "recurse_descent":
            tier = 5
            sub = rng.choice(["strings_contains", "numbers_gt", "objects_has"])
            needle = rng.choice(NOUN_POOL)[:4]
            if sub == "strings_contains":
                oi = True
                doc = {
                    kcfg: {kname: f"pre_{needle}_1", ktags: [f"{needle}-x", "other", f"pre_{needle}_1"]},
                    arr: [{ksub: f"mid_{needle}"}, {ksub: "unrelated"}],
                }
                intent = rng.choice([
                    f"return all unique strings containing substring '{needle}' anywhere in the JSON",
                    f"recursively find every unique string matching substring {needle}",
                    f"find all strings containing {needle} anywhere (unique)",
                ])
                prog = f'[.. | strings | select(contains("{needle}"))] | unique'
            elif sub == "numbers_gt":
                thr = rng.randint(20, 60)
                doc = {kcfg: {knum: thr + 25, ksub_cfg: [5, thr + 40]}, arr: [{knum2: thr - 5}, {knum2: thr + 12}]}
                intent = f"collect all numbers strictly greater than {thr} anywhere in the document"
                prog = f"[.. | numbers | select(. > {thr})]"
            else:
                doc = {kcfg: {kid: "A1", ksub_cfg: {kid: "B2", kname: "ok"}}, arr: [{kname: "skip"}]}
                intent = f"find all nested objects that have key '{kid}' anywhere in the JSON"
                prog = f'[.. | objects | select(has("{kid}"))]'
        else:
            continue

        # Verify strictly under pinned jq 1.7.1!
        r = run_jq(prog, doc, timeout=1.2)
        if not r.ok or not r.outputs or r.outputs in ([], [None], [{}]):
            continue
        if mode != "exact":
            rm = run_jq(prog, mutate_adversarial(doc, seed=attempts), timeout=1.2)
            if not rm.ok:
                continue
            raw_tok = _est_tokens(doc)
            out_tok = _est_tokens(r.raw_stdout)
            if (1.0 - out_tok / max(1, raw_tok)) < 0.72:
                continue
        else:
            raw_tok = _est_tokens(doc)

        out.append({
            "id": f"{id_prefix}-{fam}-{len(out)}",
            "corpus": "round2_ref",
            "domain": "generic_r2",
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


def to_sft_row(r: dict[str, Any]) -> dict[str, Any]:
    ctx = extract_schema_context(r["input"])
    up = build_user_prompt(r["intent"], mode=r["mode"], schema_context=ctx)
    return {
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
    }


def to_grpo_row(r: dict[str, Any]) -> dict[str, Any]:
    ctx = extract_schema_context(r["input"])
    up = build_user_prompt(r["intent"], mode=r["mode"], schema_context=ctx)
    return {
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
    }


def load_clean_replay(path: Path, max_n: int, rng: random.Random) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        prog = row.get("program", "")
        if "?_" in prog:
            continue
        asst = row["messages"][2]["content"] if "messages" in row else row.get("reference_program", "")
        if "?_" in asst:
            continue
        rows.append(row)
    rng.shuffle(rows)
    return rows[:max_n]


def main() -> None:
    forb = _load_all_forbidden_keys()
    print(f"[round2] Forbidden key count (nl2jq-bench + val_hard_ood): {len(forb)}", flush=True)

    # 1. SFT: 9,000 targeted Round 2 + 3,000 clean replay = 12,000
    rng_sft = random.Random(20261230)
    r2_sft_raw = generate_round2_rows(rng_sft, forb, n_target=9000, id_prefix="r2sft")
    print(f"[round2] Generated {len(r2_sft_raw)} verified SFT rows", flush=True)
    if len(r2_sft_raw) < 8500:
        raise SystemExit(f"Too few SFT rows generated: {len(r2_sft_raw)}")

    replay_orig = load_clean_replay(DATA_DIR / "sft_train.jsonl", 1800, rng_sft)
    replay_nat = load_clean_replay(DATA_DIR / "nat_refine_sft.jsonl", 1200, rng_sft)
    sft_rows = [to_sft_row(r) for r in r2_sft_raw] + replay_orig + replay_nat
    rng_sft.shuffle(sft_rows)

    # 2. GRPO: 700 fresh seed=2027 hard Round 2 prompts + 800 hard real-API/exact from grpo_train.jsonl
    rng_grpo = random.Random(2027)
    r2_grpo_raw = generate_round2_rows(rng_grpo, forb, n_target=700, id_prefix="r2grpo")
    print(f"[round2] Generated {len(r2_grpo_raw)} verified GRPO rows", flush=True)

    hard_real_grpo = []
    for ln in (DATA_DIR / "grpo_train.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        prog = row.get("reference_program", "")
        if "?_" in prog:
            continue
        if row.get("corpus") in {"real_api", "adversarial", "idioms", "t5_synth"} or int(row.get("tier", 1)) >= 4:
            hard_real_grpo.append(row)
    rng_grpo.shuffle(hard_real_grpo)
    grpo_rows = [to_grpo_row(r) for r in r2_grpo_raw] + hard_real_grpo[:800]
    rng_grpo.shuffle(grpo_rows)

    # 3. Write files
    sft_path = DATA_DIR / "round2_sft.jsonl"
    grpo_path = DATA_DIR / "round2_grpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as fs:
        for row in sft_rows:
            fs.write(json.dumps(row, ensure_ascii=False) + "\n")
    with grpo_path.open("w", encoding="utf-8") as fg:
        for row in grpo_rows:
            fg.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. Contamination audit + purge + strict 0-leak verification!
    forb_sets = load_forbidden_sets()
    audit_results = {}
    for p in (sft_path, grpo_path):
        purge_res = audit_file(p, forb_sets, purge=True)
        verify_res = audit_file(p, forb_sets, purge=False)
        audit_results[p.name] = {"purged": purge_res["purged"], "remaining_hits": verify_res["total_hits"], "final_rows": verify_res["total_checked"]}
        if verify_res["total_hits"] != 0:
            raise SystemExit(f"CONTAMINATION REMAINING in {p.name}: {verify_res}")

    # 5. Pack into artifacts/round2.tar.gz with POSIX forward slashes
    tar_path = ROOT / "artifacts" / "round2.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        tf.add(sft_path, arcname="round2_sft.jsonl")
        tf.add(grpo_path, arcname="round2_grpo.jsonl")

    # Distribution summary
    from collections import Counter
    fam_counts = Counter(r["id"].split("-")[1] for r in r2_sft_raw)
    print(json.dumps({
        "sft_families": dict(sorted(fam_counts.items())),
        "replay_orig": len(replay_orig),
        "replay_nat": len(replay_nat),
        "audit": audit_results,
        "tar_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
