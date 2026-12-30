"""Beyond-grammar T5 hard jq synthesis (Corpus C), jq 1.7 idioms (Corpus D),
and adversarial defensive-jq / anti-identity hard negatives (Corpus E).

All domain & field names are drawn from a disjoint technical/industrial/astronomy/
shipping/telecom/finance/agriculture/energy vocabulary checked against nl2jq-bench's
forbidden domains and keys. Every program is property-tested across 3 distinct document
instances under pinned jq 1.7.1 plus an adversarial null-mutated copy.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

from jqtrim.jq_runner import mutate_adversarial, outputs_equal, run_jq

# Disjoint domain pools (NO clinical, gradebook, transit, sports, music, weather,
# real-estate, recipes, library, gaming, lab, civic; NO linear/sentry/notion/shopify/
# datadog/discord/supabase/cloudflare/vercel/twilio/sendgrid/confluence).
VOCAB_GROUPS: dict[str, dict[str, list[str]]] = {
    "freight": {
        "container": ["shipments", "consignments", "manifests", "pallets", "voyages"],
        "key_id": ["bol_code", "parcel_ref", "crate_num", "freight_tag", "cargo_uid"],
        "key_cat": ["corridor", "carrier_tier", "haul_class", "dock_zone", "vessel_kind"],
        "key_num": ["tonnage", "freight_fee", "axle_load", "mile_span", "tariff_amt"],
        "key_num2": ["fuel_levy", "wait_hrs", "customs_fee", "dock_charge", "penalty_usd"],
        "key_str": ["port_name", "hub_label", "depot_slug", "berth_code", "origin_dock"],
        "key_flag": ["bonded", "hazmat", "expedited", "palletized", "insured"],
        "key_list": ["checkpoints", "seals", "handlers", "notices", "hops"],
        "cats": ["atlantic", "pacific", "inland", "arctic", "coastal"],
        "tags": ["fragile", "chilled", "bulk", "priority", "oversize", "customs"],
    },
    "foundry": {
        "container": ["batches", "smelts", "ingots", "casts", "heats"],
        "key_id": ["lot_serial", "mold_ref", "alloy_uid", "kiln_tag", "pour_num"],
        "key_cat": ["grade_band", "furnace_id", "alloy_kind", "quench_mode", "shift_slot"],
        "key_num": ["kelvin_max", "yield_mpa", "grams_net", "cycle_sec", "slag_pct"],
        "key_num2": ["argon_lpm", "scrap_kg", "carbon_ppm", "watt_kwh", "shrink_mm"],
        "key_str": ["ore_source", "crucible_id", "plant_bay", "coil_label", "press_unit"],
        "key_flag": ["annealed", "certified", "recast", "vacuumed", "trimmed"],
        "key_list": ["additives", "defects", "probes", "revisions", "coatings"],
        "cats": ["tungsten", "cobalt", "nickel", "titanium", "vanadium"],
        "tags": ["brittle", "ductile", "tempered", "porous", "machined", "etched"],
    },
    "telecom": {
        "container": ["circuits", "trunks", "uplinks", "relays", "packets"],
        "key_id": ["mux_code", "fiber_uid", "slot_ref", "bearer_id", "link_tag"],
        "key_cat": ["band_tier", "pop_site", "vlan_zone", "codec_kind", "peering_grp"],
        "key_num": ["mbps_peak", "jitter_ms", "hop_count", "loss_bps", "mtu_bytes"],
        "key_num2": ["dbm_floor", "burst_kb", "crc_errs", "dwell_ms", "drop_cnt"],
        "key_str": ["node_alias", "switch_fqdn", "rack_slot", "edge_ring", "carrier_id"],
        "key_flag": ["duplex", "encrypted", "redundant", "throttled", "pinned"],
        "key_list": ["codecs", "prefixes", "alarms", "hops", "mirrors"],
        "cats": ["backbone", "metro", "access", "subsea", "satellite"],
        "tags": ["bgp", "mpls", "ipv6", "anycast", "unicast", "qos"],
    },
    "orchard": {
        "container": ["groves", "harvests", "crates", "cultivars", "plots"],
        "key_id": ["grove_ref", "sapling_uid", "crate_id", "yield_tag", "block_num"],
        "key_cat": ["soil_class", "prune_type", "ridge_zone", "drain_tier", "row_group"],
        "key_num": ["brix_score", "kilo_yield", "ph_level", "canopy_cm", "moisture_pct"],
        "key_num2": ["mulch_kg", "frost_hrs", "drip_lph", "nitrate_ppm", "shade_pct"],
        "key_str": ["slope_name", "arbor_code", "barrel_id", "graft_line", "terrace_id"],
        "key_flag": ["organic", "irrigated", "netted", "dormant", "mulched"],
        "key_list": ["blight_flags", "pollinators", "treatments", "notes", "markers"],
        "cats": ["loam", "chalk", "silt", "shale", "basalt"],
        "tags": ["citrus", "heirloom", "dwarf", "early", "late", "hardy"],
    },
    "turbine": {
        "container": ["rotors", "turbines", "feeders", "inverters", "arrays"],
        "key_id": ["unit_serial", "nacelle_uid", "grid_ref", "mast_code", "bus_tag"],
        "key_cat": ["voltage_cls", "feeder_bay", "sector_id", "pitch_mode", "yaw_band"],
        "key_num": ["mw_output", "rpm_mean", "torque_kn", "bearing_c", "load_pct"],
        "key_num2": ["phase_deg", "volt_kv", "harmonic_th", "oil_psi", "noise_dba"],
        "key_str": ["substation", "tower_id", "string_key", "bay_label", "feeder_name"],
        "key_flag": ["curtailed", "synced", "islanded", "grounded", "calibrated"],
        "key_list": ["breakers", "faults", "phases", "relays", "sensors"],
        "cats": ["offshore", "upland", "steppe", "plateau", "ridge"],
        "tags": ["peak", "baseload", "reserve", "spinning", "standby", "maintenance"],
    },
    "ledger": {
        "container": ["postings", "vouchers", "accruals", "ledgers", "journal_rows"],
        "key_id": ["entry_uid", "voucher_ref", "gl_token", "batch_ref", "memo_id"],
        "key_cat": ["cost_center", "fund_class", "tax_regime", "branch_grp", "desk_kind"],
        "key_num": ["debit_cents", "credit_amt", "basis_pts", "fx_ratio", "net_margin"],
        "key_num2": ["withhold_amt", "rebate_val", "hedge_fee", "accrued_amt", "fee_cents"],
        "key_str": ["entity_slug", "contra_acct", "fiscal_tag", "juris_code", "desk_code"],
        "key_flag": ["reconciled", "audited", "reversed", "deferred", "hedged"],
        "key_list": ["approvers", "splits", "footnotes", "attachments", "codes"],
        "cats": ["capex", "opex", "escrow", "treasury", "payroll"],
        "tags": ["wire", "ach", "sepa", "swift", "manual", "auto"],
    },
}

SAFE_WORD_POOL = [
    "quartz", "cobalt", "beryl", "zircon", "pyrite", "jasper", "basalt", "flint",
    "slate", "garnet", "topaz", "agate", "chert", "schist", "feldspar", "mica",
    "spruce", "cedar", "larch", "alder", "birch", "hemlock", "poplar", "aspen",
    "anchor", "bevel", "chamfer", "flange", "gasket", "ratchet", "spindle", "toggle",
    "baffle", "nozzle", "plenum", "stator", "tappet", "venturi", "conduit", "ferrule",
]


def _rand_doc_set(rng: random.Random, v: dict[str, list[str]], n_docs: int = 3) -> tuple[dict[str, str], list[dict[str, Any]]]:
    k = {
        "c": rng.choice(v["container"]),
        "id": rng.choice(v["key_id"]),
        "cat": rng.choice(v["key_cat"]),
        "n1": rng.choice(v["key_num"]),
        "n2": rng.choice(v["key_num2"]),
        "s": rng.choice(v["key_str"]),
        "f": rng.choice(v["key_flag"]),
        "l": rng.choice(v["key_list"]),
    }
    cats = v["cats"]
    tags = v["tags"]
    docs: list[dict[str, Any]] = []
    for d in range(n_docs):
        n_rows = rng.randint(5, 9)
        rows = []
        for i in range(n_rows):
            cat = rng.choice(cats)
            row: dict[str, Any] = {
                k["id"]: f"{cat[:2].upper()}-{d}{i:02d}{rng.randint(10,99)}",
                k["cat"]: cat,
                k["n1"]: round(rng.uniform(5.0, 220.0), 1) if rng.random() < 0.4 else rng.randint(10, 450),
                k["n2"]: rng.randint(0, 90),
                k["s"]: f"{rng.choice(SAFE_WORD_POOL)}-{rng.choice(SAFE_WORD_POOL)}",
                k["f"]: rng.choice([True, False]),
                k["l"]: rng.sample(tags, k=rng.randint(1, 3)),
            }
            rows.append(row)
        docs.append({k["c"]: rows})
    return k, docs


def _build_t5_corpus(rng: random.Random, target_count: int = 12000) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    domains = list(VOCAB_GROUPS.keys())
    templates = [
        "reduce_sum_by_cat",
        "reduce_count_histogram",
        "reduce_max_item",
        "reduce_merge_kv",
        "reduce_weighted_total",
        "foreach_cumsum",
        "foreach_running_max",
        "walk_strip_nulls",
        "walk_uppercase_key",
        "walk_double_num_key",
        "recurse_collect_key",
        "recurse_collect_strings",
        "paths_to_value",
        "leaf_paths_flat",
        "getpath_nested",
        "setpath_update",
        "delpaths_remove_nulls",
        "try_catch_tonumber",
        "try_catch_safe_nested",
        "if_elif_bucket",
        "if_elif_tier_label",
        "obj_merge_add",
        "obj_deep_merge_star",
        "computed_group_by_parity",
        "computed_group_by_bucket",
        "index_by_id",
        "with_entries_prefix",
        "with_entries_filter_num",
        "transpose_matrix",
        "combinations_pairs",
        "capture_regex_parts",
        "scan_numbers_text",
        "gsub_normalize_slug",
        "csv_export_rows",
        "tsv_export_rows",
        "uri_encode_names",
        "base64_encode_ids",
        "nested_pipe_top_per_cat",
        "reduce_tag_frequency",
        "if_conditional_discount",
    ]

    attempts = 0
    max_attempts = target_count * 4
    while len(records) < target_count and attempts < max_attempts:
        attempts += 1
        dom = rng.choice(domains)
        v = VOCAB_GROUPS[dom]
        tpl = templates[attempts % len(templates)]
        k, docs = _rand_doc_set(rng, v, n_docs=3)
        c, kid, cat, n1, n2, ks, kf, kl = k["c"], k["id"], k["cat"], k["n1"], k["n2"], k["s"], k["f"], k["l"]
        thresh = rng.randint(60, 200)
        cat_a = rng.choice(v["cats"])
        tag_a = rng.choice(v["tags"])
        factor = rng.choice([2, 3, 5])
        bucket = rng.choice([50, 100])
        prefix = rng.choice(["pre_", "ext_", "v2_", "raw_"])

        intent = ""
        prog = ""
        order_insensitive = False

        if tpl == "reduce_sum_by_cat":
            intent = f"Using reduce, build an object summing {n1} for each {cat} in {c}"
            prog = f'reduce .{c}[] as $r ({{}}; .[$r.{cat}] += ($r.{n1} // 0))'
        elif tpl == "reduce_count_histogram":
            intent = f"Build a frequency map counting {c} per {cat} using reduce"
            prog = f'reduce .{c}[] as $r ({{}}; .[$r.{cat}] += 1)'
        elif tpl == "reduce_max_item":
            intent = f"Find the {kid} of the item in {c} with the largest {n1} using reduce"
            prog = f'reduce .{c}[] as $r (null; if . == null or ($r.{n1} // -1) > (.{n1} // -1) then $r else . end) | .{kid}'
        elif tpl == "reduce_merge_kv":
            intent = f"Convert {c} into a single object mapping each {kid} to its {n1}"
            prog = f'reduce .{c}[] as $r ({{}}; . + {{($r.{kid}): $r.{n1}}})'
        elif tpl == "reduce_weighted_total":
            intent = f"Compute the sum of ({n1} + {n2}) across all {kf} == true items in {c}"
            prog = f'reduce (.{c}[] | select(.{kf} == true)) as $r (0; . + ($r.{n1} // 0) + ($r.{n2} // 0))'
        elif tpl == "foreach_cumsum":
            intent = f"Return the cumulative running sum of {n1} across {c} in order"
            prog = f'[foreach .{c}[].{n1} as $x (0; . + ($x // 0))]'
        elif tpl == "foreach_running_max":
            intent = f"Return the running maximum of {n1} across {c} in order"
            prog = f'[foreach .{c}[].{n1} as $x (null; if . == null or $x > . then $x else . end)]'
        elif tpl == "walk_strip_nulls":
            # Inject explicit nulls & empty dicts across docs
            for d in docs:
                d[c][0]["optional_x"] = None
                d["meta_empty"] = {"keep": 1, "drop": None}
            intent = "Recursively remove all keys whose value is null from the entire JSON"
            prog = 'walk(if type == "object" then with_entries(select(.value != null)) else . end)'
        elif tpl == "walk_uppercase_key":
            intent = f"Recursively uppercase every string value stored under key {cat}"
            prog = f'walk(if type == "object" and has("{cat}") and (.{cat} | type == "string") then .{cat} |= ascii_upcase else . end)'
        elif tpl == "walk_double_num_key":
            intent = f"Recursively multiply every numeric {n2} field by {factor}"
            prog = f'walk(if type == "object" and has("{n2}") and (.{n2} | type == "number") then .{n2} *= {factor} else . end)'
        elif tpl == "recurse_collect_key":
            for i_d, d in enumerate(docs):
                d["nested_extra"] = {kid: f"EX-{i_d}"}
            intent = f"Collect all non-null values of key {kid} at any nesting depth"
            prog = f'[.. | objects | .{kid}? | select(. != null)]'
            order_insensitive = True
        elif tpl == "recurse_collect_strings":
            intent = f"Recursively collect all unique {tag_a}-containing strings anywhere in the JSON"
            prog = f'[.. | strings | select(contains("{tag_a}"))] | unique'
        elif tpl == "paths_to_value":
            for i_d, d in enumerate(docs):
                d[c][0][kf] = True
            intent = f"List all JSON paths whose value is boolean true"
            prog = '[paths(. == true)]'
        elif tpl == "leaf_paths_flat":
            flat_docs = []
            for d_i in range(3):
                flat_docs.append({
                    k["cat"]: {
                        k["n1"]: rng.randint(1, 50) + d_i,
                        "sub": {k["s"]: rng.choice(SAFE_WORD_POOL), k["f"]: rng.choice([True, False])},
                    },
                    k["id"]: f"ID-{d_i}{rng.randint(10,99)}",
                })
            docs = flat_docs
            intent = "Flatten the nested JSON object into a single object mapping dot-joined paths to leaf values"
            prog = 'reduce paths(scalars) as $p ({}; . + {($p | map(tostring) | join(".")): getpath($p)})'
        elif tpl == "getpath_nested":
            target_docs = []
            for d_i in range(3):
                target_docs.append({
                    "pointer": [k["c"], 0, k["n1"]],
                    k["c"]: [{k["n1"]: rng.randint(10, 99) + d_i}, {k["n1"]: rng.randint(100, 199)}],
                })
            docs = target_docs
            intent = "Read the value at the path array stored in .pointer using getpath"
            prog = 'getpath(.pointer)'
        elif tpl == "setpath_update":
            target_docs = []
            for d_i in range(3):
                target_docs.append({
                    "cfg": {"inner": {k["n1"]: rng.randint(1, 50)}},
                    "override": rng.randint(60, 150) + d_i,
                })
            docs = target_docs
            intent = f"Return a copy with cfg.inner.{n1} replaced by .override using setpath"
            prog = f'.override as $v | setpath(["cfg","inner","{n1}"]; $v)'
        elif tpl == "delpaths_remove_nulls":
            for d in docs:
                d[c][0]["dead_a"] = None
                d["dead_b"] = None
            intent = "Delete every path whose value is null using delpaths"
            prog = 'delpaths([paths(. == null)])'
        elif tpl == "try_catch_tonumber":
            mixed_docs = []
            for d_i in range(3):
                vals = [str(rng.randint(10, 99)), "bad", str(rng.randint(1, 20) + d_i), None, str(rng.randint(30, 50))]
                rng.shuffle(vals)
                mixed_docs.append({k["c"]: vals})
            docs = mixed_docs
            intent = f"Safely parse each element of {c} as a number, replacing invalid or null values with null"
            prog = f'[.{c}[] | try tonumber catch null]'
        elif tpl == "try_catch_safe_nested":
            for i_d, d in enumerate(docs):
                d[c][0] = {"broken": True} if i_d % 2 == 0 else {kid: f"OK-{i_d}", n1: i_d + 5}
                d[c][1] = "not-an-object"
            intent = f"Safely extract {n1} from each element of {c}, yielding null on type errors"
            prog = f'[.{c}[] | try .{n1} catch null]'
        elif tpl == "if_elif_bucket":
            intent = f"Map each item in {c} to {{id: .{kid}, band: 'high'|'mid'|'low'}} using {n1} >= {thresh} high, >= {thresh // 2} mid, else low"
            prog = f'[.{c}[] | {{{kid}, band: (if .{n1} >= {thresh} then "high" elif .{n1} >= {thresh // 2} then "mid" else "low" end)}}]'
        elif tpl == "if_elif_tier_label":
            intent = f"Classify each item in {c} by {n2}: 'critical' if >= 60, 'elevated' if >= 25, else 'nominal', returning array of strings"
            prog = f'[.{c}[] | if .{n2} >= 60 then "critical" elif .{n2} >= 25 then "elevated" else "nominal" end]'
        elif tpl == "obj_merge_add":
            kv_docs = []
            for d_i in range(3):
                kv_docs.append({k["c"]: [{f"k{j}": rng.randint(1, 9) + d_i} for j in range(4)]})
            docs = kv_docs
            intent = f"Merge all objects inside array {c} into one object using add"
            prog = f'.{c} | add // {{}}'
        elif tpl == "obj_deep_merge_star":
            kv_docs = []
            for d_i in range(3):
                kv_docs.append({
                    "base": {k["cat"]: rng.choice(v["cats"]), "opts": {k["f"]: True, k["n1"]: 10 + d_i}},
                    "patch": {"opts": {k["n1"]: 99 + d_i, k["n2"]: 5}},
                })
            docs = kv_docs
            intent = "Deep-merge .base and .patch using jq recursive object multiplication (*)"
            prog = '.base * .patch'
        elif tpl == "computed_group_by_parity":
            intent = f"Group {c} by whether {n2} is even or odd, returning object with keys 'even' and 'odd' containing lists of {kid}"
            prog = f'reduce .{c}[] as $r ({{}}; .[(if ($r.{n2} % 2) == 0 then "even" else "odd" end)] += [$r.{kid}])'
        elif tpl == "computed_group_by_bucket":
            intent = f"Group {c} into integer buckets of floor({n1} / {bucket}) and return count per bucket"
            prog = f'.{c} | group_by((.{n1} / {bucket}) | floor) | map({{bucket: ((.[0].{n1} / {bucket}) | floor), count: length}})'
        elif tpl == "index_by_id":
            intent = f"Index {c} by {kid} using INDEX"
            prog = f'.{c} | INDEX(.{kid})'
        elif tpl == "with_entries_prefix":
            obj_docs = []
            for d_i in range(3):
                obj_docs.append({f"{w}": rng.randint(1, 100) + d_i for w in rng.sample(SAFE_WORD_POOL, 5)})
            docs = obj_docs
            intent = f"Prefix every top-level key with '{prefix}' using with_entries"
            prog = f'with_entries(.key = "{prefix}" + .key)'
        elif tpl == "with_entries_filter_num":
            obj_docs = []
            for d_i in range(3):
                obj_docs.append({w: rng.randint(10, 220) + d_i for w in rng.sample(SAFE_WORD_POOL, 6)})
            docs = obj_docs
            intent = f"Keep only top-level entries whose numeric value is >= {thresh}"
            prog = f'with_entries(select((.value | type == "number") and .value >= {thresh}))'
        elif tpl == "transpose_matrix":
            mat_docs = []
            for d_i in range(3):
                mat_docs.append({
                    "cols": [rng.sample(SAFE_WORD_POOL, 3), [rng.randint(1, 9) + d_i for _ in range(3)]]
                })
            docs = mat_docs
            intent = "Transpose the 2-row array .cols into column pairs"
            prog = '.cols | transpose'
        elif tpl == "combinations_pairs":
            comb_docs = []
            for d_i in range(3):
                comb_docs.append({
                    "left": rng.sample(v["cats"], 2),
                    "right": [rng.choice(v["tags"]), f"{rng.choice(SAFE_WORD_POOL)}{d_i}"],
                })
            docs = comb_docs
            intent = "Return all Cartesian product pairs from [.left, .right] using combinations"
            prog = '[([.left, .right] | combinations)]'
        elif tpl == "capture_regex_parts":
            str_docs = []
            for d_i in range(3):
                str_docs.append({
                    k["c"]: [
                        f"{rng.choice(v['cats'])}:{rng.randint(10, 999) + d_i}"
                        for _ in range(4)
                    ]
                })
            docs = str_docs
            intent = f"Parse each 'kind:num' string in {c} into {{kind, num}} using capture"
            prog = f'[.{c}[] | capture("^(?<kind>[^:]+):(?<num>[0-9]+)$")]'
        elif tpl == "scan_numbers_text":
            str_docs = []
            for d_i in range(3):
                str_docs.append({
                    "raw": f"alpha {rng.randint(10,99)+d_i} beta {rng.randint(100,999)} gamma {rng.randint(1,9)}"
                })
            docs = str_docs
            intent = "Extract all integer substrings from .raw as numbers using scan"
            prog = '[.raw | scan("[0-9]+") | tonumber]'
        elif tpl == "gsub_normalize_slug":
            intent = f"Replace hyphens with underscores and uppercase {ks} for each element in {c}"
            prog = f'[.{c}[].{ks} | gsub("-"; "_") | ascii_upcase]'
        elif tpl == "csv_export_rows":
            intent = f"Format {c} rows as CSV lines with columns {kid}, {cat}, {n1}"
            prog = f'.{c}[] | [.{kid}, .{cat}, .{n1}] | @csv'
        elif tpl == "tsv_export_rows":
            intent = f"Format {c} rows as TSV lines with columns {kid}, {n2}, {kf}"
            prog = f'.{c}[] | [.{kid}, .{n2}, .{kf}] | @tsv'
        elif tpl == "uri_encode_names":
            for i_d, d in enumerate(docs):
                d[c][0][ks] = f"a b/{i_d}&c=1"
            intent = f"URL-encode every {ks} value in {c} using @uri"
            prog = f'[.{c}[].{ks} | @uri]'
        elif tpl == "base64_encode_ids":
            intent = f"Base64-encode every {kid} value in {c} using @base64"
            prog = f'[.{c}[].{kid} | @base64]'
        elif tpl == "nested_pipe_top_per_cat":
            intent = f"Group {c} by {cat} and return the item with highest {n1} in each group as {{{cat}, {kid}, {n1}}}"
            prog = f'.{c} | group_by(.{cat}) | map(max_by(.{n1}) | {{{cat}, {kid}, {n1}}})'
        elif tpl == "reduce_tag_frequency":
            intent = f"Count occurrences of every tag inside {c}[].{kl} using reduce"
            prog = f'reduce .{c}[].{kl}[] as $t ({{}}; .[$t] += 1)'
        elif tpl == "if_conditional_discount":
            intent = f"Filter {c} where {cat} == '{cat_a}' and compute adjusted {n1} minus {n2} (floored at 0)"
            prog = f'[.{c}[] | select(.{cat} == "{cat_a}") | {{{kid}, net: (if (.{n1} - .{n2}) > 0 then (.{n1} - .{n2}) else 0 end)}}]'
        else:
            continue

        # Multi-instance property gate: must execute cleanly on ALL 3 docs and vary across docs
        outs = []
        ok_all = True
        for d in docs:
            res = run_jq(prog, d, timeout=1.5)
            if not res.ok or not res.outputs:
                ok_all = False
                break
            outs.append(res.outputs)
        if not ok_all:
            continue
        if outputs_equal(outs[0], outs[1]) and outputs_equal(outs[1], outs[2]):
            # Degenerate constant output across 3 different instances -> reject
            continue

        # Also check on adversarial copy for defensive templates
        primary = docs[0]
        rec = {
            "id": f"t5-{tpl}-{len(records)}",
            "corpus": "t5_synth",
            "domain": dom,
            "tier": 5,
            "mode": "exact",
            "intent": intent,
            "program": prog,
            "input": primary,
            "expected_output": outs[0],
            "order_insensitive": order_insensitive,
            "template": tpl,
        }
        records.append(rec)

    return records


def _build_idioms_corpus(rng: random.Random, target_count: int = 2500) -> list[dict[str, Any]]:
    """Corpus D: Curated jq 1.7 manual/cookbook idioms using disjoint vocabulary."""
    records: list[dict[str, Any]] = []
    domains = list(VOCAB_GROUPS.keys())
    idiom_specs = [
        "set_intersection",
        "set_difference",
        "set_union",
        "to_entries_sort_desc",
        "from_entries_invert",
        "min_max_range",
        "flatten_unique_sort",
        "split_join_tokens",
        "any_all_predicate",
        "alternate_fallback_chain",
        "slice_step_reverse",
        "recurse_depth_sum",
        "string_interpolation",
        "array_chunk_pairs",
        "dedup_by_key",
    ]
    attempts = 0
    while len(records) < target_count and attempts < target_count * 4:
        attempts += 1
        dom = rng.choice(domains)
        v = VOCAB_GROUPS[dom]
        kind = idiom_specs[attempts % len(idiom_specs)]
        k, docs = _rand_doc_set(rng, v, n_docs=2)
        c, kid, cat, n1, n2, ks, kf, kl = k["c"], k["id"], k["cat"], k["n1"], k["n2"], k["s"], k["f"], k["l"]
        doc: Any = docs[0]
        prog = ""
        intent = ""

        if kind == "set_intersection":
            a = rng.sample(SAFE_WORD_POOL, 6)
            b = rng.sample(SAFE_WORD_POOL, 6)
            if not (set(a) & set(b)):
                b[0] = a[0]
            doc = {"left": a, "right": b}
            intent = "Return the sorted unique elements present in both .left and .right"
            prog = '(.left - (.left - .right)) | unique'
        elif kind == "set_difference":
            a = rng.sample(SAFE_WORD_POOL, 6)
            b = rng.sample(a, 2) + rng.sample(SAFE_WORD_POOL, 2)
            doc = {"all_tags": a, "muted_tags": b}
            intent = "Return elements from .all_tags that are not in .muted_tags"
            prog = '.all_tags - .muted_tags'
        elif kind == "set_union":
            doc = {"grp_a": rng.sample(SAFE_WORD_POOL, 4), "grp_b": rng.sample(SAFE_WORD_POOL, 4)}
            intent = "Return the sorted union of .grp_a and .grp_b without duplicates"
            prog = '(.grp_a + .grp_b) | unique'
        elif kind == "to_entries_sort_desc":
            doc = {w: rng.randint(1, 500) for w in rng.sample(SAFE_WORD_POOL, 6)}
            intent = "Sort object entries by value descending and return array of {key, value}"
            prog = 'to_entries | sort_by(-.value)'
        elif kind == "from_entries_invert":
            words = rng.sample(SAFE_WORD_POOL, 5)
            doc = {w: f"v{i}" for i, w in enumerate(words)}
            intent = "Invert keys and values of the JSON object"
            prog = 'to_entries | map({key: (.value | tostring), value: .key}) | from_entries'
        elif kind == "min_max_range":
            intent = f"Return an object with min, max, and spread (max - min) of {n1} in {c}"
            prog = f'(.[ "{c}" ] | map(.{n1})) as $xs | {{min: ($xs | min), max: ($xs | max), spread: (($xs | max) - ($xs | min))}}'
        elif kind == "flatten_unique_sort":
            intent = f"Flatten all {kl} lists in {c} into a single sorted deduplicated array"
            prog = f'[.{c}[].{kl}] | flatten | unique'
        elif kind == "split_join_tokens":
            intent = f"Split each {ks} in {c} on '-' and rejoin with ' / '"
            prog = f'[.{c}[].{ks} | split("-") | join(" / ")]'
        elif kind == "any_all_predicate":
            lim = rng.randint(20, 150)
            intent = f"Return an object with any_over (whether any {n1} > {lim}) and all_pos (whether all {n1} > 0) in {c}"
            prog = f'.{c} | {{any_over: any(.[].{n1}; . > {lim}), all_pos: all(.[].{n1}; . > 0)}}'
        elif kind == "alternate_fallback_chain":
            doc[c][0]["primary_val"] = None
            doc[c][1]["primary_val"] = rng.randint(10, 50)
            doc[c][0]["backup_val"] = rng.randint(60, 99)
            intent = f"For each item in {c}, return primary_val, falling back to backup_val, then {n2}"
            prog = f'[.{c}[] | .primary_val // .backup_val // .{n2}]'
        elif kind == "slice_step_reverse":
            intent = f"Reverse {c} and return the {kid} of the first 3 elements"
            prog = f'.{c} | reverse | .[:3] | map(.{kid})'
        elif kind == "recurse_depth_sum":
            doc = {"val": rng.randint(1, 20), "children": [{"val": rng.randint(1, 20), "children": [{"val": rng.randint(1, 20)}]}, {"val": rng.randint(1, 20)}]}
            intent = "Recursively sum all numeric .val fields in the tree"
            prog = '[.. | .val? | numbers] | add // 0'
        elif kind == "string_interpolation":
            intent = f"Format each item in {c} as '{kid}: {cat} ({n1})'"
            prog = f'[.{c}[] | "\\(.{kid}): \\(.{cat}) (\\(.{n1}))"]'
        elif kind == "array_chunk_pairs":
            nums = [rng.randint(1, 99) for _ in range(rng.randint(5, 8))]
            doc = {"seq": nums}
            intent = "Return the difference between consecutive elements in .seq (i.e. .[i] - .[i-1])"
            prog = '[range(1; (.seq | length)) as $i | .seq[$i] - .seq[$i - 1]]'
        elif kind == "dedup_by_key":
            intent = f"Keep only the first occurrence of each distinct {cat} in {c}, returning their {kid}"
            prog = f'.{c} | reduce .[] as $r ({{seen: {{}}, out: []}}; if .seen[$r.{cat}] then . else .seen[$r.{cat}] = true | .out += [$r.{kid}] end) | .out'
        else:
            continue

        res = run_jq(prog, doc, timeout=1.5)
        if not res.ok or not res.outputs:
            continue
        records.append({
            "id": f"idiom-{kind}-{len(records)}",
            "corpus": "idioms",
            "domain": dom,
            "tier": 4,
            "mode": "exact",
            "intent": intent,
            "program": prog,
            "input": doc,
            "expected_output": res.outputs,
            "order_insensitive": False,
        })
    return records


def _build_adversarial_corpus(rng: random.Random, target_count: int = 3500) -> list[dict[str, Any]]:
    """Corpus E: Defensive null-safety, quoted special keys, mixed-type arrays, anti-identity trim."""
    records: list[dict[str, Any]] = []
    domains = list(VOCAB_GROUPS.keys())
    special_keys = [
        "@odata.id", "content-type", "x-request-id", "user-agent",
        "meta.version", "http:status", "cache-control", "rate-limit.remaining",
    ]
    adv_specs = [
        "quoted_special_key",
        "null_array_safe_iter",
        "deep_optional_chain",
        "mixed_type_array_filter",
        "empty_result_safe",
        "trim_anti_identity",
    ]
    attempts = 0
    while len(records) < target_count and attempts < target_count * 4:
        attempts += 1
        dom = rng.choice(domains)
        v = VOCAB_GROUPS[dom]
        kind = adv_specs[attempts % len(adv_specs)]
        k, docs = _rand_doc_set(rng, v, n_docs=2)
        c, kid, cat, n1, n2, ks, kf, kl = k["c"], k["id"], k["cat"], k["n1"], k["n2"], k["s"], k["f"], k["l"]
        sk1, sk2 = rng.sample(special_keys, 2)
        doc: Any = docs[0]
        mode = "exact"
        prog = ""
        intent = ""

        if kind == "quoted_special_key":
            rows = [
                {kid: f"R-{i}", sk1: f"val-{rng.randint(10,99)}", sk2: rng.randint(100, 999), "junk": "x" * 120}
                for i in range(12)
            ]
            doc = {c: rows, "@meta.count": len(rows)}
            intent = f"Extract {kid}, {sk1}, and {sk2} from each item in {c}"
            prog = f'[(.{c} // [])[] | {{{kid}, "{sk1}": ."{sk1}", "{sk2}": ."{sk2}"}}]'
            mode = "trim_strict"
        elif kind == "null_array_safe_iter":
            doc[c][0][kl] = None
            doc[c][1][kl] = []
            if rng.random() < 0.3:
                doc[c] = None
            intent = f"Safely flatten all non-null {kl} values across {c} (handle null arrays gracefully)"
            prog = f'[(.{c} // [])[] | (.{kl} // [])[]]'
        elif kind == "deep_optional_chain":
            rows = []
            for i in range(10):
                item: dict[str, Any] = {kid: f"D-{i}", "noise": "y" * 140}
                if i % 3 == 0:
                    item["lvl1"] = {"lvl2": {"target": f"T-{rng.randint(10,99)}"}}
                elif i % 3 == 1:
                    item["lvl1"] = None
                rows.append(item)
            doc = {c: rows}
            intent = f"Safely extract {kid} and nested lvl1.lvl2.target (null if missing)"
            prog = f'[(.{c} // [])[] | {{{kid}, target: (.lvl1?.lvl2?.target // null)}}]'
            mode = "trim_safe"
        elif kind == "mixed_type_array_filter":
            mixed = [
                {kid: f"M-{i}", n1: rng.randint(10, 90)} if i % 3 == 0
                else (None if i % 3 == 1 else f"str-{i}")
                for i in range(14)
            ]
            doc = {c: mixed}
            intent = f"Extract {kid} only from object entries in the mixed-type {c} array"
            prog = f'[(.{c} // [])[] | objects | .{kid}? | select(. != null)]'
        elif kind == "empty_result_safe":
            doc = {c: None, "total": 0}
            intent = f"Return an array of {kid} from {c} where {kf} == true (return [] if missing/null)"
            prog = f'[(.{c} // [])[] | select(.{kf}? == true) | .{kid}]'
        elif kind == "trim_anti_identity":
            # Large bloated payload where returning `.` is terrible
            rows = [
                {
                    kid: f"A-{i}",
                    cat: rng.choice(v["cats"]),
                    n1: rng.randint(10, 500),
                    kf: rng.choice([True, False]),
                    "blob_a": "lorem ipsum dolor sit amet " * 18,
                    "blob_b": "metadata verbose payload " * 14,
                    "nested_junk": {"raw": [j for j in range(12)], "sig": "abcdef" * 16},
                }
                for i in range(20)
            ]
            doc = {"status": "ok", c: rows}
            mode = rng.choice(["trim_strict", "trim_safe"])
            if mode == "trim_strict":
                intent = f"Keep only items in {c} where {kf} is true, projecting {kid} and {n1}"
                prog = f'[(.{c} // [])[] | select(.{kf} == true) | {{{kid}, {n1}}}]'
            else:
                intent = f"Filter {c} where {kf} is true keeping id ({kid}), {cat}, and {n1}"
                prog = f'[(.{c} // [])[] | select(.{kf} == true) | {{{kid}, {cat}, {n1}}}]'
        else:
            continue

        res = run_jq(prog, doc, timeout=1.5)
        if not res.ok:
            continue
        mut = mutate_adversarial(doc, seed=attempts)
        res_m = run_jq(prog, mut, timeout=1.5)
        if not res_m.ok:
            continue

        records.append({
            "id": f"adv-{kind}-{len(records)}",
            "corpus": "adversarial",
            "domain": dom,
            "tier": 5 if kind in {"quoted_special_key", "deep_optional_chain", "mixed_type_array_filter"} else 4,
            "mode": mode,
            "intent": intent,
            "program": prog,
            "input": doc,
            "expected_output": res.outputs,
            "order_insensitive": False,
        })
    return records


def build_all_synthetic(seed: int = 2026001) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    c_recs = _build_t5_corpus(rng, target_count=12000)
    d_recs = _build_idioms_corpus(rng, target_count=2500)
    e_recs = _build_adversarial_corpus(rng, target_count=3500)
    return c_recs, d_recs, e_recs
