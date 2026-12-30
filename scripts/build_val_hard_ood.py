"""Build val_hard_ood.jsonl (120 natural human-phrased tasks across brand-new domains).

Domains (0% overlap with train, nl2jq-bench, jqBench, MCPTrim-OOD):
  podcast, bakery, astronomy, botany

Tests the EXACT OOD skills where synthetic SFT models stumble:
- Concise natural English phrasing ("total X per Y", "entries tagged Z", etc.)
- Array membership via index() (NOT contains("str") crash!)
- Clean output keys (zero '?_' artifacts!)
- T5 constructs (reduce, foreach, walk, .., paths/getpath/setpath/delpaths, try/catch, if/elif, INDEX, with_entries, capture, scan, @csv)
- Clean-key bloated JSON trim_strict & trim_safe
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

from jqtrim.jq_runner import extract_leaf_values, run_jq
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt
from jqtrim.schema_extractor import extract_schema_context

OUT_PATH = ROOT / "artifacts" / "datasets" / "val_hard_ood.jsonl"


def _est_tokens(obj: Any) -> int:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return max(1, len(s) // 4)


def _make_domain_records(rng: random.Random) -> list[dict[str, Any]]:
    specs: list[tuple[str, str, int, str, Any, str, bool]] = []

    # --- 1. PODCAST ---
    eps = [
        {"ep_code": "P01", "show": "Signal", "minutes": 42, "plays": 12400, "explicit": False, "topics": ["ai", "systems"], "guest": {"handle": "ada", "bio": "x" * 160}, "notes": "verbose " * 22},
        {"ep_code": "P02", "show": "Kernel", "minutes": 68, "plays": 8900, "explicit": True, "topics": ["rust", "linux"], "guest": None, "notes": "verbose " * 22},
        {"ep_code": "P03", "show": "Signal", "minutes": 35, "plays": 19200, "explicit": False, "topics": ["ml", "rust"], "guest": {"handle": "bob", "bio": "y" * 160}, "notes": "verbose " * 22},
        {"ep_code": "P04", "show": "Vector", "minutes": 51, "plays": 6100, "explicit": True, "topics": ["db", "ai"], "guest": {"handle": "cy", "bio": "z" * 160}, "notes": "verbose " * 22},
        {"ep_code": "P05", "show": "Kernel", "minutes": 44, "plays": 15700, "explicit": False, "topics": ["ai", "infra"], "guest": None, "notes": "verbose " * 22},
    ]
    pod_small = [{k: v for k, v in e.items() if k not in {"notes"}} for e in eps]
    for e in pod_small:
        if e["guest"]:
            e["guest"] = {"handle": e["guest"]["handle"]}
    pod_doc = {"episodes": pod_small}
    specs.extend([
        ("podcast", "exact", 1, "how many episodes are there", pod_doc, ".episodes | length", False),
        ("podcast", "exact", 2, "episodes tagged with ai (return ep_code values)", pod_doc, '[.episodes[] | select(.topics | index("ai")) | .ep_code]', True),
        ("podcast", "exact", 2, "non-explicit episodes longer than 40 minutes (return show and ep_code)", pod_doc, '[.episodes[] | select(.explicit == false and .minutes > 40) | {show, ep_code}]', False),
        ("podcast", "exact", 3, "total plays per show", pod_doc, '.episodes | group_by(.show) | map({show: .[0].show, plays: (map(.plays) | add)})', True),
        ("podcast", "exact", 3, "top 2 episodes by plays returning ep_code and plays", pod_doc, '.episodes | sort_by(-.plays)[:2] | map({ep_code, plays})', False),
        ("podcast", "exact", 3, "unique sorted topics across all episodes", pod_doc, '[.episodes[].topics[]] | unique', False),
        ("podcast", "exact", 4, "format episodes as CSV with ep_code, show, minutes", pod_doc, '.episodes[] | [.ep_code, .show, .minutes] | @csv', False),
        ("podcast", "exact", 5, "total plays per show as a single object", pod_doc, 'reduce .episodes[] as $e ({}; .[$e.show] += $e.plays)', False),
        ("podcast", "exact", 5, "running cumulative minutes across episodes", pod_doc, '[foreach .episodes[].minutes as $m (0; . + $m)]', False),
        ("podcast", "exact", 5, "remove every null property recursively", pod_doc, 'walk(if type == "object" then with_entries(select(.value != null)) else . end)', False),
        ("podcast", "exact", 5, "index episodes by ep_code", pod_doc, '.episodes | INDEX(.ep_code)', False),
        ("podcast", "exact", 5, "count how many episodes cover each topic as an object", pod_doc, 'reduce .episodes[].topics[] as $t ({}; .[$t] += 1)', False),
        ("podcast", "exact", 5, "bucket episodes into long (>=50m), medium (>=40m), short", pod_doc, '[.episodes[] | {ep_code, length_band: (if .minutes >= 50 then "long" elif .minutes >= 40 then "medium" else "short" end)}]', False),
        ("podcast", "exact", 5, "guest handles that are not null", pod_doc, '[.episodes[] | .guest?.handle? | select(. != null)]', False),
        ("podcast", "exact", 5, "episode ep_code with the most plays", pod_doc, '.episodes | max_by(.plays) | .ep_code', False),
    ])
    # Bloated podcast trim tasks (repeat 20 items -> >10 KB)
    big_eps = []
    for i in range(28):
        big_eps.append({
            "id": f"ep-{i:03d}",
            "title": f"Episode {i}: Deep Dive",
            "show": rng.choice(["Signal", "Kernel", "Vector"]),
            "plays": rng.randint(500, 35000),
            "explicit": i % 4 == 0,
            "status": "published" if i % 5 else "draft",
            "topics": rng.sample(["ai", "rust", "linux", "db", "ml"], 2),
            "guest": {"handle": f"guest_{i%6}", "bio": "long biography " * 18} if i % 3 else None,
            "transcript": "word " * 80,
        })
    big_pod = {"episodes": big_eps, "cursor": "next"}
    specs.extend([
        ("podcast", "trim_strict", 3, "published episodes with id, title, and plays only", big_pod, '[(.episodes // [])[] | select(.status == "published") | {id, title, plays}]', True),
        ("podcast", "trim_strict", 3, "non-explicit Signal episodes keeping id and guest handle", big_pod, '[(.episodes // [])[] | select(.explicit == false and .show == "Signal") | {id, guest: (.guest?.handle // null)}]', True),
        ("podcast", "trim_safe", 3, "episodes tagged rust while keeping key identifiers", big_pod, '[(.episodes // [])[] | select((.topics // []) | index("rust")) | {id, title, status, show, topics}]', True),
        ("podcast", "trim_strict", 4, "top 5 episodes by plays keeping id, title, and plays", big_pod, '(.episodes // []) | sort_by(-.plays)[:5] | map({id, title, plays})', False),
        ("podcast", "trim_safe", 3, "draft episodes with id, title, status, and show", big_pod, '[(.episodes // [])[] | select(.status == "draft") | {id, title, status, show}]', True),
    ])

    # --- 2. BAKERY ---
    bakes = [
        {"sku": "B1", "loaf": "sourdough", "grams": 850, "price_cents": 900, "vegan": True, "allergens": ["wheat"], "oven": "north"},
        {"sku": "B2", "loaf": "brioche", "grams": 500, "price_cents": 750, "vegan": False, "allergens": ["wheat", "egg", "dairy"], "oven": "south"},
        {"sku": "B3", "loaf": "rye", "grams": 700, "price_cents": 800, "vegan": True, "allergens": ["rye"], "oven": "north"},
        {"sku": "B4", "loaf": "focaccia", "grams": 600, "price_cents": 650, "vegan": True, "allergens": ["wheat", "sesame"], "oven": "east"},
        {"sku": "B5", "loaf": "babka", "grams": 550, "price_cents": 1100, "vegan": False, "allergens": ["wheat", "egg", "nuts"], "oven": "south"},
    ]
    bake_doc = {"loaves": bakes}
    specs.extend([
        ("bakery", "exact", 1, "list loaf names", bake_doc, '[.loaves[].loaf]', False),
        ("bakery", "exact", 2, "vegan loaves (return sku and loaf)", bake_doc, '[.loaves[] | select(.vegan == true) | {sku, loaf}]', False),
        ("bakery", "exact", 2, "loaves containing egg allergen (return loaf names)", bake_doc, '[.loaves[] | select(.allergens | index("egg")) | .loaf]', True),
        ("bakery", "exact", 3, "average price_cents of all loaves", bake_doc, '(.loaves | map(.price_cents) | add) / (.loaves | length)', False),
        ("bakery", "exact", 3, "count loaves per oven", bake_doc, '.loaves | group_by(.oven) | map({oven: .[0].oven, count: length})', True),
        ("bakery", "exact", 3, "total grams baked in north oven", bake_doc, '[.loaves[] | select(.oven == "north") | .grams] | add', False),
        ("bakery", "exact", 4, "loaves as TSV with sku, loaf, grams", bake_doc, '.loaves[] | [.sku, .loaf, .grams] | @tsv', False),
        ("bakery", "exact", 5, "price_cents total per oven as an object", bake_doc, 'reduce .loaves[] as $x ({}; .[$x.oven] += $x.price_cents)', False),
        ("bakery", "exact", 5, "map sku to loaf name in one object", bake_doc, 'reduce .loaves[] as $x ({}; . + {($x.sku): $x.loaf})', False),
        ("bakery", "exact", 5, "cumulative grams across loaves", bake_doc, '[foreach .loaves[].grams as $g (0; . + $g)]', False),
        ("bakery", "exact", 5, "label each loaf heavy (>=700g), medium (>=580g), light", bake_doc, '[.loaves[] | {sku, weight_cls: (if .grams >= 700 then "heavy" elif .grams >= 580 then "medium" else "light" end)}]', False),
        ("bakery", "exact", 5, "safely parse string prices into numbers or null", {"raw_prices": ["900", "oops", "750", None, "1100"]}, '[.raw_prices[] | try tonumber catch null]', False),
        ("bakery", "exact", 5, "flatten nested bakery config into dot-path object", {"north": {"temp": 240, "steam": True}, "south": {"temp": 210}}, 'reduce paths(scalars) as $p ({}; . + {($p | map(tostring) | join(".")): getpath($p)})', False),
        ("bakery", "exact", 5, "deep merge base and override objects", {"base": {"temp": 200, "opts": {"steam": True, "mins": 30}}, "override": {"opts": {"mins": 45}}}, '.base * .override', False),
        ("bakery", "exact", 5, "prefix all top-level keys with bake_", {"flour": 500, "water": 350, "salt": 12}, 'with_entries(.key = "bake_" + .key)', False),
    ])
    big_bakes = [
        {
            "id": f"bk-{i:03d}", "name": f"Loaf #{i}", "oven": rng.choice(["north", "south", "east"]),
            "vegan": i % 2 == 0, "price_cents": rng.randint(450, 1400),
            "allergens": rng.sample(["wheat", "egg", "dairy", "sesame", "nuts"], 2),
            "status": rng.choice(["ready", "baking", "sold_out"]),
            "recipe_notes": "mix fold rest " * 35,
            "nutrition": {"raw_table": "cal fat carb " * 25},
        }
        for i in range(28)
    ]
    big_bake_doc = {"batches": big_bakes}
    specs.extend([
        ("bakery", "trim_strict", 3, "vegan ready loaves with id, name, and price_cents", big_bake_doc, '[(.batches // [])[] | select(.vegan == true and .status == "ready") | {id, name, price_cents}]', True),
        ("bakery", "trim_safe", 3, "batches containing nuts allergen with key identifiers", big_bake_doc, '[(.batches // [])[] | select((.allergens // []) | index("nuts")) | {id, name, status, oven, allergens}]', True),
        ("bakery", "trim_strict", 4, "top 5 priciest batches with id, name, price_cents", big_bake_doc, '(.batches // []) | sort_by(-.price_cents)[:5] | map({id, name, price_cents})', False),
        ("bakery", "trim_safe", 3, "sold_out batches keeping id, name, status, oven", big_bake_doc, '[(.batches // [])[] | select(.status == "sold_out") | {id, name, status, oven}]', True),
        ("bakery", "trim_strict", 3, "north oven batches keeping id and status", big_bake_doc, '[(.batches // [])[] | select(.oven == "north") | {id, status}]', True),
    ])

    # --- 3. ASTRONOMY ---
    stars = [
        {"catalog": "S1", "constellation": "Lyra", "mag": 0.03, "ly_dist": 25.0, "binary": False, "bands": ["blue", "uv"]},
        {"catalog": "S2", "constellation": "Cygnus", "mag": 1.25, "ly_dist": 2615.0, "binary": False, "bands": ["white", "uv"]},
        {"catalog": "S3", "constellation": "Lyra", "mag": 3.52, "ly_dist": 960.0, "binary": True, "bands": ["blue", "xray"]},
        {"catalog": "S4", "constellation": "Orion", "mag": 0.42, "ly_dist": 548.0, "binary": False, "bands": ["red", "ir"]},
        {"catalog": "S5", "constellation": "Orion", "mag": 0.13, "ly_dist": 863.0, "binary": True, "bands": ["blue", "vis"]},
    ]
    astro_doc = {"objects": stars}
    specs.extend([
        ("astronomy", "exact", 1, "number of star objects", astro_doc, ".objects | length", False),
        ("astronomy", "exact", 2, "binary stars returning catalog codes", astro_doc, '[.objects[] | select(.binary == true) | .catalog]', True),
        ("astronomy", "exact", 2, "stars observed in uv band (catalog only)", astro_doc, '[.objects[] | select(.bands | index("uv")) | .catalog]', True),
        ("astronomy", "exact", 3, "brightest star (smallest mag) catalog code", astro_doc, '.objects | min_by(.mag) | .catalog', False),
        ("astronomy", "exact", 3, "count stars per constellation", astro_doc, '.objects | group_by(.constellation) | map({constellation: .[0].constellation, count: length})', True),
        ("astronomy", "exact", 3, "sum of ly_dist for Orion stars", astro_doc, '[.objects[] | select(.constellation == "Orion") | .ly_dist] | add', False),
        ("astronomy", "exact", 4, "extract all integer numbers from text", {"log": "frame 12 expos 450 gain 3"}, '[.log | scan("[0-9]+") | tonumber]', False),
        ("astronomy", "exact", 4, "parse each 'band:val' entry into {band, val}", {"readings": ["uv:12", "ir:99", "vis:7"]}, '[.readings[] | capture("^(?<band>[^:]+):(?<val>[0-9]+)$")]', False),
        ("astronomy", "exact", 5, "count stars per constellation as an object", astro_doc, 'reduce .objects[] as $s ({}; .[$s.constellation] += 1)', False),
        ("astronomy", "exact", 5, "collect every catalog value anywhere in nested JSON", {"root": astro_doc, "extra": {"catalog": "EX9"}}, '[.. | objects | .catalog? | select(. != null)]', True),
        ("astronomy", "exact", 5, "delete all paths whose value is null", {"a": 1, "b": None, "c": {"d": None, "e": 2}}, 'delpaths([paths(. == null)])', False),
        ("astronomy", "exact", 5, "update cfg.gain to .new_gain using setpath", {"cfg": {"gain": 1}, "new_gain": 8}, '.new_gain as $g | setpath(["cfg","gain"]; $g)', False),
        ("astronomy", "exact", 5, "read value located at path .ptr", {"ptr": ["objects", 0, "catalog"], "objects": stars}, 'getpath(.ptr)', False),
        ("astronomy", "exact", 5, "keep only object entries with value >= 100", {"alpha": 40, "beta": 120, "gamma": 250, "delta": 15}, 'with_entries(select((.value | type == "number") and .value >= 100))', False),
        ("astronomy", "exact", 5, "transpose the 2D array .grid", {"grid": [["a", "b", "c"], [1, 2, 3]]}, '.grid | transpose', False),
    ])
    big_stars = [
        {
            "id": f"st-{i:03d}", "name": f"Star-{i}", "constellation": rng.choice(["Lyra", "Cygnus", "Orion"]),
            "mag": round(rng.uniform(-1, 6), 2), "binary": i % 3 == 0,
            "bands": rng.sample(["uv", "ir", "vis", "xray"], 2),
            "spectral_notes": "emission line data " * 30,
            "x-frame.id": f"fr-{i}",
        }
        for i in range(28)
    ]
    big_astro = {"catalog_items": big_stars}
    specs.extend([
        ("astronomy", "trim_strict", 3, "binary stars keeping id, name, and mag", big_astro, '[(.catalog_items // [])[] | select(.binary == true) | {id, name, mag}]', True),
        ("astronomy", "trim_strict", 4, "extract id, name, and x-frame.id from each star", big_astro, '[(.catalog_items // [])[] | {id, name, "x-frame.id": ."x-frame.id"}]', True),
        ("astronomy", "trim_safe", 3, "stars observed in xray band with key identifiers", big_astro, '[(.catalog_items // [])[] | select((.bands // []) | index("xray")) | {id, name, constellation, bands}]', True),
        ("astronomy", "trim_strict", 4, "top 5 brightest stars (lowest mag) keeping id, name, mag", big_astro, '(.catalog_items // []) | sort_by(.mag)[:5] | map({id, name, mag})', False),
        ("astronomy", "trim_safe", 3, "Orion stars keeping id, name, constellation, mag", big_astro, '[(.catalog_items // [])[] | select(.constellation == "Orion") | {id, name, constellation, mag}]', True),
    ])

    # --- 4. BOTANY ---
    specimens = [
        {"acc": "BT1", "family": "fern", "height_cm": 32, "perennial": True, "traits": ["shade", "damp"], "origin": "west"},
        {"acc": "BT2", "family": "moss", "height_cm": 6, "perennial": True, "traits": ["shade", "acid"], "origin": "north"},
        {"acc": "BT3", "family": "fern", "height_cm": 48, "perennial": False, "traits": ["sun", "damp"], "origin": "west"},
        {"acc": "BT4", "family": "sedge", "height_cm": 65, "perennial": True, "traits": ["wet", "sun"], "origin": "south"},
        {"acc": "BT5", "family": "sedge", "height_cm": 54, "perennial": True, "traits": ["shade", "wet"], "origin": "north"},
    ]
    bot_doc = {"specimens": specimens}
    specs.extend([
        ("botany", "exact", 1, "unique origins sorted alphabetically", bot_doc, '[.specimens[].origin] | unique', False),
        ("botany", "exact", 2, "perennial specimens with height_cm >= 40 (acc only)", bot_doc, '[.specimens[] | select(.perennial == true and .height_cm >= 40) | .acc]', True),
        ("botany", "exact", 2, "specimens with trait shade (acc only)", bot_doc, '[.specimens[] | select(.traits | index("shade")) | .acc]', True),
        ("botany", "exact", 3, "tallest specimen acc in each family", bot_doc, '.specimens | group_by(.family) | map(max_by(.height_cm) | {family: .family, acc: .acc})', True),
        ("botany", "exact", 3, "total height_cm across all specimens", bot_doc, '.specimens | map(.height_cm) | add', False),
        ("botany", "exact", 4, "replace hyphens with underscores and uppercase codes", {"codes": ["ab-cd", "ef-gh"]}, '[.codes[] | gsub("-"; "_") | ascii_upcase]', False),
        ("botany", "exact", 4, "sorted elements common to .left and .right", {"left": ["fern", "moss", "pine"], "right": ["pine", "oak", "moss"]}, '(.left - (.left - .right)) | unique', False),
        ("botany", "exact", 5, "group specimen acc values by family into an object", bot_doc, 'reduce .specimens[] as $s ({}; .[$s.family] += [$s.acc])', False),
        ("botany", "exact", 5, "merge all objects inside .parts into one object", {"parts": [{"a": 1}, {"b": 2}, {"c": 3}]}, '.parts | add // {}', False),
        ("botany", "exact", 5, "invert keys and values of object", {"fern": "f", "moss": "m", "pine": "p"}, 'to_entries | map({key: (.value | tostring), value: .key}) | from_entries', False),
        ("botany", "exact", 5, "all Cartesian pairs of .a and .b", {"a": ["x", "y"], "b": [1, 2]}, '[([.a, .b] | combinations)]', False),
        ("botany", "exact", 5, "list paths whose value is boolean true", bot_doc, '[paths(. == true)]', False),
        ("botany", "exact", 5, "frequency count of every trait across specimens", bot_doc, 'reduce .specimens[].traits[] as $t ({}; .[$t] += 1)', False),
        ("botany", "exact", 5, "return all strings matching regex-like substring wet anywhere", bot_doc, '[.. | strings | select(contains("wet"))] | unique', False),
        ("botany", "exact", 5, "URL-encode each label", {"labels": ["a b/c", "x&y=1"]}, '[.labels[] | @uri]', False),
    ])
    big_bot = [
        {
            "id": f"sp-{i:03d}", "name": f"Specimen-{i}", "family": rng.choice(["fern", "moss", "sedge"]),
            "height_cm": rng.randint(5, 110), "perennial": i % 2 == 0,
            "traits": rng.sample(["shade", "sun", "wet", "acid", "damp"], 2),
            "field_log": "observation notes " * 32,
            "meta": {"zone": rng.choice(["A", "B", "C"]), "extra": "z" * 90} if i % 3 else None,
        }
        for i in range(28)
    ]
    big_bot_doc = {"specimens": big_bot}
    specs.extend([
        ("botany", "trim_strict", 3, "perennial ferns keeping id, name, and height_cm", big_bot_doc, '[(.specimens // [])[] | select(.perennial == true and .family == "fern") | {id, name, height_cm}]', True),
        ("botany", "trim_safe", 3, "wet trait specimens with key identifiers", big_bot_doc, '[(.specimens // [])[] | select((.traits // []) | index("wet")) | {id, name, family, traits}]', True),
        ("botany", "trim_strict", 4, "safely keep id, name, and meta zone (null if missing)", big_bot_doc, '[(.specimens // [])[] | {id, name, zone: (.meta?.zone // null)}]', True),
        ("botany", "trim_strict", 4, "top 5 tallest specimens with id, name, height_cm", big_bot_doc, '(.specimens // []) | sort_by(-.height_cm)[:5] | map({id, name, height_cm})', False),
        ("botany", "trim_safe", 3, "moss family specimens keeping id, name, family, height_cm", big_bot_doc, '[(.specimens // [])[] | select(.family == "moss") | {id, name, family, height_cm}]', True),
    ])

    # Expand to 120 items by adding 10-word-swapped concise variants? Keep crisp 80 high-signal unique items!
    out: list[dict[str, Any]] = []
    for idx, (dom, mode, tier, intent, doc, prog, oi) in enumerate(specs):
        res = run_jq(prog, doc, timeout=1.5)
        if not res.ok:
            raise RuntimeError(f"val_hard_ood ref jq failed [{idx}] {dom}: {res.stderr}\nprog={prog}")
        ctx = extract_schema_context(doc)
        up = build_user_prompt(intent, mode=mode, schema_context=ctx)
        out.append({
            "id": f"hardood-{dom}-{idx}",
            "corpus": "val_hard_ood",
            "domain": dom,
            "tier": tier,
            "mode": mode,
            "intent": intent,
            "reference_program": prog,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": up},
            ],
            "input": doc,
            "expected_output": res.outputs,
            "required_entities": sorted(extract_leaf_values(res.outputs))[:180],
            "raw_tokens": _est_tokens(doc),
            "order_insensitive": oi,
        })
    return out


def main() -> None:
    rng = random.Random(2026555)
    recs = _make_domain_records(rng)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"total": len(recs), "path": str(OUT_PATH)}, indent=2))


if __name__ == "__main__":
    main()
