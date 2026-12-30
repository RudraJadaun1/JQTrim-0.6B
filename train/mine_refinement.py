"""Diagnostic-driven hard-example miner for iterative val_internal refinement.

Reads ONLY val_internal metrics (NEVER OOD benchmarks!), classifies failure modes,
and synthesizes targeted execution-verified hard training/GRPO rows with disjoint
random identifiers targeting the weakest buckets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jqtrim.jq_runner import extract_leaf_values
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt
from jqtrim.schema_extractor import extract_schema_context
from scripts.augment_diverse_t5 import _gen_bloated_trim_random, _gen_t5_random, _load_forbidden_keys
import random


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-json", required=True)
    parser.add_argument("--out-sft", required=True)
    parser.add_argument("--out-grpo", required=True)
    parser.add_argument("--base-sft", required=True)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    m = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    failures = m.get("sample_failures") or []
    err_counts = Counter(f.get("err", "").split(":")[0] for f in failures)
    tier_counts = Counter(str(f.get("tier", "")) for f in failures)
    mode_counts = Counter(str(f.get("mode", "")) for f in failures)

    n_t5 = 2500 if m.get("t5_pass@1", 1.0) < 0.72 else 1000
    n_trim = 2000 if (m.get("trim_avg_entity_recall", 1.0) < 0.90 or m.get("trim_avg_compression_pct", 100.0) < 85.0) else 800

    rng = random.Random(args.seed)
    forb = _load_forbidden_keys()
    mined = _gen_t5_random(rng, forb, n_target=n_t5) + _gen_bloated_trim_random(rng, forb, n_target=n_trim)
    rng.shuffle(mined)

    # Also replay 50% diverse original SFT rows so refinement never forgets T1-T4
    orig_sft = [json.loads(ln) for ln in Path(args.base_sft).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(orig_sft)
    replay = orig_sft[: len(mined)]

    sft_rows = list(replay)
    grpo_rows = []
    for r in mined:
        ctx = extract_schema_context(r["input"])
        up = build_user_prompt(r["intent"], mode=r["mode"], schema_context=ctx)
        sft_rows.append({
            "id": f"mine{args.seed}-{r['id']}",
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
        grpo_rows.append({
            "id": f"mine{args.seed}-{r['id']}",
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
            "raw_tokens": r.get("raw_tokens") or max(1, len(json.dumps(r["input"])) // 4),
            "order_insensitive": bool(r.get("order_insensitive", False)),
        })

    rng.shuffle(sft_rows)
    with Path(args.out_sft).open("w", encoding="utf-8") as fs:
        for row in sft_rows:
            fs.write(json.dumps(row, ensure_ascii=False) + "\n")
    with Path(args.out_grpo).open("w", encoding="utf-8") as fg:
        for row in grpo_rows:
            fg.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "err_counts": dict(err_counts),
        "tier_counts": dict(tier_counts),
        "mode_counts": dict(mode_counts),
        "mined_t5": n_t5,
        "mined_trim": n_trim,
        "out_sft_rows": len(sft_rows),
        "out_grpo_rows": len(grpo_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
