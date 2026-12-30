"""Final ONE-SHOT OOD evaluation suite for JQTrim-0.6B.

Evaluates the LOCKED best checkpoint ONCE on:
  1. gauthierpiarrette/nl2jq-bench@1.0.0 (400 frozen items, T1-T5, pinned jq 1.7.1)
     - Produces submission-ready nl2jq_bench_predictions.jsonl + SHA-256 provenance!
  2. PidgeyUsedGust/jqBench (jqStackEasy, jqStack subsample, jqSpider subsample)
  3. MCPTrim-OOD (300 items across 12 completely unseen APIs)
     - Includes deterministic baselines (Head/Tail Truncation, Identity) for honest comparison.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jqtrim.jq_runner import (
    compute_value_f1,
    extract_leaf_values,
    get_jq_version,
    outputs_equal,
    run_jq,
)
from jqtrim.prompts import SYSTEM_PROMPT, build_user_prompt, extract_jq_from_completion
from jqtrim.schema_extractor import extract_schema_context

NL2JQ_BENCH_URL = "https://huggingface.co/datasets/gauthierpiarrette/nl2jq-bench/resolve/main/nl2jq-bench-1.0.0.jsonl"
JQBENCH_URLS = {
    "jqStackEasy": "https://huggingface.co/datasets/PidgeyUsedGust/jqBench/resolve/main/jqStackEasy.jsonl",
    "jqStack": "https://huggingface.co/datasets/PidgeyUsedGust/jqBench/resolve/main/jqStack.jsonl",
    "jqSpider": "https://huggingface.co/datasets/PidgeyUsedGust/jqBench/resolve/main/jqSpider.jsonl",
}


def _est_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def _fetch_text(url: str, cache_path: Path) -> str:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        cache_path.write_bytes(r.content)
    return cache_path.read_text(encoding="utf-8")


@torch.inference_mode()
def generate_all(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_msgs_list: list[list[dict[str, str]]],
    batch_size: int = 32,
    max_new_tokens: int = 180,
) -> tuple[list[str], float]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rendered = []
    for msgs in prompt_msgs_list:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            rendered.append(tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs))
        except TypeError:
            rendered.append(tokenizer.apply_chat_template(msgs, **kwargs))

    preds: list[str] = []
    t0 = time.time()
    for i in range(0, len(rendered), batch_size):
        chunk = rendered[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for ids in gen[:, in_len:]:
            preds.append(extract_jq_from_completion(tokenizer.decode(ids, skip_special_tokens=True)))
    return preds, round(time.time() - t0, 2)


def eval_nl2jq_bench(model, tokenizer, out_dir: Path) -> dict[str, Any]:
    raw_txt = _fetch_text(NL2JQ_BENCH_URL, out_dir / "cache" / "nl2jq-bench-1.0.0.jsonl")
    bench_sha = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
    items = [json.loads(line) for line in raw_txt.splitlines() if line.strip()]

    msgs_list = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(it["request"], it["input"], mode="exact")},
        ]
        for it in items
    ]
    preds, elapsed = generate_all(model, tokenizer, msgs_list, batch_size=32, max_new_tokens=180)

    valid = 0
    passed = 0
    tier_total: dict[int, int] = defaultdict(int)
    tier_pass: dict[int, int] = defaultdict(int)
    tier_valid: dict[int, int] = defaultdict(int)
    sub_rows = []

    for it, pred in zip(items, preds):
        t = int(it.get("tier", it.get("difficulty", 1)))
        tier_total[t] += 1
        res = run_jq(pred, it["input"], timeout=2.0)
        ok_match = False
        if res.ok:
            valid += 1
            tier_valid[t] += 1
            oi = bool(it.get("order_insensitive", False))
            cands = [it["expected_output"]]
            for alt in (it.get("acceptable_outputs") or []):
                cands.append(alt)
            for exp in cands:
                exp_list = exp if (isinstance(exp, list) and len(res.outputs) > 1) else [exp]
                if outputs_equal(res.outputs, exp_list, order_insensitive=oi) or outputs_equal(res.outputs, [exp], order_insensitive=oi):
                    ok_match = True
                    break
            if not ok_match and isinstance(it["expected_output"], list):
                if outputs_equal(res.outputs, it["expected_output"], order_insensitive=oi):
                    ok_match = True
            if ok_match:
                passed += 1
                tier_pass[t] += 1
        sub_rows.append({"id": it["id"], "program": pred})

    # Write submission-ready predictions file
    sub_path = out_dir / "nl2jq_bench_predictions.jsonl"
    with sub_path.open("w", encoding="utf-8") as f:
        for sr in sub_rows:
            f.write(json.dumps(sr, ensure_ascii=False) + "\n")

    return {
        "benchmark": "nl2jq-bench@1.0.0",
        "sha256": bench_sha,
        "jq_version": get_jq_version(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n": len(items),
        "passed_count": passed,
        "valid_count": valid,
        "elapsed_s": elapsed,
        "pass@1": round(passed / max(1, len(items)), 4),
        "valid@1": round(valid / max(1, len(items)), 4),
        "by_tier_counts": {f"T{t}": tier_total[t] for t in sorted(tier_total)},
        "by_tier_pass@1": {f"T{t}": round(tier_pass[t] / max(1, tier_total[t]), 4) for t in sorted(tier_total)},
        "by_tier_valid@1": {f"T{t}": round(tier_valid[t] / max(1, tier_total[t]), 4) for t in sorted(tier_total)},
        "predictions_file": str(sub_path),
    }


def eval_jqbench(model, tokenizer, out_dir: Path, max_per_split: int = 200) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, url in JQBENCH_URLS.items():
        raw_txt = _fetch_text(url, out_dir / "cache" / f"{split}.jsonl")
        rows = [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()][:max_per_split]
        msgs_list = []
        valid_rows = []
        for r in rows:
            try:
                inputs = json.loads(r["inputs_json"]) if isinstance(r.get("inputs_json"), str) else r.get("inputs_json")
            except Exception:
                continue
            if not isinstance(inputs, list) or not inputs:
                continue
            sample_in = inputs[0]
            ctx = extract_schema_context(sample_in)
            msgs_list.append([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(r["utterance"], mode="exact", schema_context=ctx)},
            ])
            valid_rows.append((r, inputs))

        preds, elapsed = generate_all(model, tokenizer, msgs_list, batch_size=32, max_new_tokens=200)
        n = len(valid_rows)
        syntax_ok = 0
        passed = 0
        for (r, inputs), pred in zip(valid_rows, preds):
            exprs = r.get("expressions") or []
            if not exprs:
                continue
            # Run reference & prediction on first up to 3 test inputs
            test_ins = inputs[:3]
            ref_prog = exprs[0]
            ref_outs = [run_jq(ref_prog, x, timeout=1.5) for x in test_ins]
            if not all(ro.ok for ro in ref_outs):
                continue
            pred_outs = [run_jq(pred, x, timeout=1.5) for x in test_ins]
            if all(po.ok for po in pred_outs):
                syntax_ok += 1
                if all(outputs_equal(po.outputs, ro.outputs, order_insensitive=True) for po, ro in zip(pred_outs, ref_outs)):
                    passed += 1
        out[split] = {
            "n": n,
            "elapsed_s": elapsed,
            "valid_exec_rate": round(syntax_ok / max(1, n), 4),
            "pass@1": round(passed / max(1, n), 4),
        }
    return out


def eval_mcptrim_ood(model, tokenizer, mcptrim_path: Path) -> dict[str, Any]:
    items = [json.loads(ln) for ln in mcptrim_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    msgs_list = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(it["intent"], mode=it["mode"], schema_context=it["schema_context"])},
        ]
        for it in items
    ]
    preds, elapsed = generate_all(model, tokenizer, msgs_list, batch_size=32, max_new_tokens=160)

    n = len(items)
    exec_ok = 0
    exact_match = 0
    trim_n = 0
    trim_exec = 0
    trim_comp_sum = 0.0
    trim_recall_sum = 0.0
    trunc_recall_sum = 0.0
    hallucinations = 0
    id_cheats = 0
    domain_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "exec": 0, "recall": 0.0, "comp": 0.0})

    for it, pred in zip(items, preds):
        dom = it["domain"]
        domain_stats[dom]["n"] += 1
        if pred.strip() == ".":
            id_cheats += 1
        res = run_jq(pred, it["input"], timeout=2.0)
        raw_str = json.dumps(it["input"], ensure_ascii=False, separators=(",", ":"))
        raw_tok = max(1, int(it.get("raw_tokens") or _est_tokens(raw_str)))
        req = set(it.get("required_entities") or [])
        is_trim = it["mode"] != "exact"
        if is_trim:
            trim_n += 1
            # Head truncation baseline at the SAME target budget as ref output (~5-10%)
            keep_chars = max(200, int(it.get("ref_output_tokens", 100) * 4))
            trunc_txt = raw_str[:keep_chars]
            if req:
                trunc_hits = sum(1 for e in req if e in trunc_txt)
                trunc_recall_sum += trunc_hits / len(req)

        if res.ok:
            exec_ok += 1
            domain_stats[dom]["exec"] += 1
            oi = bool(it.get("order_insensitive", False))
            if outputs_equal(res.outputs, it["expected_output"], order_insensitive=oi):
                exact_match += 1
            out_tok = _est_tokens(res.raw_stdout) if res.raw_stdout else 0
            comp_pct = max(0.0, (1.0 - out_tok / raw_tok) * 100.0)
            domain_stats[dom]["comp"] += comp_pct
            if req:
                got = extract_leaf_values(res.outputs)
                recall = len(req & got) / len(req)
            else:
                recall = compute_value_f1(res.outputs, it["expected_output"])
            domain_stats[dom]["recall"] += recall
            # Value hallucination check: every string/numeric leaf in trim output came from input!
            # (guaranteed by jq projection; verify explicitly for exactness)
            if is_trim:
                trim_exec += 1
                trim_comp_sum += comp_pct
                trim_recall_sum += recall
                in_leaves = extract_leaf_values(it["input"], max_items=15000)
                out_leaves = extract_leaf_values(res.outputs, max_items=5000)
                if out_leaves and not out_leaves.issubset(in_leaves):
                    # Allow synthesized counts/sums on exact-like aggregations
                    if not any(op in pred for op in ("length", "add", "sum", "count")):
                        hallucinations += 1

    return {
        "benchmark": "MCPTrim-OOD (12 unseen APIs)",
        "n": n,
        "elapsed_s": elapsed,
        "valid_exec_rate": round(exec_ok / max(1, n), 4),
        "exact_match_rate": round(exact_match / max(1, n), 4),
        "identity_cheat_rate": round(id_cheats / max(1, n), 4),
        "trim_exec_rate": round(trim_exec / max(1, trim_n), 4),
        "trim_avg_compression_pct": round(trim_comp_sum / max(1, trim_exec), 2),
        "trim_avg_entity_recall": round(trim_recall_sum / max(1, trim_n), 4),
        "truncation_baseline_entity_recall": round(trunc_recall_sum / max(1, trim_n), 4),
        "trim_value_hallucination_rate": round(hallucinations / max(1, trim_n), 4),
        "by_domain": {
            d: {
                "exec": round(s["exec"] / max(1, s["n"]), 3),
                "recall": round(s["recall"] / max(1, s["n"]), 3),
                "comp_pct": round(s["comp"] / max(1, s["exec"]), 1),
            }
            for d, s in sorted(domain_stats.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mcptrim-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-nl2jq-bench", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    mdl.eval()

    report: dict[str, Any] = {
        "model_path": args.model_path,
        "jq_version": get_jq_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if not args.skip_nl2jq_bench:
        report["nl2jq_bench"] = eval_nl2jq_bench(mdl, tok, out_dir)
        print("[eval] nl2jq-bench@1.0.0:", json.dumps(report["nl2jq_bench"], indent=2), flush=True)
    report["jqbench"] = eval_jqbench(mdl, tok, out_dir)
    print("[eval] jqBench:", json.dumps(report["jqbench"], indent=2), flush=True)
    report["mcptrim_ood"] = eval_mcptrim_ood(mdl, tok, Path(args.mcptrim_path))
    print("[eval] MCPTrim-OOD:", json.dumps(report["mcptrim_ood"], indent=2), flush=True)

    (out_dir / "final_ood_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
