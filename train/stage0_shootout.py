"""Stage 0 Base Model Shootout on Colab L4.

Compares zero-shot:
  1. Qwen/Qwen3-0.6B
  2. Qwen/Qwen2.5-Coder-0.5B-Instruct
  3. gauthierpiarrette/nl2jq-qwen3-0.6b (existing SFT baseline reference)

Evaluates on val_internal.jsonl (600 items) and mcptrim_ood.jsonl (300 items).
Never touches nl2jq-bench@1.0.0!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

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


def _est_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.inference_mode()
def generate_batch(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    items: list[dict[str, Any]],
    *,
    prompt_style: str = "jqtrim",
    batch_size: int = 16,
    max_new_tokens: int = 160,
) -> list[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts: list[str] = []
    for it in items:
        if prompt_style == "nl2jq":
            # Native prompt format used by gauthierpiarrette/nl2jq-qwen3-0.6b
            ctx = it.get("schema_context") or ""
            if not ctx:
                raw = json.dumps(it["input"], ensure_ascii=False, separators=(",", ":"))
                ctx = raw if len(raw) <= 2000 else it["prompt"][1]["content"]
            prompts.append(f"<|request|> {it['intent']}\n<|input|> {ctx}\n<|program|> ")
        else:
            if "prompt" in it:
                msgs = it["prompt"]
            else:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(it["intent"], mode=it["mode"], schema_context=it["schema_context"])},
                ]
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            try:
                text = tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
            except TypeError:
                text = tokenizer.apply_chat_template(msgs, **kwargs)
            prompts.append(text)

    outputs: list[str] = []
    t_gen = time.time()
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for row_ids in gen[:, in_len:]:
            txt = tokenizer.decode(row_ids, skip_special_tokens=True)
            if prompt_style == "nl2jq" and "<|end|>" in txt:
                txt = txt.split("<|end|>")[0]
            outputs.append(txt.strip())
        if (i // batch_size) % 4 == 0:
            print(f"  [gen] {min(i + batch_size, len(prompts))}/{len(prompts)} ({time.time() - t_gen:.1f}s)", flush=True)
    return outputs


def score_predictions(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    n = len(items)
    valid = 0
    exact_pass = 0
    id_cheats = 0
    tier_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    mode_stats: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])  # n, exec, comp_sum, recall_sum, f1_sum

    for it, raw_pred in zip(items, preds):
        prog = extract_jq_from_completion(raw_pred)
        if prog == ".":
            id_cheats += 1
        res = run_jq(prog, it["input"], timeout=1.5)
        mode = it.get("mode", "exact")
        tier = f"T{it.get('tier', 'api')}"
        tier_stats[tier][0] += 1
        mode_stats[mode][0] += 1

        if res.ok:
            valid += 1
            mode_stats[mode][1] += 1
            expected = it.get("expected_output")
            oi = bool(it.get("order_insensitive", False))
            if expected is not None and outputs_equal(res.outputs, expected, order_insensitive=oi):
                exact_pass += 1
                tier_stats[tier][1] += 1
            f1 = compute_value_f1(res.outputs, expected) if expected is not None else 0.0
            mode_stats[mode][4] += f1

            raw_tok = int(it.get("raw_tokens") or max(1, len(json.dumps(it["input"])) // 4))
            out_tok = _est_tokens(res.raw_stdout) if res.raw_stdout else 0
            comp_pct = max(0.0, (1.0 - out_tok / max(1, raw_tok)) * 100.0)
            mode_stats[mode][2] += comp_pct

            req_ents = set(it.get("required_entities") or [])
            if req_ents:
                got = extract_leaf_values(res.outputs)
                recall = len(req_ents & got) / len(req_ents)
            else:
                recall = f1
            mode_stats[mode][3] += recall

    tier_breakdown = {k: round(v[1] / max(1, v[0]), 4) for k, v in sorted(tier_stats.items())}
    mode_breakdown = {}
    for m, (cnt, ex, cs, rs, f1s) in sorted(mode_stats.items()):
        mode_breakdown[m] = {
            "n": int(cnt),
            "exec_rate": round(ex / max(1, cnt), 4),
            "avg_comp_pct_on_valid": round(cs / max(1, ex), 2),
            "avg_entity_recall": round(rs / max(1, cnt), 4),
            "avg_f1": round(f1s / max(1, cnt), 4),
        }

    return {
        "n": n,
        "valid_exec_rate": round(valid / max(1, n), 4),
        "exact_pass@1": round(exact_pass / max(1, n), 4),
        "identity_cheat_rate": round(id_cheats / max(1, n), 4),
        "by_tier_pass@1": tier_breakdown,
        "by_mode": mode_breakdown,
    }


def main() -> None:
    val_items = load_jsonl(ROOT / "val_internal.jsonl")
    ood_items = load_jsonl(ROOT / "mcptrim_ood.jsonl")
    print(f"[stage0] jq={get_jq_version()} val={len(val_items)} mcptrim_ood={len(ood_items)} cuda={torch.cuda.is_available()}")

    models = [
        ("Qwen/Qwen3-0.6B", "jqtrim"),
        ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "jqtrim"),
        ("gauthierpiarrette/nl2jq-qwen3-0.6b", "nl2jq"),
    ]

    results: dict[str, Any] = {
        "jq_version": get_jq_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "models": {},
    }

    for model_id, style in models:
        t0 = time.time()
        print(f"[stage0] Evaluating {model_id} (style={style})...", flush=True)
        try:
            # Ampere+ (sm_80+) has native bf16; T4 (sm_75) must use fp16 for fast Tensor Cores
            use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map="auto",
                trust_remote_code=True,
            )
            mdl.eval()
            val_preds = generate_batch(mdl, tok, val_items, prompt_style=style, batch_size=32, max_new_tokens=128)
            ood_preds = generate_batch(mdl, tok, ood_items, prompt_style=style, batch_size=32, max_new_tokens=128)
            results["models"][model_id] = {
                "style": style,
                "dtype": str(dtype),
                "elapsed_s": round(time.time() - t0, 1),
                "val_internal": score_predictions(val_items, val_preds),
                "mcptrim_ood": score_predictions(ood_items, ood_preds),
            }
            print(json.dumps({model_id: results["models"][model_id]}, indent=2), flush=True)
            del mdl, tok
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[stage0] ERROR on {model_id}: {exc}", flush=True)
            results["models"][model_id] = {"error": str(exc)}

    out = ROOT / "stage0_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[stage0] Saved {out}")


if __name__ == "__main__":
    main()
