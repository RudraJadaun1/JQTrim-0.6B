"""Fast single-checkpoint evaluator for val_internal.jsonl and val_hard_ood.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.stage1_sft import evaluate_val, load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--files", nargs="+", required=True)
    args = parser.parse_args()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    mdl.eval()

    report = {"tag": args.tag, "model_path": args.model_path, "evals": {}}
    for fp in args.files:
        p = Path(fp)
        items = load_jsonl(p)
        m = evaluate_val(mdl, tok, items, batch_size=32, max_new_tokens=160)
        report["evals"][p.stem] = m
        compact = {k: v for k, v in m.items() if k != "sample_failures"}
        print(f"[eval:{args.tag}:{p.stem}] {json.dumps(compact)}", flush=True)

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
