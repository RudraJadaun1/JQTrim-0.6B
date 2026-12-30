"""Stage 2: Execution-Verified GRPO for JQTrim-0.6B (fixed Qwen3 chat-template).

CRITICAL: Pre-renders prompt strings with enable_thinking=False so Qwen3-0.6B
never enters <think> loops inside TRL GRPOTrainer.
Balances curriculum (~35% trim_strict/trim_safe + ~45% T4/T5 exact + ~20% T2/T3 exact)
and runs pinned jq 1.7.1 in parallel inside the reward loop on both primary and
adversarial null-mutated payloads.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jqtrim.jq_runner import (
    batch_run_jq,
    compute_value_f1,
    extract_leaf_values,
    get_jq_version,
    mutate_adversarial,
    outputs_equal,
)
from jqtrim.prompts import extract_jq_from_completion
from train.stage1_sft import evaluate_val, load_jsonl, render_prompt


def _completion_to_text(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp:
        first = comp[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    return str(comp)


def build_grpo_dataset(
    rows: list[dict[str, Any]],
    tokenizer: AutoTokenizer,
    max_samples: int,
    seed: int = 42,
) -> Dataset:
    rng = random.Random(seed)
    trim_pool = [r for r in rows if r.get("mode") != "exact"]
    hard_exact = [r for r in rows if r.get("mode") == "exact" and int(r.get("tier", 3)) >= 4]
    mid_exact = [r for r in rows if r.get("mode") == "exact" and int(r.get("tier", 3)) < 4]
    rng.shuffle(trim_pool)
    rng.shuffle(hard_exact)
    rng.shuffle(mid_exact)

    if max_samples > 0:
        n_trim = min(len(trim_pool), int(max_samples * 0.35))
        n_hard = min(len(hard_exact), int(max_samples * 0.45))
        n_mid = min(len(mid_exact), max_samples - n_trim - n_hard)
        selected = mid_exact[:n_mid] + trim_pool[:n_trim] + hard_exact[:n_hard]
        # Top up if any bucket was smaller
        if len(selected) < max_samples:
            used_ids = {r["id"] for r in selected}
            extras = [r for r in (hard_exact + trim_pool + mid_exact) if r["id"] not in used_ids]
            selected.extend(extras[: max_samples - len(selected)])
    else:
        selected = mid_exact + trim_pool + hard_exact

    # Medium -> hard curriculum order
    selected.sort(key=lambda r: (int(r.get("tier", 3)), 0 if r.get("mode") == "exact" else 1))

    records: list[dict[str, Any]] = []
    for r in selected:
        # CRITICAL FIX: pre-render string with enable_thinking=False!
        prompt_str = render_prompt(tokenizer, r["prompt"])
        records.append({
            "prompt": prompt_str,
            "input_json": json.dumps(r["input"], ensure_ascii=False, separators=(",", ":")),
            "expected_json": json.dumps(r.get("expected_output"), ensure_ascii=False, separators=(",", ":")) if r.get("expected_output") is not None else "",
            "required_entities_json": json.dumps(r.get("required_entities") or [], ensure_ascii=False),
            "mode": r.get("mode", "exact"),
            "order_insensitive": bool(r.get("order_insensitive", False)),
            "raw_tokens": int(r.get("raw_tokens") or 1),
            "tier": int(r.get("tier", 3)),
            "row_id": str(r.get("id", "")),
        })
    return Dataset.from_list(records)


def make_jq_reward_fn(compression_weight: float = 0.35, identity_penalty: float = -0.60, workers: int = 8):
    def jq_execution_reward(
        completions: list[Any],
        input_json: list[str],
        expected_json: list[str],
        required_entities_json: list[str],
        mode: list[str],
        order_insensitive: list[bool],
        raw_tokens: list[int],
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        progs: list[str] = []
        fmt_scores: list[float] = []
        pairs: list[tuple[str, str]] = []
        adv_pairs: list[tuple[str, str]] = []

        for i in range(n):
            raw_txt = _completion_to_text(completions[i])
            prog = extract_jq_from_completion(raw_txt)
            progs.append(prog)
            if not prog or len(prog) > 400:
                fmt_scores.append(-0.50)
            elif "```" in raw_txt or "<think>" in raw_txt.lower() or "\n\n" in raw_txt.strip():
                fmt_scores.append(-0.15)
            else:
                fmt_scores.append(0.15)
            pairs.append((prog, input_json[i]))

        primary_results = batch_run_jq(pairs, timeout=1.2, max_output_bytes=1_200_000, max_workers=workers)

        adv_indices: list[int] = []
        for i, res in enumerate(primary_results):
            if res.ok and mode[i] != "exact":
                try:
                    mut = mutate_adversarial(json.loads(input_json[i]), seed=i)
                    adv_pairs.append((progs[i], json.dumps(mut, ensure_ascii=False, separators=(",", ":"))))
                    adv_indices.append(i)
                except Exception:
                    pass
        adv_results_list = batch_run_jq(adv_pairs, timeout=1.0, max_output_bytes=1_200_000, max_workers=workers) if adv_pairs else []
        adv_ok_map = {idx: adv_results_list[j].ok for j, idx in enumerate(adv_indices)}

        rewards: list[float] = []
        for i in range(n):
            prog = progs[i]
            res = primary_results[i]
            m = mode[i]
            score = fmt_scores[i]

            if not res.ok:
                score += -0.50 if res.error_type == "compile" else -0.35
                rewards.append(round(score, 4))
                continue

            score += 0.25
            if i in adv_ok_map:
                score += 0.10 if adv_ok_map[i] else -0.20

            if prog.strip() == ".":
                score += identity_penalty if m != "exact" else -0.25
                rewards.append(round(score, 4))
                continue

            if m == "exact":
                expected = json.loads(expected_json[i]) if expected_json[i] else None
                if expected is not None:
                    if outputs_equal(res.outputs, expected, order_insensitive=bool(order_insensitive[i])):
                        score += 1.00
                    else:
                        f1 = compute_value_f1(res.outputs, expected)
                        score += 0.55 * f1
                else:
                    score += 0.10
            else:
                if res.outputs in ([], [None], [{}]):
                    score -= 0.45
                else:
                    req_ents = set(json.loads(required_entities_json[i]) or [])
                    if req_ents:
                        got = extract_leaf_values(res.outputs)
                        recall = len(req_ents & got) / len(req_ents)
                    else:
                        expected = json.loads(expected_json[i]) if expected_json[i] else None
                        recall = compute_value_f1(res.outputs, expected) if expected is not None else 0.5
                    score += 1.00 * recall

                    out_tok = max(1, len(res.raw_stdout) // 4)
                    raw_tok = max(1, int(raw_tokens[i]))
                    comp = 1.0 - (out_tok / raw_tok)
                    if comp >= 0.85:
                        score += compression_weight
                    elif comp >= 0.70:
                        score += compression_weight * 0.75
                    elif comp >= 0.50:
                        score += compression_weight * 0.35
                    else:
                        score -= 0.35

            if len(prog) <= 140:
                score += 0.08
            elif len(prog) > 260:
                score -= 0.10

            rewards.append(round(score, 4))
        return rewards

    return jq_execution_reward


def _filter_cfg_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    fields = set(cls.__dataclass_fields__.keys()) if dataclasses.is_dataclass(cls) else set()
    return {k: v for k, v in kwargs.items() if k in fields and v is not None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=6000)
    parser.add_argument("--num-generations", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=160)
    parser.add_argument("--max-prompt-length", type=int, default=1536)
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument("--compression-weight", type=float, default=0.35)
    parser.add_argument("--jq-workers", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[grpo] jq={get_jq_version()} model={args.model_path} samples={args.max_samples} G={args.num_generations} bs={args.batch_size}x{args.grad_accum} vllm={args.use_vllm}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    rows = load_jsonl(Path(args.train_file))
    val_items = load_jsonl(Path(args.val_file))
    ds = build_grpo_dataset(rows, tokenizer, max_samples=args.max_samples, seed=args.seed)
    print(f"[grpo] Dataset ready: {len(ds)} prompts | val={len(val_items)}", flush=True)
    print(f"[grpo] Prompt sanity tail: {ds[0]['prompt'][-100:]!r}", flush=True)

    # Ensure per_device_train_batch_size is divisible by num_generations
    eff_bs = args.batch_size
    if eff_bs % args.num_generations != 0:
        eff_bs = args.num_generations

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    reward_fn = make_jq_reward_fn(compression_weight=args.compression_weight, workers=args.jq_workers)

    def _run_grpo(enable_vllm: bool) -> Any:
        raw_cfg = dict(
            output_dir=str(out_dir),
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            beta=args.beta,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=eff_bs,
            gradient_accumulation_steps=args.grad_accum,
            num_generations=args.num_generations,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            bf16=use_bf16,
            fp16=not use_bf16,
            gradient_checkpointing=True,
            temperature=0.8,
            use_vllm=enable_vllm,
            vllm_mode="colocate" if enable_vllm else None,
            vllm_gpu_memory_utilization=0.35 if enable_vllm else None,
            logging_steps=10,
            save_strategy="steps",
            save_steps=150,
            save_total_limit=2,
            report_to="none",
            loss_type="dr_grpo",
            seed=args.seed,
        )
        cfg = GRPOConfig(**_filter_cfg_kwargs(GRPOConfig, raw_cfg))
        model_load_dtype = torch.bfloat16 if use_bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=model_load_dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        trainer = GRPOTrainer(
            model=model,
            args=cfg,
            reward_funcs=[reward_fn],
            train_dataset=ds,
            processing_class=tokenizer,
        )
        tr_res = trainer.train()
        return trainer, model, tr_res

    try:
        trainer, model, res = _run_grpo(args.use_vllm)
    except Exception as exc:
        if args.use_vllm:
            print(f"[grpo] vLLM init failed ({exc}), falling back to native batched generation...", flush=True)
            trainer, model, res = _run_grpo(False)
        else:
            raise

    print(f"[grpo] Training done in {time.time() - t0:.1f}s", flush=True)
    final_dir = out_dir / "final"
    model.config.use_cache = True
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    metrics = evaluate_val(model, tokenizer, val_items, batch_size=32)
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    metrics["train_loss"] = round(float(res.training_loss), 4) if hasattr(res, "training_loss") else None
    metrics["grpo_samples"] = len(ds)
    metrics["num_generations"] = args.num_generations
    metrics["lr"] = args.lr
    metrics["compression_weight"] = args.compression_weight
    (out_dir / "grpo_val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    compact = {k: v for k, v in metrics.items() if k != "sample_failures"}
    print("[grpo] VAL METRICS:", json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
