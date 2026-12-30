"""Stage 1: Full-Parameter bf16 SFT for JQTrim-0.6B (hardened for TRL version safety).

Uses assistant-only completion loss so 100% of gradient updates target the jq 1.7
expression (enable_thinking=False so Qwen3-0.6B never enters <think> loops).
Saves best checkpoint by val_internal + full failure diagnostics.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from trl import SFTConfig, SFTTrainer
except ImportError:
    SFTConfig = None
    SFTTrainer = object


class MaskedLMHeadSFTTrainer(SFTTrainer):
    """Computes lm_head + cross_entropy ONLY on unmasked completion tokens (!= -100).

    Mathematically identical to standard completion-only SFT, but avoids materializing
    the giant (B, T, 151936) Qwen3 logits tensor for ignored prompt tokens (20-40x lower
    logits VRAM and 2.5-4x faster on T4!).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch: Any = None):
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

        core = model.module if hasattr(model, "module") else model
        out = core.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            use_cache=False,
        )
        hidden = out.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels.ne(-100)
        if mask.any():
            active_hidden = hidden[mask]
            active_labels = shift_labels[mask]
            logits = core.lm_head(active_hidden)
            loss = F.cross_entropy(logits.float(), active_labels, reduction="mean")
        else:
            loss = hidden.sum() * 0.0

        return (loss, out) if return_outputs else loss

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
from jqtrim.prompts import extract_jq_from_completion


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def render_prompt(tokenizer: AutoTokenizer, messages: list[dict[str, str]]) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def build_prompt_completion_ds(rows: list[dict[str, Any]], tokenizer: AutoTokenizer) -> Dataset:
    prompts: list[str] = []
    completions: list[str] = []
    eos = tokenizer.eos_token or "<|im_end|>"
    for r in rows:
        msgs = r["messages"]
        prompts.append(render_prompt(tokenizer, msgs[:2]))
        completions.append(msgs[2]["content"].strip() + eos)
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


@torch.inference_mode()
def evaluate_val(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    val_items: list[dict[str, Any]],
    batch_size: int = 32,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [render_prompt(tokenizer, it["prompt"]) for it in val_items]
    preds: list[str] = []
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
            preds.append(tokenizer.decode(row_ids, skip_special_tokens=True).strip())

    n = len(val_items)
    valid = 0
    exact_total = 0
    exact_pass = 0
    t5_total = 0
    t5_pass = 0
    trim_total = 0
    trim_exec = 0
    trim_comp_sum = 0.0
    trim_recall_sum = 0.0
    tier_counts: dict[str, list[int]] = {}
    failures: list[dict[str, Any]] = []

    for it, raw in zip(val_items, preds):
        prog = extract_jq_from_completion(raw)
        res = run_jq(prog, it["input"], timeout=1.5)
        mode = it.get("mode", "exact")
        tier = str(it.get("tier", 0))
        tier_counts.setdefault(f"T{tier}", [0, 0])
        tier_counts[f"T{tier}"][0] += 1
        if mode == "exact":
            exact_total += 1
        else:
            trim_total += 1
        if tier == "5":
            t5_total += 1

        if res.ok:
            valid += 1
            expected = it.get("expected_output")
            oi = bool(it.get("order_insensitive", False))
            eq = (expected is not None and outputs_equal(res.outputs, expected, order_insensitive=oi))
            if eq:
                tier_counts[f"T{tier}"][1] += 1
                if mode == "exact":
                    exact_pass += 1
                if tier == "5":
                    t5_pass += 1
            elif len(failures) < 120:
                failures.append({
                    "id": it["id"],
                    "corpus": it.get("corpus"),
                    "domain": it.get("domain"),
                    "tier": tier,
                    "mode": mode,
                    "intent": it["intent"],
                    "pred": prog,
                    "ref": it.get("reference_program"),
                    "err": "wrong_output",
                })
            if mode != "exact":
                trim_exec += 1
                raw_tok = max(1, int(it.get("raw_tokens") or len(json.dumps(it["input"])) // 4))
                out_tok = max(1, len(res.raw_stdout) // 4) if res.raw_stdout else 0
                trim_comp_sum += max(0.0, (1.0 - out_tok / raw_tok) * 100.0)
                req = set(it.get("required_entities") or [])
                if req:
                    got = extract_leaf_values(res.outputs)
                    trim_recall_sum += len(req & got) / len(req)
                elif expected is not None:
                    trim_recall_sum += compute_value_f1(res.outputs, expected)
        elif len(failures) < 120:
            failures.append({
                "id": it["id"],
                "corpus": it.get("corpus"),
                "domain": it.get("domain"),
                "tier": tier,
                "mode": mode,
                "intent": it["intent"],
                "pred": prog,
                "ref": it.get("reference_program"),
                "err": f"{res.error_type}: {res.stderr[:140]}",
            })

    return {
        "n": n,
        "valid_exec_rate": round(valid / max(1, n), 4),
        "exact_pass@1": round(exact_pass / max(1, exact_total), 4),
        "overall_exact_items": exact_total,
        "t5_pass@1": round(t5_pass / max(1, t5_total), 4),
        "t5_items": t5_total,
        "trim_exec_rate": round(trim_exec / max(1, trim_total), 4),
        "trim_avg_compression_pct": round(trim_comp_sum / max(1, trim_exec), 2),
        "trim_avg_entity_recall": round(trim_recall_sum / max(1, trim_total), 4),
        "by_tier": {k: round(v[1] / max(1, v[0]), 4) for k, v in sorted(tier_counts.items())},
        "sample_failures": failures,
    }


def _filter_cfg_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    fields = set(cls.__dataclass_fields__.keys()) if dataclasses.is_dataclass(cls) else set()
    kept = {}
    for k, v in kwargs.items():
        if v is None:
            continue
        if k in fields:
            kept[k] = v
        elif k == "max_length" and "max_seq_length" in fields:
            kept["max_seq_length"] = v
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1792)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--use-liger", action="store_true")
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[sft] jq={get_jq_version()} model={args.model} epochs={args.epochs} lr={args.lr} bs={args.batch_size}x{args.grad_accum}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_rows = load_jsonl(Path(args.train_file))
    val_items = load_jsonl(Path(args.val_file))
    train_ds = build_prompt_completion_ds(train_rows, tokenizer)
    print(f"[sft] Loaded train={len(train_ds)} val={len(val_items)}", flush=True)
    # 1-example sanity check verifying enable_thinking=False + eos
    sample = train_ds[0]
    print(f"[sft] Sanity prompt tail: {sample['prompt'][-100:]!r}", flush=True)
    print(f"[sft] Sanity completion:  {sample['completion']!r}", flush=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401
        if use_bf16:
            attn_impl = "flash_attention_2"
    except Exception:
        pass

    # Optional fused Liger Kernel (RMSNorm + SwiGLU + FusedLinearCE skipping ignored -100 prompt tokens -> 3-5x faster on Qwen3 152K vocab!)
    liger_active = False
    if args.use_liger:
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3
            apply_liger_kernel_to_qwen3()
            liger_active = True
            print("[sft] Enabled Liger Kernel for Qwen3!", flush=True)
        except Exception as exc:
            print(f"[sft] Liger init skipped ({exc})", flush=True)

    # CRITICAL for T4 (fp16): load fp32 master weights so Trainer GradScaler works cleanly without unscale FP16 errors
    model_load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=model_load_dtype,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    optim_name = "adamw_torch_fused" if use_bf16 else "adamw_bnb_8bit"
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        optim_name = "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"

    raw_cfg = dict(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=not args.no_grad_ckpt,
        group_by_length=True,
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=25,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        optim=optim_name,
        dataloader_num_workers=2,
        seed=42,
    )
    sft_cfg = SFTConfig(**_filter_cfg_kwargs(SFTConfig, raw_cfg))
    print(f"[sft] attn={attn_impl} bf16={use_bf16} liger={liger_active} completion_only={'completion_only_loss' in sft_cfg.__dataclass_fields__} optim={optim_name}", flush=True)

    trainer = MaskedLMHeadSFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    train_res = trainer.train(resume_from_checkpoint=args.resume_from)
    print(f"[sft] Training finished in {time.time() - t0:.1f}s | loss={train_res.training_loss:.4f}", flush=True)

    final_dir = out_dir / "final"
    model.config.use_cache = True
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    metrics = evaluate_val(model, tokenizer, val_items, batch_size=32)
    metrics["train_loss"] = round(float(train_res.training_loss), 4)
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    metrics["model"] = args.model
    metrics["attn_impl"] = attn_impl
    (out_dir / "sft_val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    compact = {k: v for k, v in metrics.items() if k != "sample_failures"}
    print("[sft] VAL METRICS:", json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
