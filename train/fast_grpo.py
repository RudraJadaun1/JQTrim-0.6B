"""Ultra-fast, exact Execution-Verified dr_GRPO for Qwen3-0.6B on T4/L4/G4/A100.

Matches train/fast_sft.py's zero-cast FP16 + exact FP32 master-weight AdamW8bit
+ completion-only lm_head log-prob slicing (20-40x smaller logits VRAM on Qwen3's
151,936 vocab!). Runs pinned jq 1.7.1 directly in the reward loop on BOTH primary
and adversarial null-mutated payloads.

Skips zero-variance prompts (all G rollouts got identical reward -> zero gradient)
so 100% of backward compute goes into learning!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def select_curriculum(rows: list[dict[str, Any]], max_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    # Focus GRPO where SFT still leaves real headroom: trim_safe/trim_strict + adversarial + idioms + T3/T4/T5!
    trim_pool = [r for r in rows if r.get("mode") != "exact"]
    hard_exact = [r for r in rows if r.get("mode") == "exact" and r.get("corpus") in {"adversarial", "idioms", "t5_synth", "real_api"}]
    nl2jq_hard = [r for r in rows if r.get("mode") == "exact" and r.get("corpus") == "nl2jq" and int(r.get("tier", 2)) >= 3]
    rng.shuffle(trim_pool)
    rng.shuffle(hard_exact)
    rng.shuffle(nl2jq_hard)

    if max_samples > 0 and len(rows) > max_samples:
        n_trim = min(len(trim_pool), int(max_samples * 0.50))
        n_nl2jq = min(len(nl2jq_hard), int(max_samples * 0.30))
        n_hard = min(len(hard_exact), max_samples - n_trim - n_nl2jq)
        sel = trim_pool[:n_trim] + nl2jq_hard[:n_nl2jq] + hard_exact[:n_hard]
        if len(sel) < max_samples:
            used = {r["id"] for r in sel}
            extras = [r for r in (trim_pool + nl2jq_hard + hard_exact + rows) if r["id"] not in used]
            sel.extend(extras[: max_samples - len(sel)])
    else:
        sel = trim_pool + nl2jq_hard + hard_exact

    # Shuffled interleave so informative trim/nl2jq/T5 prompts start immediately!
    rng.shuffle(sel)
    return sel


def score_group_rewards(
    row: dict[str, Any],
    completions_text: list[str],
    compression_weight: float = 0.35,
    identity_penalty: float = -0.60,
    jq_workers: int = 2,
) -> list[float]:
    n = len(completions_text)
    in_json = json.dumps(row["input"], ensure_ascii=False, separators=(",", ":"))
    mode = row.get("mode", "exact")
    oi = bool(row.get("order_insensitive", False))
    expected = row.get("expected_output")
    req_ents = set(row.get("required_entities") or [])
    raw_tok = max(1, int(row.get("raw_tokens") or len(in_json) // 4))

    progs: list[str] = []
    fmt_scores: list[float] = []
    pairs: list[tuple[str, str]] = []
    for txt in completions_text:
        prog = extract_jq_from_completion(txt)
        progs.append(prog)
        if not prog or len(prog) > 380:
            fmt_scores.append(-0.50)
        elif "```" in txt or "<think>" in txt.lower() or "\n\n" in txt.strip():
            fmt_scores.append(-0.15)
        else:
            fmt_scores.append(0.15)
        pairs.append((prog, in_json))

    prim = batch_run_jq(pairs, timeout=1.2, max_output_bytes=1_000_000, max_workers=jq_workers)

    # Adversarial null-safety stress test on valid trim programs
    adv_ok_map: dict[int, bool] = {}
    if mode != "exact":
        adv_idxs = [i for i, r in enumerate(prim) if r.ok]
        if adv_idxs:
            mut_json = json.dumps(mutate_adversarial(row["input"], seed=len(in_json) % 997), ensure_ascii=False, separators=(",", ":"))
            adv_res = batch_run_jq([(progs[i], mut_json) for i in adv_idxs], timeout=1.0, max_output_bytes=1_000_000, max_workers=jq_workers)
            adv_ok_map = {idx: ar.ok for idx, ar in zip(adv_idxs, adv_res)}

    rewards: list[float] = []
    for i, res in enumerate(prim):
        prog = progs[i]
        s = fmt_scores[i]
        if not res.ok:
            s += -0.50 if res.error_type == "compile" else -0.35
            rewards.append(s)
            continue

        s += 0.25
        if i in adv_ok_map:
            s += 0.10 if adv_ok_map[i] else -0.20

        if prog.strip() == ".":
            s += identity_penalty if mode != "exact" else -0.25
            rewards.append(s)
            continue

        if mode == "exact":
            if expected is not None:
                if outputs_equal(res.outputs, expected, order_insensitive=oi):
                    s += 1.00
                else:
                    s += 0.55 * compute_value_f1(res.outputs, expected)
            else:
                s += 0.10
        else:
            if res.outputs in ([], [None], [{}]):
                s -= 0.45
            else:
                if req_ents:
                    got = extract_leaf_values(res.outputs)
                    recall = len(req_ents & got) / len(req_ents)
                elif expected is not None:
                    recall = compute_value_f1(res.outputs, expected)
                else:
                    recall = 0.5
                s += 1.00 * recall
                out_tok = max(1, len(res.raw_stdout) // 4)
                comp = 1.0 - (out_tok / raw_tok)
                if comp >= 0.85:
                    s += compression_weight
                elif comp >= 0.70:
                    s += compression_weight * 0.75
                elif comp >= 0.50:
                    s += compression_weight * 0.35
                else:
                    s -= 0.35

        if len(prog) <= 140:
            s += 0.08
        elif len(prog) > 260:
            s -= 0.10
        rewards.append(s)
    return rewards


def completion_token_logprobs(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    comp_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities ONLY on active completion tokens (!= False).

    Returns (active_logprobs, active_mask_counts) without materializing (B, T, 151936).
    """
    out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    target_ids = input_ids[:, 1:]
    mask = comp_mask[:, 1:]
    active_h = hidden[mask]
    active_t = target_ids[mask]
    if active_t.numel() == 0:
        return hidden.sum() * 0.0, torch.zeros((), device=input_ids.device)
    logits = model.lm_head(active_h).float()
    logp = -F.cross_entropy(logits, active_t, reduction="none")
    return logp, mask.sum(dim=1)


def save_master_hf(
    model: AutoModelForCausalLM,
    master_params: list[torch.Tensor],
    tokenizer: AutoTokenizer,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for p, mp in zip(model.parameters(), master_params):
            p.data.copy_(mp.data.to(p.dtype))
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=3200)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--grad-accum-prompts", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-prompt-len", type=int, default=1400)
    parser.add_argument("--max-completion-len", type=int, default=140)
    parser.add_argument("--compression-weight", type=float, default=0.35)
    parser.add_argument("--jq-workers", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    t_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(
        f"[fast_grpo] jq={get_jq_version()} model={args.model_path} samples={args.max_samples} "
        f"G={args.num_generations} lr={args.lr} beta={args.beta} dtype={compute_dtype}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    rows = load_jsonl(Path(args.train_file))
    val_items = load_jsonl(Path(args.val_file))
    curriculum = select_curriculum(rows, max_samples=args.max_samples, seed=args.seed)
    print(f"[fast_grpo] Selected {len(curriculum)} curriculum prompts | val={len(val_items)}", flush=True)

    # Policy model in fp16 + exact fp32 master copy + AdamW8bit + frozen fp16 reference model
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=compute_dtype, attn_implementation="sdpa", trust_remote_code=True).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=compute_dtype, attn_implementation="sdpa", trust_remote_code=True).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model_params = [p for p in model.parameters() if p.requires_grad]
    master_params = [p.detach().clone().float().requires_grad_(True) for p in model_params]
    opt = bnb.optim.AdamW8bit(master_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    total_opt_steps = max(1, math.ceil(len(curriculum) / args.grad_accum_prompts))
    warmup_steps = max(1, int(total_opt_steps * 0.05))
    loss_scale = 1.0 if use_bf16 else 512.0

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    G = args.num_generations
    accum_active = 0
    opt_step = 0
    skipped_zero_var = 0
    reward_hist: list[float] = []
    kl_hist: list[float] = []
    best_composite = -1.0

    for p in model_params:
        p.grad = None

    for idx, row in enumerate(curriculum, 1):
        prompt_str = render_prompt(tokenizer, row["prompt"])
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        if len(p_ids) > args.max_prompt_len:
            continue

        # 1. Fast rollout generation (G copies of prompt)
        model.eval()
        model.config.use_cache = True
        p_tensor = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(G, -1)
        p_mask = torch.ones_like(p_tensor)
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=p_tensor,
                attention_mask=p_mask,
                max_new_tokens=args.max_completion_len,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        comp_ids = gen_ids[:, len(p_ids) :]
        comp_texts = [tokenizer.decode(c, skip_special_tokens=True).strip() for c in comp_ids]

        # 2. Execution-verified rewards via pinned jq 1.7.1
        rewards = score_group_rewards(
            row,
            comp_texts,
            compression_weight=args.compression_weight,
            jq_workers=args.jq_workers,
        )
        reward_hist.append(sum(rewards) / len(rewards))

        r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        mean_r = r_t.mean()
        std_r = r_t.std(unbiased=False)
        if std_r < 1e-4:
            skipped_zero_var += 1
        else:
            # dr_GRPO advantage: unscaled mean-centered (or mild norm to prevent noisy spikes)
            adv = (r_t - mean_r) / (std_r + 1e-2)
            # Build completion mask (stop at first EOS inclusive)
            seq_len = gen_ids.shape[1]
            plen = len(p_ids)
            comp_mask = torch.zeros((G, seq_len), dtype=torch.bool, device=device)
            attn_mask = torch.ones((G, seq_len), dtype=torch.long, device=device)
            for g in range(G):
                c_slice = gen_ids[g, plen:]
                eos_pos = (c_slice == eos_id).nonzero(as_tuple=False)
                end_offset = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else c_slice.numel()
                end_idx = plen + end_offset
                comp_mask[g, plen:end_idx] = True
                if end_idx < seq_len:
                    attn_mask[g, end_idx:] = 0

            # Adaptive micro-chunk so long prompts never OOM on 15GB T4
            if seq_len > 900:
                chunk_sz = 1
            elif seq_len > 600:
                chunk_sz = 2
            else:
                chunk_sz = 4 if G >= 4 else G
            model.train()
            model.config.use_cache = False
            denom = float(G * args.grad_accum_prompts)
            for s in range(0, G, chunk_sz):
                e = min(G, s + chunk_sz)
                ids_c = gen_ids[s:e]
                am_c = attn_mask[s:e]
                cm_c = comp_mask[s:e]
                with torch.no_grad():
                    ref_lp, _ = completion_token_logprobs(ref_model, ids_c, am_c, cm_c)
                pol_lp, tok_counts = completion_token_logprobs(model, ids_c, am_c, cm_c)
                if tok_counts.sum().item() == 0:
                    continue

                # Expand advantages per active completion token
                adv_rep = torch.repeat_interleave(adv[s:e], tok_counts.long())
                # Non-negative Schulman KL estimator: exp(ref - pol) - (ref - pol) - 1
                log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                kl = torch.exp(log_ratio) - log_ratio - 1.0
                kl_hist.append(float(kl.detach().mean().item()))

                # On-policy single-step dr_GRPO: -adv * logp + beta * kl (divided by fixed max_comp_len or mean per seq)
                per_tok_loss = -(adv_rep * pol_lp) + args.beta * kl
                loss_sum = per_tok_loss.sum() / (max(1.0, float(args.max_completion_len)) * denom) * float(e - s)
                (loss_sum * loss_scale).backward()

            accum_active += 1

        # Optimizer step every grad_accum_prompts informative prompts (or end)
        if accum_active >= args.grad_accum_prompts or (idx == len(curriculum) and accum_active > 0):
            valid_step = True
            for mp, p in zip(master_params, model_params):
                if p.grad is None:
                    mp.grad = None
                    continue
                g = p.grad.float() / loss_scale
                if not use_bf16 and not torch.isfinite(g).all():
                    valid_step = False
                    break
                mp.grad = g
                p.grad = None

            if valid_step:
                lr_now = get_lr(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(master_params, 1.0)
                opt.step()
                with torch.no_grad():
                    for p, mp in zip(model_params, master_params):
                        p.data.copy_(mp.data.to(compute_dtype))
            else:
                for p in model_params:
                    p.grad = None
                for mp in master_params:
                    mp.grad = None
                loss_scale = max(16.0, loss_scale * 0.5)
                print(f"[fast_grpo] skip overflow step={opt_step} new_scale={loss_scale}", flush=True)

            opt.zero_grad(set_to_none=True)
            accum_active = 0
            opt_step += 1

        if idx % 25 == 0 or idx == len(curriculum):
            el_m = (time.time() - t_start) / 60.0
            avg_r = sum(reward_hist[-25:]) / max(1, len(reward_hist[-25:]))
            avg_kl = sum(kl_hist[-100:]) / max(1, len(kl_hist[-100:])) if kl_hist else 0.0
            eta_m = ((len(curriculum) - idx) / max(1, idx)) * el_m
            mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            print(
                f"[fast_grpo] {idx}/{len(curriculum)} | step={opt_step} | r={avg_r:.3f} | "
                f"kl={avg_kl:.4f} | skip0={skipped_zero_var} | mem={mem_gb:.1f}GB | eta={eta_m:.1f}m",
                flush=True,
            )

        if args.eval_every > 0 and idx % args.eval_every == 0 and idx < len(curriculum):
            torch.cuda.empty_cache()
            model.config.use_cache = True
            vm = evaluate_val(model, tokenizer, val_items, batch_size=32)
            comp = (vm["exact_pass@1"] + vm["t5_pass@1"] + min(1.0, vm.get("trim_avg_entity_recall", 0.0))) / 3.0
            print(f"[fast_grpo] MID EVAL @{idx}:", json.dumps({k: v for k, v in vm.items() if k != "sample_failures"}), flush=True)
            if comp >= best_composite:
                best_composite = comp
                save_master_hf(model, master_params, tokenizer, out_dir / "final")
                (out_dir / "grpo_val_metrics.json").write_text(json.dumps(vm, indent=2), encoding="utf-8")

    # Final eval
    model.config.use_cache = True
    vm = evaluate_val(model, tokenizer, val_items, batch_size=32)
    vm["elapsed_s"] = round(time.time() - t_start, 1)
    vm["grpo_samples"] = len(curriculum)
    vm["skipped_zero_var"] = skipped_zero_var
    vm["avg_reward_tail"] = round(sum(reward_hist[-100:]) / max(1, len(reward_hist[-100:])), 4)
    comp = (vm["exact_pass@1"] + vm["t5_pass@1"] + min(1.0, vm.get("trim_avg_entity_recall", 0.0))) / 3.0
    if comp >= best_composite or not (out_dir / "final").exists():
        save_master_hf(model, master_params, tokenizer, out_dir / "final")
        (out_dir / "grpo_val_metrics.json").write_text(json.dumps(vm, indent=2), encoding="utf-8")
    else:
        save_master_hf(model, master_params, tokenizer, out_dir / "last")
        (out_dir / "grpo_last_val_metrics.json").write_text(json.dumps(vm, indent=2), encoding="utf-8")
    print("[fast_grpo] FINAL VAL:", json.dumps({k: v for k, v in vm.items() if k != "sample_failures"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
