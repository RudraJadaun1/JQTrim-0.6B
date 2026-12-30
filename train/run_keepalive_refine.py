"""Keepalive runner for Natural-Language + Clean-Key + Array-index() Refinement (SFT + GRPO)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def run_streamed(name: str, cmd: list[str], markers: tuple[str, ...]) -> None:
    env = os.environ.copy()
    env["JQTRIM_JQ_BIN"] = "/usr/local/bin/jq"
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    log_path = LOGS / f"{name}.log"
    print(f"=== START {name} ===", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if any(m in line for m in markers):
                print(line.rstrip(), flush=True)
        rc = proc.wait()
    if rc != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-30:])
        print(f"FAILED {name} rc={rc}\n{tail}", flush=True)
        sys.exit(rc)
    print(f"=== DONE {name} ===", flush=True)


def main() -> None:
    base = str(ROOT / "outputs" / "grpo_r0" / "final")
    sft_out = ROOT / "outputs" / "refine_sft"
    grpo_out = ROOT / "outputs" / "refine_grpo"

    # 1. Focused 1-epoch SFT refinement on 11,543 clean natural-English + replay rows (~22 min on T4)
    run_streamed(
        "refine_sft",
        [
            sys.executable, "-u", str(ROOT / "train" / "fast_sft.py"),
            "--model", base,
            "--train-file", str(ROOT / "data" / "nat_refine_sft.jsonl"),
            "--val-file", str(ROOT / "data" / "val_internal.jsonl"),
            "--output-dir", str(sft_out),
            "--epochs", "1",
            "--lr", "8e-6",
            "--target-batch", "64",
            "--max-tokens-mb", "3840",
            "--max-bs", "8",
            "--max-length", "1536",
            "--save-every-steps", "0",
        ],
        ("[fast_sft]", "Traceback", "Error", "EPOCH", "NEW BEST"),
    )

    # 2. Eval refine_sft on BOTH val_internal & val_hard_ood
    run_streamed(
        "eval_refine_sft",
        [
            sys.executable, "-u", str(ROOT / "train" / "eval_checkpoint.py"),
            "--model-path", str(sft_out / "final"),
            "--tag", "refine_sft",
            "--out-json", str(ROOT / "outputs" / "eval_refine_sft.json"),
            "--files", str(ROOT / "data" / "val_internal.jsonl"), str(ROOT / "data" / "val_hard_ood.jsonl"),
        ],
        ("[eval:", "Traceback", "Error"),
    )

    # 3. Focused execution-verified GRPO on fresh unseen natural-English prompts (~30 min on T4)
    run_streamed(
        "refine_grpo",
        [
            sys.executable, "-u", str(ROOT / "train" / "fast_grpo.py"),
            "--model-path", str(sft_out / "final"),
            "--train-file", str(ROOT / "data" / "nat_refine_grpo.jsonl"),
            "--val-file", str(ROOT / "data" / "val_hard_ood.jsonl"),
            "--output-dir", str(grpo_out),
            "--max-samples", "1000",
            "--num-generations", "8",
            "--grad-accum-prompts", "4",
            "--lr", "1.5e-6",
            "--beta", "0.03",
            "--temperature", "1.0",
            "--max-completion-len", "140",
            "--compression-weight", "0.35",
            "--jq-workers", "2",
            "--eval-every", "500",
        ],
        ("[fast_grpo]", "Traceback", "Error", "MID EVAL", "FINAL VAL"),
    )

    # 4. Eval refine_grpo on BOTH val_internal & val_hard_ood
    run_streamed(
        "eval_refine_grpo",
        [
            sys.executable, "-u", str(ROOT / "train" / "eval_checkpoint.py"),
            "--model-path", str(grpo_out / "final"),
            "--tag", "refine_grpo",
            "--out-json", str(ROOT / "outputs" / "eval_refine_grpo.json"),
            "--files", str(ROOT / "data" / "val_internal.jsonl"), str(ROOT / "data" / "val_hard_ood.jsonl"),
        ],
        ("[eval:", "Traceback", "Error"),
    )

    # 5. Select winning checkpoint strictly on val_hard_ood + val_internal composite (NEVER OOD bench!)
    candidates = [
        ("grpo_r0", ROOT / "outputs" / "grpo_r0" / "final", ROOT / "outputs" / "eval_grpo_r0_hardood.json", ROOT / "outputs" / "grpo_r0" / "grpo_val_metrics.json"),
        ("refine_sft", sft_out / "final", ROOT / "outputs" / "eval_refine_sft.json", None),
        ("refine_grpo", grpo_out / "final", ROOT / "outputs" / "eval_refine_grpo.json", None),
    ]
    best_name, best_path, best_score = "", None, -1.0
    for name, path, ev_json, vi_json in candidates:
        if not path.exists() or not ev_json.exists():
            continue
        data = json.loads(ev_json.read_text())
        ho = data.get("evals", {}).get("val_hard_ood", {})
        vi = data.get("evals", {}).get("val_internal")
        if vi is None and vi_json and vi_json.exists():
            vi = json.loads(vi_json.read_text())
        vi = vi or {}
        score = (
            0.35 * ho.get("exact_pass@1", 0.0)
            + 0.25 * ho.get("t5_pass@1", 0.0)
            + 0.20 * ho.get("trim_avg_entity_recall", 0.0)
            + 0.10 * vi.get("exact_pass@1", 0.0)
            + 0.10 * vi.get("trim_avg_entity_recall", 0.0)
        )
        print(f"[select] {name}: score={score:.4f} | hard_ood_exact={ho.get('exact_pass@1')} hard_ood_t5={ho.get('t5_pass@1')} hard_ood_trim_rec={ho.get('trim_avg_entity_recall')} | vi_exact={vi.get('exact_pass@1')}", flush=True)
        if score > best_score:
            best_score = score
            best_name = name
            best_path = path

    best_dst = ROOT / "outputs" / "best"
    if best_path is not None:
        if best_dst.exists():
            shutil.rmtree(best_dst)
        shutil.copytree(best_path, best_dst)
        (ROOT / "outputs" / "best_selection.json").write_text(
            json.dumps({"best_name": best_name, "best_score": round(best_score, 4), "source": str(best_path)}, indent=2),
            encoding="utf-8",
        )
        print(f"LOCKED_BEST={best_name} score={best_score:.4f} -> {best_dst}", flush=True)
    print("REFINE_PIPELINE_OK", flush=True)


if __name__ == "__main__":
    main()
