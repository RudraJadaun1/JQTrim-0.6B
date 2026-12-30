"""Keepalive foreground runner for train/fast_grpo.py (prevents Colab idle disconnect!)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/content/jqtrim/outputs/sft/final")
    parser.add_argument("--output-dir", default="/content/jqtrim/outputs/grpo_r0")
    parser.add_argument("--max-samples", type=int, default=1600)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--beta", type=float, default=0.03)
    parser.add_argument("--eval-every", type=int, default=400)
    args = parser.parse_args()

    env = os.environ.copy()
    env["JQTRIM_JQ_BIN"] = "/usr/local/bin/jq"
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable, "-u", str(ROOT / "train" / "fast_grpo.py"),
        "--model-path", args.model_path,
        "--train-file", str(ROOT / "data" / "grpo_train.jsonl"),
        "--val-file", str(ROOT / "data" / "val_internal.jsonl"),
        "--output-dir", args.output_dir,
        "--max-samples", str(args.max_samples),
        "--num-generations", "8",
        "--grad-accum-prompts", "4",
        "--lr", str(args.lr),
        "--beta", str(args.beta),
        "--temperature", "1.1",
        "--max-completion-len", "140",
        "--compression-weight", "0.35",
        "--jq-workers", "2",
        "--eval-every", str(args.eval_every),
    ]
    log_path = LOGS / "grpo_r0.log"
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if any(k in line for k in ("[fast_grpo]", "Traceback", "Error", "MID EVAL", "FINAL VAL")):
                print(line.rstrip(), flush=True)
        rc = proc.wait()
    if rc != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-30:])
        print(f"GRPO FAILED rc={rc}\n{tail}", flush=True)
        sys.exit(rc)
    print("KEEPALIVE_GRPO_OK", flush=True)


if __name__ == "__main__":
    main()
