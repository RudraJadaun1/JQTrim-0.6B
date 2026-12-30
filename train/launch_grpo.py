"""VRAM-adaptive detached launcher for Stage 2 Execution-Verified GRPO on Colab."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/content/jqtrim/outputs/sft/final")
    parser.add_argument("--train-file", default="/content/jqtrim/data/grpo_train.jsonl")
    parser.add_argument("--output-dir", default="/content/jqtrim/outputs/grpo_r0")
    parser.add_argument("--tag", default="grpo_r0")
    parser.add_argument("--max-samples", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--compression-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path("/content/jqtrim")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    exit_file = logs / f"{args.tag}.exit"
    log_file = logs / f"{args.tag}.log"
    exit_file.unlink(missing_ok=True)

    script = root / f"run_{args.tag}.sh"
    script.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
export JQTRIM_JQ_BIN=/usr/local/bin/jq
export PYTHONPATH=/content/jqtrim
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/jqtrim

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
CPUS=$(nproc)
WORKERS=$(( CPUS > 8 ? 8 : CPUS ))
if [ "$WORKERS" -lt 2 ]; then WORKERS=2; fi

if [ "${{VRAM_MB}}" -ge 22000 ]; then
  NGEN=16
  BS=16
  ACCUM=2
else
  NGEN=8
  BS=8
  ACCUM=4
fi
echo "GRPO_CONFIG: tag={args.tag} VRAM_MB=${{VRAM_MB}} NGEN=${{NGEN}} BS=${{BS}}x${{ACCUM}} WORKERS=${{WORKERS}}"

python3 -u train/stage2_grpo.py \
  --model-path "{args.model_path}" \
  --train-file "{args.train_file}" \
  --val-file /content/jqtrim/data/val_internal.jsonl \
  --output-dir "{args.output_dir}" \
  --max-samples {args.max_samples} \
  --num-generations "${{NGEN}}" \
  --batch-size "${{BS}}" \
  --grad-accum "${{ACCUM}}" \
  --lr {args.lr} \
  --beta {args.beta} \
  --compression-weight {args.compression_weight} \
  --jq-workers "${{WORKERS}}" \
  --seed {args.seed}
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    cmd = f"bash {script} > {log_file} 2>&1; echo $? > {exit_file}"
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=str(root),
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"GRPO_LAUNCHED_PID={proc.pid} LOG={log_file} EXIT={exit_file}")


if __name__ == "__main__":
    main()
