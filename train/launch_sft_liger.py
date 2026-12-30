"""Detached launcher for fast Liger-accelerated full-parameter SFT on T4/L4/A100/G4."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
EXIT_FILE = LOGS / "sft.exit"
LOG_FILE = LOGS / "sft.log"
EXIT_FILE.unlink(missing_ok=True)

script = ROOT / "run_sft_liger.sh"
script.write_text(
    """#!/usr/bin/env bash
set -euo pipefail
export JQTRIM_JQ_BIN=/usr/local/bin/jq
export PYTHONPATH=/content/jqtrim
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/jqtrim

pip install -q liger-kernel

# Save tokenized cache implicitly via datasets arrow cache; try no-grad-ckpt first for extra 33% speedup
if ! python3 -u train/stage1_sft.py \
  --model Qwen/Qwen3-0.6B \
  --train-file /content/jqtrim/data/sft_train.jsonl \
  --val-file /content/jqtrim/data/val_internal.jsonl \
  --output-dir /content/jqtrim/outputs/sft \
  --epochs 3 \
  --lr 2e-5 \
  --batch-size 8 \
  --grad-accum 8 \
  --max-length 1536 \
  --use-liger \
  --no-grad-ckpt; then
  echo "[launcher] Retrying with gradient checkpointing enabled..."
  python3 -u train/stage1_sft.py \
    --model Qwen/Qwen3-0.6B \
    --train-file /content/jqtrim/data/sft_train.jsonl \
    --val-file /content/jqtrim/data/val_internal.jsonl \
    --output-dir /content/jqtrim/outputs/sft \
    --epochs 3 \
    --lr 2e-5 \
    --batch-size 8 \
    --grad-accum 8 \
    --max-length 1536 \
    --use-liger
fi
""",
    encoding="utf-8",
)
script.chmod(0o755)

cmd = f"bash {script} > {LOG_FILE} 2>&1; echo $? > {EXIT_FILE}"
proc = subprocess.Popen(
    ["bash", "-c", cmd],
    cwd=str(ROOT),
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
print(f"LIGER_SFT_PID={proc.pid}")
