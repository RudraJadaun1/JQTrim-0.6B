"""Detached launcher for train/fast_sft.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
EXIT_FILE = LOGS / "sft.exit"
LOG_FILE = LOGS / "sft.log"
EXIT_FILE.unlink(missing_ok=True)

script = ROOT / "run_fast_sft.sh"
script.write_text(
    """#!/usr/bin/env bash
set -euo pipefail
export JQTRIM_JQ_BIN=/usr/local/bin/jq
export PYTHONPATH=/content/jqtrim
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/jqtrim

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
if [ "${VRAM_MB}" -ge 22000 ]; then
  MAX_TOK=8192
  MAX_BS=16
else
  MAX_TOK=3840
  MAX_BS=8
fi

python3 -u train/fast_sft.py \
  --model Qwen/Qwen3-0.6B \
  --train-file /content/jqtrim/data/sft_train.jsonl \
  --val-file /content/jqtrim/data/val_internal.jsonl \
  --output-dir /content/jqtrim/outputs/sft \
  --epochs 3 \
  --lr 2e-5 \
  --target-batch 64 \
  --max-tokens-mb "${MAX_TOK}" \
  --max-bs "${MAX_BS}" \
  --max-length 1536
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
print(f"FAST_PYTORCH_SFT_PID={proc.pid}")
