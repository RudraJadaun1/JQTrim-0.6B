"""Detached launcher for MaskedLMHeadSFTTrainer full-parameter SFT on T4/L4/G4/A100."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
EXIT_FILE = LOGS / "sft.exit"
LOG_FILE = LOGS / "sft.log"
EXIT_FILE.unlink(missing_ok=True)

script = ROOT / "run_sft_masked.sh"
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
  BS=8
  ACCUM=8
  MAXLEN=1792
else
  BS=4
  ACCUM=16
  MAXLEN=1536
fi
echo "MASKED_SFT_CONFIG: VRAM_MB=${VRAM_MB} BS=${BS} ACCUM=${ACCUM} MAXLEN=${MAXLEN}"

# Primary: no gradient checkpointing (20-40x smaller logits VRAM makes it fit + saves 33% recompute!)
if ! python3 -u train/stage1_sft.py \
  --model Qwen/Qwen3-0.6B \
  --train-file /content/jqtrim/data/sft_train.jsonl \
  --val-file /content/jqtrim/data/val_internal.jsonl \
  --output-dir /content/jqtrim/outputs/sft \
  --epochs 3 \
  --lr 2e-5 \
  --batch-size "${BS}" \
  --grad-accum "${ACCUM}" \
  --max-length "${MAXLEN}" \
  --no-grad-ckpt; then
  echo "[launcher] OOM or error without grad_ckpt, retrying WITH gradient checkpointing..."
  python3 -u train/stage1_sft.py \
    --model Qwen/Qwen3-0.6B \
    --train-file /content/jqtrim/data/sft_train.jsonl \
    --val-file /content/jqtrim/data/val_internal.jsonl \
    --output-dir /content/jqtrim/outputs/sft \
    --epochs 3 \
    --lr 2e-5 \
    --batch-size "${BS}" \
    --grad-accum "${ACCUM}" \
    --max-length "${MAXLEN}"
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
print(f"MASKED_SFT_PID={proc.pid}")
