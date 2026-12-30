"""VRAM-adaptive detached launcher for Stage 1 Full-Parameter SFT on Colab."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
EXIT_FILE = LOGS / "sft.exit"
LOG_FILE = LOGS / "sft.log"
EXIT_FILE.unlink(missing_ok=True)

script = ROOT / "run_sft.sh"
script.write_text(
    """#!/usr/bin/env bash
set -euo pipefail
export JQTRIM_JQ_BIN=/usr/local/bin/jq
export PYTHONPATH=/content/jqtrim
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/jqtrim

if [ ! -x /usr/local/bin/jq ]; then
  curl -sSL https://github.com/jqlang/jq/releases/download/jq-1.7.1/jq-linux-amd64 -o /usr/local/bin/jq
  chmod +x /usr/local/bin/jq
fi
/usr/local/bin/jq --version
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
echo "GPU=${GPU_NAME} VRAM_MB=${VRAM_MB}"

if [ "${VRAM_MB}" -ge 22000 ]; then
  BS=16
  ACCUM=4
  MAXLEN=1792
  NO_GC="--no-grad-ckpt"
else
  BS=8
  ACCUM=8
  MAXLEN=1536
  NO_GC=""
fi
echo "SFT_CONFIG: BS=${BS} ACCUM=${ACCUM} MAXLEN=${MAXLEN} NO_GC=${NO_GC}"

pip install -q --upgrade transformers trl accelerate datasets bitsandbytes peft huggingface_hub pydantic requests
pip install -q --no-deps -e .

python3 -u train/stage1_sft.py \
  --model Qwen/Qwen3-0.6B \
  --train-file /content/jqtrim/data/sft_train.jsonl \
  --val-file /content/jqtrim/data/val_internal.jsonl \
  --output-dir /content/jqtrim/outputs/sft \
  --epochs 3 \
  --lr 2e-5 \
  --batch-size "${BS}" \
  --grad-accum "${ACCUM}" \
  --max-length "${MAXLEN}" ${NO_GC}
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
print(f"SFT_LAUNCHED_PID={proc.pid} LOG={LOG_FILE} EXIT={EXIT_FILE}")
