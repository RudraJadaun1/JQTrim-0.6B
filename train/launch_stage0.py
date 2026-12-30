"""Detached launcher for Stage 0 shootout on Colab L4."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS / "stage0.log"
EXIT_FILE = LOGS / "stage0.exit"

if EXIT_FILE.exists():
    EXIT_FILE.unlink()

# Install pinned jq 1.7.1 & python deps inside a single detached shell script
runner = ROOT / "run_stage0.sh"
runner.write_text(
    """#!/usr/bin/env bash
set -euo pipefail
export JQTRIM_JQ_BIN=/usr/local/bin/jq
export PYTHONPATH=/content/jqtrim
cd /content/jqtrim

if [ ! -x /usr/local/bin/jq ]; then
  curl -sSL https://github.com/jqlang/jq/releases/download/jq-1.7.1/jq-linux-amd64 -o /usr/local/bin/jq
  chmod +x /usr/local/bin/jq
fi
/usr/local/bin/jq --version

pip install -q --upgrade transformers accelerate huggingface_hub pydantic requests
pip install -q --no-deps -e .

python3 train/stage0_shootout.py
""",
    encoding="utf-8",
)
runner.chmod(0o755)

wrapper = f"bash {runner} > {LOG_FILE} 2>&1; echo $? > {EXIT_FILE}"
proc = subprocess.Popen(
    ["bash", "-c", wrapper],
    cwd=str(ROOT),
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
print(f"LAUNCHED_PID={proc.pid} LOG={LOG_FILE} EXIT={EXIT_FILE}")
