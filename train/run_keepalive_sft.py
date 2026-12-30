"""Keepalive foreground SFT runner for Colab (prevents idle VM pruning!).

Streams concise 1-line status updates every ~3 minutes so the Jupyter kernel
stays BUSY the entire run, preventing Colab's 25-minute idle timeout.
"""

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
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--start-epoch", type=int, default=1)
    parser.add_argument("--max-epochs-this-run", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    env = os.environ.copy()
    env["JQTRIM_JQ_BIN"] = "/usr/local/bin/jq"
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if not Path("/usr/local/bin/jq").exists():
        subprocess.run(
            "curl -sSL https://github.com/jqlang/jq/releases/download/jq-1.7.1/jq-linux-amd64 -o /usr/local/bin/jq && chmod +x /usr/local/bin/jq",
            shell=True,
            check=True,
        )
    print("JQ:", subprocess.check_output(["/usr/local/bin/jq", "--version"]).decode().strip(), flush=True)
    print("GPU:", subprocess.check_output("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True).decode().strip(), flush=True)

    # Install deps silently to log
    setup_log = LOGS / "setup.log"
    with setup_log.open("w", encoding="utf-8") as lf:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers", "trl", "accelerate", "datasets", "bitsandbytes", "peft", "huggingface_hub", "pydantic", "requests"],
            stdout=lf, stderr=subprocess.STDOUT, check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."],
            cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True,
        )
    print("DEPS READY", flush=True)

    # Run fast_sft.py with live concise line streaming (keeps kernel 100% busy!)
    cmd = [
        sys.executable, "-u", str(ROOT / "train" / "fast_sft.py"),
        "--model", args.model,
        "--train-file", str(ROOT / "data" / "sft_train.jsonl"),
        "--val-file", str(ROOT / "data" / "val_internal.jsonl"),
        "--output-dir", str(ROOT / "outputs" / "sft"),
        "--epochs", str(args.epochs),
        "--start-epoch", str(args.start_epoch),
        "--max-epochs-this-run", str(args.max_epochs_this_run),
        "--lr", "2e-5",
        "--target-batch", "64",
        "--max-tokens-mb", "3840",
        "--max-bs", "8",
        "--max-length", "1536",
        "--save-every-steps", "250",
    ]
    sft_log = LOGS / f"sft_ep{args.start_epoch}.log"
    with sft_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            # Stream only compact key lines to Jupyter stdout to keep kernel alive & context clean
            if any(tok in line for tok in ("[fast_sft]", "Traceback", "Error", "EPOCH", "NEW BEST")):
                print(line.rstrip(), flush=True)
        rc = proc.wait()
    if rc != 0:
        tail = "\n".join(sft_log.read_text(errors="replace").splitlines()[-30:])
        print(f"FAILED rc={rc}\n{tail}", flush=True)
        sys.exit(rc)
    print(f"KEEPALIVE_SFT_OK start_epoch={args.start_epoch}", flush=True)


if __name__ == "__main__":
    main()
