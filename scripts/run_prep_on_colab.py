"""Single-shot Colab CPU orchestration script for Phase 1 dataset prep & audit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/content/jqtrim")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def run_step(name: str, cmd: list[str], cwd: Path = ROOT) -> None:
    log_path = LOGS / f"{name}.log"
    t0 = time.time()
    print(f"[prep] START {name}: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["JQTRIM_JQ_BIN"] = "/usr/local/bin/jq"
    env["PYTHONPATH"] = str(ROOT)
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=logf, stderr=subprocess.STDOUT, check=False)
    dt = round(time.time() - t0, 1)
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-35:])
        print(f"[prep] FAILED {name} ({dt}s, rc={proc.returncode}):\n{tail}", flush=True)
        sys.exit(proc.returncode)
    print(f"[prep] OK {name} ({dt}s)", flush=True)


def main() -> None:
    # Ensure deps
    run_step("pip_deps", [sys.executable, "-m", "pip", "install", "-q", "datasets", "huggingface_hub", "requests", "pydantic", "httpx", "pytest"])
    # Install package editable (no-deps)
    run_step("pip_editable", [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
    # Core unit tests
    run_step("pytest_core", [sys.executable, "-m", "pytest", "tests/test_core.py"])
    # Scrape 35+ live public REST APIs + enterprise fixtures
    run_step("scrape_apis", [sys.executable, "scripts/scrape_real_apis.py"])
    # Build strictly held-out 12-API MCPTrim-OOD benchmark
    run_step("build_mcptrim_ood", [sys.executable, "scripts/build_mcptrim_ood.py"])
    # Build Corpora A-E + val_internal
    run_step("build_datasets", [sys.executable, "scripts/build_datasets.py", "--target-a", "18000", "--target-b", "14000", "--grpo-max", "16000"])
    # Contamination audit: purge any accidental overlap then strict verify
    run_step("audit_purge", [sys.executable, "scripts/audit_contamination.py", "--purge"])
    run_step("audit_verify", [sys.executable, "scripts/audit_contamination.py"])

    # Print concise summaries
    for p in [
        ROOT / "artifacts" / "raw_apis" / "scrape_summary.json",
        ROOT / "artifacts" / "datasets" / "dataset_summary.json",
        ROOT / "artifacts" / "datasets" / "contamination_audit.json",
    ]:
        if p.exists():
            print(f"\n=== {p.name} ===", flush=True)
            print(p.read_text(encoding="utf-8"), flush=True)

    # Bundle artifacts for single fast download
    bundle = Path("/content/jqtrim_datasets_bundle.tar.gz")
    with tarfile.open(bundle, "w:gz") as tf:
        tf.add(ROOT / "artifacts" / "datasets", arcname="datasets")
        tf.add(ROOT / "artifacts" / "raw_apis" / "scrape_summary.json", arcname="raw_apis/scrape_summary.json")
        tf.add(ROOT / "artifacts" / "raw_apis" / "train_api_payloads.jsonl", arcname="raw_apis/train_api_payloads.jsonl")
    size_mb = round(bundle.stat().st_size / (1024 * 1024), 2)
    print(json.dumps({"bundle_path": str(bundle), "bundle_mb": size_mb}), flush=True)


if __name__ == "__main__":
    main()
