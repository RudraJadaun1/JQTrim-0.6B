"""Automated zero-contamination gate against nl2jq-bench@1.0.0, jqBench, and MCPTrim-OOD.

NOTE: Never prints test items or leaks them into training. Only hashes/normalizes
to detect and report/purge any accidental overlap. Exits non-zero if leaks remain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "artifacts" / "datasets"
CACHE_DIR = ROOT / "artifacts" / "audit_cache"

NL2JQ_BENCH_URL = "https://huggingface.co/datasets/gauthierpiarrette/nl2jq-bench/resolve/main/nl2jq-bench-1.0.0.jsonl"
JQBENCH_URLS = {
    "jqStack": "https://huggingface.co/datasets/PidgeyUsedGust/jqBench/resolve/main/jqStack.jsonl",
    "jqStackEasy": "https://huggingface.co/datasets/PidgeyUsedGust/jqBench/resolve/main/jqStackEasy.jsonl",
    "jqSpider": "https://huggingface.co/datasets/PidgeyUsedGust/jqBench/resolve/main/jqSpider.jsonl",
}

OOD_API_MARKERS = {
    "linear",
    "sentry",
    "notion",
    "shopify",
    "datadog",
    "discord",
    "supabase",
    "cloudflare",
    "vercel",
    "twilio",
    "sendgrid",
    "confluence",
}

NL2JQ_BENCH_DOMAINS = {
    "clinical",
    "gradebook",
    "transit",
    "sports",
    "music",
    "weather",
    "real-estate",
    "real_estate",
    "recipes",
    "library",
    "gaming",
    "lab",
    "civic",
}

_NORM_RE = re.compile(r"[^a-z0-9]+")


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").lower()).strip()


def _download_cached(name: str, url: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / name
    if not p.exists():
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def _collect_keys(obj: Any, out: set[str], depth: int = 0) -> None:
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if len(k) >= 3:
                out.add(k.lower())
            _collect_keys(v, out, depth + 1)
    elif isinstance(obj, list):
        for x in obj[:5]:
            _collect_keys(x, out, depth + 1)


def load_forbidden_sets() -> dict[str, Any]:
    bench_requests: set[str] = set()
    bench_canaries: set[str] = set()
    bench_progs: set[str] = set()
    bench_keys: set[str] = set()

    bench_path = _download_cached("nl2jq-bench-1.0.0.jsonl", NL2JQ_BENCH_URL)
    for line in bench_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        req = _norm(row.get("request", ""))
        if req:
            bench_requests.add(req)
        if row.get("canary_id"):
            bench_canaries.add(str(row["canary_id"]))
        prog = (row.get("reference_program") or "").strip()
        if len(prog) >= 18:
            bench_progs.add(re.sub(r"\s+", "", prog))
        _collect_keys(row.get("input"), bench_keys)

    jqbench_requests: set[str] = set()
    jqbench_progs: set[str] = set()
    for name, url in JQBENCH_URLS.items():
        p = _download_cached(f"{name}.jsonl", url)
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            u = _norm(row.get("utterance", ""))
            if len(u) >= 12:
                jqbench_requests.add(u)
            for expr in row.get("expressions") or []:
                e = re.sub(r"\s+", "", str(expr))
                if len(e) >= 24:
                    jqbench_progs.add(e)

    mcptrim_path = DATA_DIR / "mcptrim_ood.jsonl"
    mcptrim_intents: set[str] = set()
    mcptrim_shas: set[str] = set()
    if mcptrim_path.exists():
        for line in mcptrim_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            mcptrim_intents.add(_norm(row.get("intent", "")))
            if row.get("sha256"):
                mcptrim_shas.add(str(row["sha256"]))

    return {
        "bench_requests": bench_requests,
        "bench_canaries": bench_canaries,
        "bench_progs": bench_progs,
        "bench_keys": bench_keys,
        "jqbench_requests": jqbench_requests,
        "jqbench_progs": jqbench_progs,
        "mcptrim_intents": mcptrim_intents,
        "mcptrim_shas": mcptrim_shas,
        "bench_sha256": hashlib.sha256(bench_path.read_bytes()).hexdigest(),
    }


def audit_file(path: Path, forb: dict[str, Any], purge: bool = False) -> dict[str, Any]:
    hits = {
        "nl2jq_bench_request": 0,
        "nl2jq_bench_canary": 0,
        "nl2jq_bench_program": 0,
        "nl2jq_bench_domain_synth": 0,
        "jqbench_request": 0,
        "jqbench_program": 0,
        "mcptrim_ood_domain": 0,
        "mcptrim_ood_intent": 0,
        "synth_field_overlap_with_bench": 0,
    }
    total = 0
    kept_lines: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            if not raw_line.strip():
                continue
            total += 1
            row = json.loads(raw_line)
            leak = False
            req = _norm(row.get("intent", row.get("request", "")))
            prog = re.sub(r"\s+", "", str(row.get("program", row.get("reference_program", ""))))
            dom = str(row.get("domain", "")).lower()
            corpus = str(row.get("corpus", "")).lower()
            txt_blob = raw_line

            if req and req in forb["bench_requests"]:
                hits["nl2jq_bench_request"] += 1
                leak = True
            for cid in forb["bench_canaries"]:
                if cid in txt_blob:
                    hits["nl2jq_bench_canary"] += 1
                    leak = True
                    break
            if len(prog) >= 18 and prog in forb["bench_progs"]:
                hits["nl2jq_bench_program"] += 1
                leak = True
            if corpus in {"c", "t5_synth", "d", "idioms", "e", "adversarial"} and dom in NL2JQ_BENCH_DOMAINS:
                hits["nl2jq_bench_domain_synth"] += 1
                leak = True
            if req and req in forb["jqbench_requests"]:
                hits["jqbench_request"] += 1
                leak = True
            if len(prog) >= 24 and prog in forb["jqbench_progs"]:
                hits["jqbench_program"] += 1
                leak = True
            if dom in OOD_API_MARKERS:
                hits["mcptrim_ood_domain"] += 1
                leak = True
            if req and req in forb["mcptrim_intents"]:
                hits["mcptrim_ood_intent"] += 1
                leak = True
            if corpus in {"c", "t5_synth"}:
                row_keys: set[str] = set()
                _collect_keys(row.get("input"), row_keys)
                if row_keys & forb["bench_keys"]:
                    hits["synth_field_overlap_with_bench"] += 1
                    leak = True

            if not leak:
                kept_lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

    purged = total - len(kept_lines)
    if purge and purged > 0:
        path.write_text("".join(kept_lines), encoding="utf-8")

    return {
        "file": path.name,
        "total_checked": total,
        "total_hits": purged,
        "kept_after_purge": len(kept_lines) if purge else total,
        "purged": purged if purge else 0,
        "hits": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--purge", action="store_true", help="Remove flagged rows in place")
    args = parser.parse_args()

    forb = load_forbidden_sets()
    targets = [
        DATA_DIR / "sft_train.jsonl",
        DATA_DIR / "grpo_train.jsonl",
        DATA_DIR / "val_internal.jsonl",
    ]
    report: dict[str, Any] = {
        "nl2jq_bench_sha256": forb["bench_sha256"],
        "forbidden_counts": {
            "bench_requests": len(forb["bench_requests"]),
            "bench_canaries": len(forb["bench_canaries"]),
            "bench_keys": len(forb["bench_keys"]),
            "jqbench_requests": len(forb["jqbench_requests"]),
            "mcptrim_intents": len(forb["mcptrim_intents"]),
        },
        "files": [],
    }
    any_unpurged = False
    for p in targets:
        if not p.exists():
            continue
        res = audit_file(p, forb, purge=args.purge)
        report["files"].append(res)
        if not args.purge and res["total_hits"] > 0:
            any_unpurged = True

    out_path = DATA_DIR / "contamination_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if any_unpurged:
        print("CONTAMINATION DETECTED! Re-run with --purge.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
