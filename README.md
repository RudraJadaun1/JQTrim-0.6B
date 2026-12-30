![JQTrim-0.6B](assets/title_banner.png)

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-rudrajadaun%2FJQTrim--0.6B-FFD21E?style=for-the-badge)](https://huggingface.co/rudrajadaun/JQTrim-0.6B)
[![GitHub](https://img.shields.io/badge/GitHub-RudraJadaun1%2FJQTrim--0.6B-181717?style=for-the-badge&logo=github)](https://github.com/RudraJadaun1/JQTrim-0.6B)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-58a6ff?style=for-the-badge)](https://github.com/RudraJadaun1/JQTrim-0.6B/blob/main/LICENSE)
[![CI](https://github.com/RudraJadaun1/JQTrim-0.6B/actions/workflows/ci.yml/badge.svg)](https://github.com/RudraJadaun1/JQTrim-0.6B/actions/workflows/ci.yml)

# JQTrim-0.6B

**Hugging Face:** [`rudrajadaun/JQTrim-0.6B`](https://huggingface.co/rudrajadaun/JQTrim-0.6B) · **Ollama:** `ollama run hf.co/rudrajadaun/JQTrim-0.6B:Q4_K_M`

**A 378 MiB CPU-runnable `jq 1.7` synthesizer & zero-hallucination MCP/API JSON payload compressor.**

> Stop dumping 25 KB of raw JSON from Slack, GitHub, Jira, Sentry, and Datadog into your frontier LLM's context window.
> `JQTrim-0.6B` extracts a compact schema skeleton, emits a ~25-token `jq 1.7` filter on CPU (`76.9 tok/s`), and executes pinned **`jq 1.7.1`** *before* ingestion — **92.0% token reduction, 0.00% value hallucination, 100% prompt-cache safe.**

![nl2jq-bench@1.0.0 one-shot benchmark](assets/hero_nl2jq_bench.png)

![MCPTrim-OOD across 12 unseen APIs](assets/hero_mcptrim_ood.png)

---

## Why JQTrim?

| Approach | Token Reduction | Hallucination Risk | Prompt-Cache Safe | Needs GPU |
|---|---:|---:|---:|---:|
| Raw JSON dump | 0% | 0% | Yes | No |
| Head truncation (same budget) | 92% | 0% (drops 83.8% of entities) | Yes | No |
| LLM summarization | 70–85% | High (paraphrases IDs/numbers) | Yes | Yes / API cost |
| **JQTrim-0.6B + `jq 1.7.1`** | **92.0%** | **0.00% (verified verbatim projection)** | **Yes (deterministic pre-ingest)** | **No (378 MiB CPU)** |

---

## Verified Benchmark Results (Zero-Leak, One-Shot)

All benchmarks were audited for **0 contamination hits** against `nl2jq-bench@1.0.0`, `jqBench` (15,338 requests), and `MCPTrim-OOD` before training. `nl2jq-bench@1.0.0` was evaluated **strictly once** after locking the final checkpoint (`round2_sft`).

### 1. `nl2jq-bench@1.0.0` (400 frozen items, 0% field overlap, pinned `jq 1.7.1`)

| Model | Params / Size | Overall pass@1 | Valid@1 | T5 (Beyond-Grammar) |
|---|---:|---:|---:|---:|
| `Qwen3-0.6B` (Base) | 0.6B | 1.0% | — | 2.0% |
| `nl2jq-qwen3-0.6b` (SFT LoRA) | 0.6B | 40.0% | — | 20.0% |
| `nl2jq-qwen3.5-2b` (3.3× larger) | 2.0B | 46.0% | — | 13.0% |
| **`JQTrim-0.6B` (Ours, `Q4_K_M`)** | **596M (378 MiB)** | **40.5% (162/400)** | **75.8% (303/400)** | **15.0%** |
| Claude Opus 4.8 (Frontier Ref) | — | 96.0% | — | 90.0% |

**Tier breakdown (JQTrim-0.6B):** `T1`: **51.7%** (78.3% valid) · `T2`: **55.0%** (86.0% valid) · `T3`: **42.0%** (75.0% valid) · `T4`: **31.3%** (77.5% valid) · `T5`: **15.0%** (55.0% valid).  
Provenance: `nl2jq-bench@1.0.0` SHA-256 `25e7c01360707b30df93e7c1ed26997b3bb3ee7840a093d024bb4d16f489c5de` · predictions SHA-256 `3ae84174494e8dbe9108e13fc836da67dc176d86eac2440f34708b99e6c21e6d` (see [`artifacts/evals/nl2jq_bench_attestation.json`](artifacts/evals/nl2jq_bench_attestation.json)).

### 2. `MCPTrim-OOD` (300 items across 12 completely unseen APIs)

- **Avg token compression:** **`91.98%`**
- **Trim valid `jq` execution:** **`92.08%`** (`90.67%` overall across all 300 tasks)
- **Value hallucination rate:** **`0.00%`**
- **Identity-cheat (`.`) rate:** **`0.00%`**
- **Verbatim required-entity recall:** **`63.23%`** vs **`16.17%`** head truncation at the same token budget (**3.9× better**) and **`2.5%`** base `Qwen3-0.6B`.

| Unseen API | Valid Exec | Entity Recall | Token Reduction |
|---|---:|---:|---:|
| Cloudflare | **100.0%** | **96.6%** | 86.7% |
| Discord | 96.0% | **89.2%** | 85.8% |
| Sentry | **100.0%** | **88.3%** | 95.9% |
| Twilio | **100.0%** | **87.2%** | 93.3% |
| Confluence | **100.0%** | **86.2%** | 89.9% |
| Supabase | 80.0% | **80.0%** | 93.2% |
| Datadog | **100.0%** | 76.2% | 95.4% |
| Vercel | **100.0%** | 66.9% | **97.1%** |
| Shopify | **100.0%** | 55.3% | **97.4%** |
| SendGrid | 84.0% | 45.8% | 93.3% |
| Notion *(rich-text indirection)* | **100.0%** | 19.2% | 96.8% |
| Linear *(deep GraphQL nesting)* | 28.0% | 0.0% | 100.0% |

### 3. `PidgeyUsedGust/jqBench` (subsample, `n=200` per split)

- `jqStackEasy`: `44.5%` valid exec, `11.5%` pass@1
- `jqStack`: `37.0%` valid exec, `4.5%` pass@1
- *(Note: `jqSpider` uses a non-list input schema skipped by our evaluator.)*

---

## Training Progression

![Training progression on val_internal and val_hard_ood](assets/training_progression.png)

- **`val_internal` (`n=507`):** `99.8%` valid exec · `99.3%` exact pass@1 · `100.0%` T5 · `96.5%` trim recall @ `94.1%` compression.
- **`val_hard_ood` (`n=78`, unseen natural-English domains: podcast, bakery, astronomy, botany):** `51.7%` → **`89.7%` exact pass@1** (`T1=100%`, `T2=100%`, `T4=100%`, `T5=86.2%`, `98.7%` valid exec).

---

## Artifacts & CPU Performance

| File | Quant | Size | `llama-bench` (12-core CPU) |
|---|---|---:|---|
| [`JQTrim-0.6B-Q4_K_M.gguf`](https://huggingface.co/rudrajadaun/JQTrim-0.6B/blob/main/JQTrim-0.6B-Q4_K_M.gguf) | `Q4_K_M` | **378.33 MiB** | `pp350`: **360.05 tok/s** · `tg32`: **76.86 tok/s** (~0.42s/filter) |
| [`JQTrim-0.6B-Q8_0.gguf`](https://huggingface.co/rudrajadaun/JQTrim-0.6B/blob/main/JQTrim-0.6B-Q8_0.gguf) | `Q8_0` | **609.83 MiB** | Near-lossless quantization |
| [`model.safetensors`](https://huggingface.co/rudrajadaun/JQTrim-0.6B/blob/main/model.safetensors) | `bfloat16` | **1.11 GiB** | Full Hugging Face weights (310 tensors) |

**50-item `Q4_K_M` vs `bfloat16` parity check (`val_internal`):** **`100.0%` exact valid (`30/30`)**, **`100.0%` exact pass@1 (`30/30`)**, **`100.0%` trim valid exec (`20/20`)**, **`94.91%` compression**, **`86.3%` recall**.

---

## Quickstart

### Install locally
```bash
pip install -e ".[dev]"
pytest tests/   # 8/8 passing
```

### Python API (schema extraction + safe `jq 1.7.1` execution)
```python
from jqtrim.schema_extractor import extract_schema_context
from jqtrim.prompts import build_messages
from jqtrim.jq_runner import run_jq

ctx = extract_schema_context(huge_json_payload)  # ~350 tokens even for 10 MB JSON
msgs = build_messages("failed deploys keeping id, service, and error", mode="trim_safe", schema_context=ctx)
# Feed msgs to JQTrim-0.6B (enable_thinking=False) -> jq_filter
res = run_jq(jq_filter, huge_json_payload)
print(res.outputs)
```

### `llama.cpp` CLI
```bash
llama-completion -m artifacts/gguf/JQTrim-0.6B-Q4_K_M.gguf \
  -p "<|im_start|>system\nYou are JQTrim...<|im_end|>\n<|im_start|>user\nMODE: trim_safe\nINTENT: ...\nSCHEMA: ...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" \
  -n 140 --temp 0 --single-turn --no-conversation --simple-io --no-display-prompt
```

### Ollama `Modelfile`
```dockerfile
FROM ./JQTrim-0.6B-Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_predict 160
PARAMETER stop "<|im_end|>"
```

### MCP Proxy (`jqtrim-proxy`)
See [`jqtrim/mcp_proxy.py`](jqtrim/mcp_proxy.py) for transparent pre-ingestion payload compression on any MCP server response.

---

## Limitations & Roadmap

- **Deeply nested GraphQL & rich-text indirection:** On unseen schemas with 4+ wrapper levels (e.g., Linear `data.issues.nodes` or Notion rich-text arrays), the 0.6B model can miss nested array paths. Adding targeted GraphQL/Notion-like structural patterns (without benchmark overlap) is the highest-leverage next release (`JQTrim-1.5B` / `v1.1`).
- **Complex StackOverflow `jq` idioms:** Full-program exact equivalence on `jqBench` remains challenging for 0.6B models (`11.5%` on `jqStackEasy`, `4.5%` on `jqStack`).

## License

Apache 2.0 (inherits `Qwen/Qwen3-0.6B` Apache 2.0 license).
