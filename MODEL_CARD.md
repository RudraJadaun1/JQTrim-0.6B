---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
language:
  - en
pipeline_tag: text-generation
tags:
  - jq
  - mcp
  - json
  - context-compression
  - agent-tools
  - gguf
  - qwen3
  - code
---

![JQTrim-0.6B](assets/title_banner.png)

# JQTrim-0.6B

**Hugging Face:** [`rudrajadaun/JQTrim-0.6B`](https://huggingface.co/rudrajadaun/JQTrim-0.6B)

`JQTrim-0.6B` is a full-parameter fine-tuned **`Qwen/Qwen3-0.6B`** (`596.05M` parameters, `378.33 MiB` `Q4_K_M` GGUF) specialized for **two coupled developer tasks**:

1. **Zero-hallucination MCP/API JSON payload compression** (`MODE=trim_safe` / `MODE=trim_strict`): reads a compact deterministic schema skeleton instead of the raw payload and outputs a defensive, null-safe `jq 1.7` filter executed pre-ingestion by pinned `jq 1.7.1`.
2. **Natural-language to `jq 1.7` program synthesis** (`MODE=exact`): translates human English queries into single executable `jq 1.7` expressions without reasoning preamble (`enable_thinking=False`).

## Model Details

- **Architecture:** `Qwen3ForCausalLM` (`596.05M` parameters, 40K context, pure text — universal `llama.cpp` / Ollama / GGUF support)
- **Training Pipeline:**
  - Stage 1 Full-Parameter SFT Epoch 1: `46,486` verified rows (Corpora A–E: `nl2jq` synthetic/public, 82 scraped live REST APIs + 38 enterprise OpenAPI fixtures, random-identifier T5 synthesis, jq idioms, adversarial null mutations).
  - Stage 2 Execution-Verified GRPO (`grpo_r0`): `1,600 × G=8` rollouts scored directly by pinned `jq 1.7.1` + adversarial null mutations.
  - Natural-English + Clean-Key Refinement (`refine_sft`): `11,543` rows (`val_hard_ood`: `51.7%` → `72.4%`).
  - Targeted Round 2 Refinement (`round2_sft`, **final selected checkpoint**): `12,000` rows covering 10 universal `jq 1.7` failure families with 704 forbidden benchmark/val identifiers excluded (`val_hard_ood`: `72.4%` → **`89.7%`**).
- **License:** Apache 2.0

## Prompt Format (`enable_thinking=False`)

```text
<|im_start|>system
You are JQTrim, an expert jq 1.7 program synthesizer. Given MODE, INTENT, and either RAW_JSON or a SCHEMA+SAMPLE skeleton, output ONLY a single valid jq 1.7 filter expression with zero markdown fences, zero explanation, and no surrounding quotes. Use defensive null-safe access (e.g. // [], ?, // null) on optional/nullable fields. In MODE=trim_strict, return only the minimal fields required by INTENT. In MODE=trim_safe, keep the fields required by INTENT plus primary identifiers (such as id, name, title, url, status, error when present). In MODE=exact, return the exact transformed JSON value requested by INTENT.<|im_end|>
<|im_start|>user
MODE: trim_safe
INTENT: failed deployments keeping id, service, and error
SCHEMA: ...<|im_end|>
<|im_start|>assistant
<think>

</think>

```

## Evaluation (Strict One-Shot, Zero Contamination)

### `nl2jq-bench@1.0.0` (400 frozen items, 0% field overlap, pinned `jq 1.7.1`)

- **Pass@1:** **`40.5%`** (`162/400`) — vs `Qwen3-0.6B` base (`1.0%`), `nl2jq-qwen3-0.6b` (`40.0%`), `nl2jq-qwen3.5-2b` (`46.0%`), Claude Opus 4.8 (`96.0%`)
- **Valid@1:** **`75.75%`** (`303/400`)
- **By tier pass@1:** `T1: 51.7%` · `T2: 55.0%` · `T3: 42.0%` · `T4: 31.3%` · `T5: 15.0%` *(beats 3.3× larger `nl2jq-qwen3.5-2b` T5 `13.0%`)*
- **Benchmark SHA-256:** `25e7c01360707b30df93e7c1ed26997b3bb3ee7840a093d024bb4d16f489c5de`
- **Predictions SHA-256:** `3ae84174494e8dbe9108e13fc836da67dc176d86eac2440f34708b99e6c21e6d`

### `MCPTrim-OOD` (300 items across 12 unseen APIs)

- **Valid execution:** `90.67%` overall / **`92.08%` trim**
- **Average token reduction:** **`91.98%`**
- **Required-entity recall:** **`63.23%`** vs `16.17%` head truncation (**3.9× better**)
- **Value hallucination rate:** **`0.00%`**
- **Identity cheat rate (`.`):** **`0.00%`**

### `PidgeyUsedGust/jqBench` (`n=200` per split)

- `jqStackEasy`: `44.5%` valid exec, `11.5%` pass@1
- `jqStack`: `37.0%` valid exec, `4.5%` pass@1

### Zero-Contamination Audit

| Dataset Split | Rows Checked | Contamination Hits |
|---|---:|---:|
| `sft_train.jsonl` | 46,486 | **0** |
| `grpo_train.jsonl` | 20,072 | **0** |
| `val_internal.jsonl` | 507 | **0** |
| `round2_sft.jsonl` | 12,000 | **0** |
| `round2_grpo.jsonl` | 1,500 | **0** |

## Quantization & CPU Benchmarks

| Format | File | Size | Notes |
|---|---|---:|---|
| `Q4_K_M` | `JQTrim-0.6B-Q4_K_M.gguf` | `378.33 MiB` | `llama-bench` (12c CPU): `pp350 = 360.05 t/s`, `tg32 = 76.86 t/s`; 50-item parity: `30/30` exact, `20/20` trim valid, `94.91%` comp |
| `Q8_0` | `JQTrim-0.6B-Q8_0.gguf` | `609.83 MiB` | Near-lossless GGUF export |

## Limitations

- Not a general-purpose chat or coding model; always use the exact prompt template with `enable_thinking=False` and `temperature=0`.
- Lower recall on deeply nested GraphQL envelopes (e.g., Linear `data.issues.nodes`: `28%` exec) and multi-level rich-text indirection (e.g., Notion: `19.2%` recall).
- Treat generated `jq` filters as untrusted strings if exposed to arbitrary inputs: execute under resource/timeout limits with pinned `jq 1.7.1`.
