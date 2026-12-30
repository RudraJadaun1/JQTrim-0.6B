#!/usr/bin/env bash
set -euo pipefail
# Export locked Hugging Face model checkpoint to F16, Q8_0, and Q4_K_M GGUF via llama.cpp.
MODEL_DIR="${1:-/content/jqtrim/outputs/best}"
OUT_DIR="${2:-/content/jqtrim/outputs/gguf}"
NAME="${3:-JQTrim-0.6B}"
mkdir -p "$OUT_DIR"

LLAMA_DIR="/content/llama.cpp"
if [ ! -d "$LLAMA_DIR" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

if [ ! -x "$LLAMA_DIR/build/bin/llama-quantize" ]; then
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release > /content/jqtrim/logs/llama_cmake.log 2>&1
  cmake --build "$LLAMA_DIR/build" --target llama-quantize llama-bench llama-completion -j "$(nproc)" >> /content/jqtrim/logs/llama_cmake.log 2>&1
fi

pip install -q sentencepiece protobuf gguf

python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$MODEL_DIR" \
  --outfile "$OUT_DIR/${NAME}-F16.gguf" \
  --outtype f16 > /content/jqtrim/logs/gguf_convert.log 2>&1

"$LLAMA_DIR/build/bin/llama-quantize" "$OUT_DIR/${NAME}-F16.gguf" "$OUT_DIR/${NAME}-Q8_0.gguf" Q8_0 >> /content/jqtrim/logs/gguf_convert.log 2>&1
"$LLAMA_DIR/build/bin/llama-quantize" "$OUT_DIR/${NAME}-F16.gguf" "$OUT_DIR/${NAME}-Q4_K_M.gguf" Q4_K_M >> /content/jqtrim/logs/gguf_convert.log 2>&1

ls -lh "$OUT_DIR"/*.gguf
echo "=== LLAMA-BENCH Q4_K_M (CPU) ==="
"$LLAMA_DIR/build/bin/llama-bench" -m "$OUT_DIR/${NAME}-Q4_K_M.gguf" -p 350 -n 32 -r 3 -t "$(nproc)" 2>&1 || true
