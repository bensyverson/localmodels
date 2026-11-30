#!/bin/zsh
# Serves Inkling 2 Mini over an OpenAI-compatible API for OpenCode
# (provider "llamacpp" in ~/.config/opencode/opencode.json).
#
# Fallback route, built by scripts/setup-inkling-2-mini-from-source.sh; the why behind every default is in
# project/2026-11-20-inkling-2-mini-on-apple-silicon.md. In short:
# - The model is Unsloth's GGUF with its NVFP4 experts re-quantized to Q4_K using
#   an importance matrix, because Metal has no NVFP4 kernels.
# - UB=256 because the attention compute buffer scales with ctx x ubatch; at 256k
#   context and ubatch 512 the server exceeds Metal's ~38 GB limit on a 48 GB Mac.
# - q8_0 KV cache halves the cache (8.4 -> 4.5 GB at 256k).
#
# Override with env vars, e.g. CTX=131072 KV=f16 ./serve-inkling-2-mini-from-source.sh
# Keep the context limit in the OpenCode config in sync with CTX.

LLAMA_DIR=${LLAMA_DIR:-$HOME/git/llama.cpp-pr32695}
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
MODEL=${MODEL:-$MODELS_DIR/Inkling-2-Mini-experts-Q4_K-imat.gguf}
CTX=${CTX:-262144}
KV=${KV:-q8_0}
UB=${UB:-256}
PORT=${PORT:-8080}

exec "$LLAMA_DIR/build/bin/llama-server" \
  -m "$MODEL" \
  -a inkling-2-mini \
  -c "$CTX" \
  -ctk "$KV" -ctv "$KV" \
  -fa on \
  -np 1 \
  -ub "$UB" \
  -ngl 99 \
  --host 127.0.0.1 --port "$PORT" \
  "$@"
