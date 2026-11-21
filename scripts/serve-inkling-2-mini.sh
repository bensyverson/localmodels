#!/bin/zsh
# Serves Inkling 2 Mini over an OpenAI-compatible API for OpenCode
# (provider "llamacpp" in ~/.config/opencode/opencode.json).
#
# Set up by scripts/setup-inkling-2-mini.sh; the why behind every default is in
# project/2026-11-20-inkling-2-mini-on-apple-silicon.md. In short:
# - Unsloth's llama.cpp build has Metal NVFP4 kernels, so it runs Unsloth's GGUF
#   with the original NVFP4 experts on the GPU, no re-quantizing.
# - UB=256 and q8_0 KV: at 256k context that projects to ~28.4 GB of the ~38.3 GB
#   Metal limit on a 48 GB Mac. CTX=393216 (~34.4 GB) also fits; 512k does not.
# - Sampling follows Unsloth's recommendation (temperature 1.0, no truncation);
#   OpenCode may override temperature per request.
#
# Override with env vars, e.g. CTX=393216 ./serve-inkling-2-mini.sh
# Keep the context limit in the OpenCode config in sync with CTX.

LLAMA_BIN=${LLAMA_BIN:-$HOME/models/runtimes/unsloth-llama.cpp}
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
MODEL=${MODEL:-$MODELS_DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf}
CTX=${CTX:-262144}
KV=${KV:-q8_0}
UB=${UB:-256}
PORT=${PORT:-8080}

exec "$LLAMA_BIN/llama-server" \
  -m "$MODEL" \
  -a inkling-2-mini \
  -c "$CTX" \
  -ctk "$KV" -ctv "$KV" \
  -fa on \
  -np 1 \
  -ub "$UB" \
  -ngl 99 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port "$PORT" \
  "$@"
