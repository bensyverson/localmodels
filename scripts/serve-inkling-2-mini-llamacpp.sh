#!/bin/zsh
# Fallback to serve-inkling-2-mini.sh (Splash), on the same port.
# Serves Inkling 2 Mini over an OpenAI-compatible API for OpenCode
# (provider "llamacpp" in ~/.config/opencode/opencode.json).
#
# Set up by scripts/setup-inkling-2-mini-llamacpp.sh; the why behind every default is in
# project/2026-11-20-inkling-2-mini-on-apple-silicon.md. In short:
# - Unsloth's llama.cpp build has Metal NVFP4 kernels, so it runs Unsloth's GGUF
#   with the original NVFP4 experts on the GPU, no re-quantizing.
# - UB=256 and q8_0 KV: at 256k context that projects to ~25.7 GB of the ~38.3 GB
#   Metal limit on a 48 GB Mac (with the projector). CTX=393216 (~30.3 GB) also
#   fits; 512k is unmeasured on this build.
# - Sampling follows Unsloth's recommendation (temperature 1.0, no truncation);
#   OpenCode may override temperature per request.
# - --metrics serves Prometheus counters at /metrics (counts and rates, no
#   prompt content); the server only listens on 127.0.0.1. /slots shows the
#   request in flight.
# - --mmproj loads the vision projector (mmproj-F16.gguf, 0.64 GB), so OpenCode
#   can send images. Without it llama-server rejects them with "image input is
#   not supported". MMPROJ= (empty) serves text only.
#
# - DRAFT=<dspark gguf> adds speculative decoding (DRAFT_N sets the depth). It
#   gained ~7% on average for +2.7 GB, within noise, so it is off by default;
#   scripts/bench-inkling-2-mini-spec.sh compares.
#
# Override with env vars, e.g. CTX=393216 ./serve-inkling-2-mini-llamacpp.sh
# Keep the context limit in the OpenCode config in sync with CTX.

LLAMA_BIN=${LLAMA_BIN:-$HOME/models/runtimes/unsloth-llama.cpp}
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
MODEL=${MODEL:-$MODELS_DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf}
CTX=${CTX:-262144}
KV=${KV:-q8_0}
UB=${UB:-256}
PORT=${PORT:-8080}
MMPROJ=${MMPROJ-$MODELS_DIR/mmproj-F16.gguf}
DRAFT=${DRAFT-} # speculative drafter, e.g. $MODELS_DIR/dspark-Inkling-2-Mini-Q8_0.gguf
DRAFT_N=${DRAFT_N:-2}

vision=()
[ -z "$MMPROJ" ] || vision=(--mmproj "$MMPROJ")
draft=()
[ -z "$DRAFT" ] || draft=(--model-draft "$DRAFT" --spec-type draft-dspark
  --spec-draft-n-max "$DRAFT_N" --n-gpu-layers-draft 99)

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
  --metrics \
  "${vision[@]}" \
  "${draft[@]}" \
  --host 127.0.0.1 --port "$PORT" \
  "$@"
