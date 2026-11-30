#!/bin/zsh
# Serves Inkling 2 Mini with Splash over an OpenAI-compatible API for OpenCode
# (provider "splash" in ~/.config/opencode/opencode.json).
#
# Set up by scripts/setup-inkling-2-mini.sh; measurements are in
# project/2026-11-30-splash-trial.md. In short:
# - Splash drafts tokens with DFlash2, on Unsloth's GGUF and vision projector,
#   the same files the llama.cpp fallback serves.
# - CTX=262144, and MAX_MEMORY=28G caps Metal allocations so other work has room
#   (Splash would otherwise take nearly the whole GPU limit).
# - IDLE_RELEASE=off keeps the weights loaded; Splash's own default frees them
#   after 10 idle minutes. Set IDLE_RELEASE=10m to get the memory back.
# - KV cache is Splash's default int8. Sampling defaults are the model's
#   (temperature 1.0, no truncation); requests may override them.
# - Greedy and seeded replies can differ from run to run (--verify-rows auto).
# - Splash keeps a temporary SSD cache (up to 32 GiB, --max-cache-disk) and
#   some state in ~/Library/Application Support/Splash.
# - Port 8080, like the llama.cpp fallback: only one of them runs at a time.
#
# Override with env vars, e.g. CTX=131072 ./serve-inkling-2-mini.sh; MMPROJ=
# (empty) serves text only. Extra arguments go to `splash serve`.
# Keep the context limit in the OpenCode config in sync with CTX.

SPLASH_DIR=${SPLASH_DIR:-$HOME/models/runtimes/splash}
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
MODEL=${MODEL:-$MODELS_DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf}
MMPROJ=${MMPROJ-$MODELS_DIR/mmproj-F16.gguf}
DRAFT=${DRAFT:-$MODELS_DIR/dflash2}
CTX=${CTX:-262144}
MAX_MEMORY=${MAX_MEMORY:-28G}
IDLE_RELEASE=${IDLE_RELEASE:-off}
PORT=${PORT:-8080}

vision=(--language-only)
[ -z "$MMPROJ" ] || vision=(--mmproj "$MMPROJ")

# Everything is already on disk, so nothing is fetched from the Hub.
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec "$SPLASH_DIR/python/bin/python3" "$SPLASH_DIR/install/launcher.py" serve \
  --model local/inkling-2-mini \
  --served-model-name inkling-2-mini \
  --model-dir "$MODEL" \
  "${vision[@]}" \
  --draft-model "$DRAFT" \
  --max-context "$CTX" \
  --max-memory "$MAX_MEMORY" \
  --idle-release "$IDLE_RELEASE" \
  --host 127.0.0.1 --port "$PORT" \
  "$@"
