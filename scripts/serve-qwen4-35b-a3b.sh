#!/bin/zsh
# Serves Qwen4 35B-A3B with Splash over an OpenAI-compatible API for OpenCode
# and pi (provider "splash", model qwen4-35b-a3b, in ~/.config/opencode/opencode.json
# and ~/.pi/agent/models.json).
#
# Set up by scripts/setup-qwen4-35b-a3b.sh; measurements are in
# project/2026-12-04-qwen4-splash-trial.md (1.7.6),
# project/2026-12-10-splash-1.8.0-upgrade.md (1.8.0) and
# project/2026-12-16-splash-1.8.2-upgrade.md (1.8.2). In short:
# - Splash 1.8.2 drafts tokens with Inco's DFlash2 draft, on Unsloth's
#   UD-Q4_K_M GGUF (a folder of two parts) and its BF16 vision projector.
# - The GGUF's second part is the 11.5 GB n-gram table, which Splash streams from
#   the SSD through a small RAM cache (--ple-memory auto); the routed experts
#   (19.2 GB) stay in memory.
# - CTX=262144 and MAX_MEMORY=28G, as for Inkling 2 Mini. Under that cap Splash
#   serves one request at a time at full context, and keeps the KV of a prompt
#   past ~254k tokens on its SSD cache.
# - IDLE_RELEASE=off keeps the weights loaded; Splash's own default frees them
#   after 10 idle minutes.
# - Thinking is on by default (reasoning effort high). Sampling defaults are
#   Qwen's thinking-mode values (temperature 1.0, top-p 0.95, top-k 20);
#   requests may override them (non-thinking wants different values).
# - LOOP_ADAPTER=<folder> runs Looped Qwen4's T=2/T=3 adapter over the target;
#   default none. Each extra pass keeps its own KV and state, so long contexts
#   spill more to SSD.
# - Greedy and seeded replies can differ from run to run (--verify-rows auto).
# - Port 8080, like the Inkling 2 Mini servers: only one of them runs at a time.
#
# Override with env vars, e.g. CTX=131072 ./serve.sh; MMPROJ= (empty) serves
# text only. Extra arguments go to `splash serve`. Keep the context limit in the
# OpenCode and pi configs in sync with CTX.

SPLASH_DIR=${SPLASH_DIR:-$HOME/models/runtimes/splash-1.8.2}
MODELS_DIR=${MODELS_DIR:-$HOME/models/Qwen4-35B-A3B}
MODEL=${MODEL:-$MODELS_DIR/UD-Q4_K_M}
MMPROJ=${MMPROJ-$MODELS_DIR/mmproj-BF16.gguf}
DRAFT=${DRAFT:-$MODELS_DIR/dflash2-incoai}
LOOP_ADAPTER=${LOOP_ADAPTER:-}
CTX=${CTX:-262144}
MAX_MEMORY=${MAX_MEMORY:-28G}
IDLE_RELEASE=${IDLE_RELEASE:-off}
PORT=${PORT:-8080}

vision=(--language-only)
[ -z "$MMPROJ" ] || vision=(--mmproj "$MMPROJ")
loop=()
[ -z "$LOOP_ADAPTER" ] || loop=(--loop-adapter "$LOOP_ADAPTER")

# Everything is already on disk, so nothing is fetched from the Hub.
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec "$SPLASH_DIR/python/bin/python3" "$SPLASH_DIR/install/launcher.py" serve \
  --model local/qwen4-35b-a3b \
  --served-model-name qwen4-35b-a3b \
  --model-dir "$MODEL" \
  "${vision[@]}" \
  --draft-model "$DRAFT" \
  "${loop[@]}" \
  --max-context "$CTX" \
  --max-memory "$MAX_MEMORY" \
  --idle-release "$IDLE_RELEASE" \
  --host 127.0.0.1 --port "$PORT" \
  "$@"
