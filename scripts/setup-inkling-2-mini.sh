#!/usr/bin/env bash
# Sets up Inkling 2 Mini for OpenCode on an Apple Silicon Mac using Splash, a
# prebuilt engine with a DFlash2 drafter. Downloads a pinned, checksum-verified
# release, the model, its vision projector and the drafter, links the serve
# script and adds a "splash" provider to OpenCode.
#
# Usage: scripts/setup-inkling-2-mini.sh [step ...]
#   Steps: check runtime download serve opencode verify
#          bench               (optional, not part of "all")
#   No step, or "all", runs: check runtime download serve opencode verify
#
# Steps are idempotent; FORCE=1 redoes finished work. Paths and knobs are env
# vars (see Config). verify and bench use a Splash already on PORT if it runs the
# pinned release and serves this model, and start one otherwise. Fallbacks on
# llama.cpp: setup-inkling-2-mini-llamacpp.sh and setup-inkling-2-mini-from-source.sh.
# Background and measurements: project/2026-11-30-splash-trial.md

set -euo pipefail

# --- Config ------------------------------------------------------------------

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
RUNTIMES_DIR=${RUNTIMES_DIR:-$HOME/models/runtimes}
OPENCODE_CONFIG=${OPENCODE_CONFIG:-$HOME/.config/opencode/opencode.json}
CTX=${CTX:-262144} # must match the serve script's CTX
PORT=${PORT:-8080}
FORCE=${FORCE:-0}

# Pinned release and drafter. Splash ships often; bump deliberately, then re-run
# bench and scripts/check-inkling-2-mini-agreement.py.
VERSION=1.7.4
ASSET=splash-$VERSION-arm64-macos26.tar.gz
ASSET_SHA256=189dd9fc53897cc891bd27ea521f2c19963bbf1fe967bd0eb53268a3a4511b33
DRAFT_REPO=incoai/Inkling-2-Mini-DFlash2
DRAFT_REV=4f9088ea66c21f2b99ed657d1941c306b03e84d2
DRAFT_SHA256=217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee
MIN_MACOS=26.4

RUNTIME_DIR=$RUNTIMES_DIR/splash-$VERSION
RUNTIME_LINK=$RUNTIMES_DIR/splash # what the serve script uses
MODEL=$MODELS_DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf
MMPROJ=$MODELS_DIR/mmproj-F16.gguf
DRAFT=$MODELS_DIR/dflash2
SERVE_SCRIPT=$REPO_ROOT/scripts/serve-inkling-2-mini.sh
URL=http://127.0.0.1:$PORT

# shellcheck source=scripts/common.sh
. "$REPO_ROOT/scripts/common.sh"
# shellcheck source=scripts/splash-common.sh
. "$REPO_ROOT/scripts/splash-common.sh"

# --- Helpers -----------------------------------------------------------------

# Called by ensure_server (splash-common.sh).
start_server() {
  SPLASH_DIR=$RUNTIME_DIR MODELS_DIR=$MODELS_DIR MODEL=$MODEL MMPROJ=$MMPROJ DRAFT=$DRAFT CTX=$CTX PORT=$PORT \
    "$SERVE_SCRIPT" >"$1" 2>&1 &
  SERVER_PID=$!
}

# --- Steps -------------------------------------------------------------------

step_check() { splash_check; }

step_runtime() { splash_runtime; }

step_download() {
  # The model and projector are the ones the llama.cpp route serves.
  MODELS_DIR=$MODELS_DIR FORCE=$FORCE "$REPO_ROOT/scripts/setup-inkling-2-mini-llamacpp.sh" download
  splash_drafter
}

step_serve() {
  log "Linking $MODELS_DIR/serve.sh -> $SERVE_SCRIPT"
  mkdir -p "$MODELS_DIR"
  ln -sfn "$SERVE_SCRIPT" "$MODELS_DIR/serve.sh"
}

step_opencode() {
  log "Adding the splash provider to $OPENCODE_CONFIG"
  python3 -I "$REPO_ROOT/scripts/opencode-add-provider.py" "$OPENCODE_CONFIG" splash \
    "$URL/v1" inkling-2-mini "Inkling 2 Mini (Splash, $((CTX / 1024))k)" "$CTX" --image \
    --provider-name "Splash (local)"
}

step_verify() {
  log "Verifying the server answers a chat and an image request, using the drafter"
  ensure_server verify inkling-2-mini
  check_server "$URL" inkling-2-mini drafted || die "verify failed (see $MODELS_DIR/logs/)"
}

step_bench() {
  log "Benchmarking Splash on port $PORT"
  ensure_server bench inkling-2-mini
  python3 "$REPO_ROOT/scripts/bench-inkling-2-mini-engines.py" --url "$URL" --label "splash-$VERSION"
}

# --- Main --------------------------------------------------------------------

steps=("$@")
if [ ${#steps[@]} -eq 0 ] || [ "${steps[0]}" = all ]; then
  steps=(check runtime download serve opencode verify)
fi
for s in "${steps[@]}"; do
  case $s in
    check | runtime | download | serve | opencode | verify | bench) "step_$s" ;;
    *) die "unknown step: $s (see the header of $0)" ;;
  esac
done
log "Done. Start the server with $MODELS_DIR/serve.sh, then pick splash/inkling-2-mini in OpenCode."
