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
# vars (see Config). verify and bench use a Splash already on PORT, and start
# one otherwise; they refuse a Splash of another version. Fallbacks on llama.cpp: setup-inkling-2-mini-llamacpp.sh and
# setup-inkling-2-mini-from-source.sh.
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

# shellcheck source=scripts/inkling-common.sh
. "$REPO_ROOT/scripts/inkling-common.sh"

# --- Helpers -----------------------------------------------------------------

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

SERVER_PID=""
stop_own_server() {
  [ -z "$SERVER_PID" ] || stop_server "$SERVER_PID"
  SERVER_PID=""
}
trap stop_own_server EXIT

# Fails unless the server listening on PORT runs the pinned release, so a result
# is never credited to a version that was not tested.
require_pinned_server() {
  local pid engine
  engine=$(cd "$RUNTIME_DIR" 2>/dev/null && pwd -P)/engine/splash
  for pid in $(lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN); do
    ps -o command= -p "$pid" | grep -qF -- "--binary $engine " && return
  done
  die "the Splash on port $PORT is not $VERSION from $RUNTIME_DIR; stop it first"
}

# Uses the Splash on PORT, or starts one that is stopped when the script exits.
ensure_server() {
  local logf="$MODELS_DIR/logs/splash-$1.log"
  case $(server_engine "$URL") in
    splash)
      require_pinned_server
      echo "using the Splash already on port $PORT"
      return
      ;;
    llama) die "a llama-server is on port $PORT; stop it first, or set PORT" ;;
  esac
  require_no_server
  mkdir -p "$MODELS_DIR/logs"
  SPLASH_DIR=$RUNTIME_LINK MODELS_DIR=$MODELS_DIR MODEL=$MODEL MMPROJ=$MMPROJ DRAFT=$DRAFT CTX=$CTX PORT=$PORT \
    "$SERVE_SCRIPT" >"$logf" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 300); do
    curl -sf "$URL/ready" >/dev/null && return
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  die "Splash did not become ready (see $logf)"
}

# --- Steps -------------------------------------------------------------------

step_check() {
  log "Checking prerequisites"
  [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || die "this targets Apple Silicon macOS"
  need curl "ships with macOS"
  need shasum "ships with macOS"
  need uvx "brew install uv"
  need python3 "brew install python"
  command -v opencode >/dev/null || echo "note: opencode not found (brew install opencode); the config is written anyway"
  local os chip
  os=$(sw_vers -productVersion)
  [ "$(printf '%s\n%s\n' "$MIN_MACOS" "$os" | sort -V | head -1)" = "$MIN_MACOS" ] ||
    die "Splash needs macOS $MIN_MACOS or newer (this is $os)"
  chip=$(sysctl -n machdep.cpu.brand_string)
  case $chip in
    "Apple M1"* | "Apple M2"*) die "Splash needs an M3 or newer (this is an $chip)" ;;
  esac
  local mem_gb=$(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024))
  echo "$chip, macOS $os, ${mem_gb} GB"
  [ "$mem_gb" -ge 48 ] || echo "warning: defaults were sized on a 48 GB Mac; lower CTX and MAX_MEMORY on smaller machines"
}

step_runtime() {
  log "Installing Splash $VERSION into $RUNTIME_DIR"
  if [ "$FORCE" != 1 ] && [ -x "$RUNTIME_DIR/engine/splash" ] &&
    [ "$(cat "$RUNTIME_DIR/.sha256" 2>/dev/null)" = "$ASSET_SHA256" ]; then
    echo "have $RUNTIME_DIR"
  else
    [ ! -d "$RUNTIME_DIR" ] || require_no_server # never replace a runtime in use
    mkdir -p "$RUNTIMES_DIR"
    local tmp got
    tmp=$(mktemp -d "$RUNTIMES_DIR/.download.XXXXXX")
    curl -fsSL -o "$tmp/$ASSET" "https://github.com/incoai/splash/releases/download/$VERSION/$ASSET"
    got=$(sha256 "$tmp/$ASSET")
    if [ "$got" != "$ASSET_SHA256" ]; then
      rm -rf "$tmp"
      die "checksum mismatch for $ASSET: got $got"
    fi
    mkdir "$tmp/x"
    tar -xzf "$tmp/$ASSET" -C "$tmp/x"
    # The archive holds one folder with engine/, python/, install/ and server/.
    local engine inner
    engine=$(find "$tmp/x" -maxdepth 3 -type f -path '*/engine/splash' | head -1)
    [ -n "$engine" ] || { rm -rf "$tmp"; die "no engine/splash in $ASSET"; }
    inner=$(dirname "$(dirname "$engine")")
    echo "$ASSET_SHA256" >"$inner/.sha256"
    rm -rf "$RUNTIME_DIR"
    mv "$inner" "$RUNTIME_DIR"
    rm -rf "$tmp"
  fi
  ln -sfn "$RUNTIME_DIR" "$RUNTIME_LINK"
  cat "$RUNTIME_LINK/release.json"
}

step_download() {
  # The model and projector are the ones the llama.cpp route serves.
  MODELS_DIR=$MODELS_DIR FORCE=$FORCE "$REPO_ROOT/scripts/setup-inkling-2-mini-llamacpp.sh" download
  log "Downloading the drafter $DRAFT_REPO at ${DRAFT_REV:0:8}"
  # A drafter already on disk is kept if its weights have the pinned checksum.
  if [ "$FORCE" != 1 ] && [ -s "$DRAFT/config.json" ] && [ -s "$DRAFT/model.safetensors" ] &&
    [ "$(sha256 "$DRAFT/model.safetensors")" = "$DRAFT_SHA256" ]; then
    echo "have $DRAFT"
    return
  fi
  uvx --from 'huggingface_hub[hf_xet]' hf download "$DRAFT_REPO" config.json model.safetensors README.md \
    --revision "$DRAFT_REV" --local-dir "$DRAFT"
  local got
  got=$(sha256 "$DRAFT/model.safetensors")
  if [ "$got" != "$DRAFT_SHA256" ]; then
    rm -f "$DRAFT/model.safetensors" # or the serve script would load it
    die "checksum mismatch for the drafter: got $got"
  fi
  rm -rf "$DRAFT/.cache"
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
  ensure_server verify
  check_server "$URL" drafted || die "verify failed (see $MODELS_DIR/logs/)"
}

step_bench() {
  log "Benchmarking Splash on port $PORT"
  ensure_server bench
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
