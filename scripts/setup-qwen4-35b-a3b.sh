#!/usr/bin/env bash
# Sets up Qwen4 35B-A3B for OpenCode (and optionally pi, see the pi step) on an
# Apple Silicon Mac using Splash, the default route. Downloads a pinned,
# checksum-verified Splash release, Unsloth's GGUF and vision projector at a
# pinned revision, and Inco's DFlash2 drafter, links the serve script and
# adds the model to OpenCode's "splash" provider.
#
# Usage: scripts/setup-qwen4-35b-a3b.sh [step ...]
#   Steps: check runtime download serve opencode verify
#          pi bench            (optional, not part of "all")
#   No step, or "all", runs: check runtime download serve opencode verify
#
# Steps are idempotent; FORCE=1 redoes finished work. Every download is checked
# against a pinned sha256. Paths and knobs are env
# vars (see Config). verify and bench use a Splash already on PORT if it runs
# the pinned release and serves this model, and start one otherwise.
# The download is ~37 GB. Its Splash release sits in its own folder, so it does
# not move the Inkling 2 Mini route (setup-inkling-2-mini.sh), which keeps its own.
# Background and measurements: project/2026-12-04-qwen4-splash-trial.md,
# project/2026-12-10-splash-1.8.0-upgrade.md and
# project/2026-12-16-splash-1.8.2-upgrade.md

set -euo pipefail

# --- Config ------------------------------------------------------------------

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/models/Qwen4-35B-A3B}
RUNTIMES_DIR=${RUNTIMES_DIR:-$HOME/models/runtimes}
OPENCODE_CONFIG=${OPENCODE_CONFIG:-$HOME/.config/opencode/opencode.json}
PI_CONFIG=${PI_CONFIG:-$HOME/.pi/agent/models.json}
CTX=${CTX:-262144} # must match the serve script's CTX
OUTPUT=${OUTPUT:-65536} # max reply tokens written to the OpenCode and pi entries
PORT=${PORT:-8080}
FORCE=${FORCE:-0}

# Pinned release, model and drafter. Bump deliberately, then re-run bench and
# scripts/opencode-task-trial.py. The serve script names the same release, and
# the check step fails if the two disagree.
VERSION=1.8.2
ASSET=splash-$VERSION-arm64-macos26.tar.gz
ASSET_SHA256=8c4c9fa83cec4aebeaea3a4e2a2d393b8c47b720511ccd51a563008aac50ecbd
MIN_MACOS=26.4
MODEL_REPO=unsloth/Qwen4-35B-A3B-GGUF
MODEL_REV=85a51187d937d87d799be9a10fa30732ee31432c
QUANT=UD-Q4_K_M
# Each file and its sha256 (Hugging Face's LFS oid at MODEL_REV).
MODEL_FILES=("$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf" "$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf" mmproj-BF16.gguf)
MODEL_SHA256S=(e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76
  419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
  db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e)
DRAFT_REPO=incoai/Qwen4-35B-A3B-DFlash2
DRAFT_REV=c5a9152602aa9af9165e518f1df3aa09688217fe
DRAFT_SHA256=9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1

RUNTIME_DIR=$RUNTIMES_DIR/splash-$VERSION
RUNTIME_LINK="" # the serve script names RUNTIME_DIR itself
MODEL=$MODELS_DIR/$QUANT
MMPROJ=$MODELS_DIR/mmproj-BF16.gguf
DRAFT=$MODELS_DIR/dflash2-incoai
SERVED=qwen4-35b-a3b
SERVE_SCRIPT=$REPO_ROOT/scripts/serve-qwen4-35b-a3b.sh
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

# Checks model file $1 against sha256 $2, deleting it on a mismatch. Hashing 37 GB
# takes about a minute, so a match is recorded in $STAMP with the file's size and
# modification time, and a later run trusts an unchanged file (FORCE=1 rehashes).
STAMP=$MODELS_DIR/.verified
check_model_file() {
  local f=$1 want=$2 path=$MODELS_DIR/$1 id got
  id="$f $want $(stat -f '%z %m' "$path")"
  if [ "$FORCE" != 1 ] && grep -qxF "$id" "$STAMP" 2>/dev/null; then return; fi
  echo "checking $f"
  got=$(sha256 "$path")
  if [ "$got" != "$want" ]; then
    rm -f "$path" # so a rerun downloads it again
    die "checksum mismatch for $f: got $got"
  fi
  { grep -vF "$f " "$STAMP" 2>/dev/null || true; echo "$id"; } >"$STAMP.tmp"
  mv "$STAMP.tmp" "$STAMP"
}

# --- Steps -------------------------------------------------------------------

step_check() {
  splash_check
  # The serve script names the release and drafter itself, so the two must agree.
  grep -qF "runtimes/splash-$VERSION}" "$SERVE_SCRIPT" ||
    die "$SERVE_SCRIPT does not default to Splash $VERSION; bump both together"
  grep -qF "\$MODELS_DIR/${DRAFT##*/}}" "$SERVE_SCRIPT" ||
    die "$SERVE_SCRIPT does not default to the drafter in ${DRAFT##*/}; change both together"
}

step_runtime() { splash_runtime; }

step_download() {
  log "Downloading $MODEL_REPO $QUANT and its projector at ${MODEL_REV:0:8}"
  local f missing=()
  for f in "${MODEL_FILES[@]}"; do
    if [ "$FORCE" = 1 ] || [ ! -s "$MODELS_DIR/$f" ]; then missing+=("$f"); fi
  done
  if [ ${#missing[@]} -eq 0 ]; then
    echo "have ${MODEL_FILES[*]}"
  else
    mkdir -p "$MODELS_DIR"
    # hf writes into .cache/ and renames on completion, so a partial download never
    # looks finished, and a rerun resumes it. A pinned revision fixes the content.
    uvx --from 'huggingface_hub[hf_xet]' hf download "$MODEL_REPO" "${missing[@]}" \
      --revision "$MODEL_REV" --local-dir "$MODELS_DIR"
    rm -rf "$MODELS_DIR/.cache"
  fi
  local i
  for i in "${!MODEL_FILES[@]}"; do check_model_file "${MODEL_FILES[$i]}" "${MODEL_SHA256S[$i]}"; done
  splash_drafter
}

step_serve() {
  log "Linking $MODELS_DIR/serve.sh -> $SERVE_SCRIPT"
  mkdir -p "$MODELS_DIR"
  ln -sfn "$SERVE_SCRIPT" "$MODELS_DIR/serve.sh"
}

step_opencode() {
  log "Adding $SERVED to the splash provider in $OPENCODE_CONFIG"
  python3 -I "$REPO_ROOT/scripts/opencode-add-provider.py" "$OPENCODE_CONFIG" splash \
    "$URL/v1" "$SERVED" "Qwen4 35B-A3B (Splash, $((CTX / 1024))k)" "$CTX" "$OUTPUT" --image \
    --provider-name "Splash (local)"
}

# pi reads its endpoints from models.json. The thinking settings were verified
# against the live server: it takes enable_thinking plus reasoning_effort (pi's
# "qwen" format) and rejects reasoning_effort "off"; xhigh is opt-in for pi.
step_pi() {
  log "Adding $SERVED to the splash provider in $PI_CONFIG"
  python3 -I "$REPO_ROOT/scripts/pi-add-provider.py" "$PI_CONFIG" splash \
    "$URL/v1" "$SERVED" "Qwen4 35B-A3B (Splash, $((CTX / 1024))k)" "$CTX" "$OUTPUT" \
    --image --reasoning --provider-name "Splash (local)" \
    --thinking-format qwen --thinking-levels '{"xhigh": "xhigh"}'
}

step_verify() {
  log "Verifying the server answers a chat and an image request, using the drafter"
  ensure_server verify "$SERVED"
  check_server "$URL" "$SERVED" drafted || die "verify failed (see $MODELS_DIR/logs/)"
}

step_bench() {
  log "Benchmarking Splash on port $PORT"
  ensure_server bench "$SERVED"
  python3 "$REPO_ROOT/scripts/bench-inkling-2-mini-engines.py" --url "$URL" --model "$SERVED" --label "qwen4-splash-$VERSION"
}

# --- Main --------------------------------------------------------------------

steps=("$@")
if [ ${#steps[@]} -eq 0 ] || [ "${steps[0]}" = all ]; then
  steps=(check runtime download serve opencode verify)
fi
for s in "${steps[@]}"; do
  case $s in
    check | runtime | download | serve | opencode | pi | verify | bench) "step_$s" ;;
    *) die "unknown step: $s (see the header of $0)" ;;
  esac
done
log "Done. Start the server with $MODELS_DIR/serve.sh, then pick splash/$SERVED in OpenCode."
