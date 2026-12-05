# Shared by the setup scripts that serve a model with Splash; source it after
# common.sh, don't run it.
#
# The sourcing script sets, before calling these:
#   VERSION ASSET ASSET_SHA256   the pinned Splash release
#   RUNTIMES_DIR RUNTIME_DIR     where releases go, and this one's folder
#   RUNTIME_LINK                 a link to point at RUNTIME_DIR, or empty for none
#   DRAFT DRAFT_REPO DRAFT_REV DRAFT_SHA256   the DFlash2 drafter
#   MIN_MACOS                    the oldest macOS the release runs on
#   MODELS_DIR URL PORT FORCE
# and defines start_server LOGFILE, which starts its serve script in the
# background with RUNTIME_DIR as the engine and sets SERVER_PID.
# shellcheck shell=bash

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
# $1 names the log file, $2 the model the running server must serve.
ensure_server() {
  local logf="$MODELS_DIR/logs/splash-$1.log"
  case $(server_engine "$URL") in
    splash)
      require_pinned_server
      local models
      models=$(curl -sf "$URL/v1/models") || die "the Splash on port $PORT did not list its models"
      [[ $models == *"\"$2\""* ]] || die "the Splash on port $PORT does not serve $2; stop it first"
      echo "using the Splash already on port $PORT"
      return
      ;;
    llama) die "a llama-server is on port $PORT; stop it first, or set PORT" ;;
  esac
  require_no_server
  mkdir -p "$MODELS_DIR/logs"
  start_server "$logf"
  for _ in $(seq 1 300); do
    curl -sf "$URL/ready" >/dev/null && return
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  die "Splash did not become ready (see $logf)"
}

# Checks the machine and tools a Splash setup needs. Needs MIN_MACOS.
splash_check() {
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

# Installs the pinned release into RUNTIME_DIR, checked against its sha256, and
# points RUNTIME_LINK at it when set.
splash_runtime() {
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
  [ -z "$RUNTIME_LINK" ] || ln -sfn "$RUNTIME_DIR" "$RUNTIME_LINK"
  cat "$RUNTIME_DIR/release.json"
}

# Downloads the drafter at its pinned revision into DRAFT, checked against its
# sha256. A drafter already on disk is kept if its weights match.
splash_drafter() {
  log "Downloading the drafter $DRAFT_REPO at ${DRAFT_REV:0:8}"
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
