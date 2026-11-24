#!/usr/bin/env bash
# Sets up Inkling 2 Mini for OpenCode on an Apple Silicon Mac using Unsloth's
# prebuilt llama.cpp, which runs Unsloth's GGUF (original NVFP4 experts) on the
# GPU. Downloads a pinned, checksum-verified runtime, the model and its vision
# projector (for image input), links the serve script and adds a local provider
# to OpenCode.
#
# Usage: scripts/setup-inkling-2-mini.sh [step ...]
#   Steps: check runtime download serve opencode verify
#          evaluate bench      (optional, not part of "all")
#   No step, or "all", runs: check runtime download serve opencode verify
#
# Steps are idempotent; FORCE=1 redoes finished work. Paths and knobs are env
# vars (see Config). To build everything from source instead, without
# third-party binaries: scripts/setup-inkling-2-mini-from-source.sh.
# Background and measurements: project/2026-11-20-inkling-2-mini-on-apple-silicon.md

set -euo pipefail

# --- Config ------------------------------------------------------------------

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
RUNTIMES_DIR=${RUNTIMES_DIR:-$HOME/models/runtimes}
OPENCODE_CONFIG=${OPENCODE_CONFIG:-$HOME/.config/opencode/opencode.json}
CTX=${CTX:-262144} # must match the serve script's CTX
PORT=${PORT:-8080}
FORCE=${FORCE:-0}
BENCH_DEPTHS=${BENCH_DEPTHS:-0,16384}
EVAL_REF=${EVAL_REF:-} # GGUF whose CPU run is the reference; default: the model itself
EVAL_EXTRA=${EVAL_EXTRA:-} # more GGUFs to score against the reference, space separated

# Pinned runtime: Unsloth's release with the Metal NVFP4 kernels (unslothai#330)
# and chunked Inkling attention (unslothai#385, #386); b12649 prompts 28-58%
# faster than the first such release, b12588. The fork ships several releases a
# day; bump the pin deliberately and re-run bench.
RUNTIME_REPO=unslothai/llama.cpp
RUNTIME_TAG=b12649-mix-c7059d6
RUNTIME_ASSET=llama-$RUNTIME_TAG-bin-macos-arm64.tar.gz
RUNTIME_SHA256=4e2629c4bf538eb22a75a7e6a7f07cbab606d19f44f8846428df5ce9088267f9
HF_REPO=unsloth/Inkling-2-Mini-GGUF
HF_FILE=Inkling-2-Mini-UD-Q4_K_XL.gguf # root layout, which needs Unsloth's runtime
HF_MMPROJ=mmproj-F16.gguf               # vision projector, for image input
CORPUS_REF=29b52d398b294509746ec0a3f28948a3107c0213 # llama.cpp commit the eval text comes from

RUNTIME_DIR=$RUNTIMES_DIR/unsloth-llama.cpp-$RUNTIME_TAG
RUNTIME_LINK=$RUNTIMES_DIR/unsloth-llama.cpp # what the serve script uses
MODEL=$MODELS_DIR/$HF_FILE
MMPROJ=$MODELS_DIR/$HF_MMPROJ
SERVE_SCRIPT=$REPO_ROOT/scripts/serve-inkling-2-mini.sh

# --- Helpers -----------------------------------------------------------------

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing $1 ($2)"; }

# Waits for exit, not just the signal, so the next GPU-heavy step sees it gone.
stop_server() {
  kill "$1" 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}

require_no_server() {
  if pgrep -f 'llama-server' >/dev/null; then
    die "a llama-server is running; stop it first (pkill -f llama-server)"
  fi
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
  local mem_gb=$(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024))
  echo "memory: ${mem_gb} GB"
  [ "$mem_gb" -ge 48 ] || echo "warning: defaults were sized on a 48 GB Mac; lower CTX (e.g. CTX=131072) on smaller machines"
}

step_runtime() {
  log "Installing Unsloth llama.cpp $RUNTIME_TAG into $RUNTIME_DIR"
  if [ "$FORCE" != 1 ] && [ -x "$RUNTIME_DIR/llama-server" ] &&
    [ "$(cat "$RUNTIME_DIR/.sha256" 2>/dev/null)" = "$RUNTIME_SHA256" ]; then
    echo "have $RUNTIME_DIR"
  else
    mkdir -p "$RUNTIMES_DIR"
    local tmp
    tmp=$(mktemp -d "$RUNTIMES_DIR/.download.XXXXXX")
    curl -fsSL -o "$tmp/$RUNTIME_ASSET" \
      "https://github.com/$RUNTIME_REPO/releases/download/$RUNTIME_TAG/$RUNTIME_ASSET"
    local got
    got=$(shasum -a 256 "$tmp/$RUNTIME_ASSET" | awk '{print $1}')
    if [ "$got" != "$RUNTIME_SHA256" ]; then
      rm -rf "$tmp"
      die "checksum mismatch for $RUNTIME_ASSET: got $got"
    fi
    mkdir "$tmp/x"
    tar -xzf "$tmp/$RUNTIME_ASSET" -C "$tmp/x"
    # The archive holds one llama-<build>/ folder with the binaries and dylibs.
    local inner
    inner=$(find "$tmp/x" -name llama-server -type f -maxdepth 2 | head -1)
    [ -n "$inner" ] || { rm -rf "$tmp"; die "no llama-server in $RUNTIME_ASSET"; }
    echo "$RUNTIME_SHA256" >"$(dirname "$inner")/.sha256"
    rm -rf "$RUNTIME_DIR"
    mv "$(dirname "$inner")" "$RUNTIME_DIR"
    rm -rf "$tmp"
  fi
  ln -sfn "$RUNTIME_DIR" "$RUNTIME_LINK"
  "$RUNTIME_LINK/llama-server" --version 2>&1 | grep -E '^version|built with'
}

step_download() {
  local f
  for f in "$HF_FILE" "$HF_MMPROJ"; do
    log "Downloading $HF_REPO/$f"
    if [ "$FORCE" != 1 ] && [ -s "$MODELS_DIR/$f" ]; then echo "have $MODELS_DIR/$f"; continue; fi
    mkdir -p "$MODELS_DIR"
    # hf writes into .cache/ and renames on completion, so a partial download never
    # looks finished, and a rerun resumes it.
    uvx --from 'huggingface_hub[hf_xet]' hf download "$HF_REPO" "$f" --local-dir "$MODELS_DIR"
  done
  rm -rf "$MODELS_DIR/.cache"
}

step_serve() {
  log "Linking $MODELS_DIR/serve.sh -> $SERVE_SCRIPT"
  mkdir -p "$MODELS_DIR"
  ln -sfn "$SERVE_SCRIPT" "$MODELS_DIR/serve.sh"
}

step_opencode() {
  log "Adding the llamacpp provider to $OPENCODE_CONFIG"
  python3 -I "$REPO_ROOT/scripts/opencode-add-provider.py" "$OPENCODE_CONFIG" llamacpp \
    "http://127.0.0.1:$PORT/v1" inkling-2-mini "Inkling 2 Mini (Unsloth runtime, $((CTX / 1024))k)" "$CTX" --image
}

step_verify() {
  log "Verifying the server answers a chat request"
  local url="http://127.0.0.1:$PORT" pid="" logf="$MODELS_DIR/logs/verify-server.log"
  mkdir -p "$MODELS_DIR/logs"
  if curl -sf "$url/health" >/dev/null; then
    echo "using the server already on port $PORT"
  else
    LLAMA_BIN=$RUNTIME_LINK MODELS_DIR=$MODELS_DIR MODEL=$MODEL MMPROJ=$MMPROJ CTX=$CTX PORT=$PORT \
      "$SERVE_SCRIPT" >"$logf" 2>&1 &
    pid=$!
    for _ in $(seq 1 180); do
      grep -q -E 'listening on|exiting due' "$logf" 2>/dev/null && break
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    # Metal OOM during warmup is logged, yet the server still starts listening.
    if grep -q 'Insufficient Memory' "$logf"; then
      stop_server "$pid"
      die "Metal ran out of memory at CTX=$CTX; free memory or lower CTX (see $logf)"
    fi
    grep -q 'listening on' "$logf" || die "server did not start (see $logf)"
  fi
  local reply image_reply
  reply=$(curl -s "$url/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a Python one-liner that reverses a string s."}],"max_tokens":1500}')
  image_reply=$(image_request | curl -s "$url/v1/chat/completions" \
    -H 'Content-Type: application/json' --data-binary @-)
  [ -z "$pid" ] || stop_server "$pid"
  printf '%s' "$reply" | check_reply
  echo "image check:"
  printf '%s' "$image_reply" | check_reply red ||
    die "image input failed; is the server running with --mmproj $MMPROJ?"
}

# Prints a chat request that asks for the color of a solid red 64x64 PNG.
image_request() {
  python3 -I -c '
import base64, json, struct, zlib
w = h = 64
def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
rows = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
url = "data:image/png;base64," + base64.b64encode(png).decode()
print(json.dumps({"model": "inkling-2-mini", "max_tokens": 1500, "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What color is this image? Answer in one word."},
    {"type": "image_url", "image_url": {"url": url}}]}]}))
'
}

# Reads a chat completion on stdin, prints the answer and speed, and fails on an
# error, an empty answer, or one that lacks the word given as $1.
check_reply() {
  python3 -I -c '
import json, sys
r = json.load(sys.stdin)
if "choices" not in r:
    sys.exit(f"server error: {r}")
content = (r["choices"][0]["message"].get("content") or "").strip()
t = r.get("timings", {})
pp, tg = t.get("prompt_per_second", 0), t.get("predicted_per_second", 0)
print(content)
print(f"prompt {pp:.0f} tok/s, generation {tg:.1f} tok/s")
want = sys.argv[1]
if not content:
    sys.exit("empty reply")
if want and want not in content.lower():
    sys.exit(f"expected the reply to mention {want!r}")
' "${1:-}"
}

step_bench() {
  log "Benchmarking with the server's settings at depths $BENCH_DEPTHS"
  require_no_server
  "$RUNTIME_LINK/llama-bench" -m "$MODEL" -ctk q8_0 -ctv q8_0 -fa 1 -ub 256 -ngl 99 \
    -p 4096 -n 128 -d "$BENCH_DEPTHS" -r 2 2>&1 | grep -E '^\|'
}

# Text drift is measured on: prose (docs) and code (C++, Python), the same text
# as the from-source script, fetched from llama.cpp at CORPUS_REF.
corpus_file() {
  curl -fs "https://raw.githubusercontent.com/ggml-org/llama.cpp/$CORPUS_REF/$1"
}
eval_corpus() (
  set +o pipefail # head -c closes the pipe early by design
  for f in README.md docs/build.md docs/function-calling.md; do corpus_file "$f"; done | head -c 34000
  echo
  corpus_file src/llama-model.cpp | head -c 15000
  echo
  corpus_file convert_hf_to_gguf.py | head -c 15000
)

# Scores MODEL and EVAL_EXTRA on the GPU against a CPU run of EVAL_REF (default:
# MODEL), as KL divergence. Use it to check a runtime bump or a re-uploaded GGUF:
#   EVAL_REF=new.gguf EVAL_EXTRA=new.gguf scripts/setup-inkling-2-mini.sh evaluate
# scores the old file and the new one against the new file's CPU run.
step_evaluate() {
  log "Measuring KL divergence against a CPU run"
  require_no_server
  local ref_model=${EVAL_REF:-$MODEL} work=$MODELS_DIR/work logs=$MODELS_DIR/logs m
  [ -s "$ref_model" ] || die "missing $ref_model"
  mkdir -p "$work" "$logs"
  eval_corpus >"$work/eval.txt"
  [ -s "$work/eval.txt" ] || die "could not fetch the eval text"
  echo "reference: $ref_model on the CPU ($(wc -c <"$work/eval.txt") bytes of text)"
  "$RUNTIME_LINK/llama-perplexity" -m "$ref_model" -f "$work/eval.txt" -c 1024 -ngl 0 \
    --kl-divergence-base "$work/ref.kld" >"$logs/eval-ref.log" 2>&1 || die "reference run failed (see $logs/eval-ref.log)"
  for m in "$MODEL" $EVAL_EXTRA; do
    echo "--- $m"
    "$RUNTIME_LINK/llama-perplexity" -m "$m" -c 1024 -ngl 99 --kl-divergence-base "$work/ref.kld" \
      --kl-divergence >"$logs/eval-$(basename "$(dirname "$m")")-$(basename "$m" .gguf).log" 2>&1 || die "run failed for $m (see $logs)"
    grep -E 'Mean PPL\(Q\) |Mean +KLD|99\.0% +KLD|Same top p' "$logs/eval-$(basename "$(dirname "$m")")-$(basename "$m" .gguf).log"
  done
  rm -rf "$work"
}

# --- Main --------------------------------------------------------------------

steps=("$@")
if [ ${#steps[@]} -eq 0 ] || [ "${steps[0]}" = all ]; then
  steps=(check runtime download serve opencode verify)
fi
for s in "${steps[@]}"; do
  case $s in
    check | runtime | download | serve | opencode | verify | evaluate | bench) "step_$s" ;;
    *) die "unknown step: $s (see the header of $0)" ;;
  esac
done
log "Done. Start the server with $MODELS_DIR/serve.sh, then pick llamacpp/inkling-2-mini in OpenCode."
