#!/usr/bin/env bash
# Fallback: sets up Inkling 2 Mini for OpenCode on an Apple Silicon Mac from source.
# The default route is scripts/setup-inkling-2-mini.sh (Splash);
# use this one to avoid third-party binaries or if that runtime breaks. It
# builds a patched llama.cpp, downloads Unsloth's GGUF, re-quantizes its NVFP4
# experts to Q4_K with an importance matrix (Metal can't run NVFP4), points the
# serve script at the result and adds a local provider to OpenCode.
#
# Usage: scripts/setup-inkling-2-mini-from-source.sh [step ...]
#   Steps: check build download quantize serve opencode verify clean
#          evaluate bench      (optional, not part of "all")
#   No step, or "all", runs: check build download quantize serve opencode verify clean
#
# Every step is idempotent; FORCE=1 redoes finished work. Paths and knobs are
# env vars (see the Config block). Background and measurements:
# project/2026-11-20-inkling-2-mini-on-apple-silicon.md

set -euo pipefail

# --- Config ------------------------------------------------------------------

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLAMA_DIR=${LLAMA_DIR:-$HOME/git/llama.cpp-pr32695}
MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
OPENCODE_CONFIG=${OPENCODE_CONFIG:-$HOME/.config/opencode/opencode.json}
CTX=${CTX:-262144}           # must match the serve script's CTX
PORT=${PORT:-8080}
FORCE=${FORCE:-0}
KEEP_INTERMEDIATE=${KEEP_INTERMEDIATE:-0}
BENCH_DEPTHS=${BENCH_DEPTHS:-0,16384}

# Pinned inputs. Upstream master can't load Unsloth's GGUF (different loop
# metadata and tensor layout), so we build the looped-architecture PR and add
# the expert-scale fix that landed on master after the PR branched.
LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
LOOP_PR=32695
LOOP_PR_COMMIT=6196d9802e0757a5218f16f91d9a6830793ba800 # "register the looped Inkling 2 architecture separately"
SCALES_COMMIT=a1f4222608594c57202fdaa6a45dca1ef05abc62  # #32657 "load ffn_gate_up_exps scales"
CORPUS_REF=29b52d398b294509746ec0a3f28948a3107c0213     # master commit the calibration/eval text comes from
HF_REPO=unsloth/Inkling-2-Mini-GGUF
HF_FILE=Inkling-2-Mini-UD-Q4_K_XL.gguf

# The Unsloth-runtime setup keeps the original at the top of MODELS_DIR; reuse it
# if present. "clean" only deletes our own copy in src/.
SRC_MODEL=$MODELS_DIR/src/$HF_FILE
[ -s "$MODELS_DIR/$HF_FILE" ] && SRC_MODEL=$MODELS_DIR/$HF_FILE
Q8_MODEL=$MODELS_DIR/work/Inkling-2-Mini-experts-Q8_0.gguf
IMATRIX=$MODELS_DIR/imatrix-inkling2mini.gguf
FINAL_MODEL=$MODELS_DIR/Inkling-2-Mini-experts-Q4_K-imat.gguf
SERVE_SCRIPT=$REPO_ROOT/scripts/serve-inkling-2-mini-from-source.sh
BIN=$LLAMA_DIR/build/bin

# llama-quantize's base type (Q8_0 below) re-quantizes every eligible tensor,
# including small ones Unsloth deliberately left at higher precision: the loop
# controls (F32; upstream excludes "loop_" from quantization, but the PR branch
# predates that) and the attention sink / conv projections (BF16). Together they
# are ~118 MB, so pinning them costs nothing. Check with scripts/gguf-inspect.py.
KEEP_ORIGINAL_TYPES=(
  --tensor-type 'loop_=f32'
  --tensor-type 'attn_sink_proj=bf16'
  --tensor-type 'conv_proj=bf16'
)

# --- Helpers -----------------------------------------------------------------

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing $1 ($2)"; }
done_already() { [ "$FORCE" != 1 ] && [ -s "$1" ]; }

# Everything a generated file depends on. A file whose <file>.recipe stamp
# differs was built some other way and is rebuilt, never trusted. Bump
# RECIPE_VERSION when changing how files are generated in a way the pins
# below don't capture.
RECIPE_VERSION=2
recipe() {
  printf '%s\n' "version=$RECIPE_VERSION" "llama=$LOOP_PR_COMMIT+$SCALES_COMMIT" \
    "corpus=$CORPUS_REF" "source=$HF_REPO/$HF_FILE" "keep=${KEEP_ORIGINAL_TYPES[*]}" \
    "experts=q4_k via imatrix from q8_0"
}
fresh() { [ "$FORCE" != 1 ] && [ -s "$1" ] && [ "$(cat "$1.recipe" 2>/dev/null)" = "$(recipe)" ]; }

# Tools write to partial "$1"; finish moves it into place and stamps it, so an
# interrupted run never leaves a file that looks finished. The extension is
# kept because llama-imatrix picks its output format from it.
partial() { printf '%s.partial.%s' "${1%.*}" "${1##*.}"; }
finish() { mv "$(partial "$1")" "$1" && recipe >"$1.recipe"; }

# GPU-heavy steps OOM if the server is also holding ~33 GB of Metal memory.
require_no_server() {
  if pgrep -f 'llama-server|engine/splash|install/launcher\.py serve' >/dev/null; then
    die "a model server is running; stop it first"
  fi
}

# Waits for exit, not just the signal: the next GPU step checks for a server.
stop_server() {
  kill "$1" 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}

# Prints a file from llama.cpp at CORPUS_REF.
corpus_file() { git -C "$LLAMA_DIR" show "$CORPUS_REF:$1"; }

# Text the importance matrix is computed on: llama.cpp docs, C++, Python and
# JS/TS, chosen to not overlap with eval_corpus. Pipes end in head -c, so
# pipefail is off here (the writer gets SIGPIPE by design).
calib_corpus() (
  set +o pipefail
  docs=$(git -C "$LLAMA_DIR" ls-tree -r --name-only "$CORPUS_REF" docs |
    grep -E '^docs/[^/]+\.md$|^docs/[^/]+/[^/]+\.md$' |
    grep -v -E '^docs/(build|function-calling)\.md$' | LC_ALL=C sort)
  web=$(git -C "$LLAMA_DIR" ls-tree -r --name-only "$CORPUS_REF" tools/server |
    grep -E '\.(ts|js)$' | LC_ALL=C sort | head -20)
  for f in $docs; do corpus_file "$f"; echo; done | head -c 70000; echo
  corpus_file src/llama-context.cpp | head -c 25000; echo
  corpus_file src/llama-vocab.cpp | head -c 15000; echo
  { corpus_file gguf-py/gguf/gguf_reader.py; corpus_file gguf-py/gguf/vocab.py; } | head -c 25000; echo
  for f in $web; do corpus_file "$f"; done | head -c 15000
)

# Text drift is measured on: prose (docs) and code (C++, Python).
eval_corpus() (
  set +o pipefail
  for f in README.md docs/build.md docs/function-calling.md; do corpus_file "$f"; done | head -c 34000; echo
  corpus_file src/llama-model.cpp | head -c 15000; echo
  corpus_file convert_hf_to_gguf.py | head -c 15000
)

# --- Steps -------------------------------------------------------------------

step_check() {
  log "Checking prerequisites"
  [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || die "this targets Apple Silicon macOS"
  need git "xcode-select --install"
  need cmake "brew install cmake"
  need uvx "brew install uv"
  need python3 "brew install python"
  need curl "ships with macOS"
  command -v opencode >/dev/null || echo "note: opencode not found (brew install opencode); the config is written anyway"
  local mem_gb=$(($(sysctl -n hw.memsize) / 1024 / 1024 / 1024))
  echo "memory: ${mem_gb} GB"
  [ "$mem_gb" -ge 48 ] || echo "warning: defaults were sized on a 48 GB Mac; lower CTX (e.g. CTX=131072) on smaller machines"
}

step_build() {
  log "Building llama.cpp (PR #$LOOP_PR + #32657) in $LLAMA_DIR"
  if ! git -C "$LLAMA_DIR" rev-parse --git-dir >/dev/null 2>&1; then
    git clone --filter=blob:none "$LLAMA_REPO" "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" cat-file -e "$CORPUS_REF^{commit}" 2>/dev/null ||
    git -C "$LLAMA_DIR" fetch origin master
  if git -C "$LLAMA_DIR" merge-base --is-ancestor "$LOOP_PR_COMMIT" HEAD 2>/dev/null &&
    git -C "$LLAMA_DIR" log --format=%s "$LOOP_PR_COMMIT..HEAD" | grep -q '(#32657)'; then
    echo "already on the patched branch: $(git -C "$LLAMA_DIR" log -1 --format='%h %s')"
  else
    git -C "$LLAMA_DIR" cat-file -e "$LOOP_PR_COMMIT^{commit}" 2>/dev/null ||
      git -C "$LLAMA_DIR" fetch origin "pull/$LOOP_PR/head"
    git -C "$LLAMA_DIR" cat-file -e "$LOOP_PR_COMMIT^{commit}" 2>/dev/null ||
      die "PR commit $LOOP_PR_COMMIT is gone (force-pushed?); check whether #$LOOP_PR merged and update the pins"
    git -C "$LLAMA_DIR" checkout -B inkling2-local "$LOOP_PR_COMMIT"
    git -C "$LLAMA_DIR" -c user.name=local -c user.email=local@localhost cherry-pick "$SCALES_COMMIT"
  fi
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$LLAMA_DIR/build" -j --config Release \
    --target llama-server llama-cli llama-quantize llama-imatrix llama-perplexity llama-bench
}

step_download() {
  log "Downloading $HF_REPO/$HF_FILE"
  if done_already "$SRC_MODEL"; then echo "have $SRC_MODEL"; return; fi
  # "all" deletes the source when done; don't fetch it again just to skip quantize.
  if [ "$ALL_MODE" = 1 ] && fresh "$FINAL_MODEL"; then
    echo "skipping: $FINAL_MODEL is current (run the download step explicitly to fetch the source)"
    return
  fi
  mkdir -p "$MODELS_DIR/src"
  uvx --from 'huggingface_hub[hf_xet]' hf download "$HF_REPO" "$HF_FILE" --local-dir "$MODELS_DIR/src"
  rm -rf "$MODELS_DIR/src/.cache"
}

step_quantize() {
  log "Quantizing experts to Q4_K with an importance matrix"
  if fresh "$FINAL_MODEL"; then echo "have $FINAL_MODEL"; return; fi
  [ -s "$FINAL_MODEL" ] && [ "$FORCE" != 1 ] && echo "rebuilding $FINAL_MODEL: its recipe stamp is missing or different"
  require_no_server
  [ -s "$SRC_MODEL" ] || die "missing $SRC_MODEL; run the download step"
  mkdir -p "$MODELS_DIR/work" "$MODELS_DIR/logs"

  # The importance matrix is measured on a near-lossless copy that runs on the
  # GPU: the same file with the NVFP4 experts expanded to Q8_0.
  if ! fresh "$Q8_MODEL"; then
    "$BIN/llama-quantize" --allow-requantize "${KEEP_ORIGINAL_TYPES[@]}" \
      --tensor-type ffn_down_exps=q8_0 --tensor-type ffn_gate_up_exps=q8_0 \
      "$SRC_MODEL" "$(partial "$Q8_MODEL")" Q8_0 >"$MODELS_DIR/logs/quantize-q8.log" 2>&1
    finish "$Q8_MODEL"
  fi
  if ! fresh "$IMATRIX"; then
    calib_corpus >"$MODELS_DIR/work/calib.txt"
    echo "calibration text: $(wc -c <"$MODELS_DIR/work/calib.txt") bytes"
    "$BIN/llama-imatrix" -m "$Q8_MODEL" -f "$MODELS_DIR/work/calib.txt" -o "$(partial "$IMATRIX")" \
      -c 1024 -ngl 99 >"$MODELS_DIR/logs/imatrix.log" 2>&1
    finish "$IMATRIX"
  fi
  # Quantize from the original NVFP4 weights, not the Q8_0 copy, to round once.
  # ffn_down_exps rows are 1152 wide, not a multiple of Q4_K's 256-wide blocks,
  # so llama-quantize falls back to Q5_0 for them.
  "$BIN/llama-quantize" --allow-requantize --imatrix "$IMATRIX" "${KEEP_ORIGINAL_TYPES[@]}" \
    --tensor-type ffn_down_exps=q4_k --tensor-type ffn_gate_up_exps=q4_k \
    "$SRC_MODEL" "$(partial "$FINAL_MODEL")" Q8_0 >"$MODELS_DIR/logs/quantize-q4k-imat.log" 2>&1
  finish "$FINAL_MODEL"
  ls -lh "$FINAL_MODEL"
}

step_serve() {
  log "Linking $MODELS_DIR/serve-from-source.sh -> $SERVE_SCRIPT"
  mkdir -p "$MODELS_DIR"
  ln -sfn "$SERVE_SCRIPT" "$MODELS_DIR/serve-from-source.sh"
}

step_opencode() {
  log "Adding the llamacpp provider to $OPENCODE_CONFIG"
  mkdir -p "$(dirname "$OPENCODE_CONFIG")"
  python3 -I - "$OPENCODE_CONFIG" "$CTX" "$PORT" <<'PY'
import datetime, json, os, shutil, sys

path, ctx, port = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = {"$schema": "https://opencode.ai/config.json"}
if os.path.exists(path):
    with open(path) as f:
        cfg = json.load(f)
    backup = f"{path}.bak-{datetime.date.today():%Y%m%d}"
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
        print(f"backup: {backup}")

# OpenCode 2.x still accepts the deprecated "provider" key, and only it takes a baseURL.
provider = cfg.setdefault("provider", {}).setdefault("llamacpp", {})
provider.update({
    "npm": "@ai-sdk/openai-compatible",
    "name": "llama.cpp (local)",
    "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "local"},
})
provider.setdefault("models", {})["inkling-2-mini"] = {
    "name": f"Inkling 2 Mini (Q4_K imatrix, {ctx // 1024}k)",
    "tool_call": True,
    "reasoning": True,
    "temperature": True,
    "limit": {"context": ctx, "output": 16384},
}
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
print("model: llamacpp/inkling-2-mini")
PY
}

step_verify() {
  log "Verifying the server answers a chat request"
  local url="http://127.0.0.1:$PORT" pid="" logf="$MODELS_DIR/logs/verify-server.log"
  mkdir -p "$MODELS_DIR/logs"
  if curl -sf "$url/status" 2>/dev/null | grep -q '"schema_version"'; then
    die "Splash is on port $PORT; stop it first, or set PORT"
  fi
  if curl -sf "$url/health" >/dev/null; then
    echo "using the server already on port $PORT"
  else
    require_no_server
    LLAMA_DIR=$LLAMA_DIR MODELS_DIR=$MODELS_DIR CTX=$CTX PORT=$PORT "$SERVE_SCRIPT" >"$logf" 2>&1 &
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
    if ! grep -q 'listening on' "$logf"; then
      stop_server "$pid"
      die "server did not start (see $logf)"
    fi
  fi
  local reply
  reply=$(curl -s "$url/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a Python one-liner that reverses a string s."}],"max_tokens":1500}')
  [ -z "$pid" ] || stop_server "$pid"
  printf '%s' "$reply" | python3 -I -c '
import json, sys
r = json.load(sys.stdin)
if "choices" not in r:
    sys.exit(f"server error: {r}")
content = r["choices"][0]["message"].get("content") or ""
t = r.get("timings", {})
pp, tg = t.get("prompt_per_second", 0), t.get("predicted_per_second", 0)
print(content.strip())
print(f"prompt {pp:.0f} tok/s, generation {tg:.1f} tok/s")
sys.exit(0 if content.strip() else "empty reply")
'
}

step_clean() {
  log "Removing intermediates"
  if [ "$KEEP_INTERMEDIATE" = 1 ]; then echo "KEEP_INTERMEDIATE=1; keeping them"; return; fi
  rm -rf "$MODELS_DIR/work" "$MODELS_DIR/src"
}

# Measures drift of FINAL_MODEL (and any extra GGUFs passed as EVAL_EXTRA) from
# the original NVFP4 weights. The reference pass runs the experts on the CPU.
step_evaluate() {
  log "Measuring KL divergence against the original weights"
  require_no_server
  [ -s "$SRC_MODEL" ] || die "missing $SRC_MODEL; run the download step (clean removes it)"
  mkdir -p "$MODELS_DIR/work" "$MODELS_DIR/logs"
  local ref=$MODELS_DIR/work/ref.kld
  eval_corpus >"$MODELS_DIR/work/eval.txt"
  if ! fresh "$ref"; then
    "$BIN/llama-perplexity" -m "$SRC_MODEL" -f "$MODELS_DIR/work/eval.txt" -c 1024 -ngl 99 \
      --kl-divergence-base "$(partial "$ref")" >"$MODELS_DIR/logs/eval-ref.log" 2>&1
    finish "$ref"
  fi
  local m
  for m in "$FINAL_MODEL" ${EVAL_EXTRA:-}; do
    echo "--- $(basename "$m")"
    "$BIN/llama-perplexity" -m "$m" -c 1024 -ngl 99 --kl-divergence-base "$ref" --kl-divergence \
      >"$MODELS_DIR/logs/eval-$(basename "$m" .gguf).log" 2>&1
    grep -E 'Mean PPL\(Q\) |Mean +KLD|99\.0% +KLD|Same top p' "$MODELS_DIR/logs/eval-$(basename "$m" .gguf).log"
  done
  [ "$KEEP_INTERMEDIATE" = 1 ] || rm -f "$ref" "$ref.recipe"
}

step_bench() {
  log "Benchmarking with the server's settings at depths $BENCH_DEPTHS"
  require_no_server
  "$BIN/llama-bench" -m "$FINAL_MODEL" -ctk q8_0 -ctv q8_0 -fa 1 -ub 256 -ngl 99 \
    -p 4096 -n 128 -d "$BENCH_DEPTHS" -r 2 2>&1 | grep -E '^\|'
}

# --- Main --------------------------------------------------------------------

steps=("$@")
ALL_MODE=0
if [ ${#steps[@]} -eq 0 ] || [ "${steps[0]}" = all ]; then
  ALL_MODE=1
  steps=(check build download quantize serve opencode verify clean)
fi
for s in "${steps[@]}"; do
  case $s in
    check | build | download | quantize | serve | opencode | verify | clean | evaluate | bench) "step_$s" ;;
    *) die "unknown step: $s (see the header of $0)" ;;
  esac
done
log "Done. Start the server with $MODELS_DIR/serve-from-source.sh, then pick llamacpp/inkling-2-mini in OpenCode."
