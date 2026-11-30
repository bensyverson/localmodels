#!/bin/zsh
# Compares Inkling 2 Mini generation speed with and without the dspark drafter.
# Starts serve-inkling-2-mini-llamacpp.sh three ways (no drafter, DRAFT_N=2, DRAFT_N=3),
# sends the same three 600-token coding prompts (seed 1) to each, and prints the
# projected Metal memory, generation tok/s and draft acceptance. Stop any running
# llama-server first; this is exclusive GPU time (~5 min). Run it twice, or
# bracket it with the no-drafter case, since background load moves the numbers
# by a few tok/s.
#
# Env: MODELS_DIR, PORT, CTX (passed to the serve script), DRAFT (drafter file).

MODELS_DIR=${MODELS_DIR:-$HOME/models/Inkling-2-Mini}
DRAFT=${DRAFT:-$MODELS_DIR/dspark-Inkling-2-Mini-Q8_0.gguf}
PORT=${PORT:-8080}
SERVE=$(cd "$(dirname "$0")" && pwd)/serve-inkling-2-mini-llamacpp.sh
LOGDIR=$(mktemp -d)

pgrep -f 'llama-server|engine/splash|install/launcher\.py serve' >/dev/null && { echo "error: a model server is running; stop it first" >&2; exit 1; }
[ -f "$DRAFT" ] || { echo "error: no drafter at $DRAFT" >&2; exit 1; }

prompts=(
  "Write a Python function that parses an ISO 8601 date string without any libraries, with docstring and three tests."
  "Write a Rust function that merges overlapping intervals, with unit tests."
  "Explain how a B-tree insert splits a full node, with a short example in C."
)

run() { # label, then env assignments for the server
  local label=$1 log=$LOGDIR/$1.log pid q
  shift
  echo "== $label"
  env "$@" PORT=$PORT "$SERVE" -lv 4 >"$log" 2>&1 &
  pid=$!
  for _ in $(seq 1 300); do
    grep -q -E 'listening on|exiting due' "$log" && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  echo "Metal OOM lines: $(grep -c 'Insufficient Memory' "$log")"
  grep 'projected to use' "$log" | tail -1 | sed 's/.*common_params_fit_impl: //'
  for q in "${prompts[@]}"; do
    curl -s "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":"x","max_tokens":600,"seed":1,"messages":[{"role":"user","content":sys.argv[1]}]}))' "$q")" |
      python3 -I -c '
import json, sys
t = json.load(sys.stdin)["timings"]
line = "generation %.1f tok/s (%d tokens)" % (t["predicted_per_second"], t["predicted_n"])
if t.get("draft_n"):
    line += ", draft accepted %d/%d" % (t["draft_n_accepted"], t["draft_n"])
print(line)'
  done
  kill "$pid"
  wait "$pid" 2>/dev/null
}

run none DRAFT=
run draft2 DRAFT="$DRAFT" DRAFT_N=2
run draft3 DRAFT="$DRAFT" DRAFT_N=3
run none-again DRAFT=
echo "logs: $LOGDIR"
