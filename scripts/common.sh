# Shared by the model setup scripts, whatever the engine; source it, don't run it.
# Splash-specific steps are in splash-common.sh.
# shellcheck shell=bash

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing $1 ($2)"; }

# Process patterns of every engine that holds, or is about to hold, a model on
# the GPU. Splash's launcher prepares the model before it execs the server.
MODEL_SERVERS='llama-server|engine/splash|install/launcher\.py serve'

require_no_server() {
  if pgrep -f "$MODEL_SERVERS" >/dev/null; then
    die "a model server is running; stop it first (pkill -f 'llama-server|server\.server')"
  fi
}

# Prints which engine answers at URL $1: splash, llama, or none. Both use the
# same port and API, so a health check alone cannot tell them apart.
server_engine() {
  if ! curl -sf "$1/health" >/dev/null; then
    echo none
  elif curl -sf "$1/status" 2>/dev/null | grep -q '"schema_version"'; then
    echo splash
  else
    echo llama
  fi
}

# Stops server $1 and its engine processes, and waits for all of them to exit, so
# the next GPU-heavy step sees them gone.
stop_server() {
  local children child
  children=$(pgrep -P "$1" || true)
  kill "$1" 2>/dev/null || true
  wait "$1" 2>/dev/null || true
  for child in $children; do
    while kill -0 "$child" 2>/dev/null; do sleep 1; done
  done
}

# Prints a chat request to model $1 that asks for the color of a solid red 64x64 PNG.
image_request() {
  python3 -I -c '
import base64, json, struct, sys, zlib
w = h = 64
def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
rows = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
url = "data:image/png;base64," + base64.b64encode(png).decode()
print(json.dumps({"model": sys.argv[1], "max_tokens": 1500, "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What color is this image? Answer in one word."},
    {"type": "image_url", "image_url": {"url": url}}]}]}))
' "$1"
}

# Reads a chat completion on stdin, prints the answer and speed, and fails on an
# error, an empty answer, or one that lacks the word given as $1. With $2 set to
# "drafted", also fails unless the reply used a speculative drafter.
check_reply() {
  python3 -I -c '
import json, re, sys
r = json.load(sys.stdin)
if "choices" not in r:
    sys.exit(f"server error: {r}")
content = (r["choices"][0]["message"].get("content") or "").strip()
t = r.get("timings", {})
pp, tg = t.get("prompt_per_second", 0), t.get("predicted_per_second", 0)
print(content)
print(f"prompt {pp:.0f} tok/s, generation {tg:.1f} tok/s")
want, drafted = sys.argv[1], sys.argv[2]
if not content:
    sys.exit("empty reply")
if want and not re.search(rf"\b{re.escape(want)}\b", content.lower()):
    sys.exit(f"expected the reply to mention {want!r}")
if drafted and not t.get("draft_n"):
    sys.exit("the drafter was not used")
' "${1:-}" "${2:-}"
}

# Sends the text and image checks to model $2 on the server at URL $1; $3 is
# passed to check_reply as its drafted flag. Prints the answers.
check_server() {
  local reply image_reply
  reply=$(curl -s "$1/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"'"$2"'","messages":[{"role":"user","content":"Write a Python one-liner that reverses a string s."}],"max_tokens":1500}')
  image_reply=$(image_request "$2" | curl -s "$1/v1/chat/completions" \
    -H 'Content-Type: application/json' --data-binary @-)
  printf '%s' "$reply" | check_reply "" "${3:-}" || return 1
  echo "image check:"
  printf '%s' "$image_reply" | check_reply red
}
