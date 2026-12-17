#!/usr/bin/env bash
# Runs one pi delegation run and writes its ledger row when it exits (outcome "pending").
# Usage: pi-run.sh --worktree DIR --brief FILE --kind implement|review|design|hunt|other \
#          [--leaves ID,ID] [--task "title"] [--thinking medium|high|xhigh] [--project NAME] [--resume-of RUNID]
# Start it as the Bash tool's own run_in_background command (a nohup subshell sends no completion
# notice). The log is kept in ledger/logs/ (not committed). After the diff is integrated:
#   pi-ledger.py judge <run> --outcome pass|mixed|fail --notes "..."
# WB_TIMEOUT_PL names the 60-minute wrapper (default: the workbench repo's with-timeout.pl).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
timeout_pl="${WB_TIMEOUT_PL:-$HOME/git/workbench/scripts/guide-trial/with-timeout.pl}"
thinking=medium; project=workbench; leaves=""; task=""; resume=""
worktree=""; brief=""; kind=""
while [ $# -gt 0 ]; do
  case "$1" in
    --worktree) worktree="$2" ;; --brief) brief="$2" ;; --kind) kind="$2" ;;
    --leaves) leaves="$2" ;; --task) task="$2" ;; --thinking) thinking="$2" ;;
    --project) project="$2" ;; --resume-of) resume="$2" ;;
    *) echo "unknown flag $1" >&2; exit 2 ;;
  esac
  shift 2
done
[ -d "$worktree" ] && [ -f "$brief" ] && [ -n "$kind" ] || { sed -n 2,6p "$0" >&2; exit 2; }
[ -f "$timeout_pl" ] || { echo "no with-timeout.pl at $timeout_pl (set WB_TIMEOUT_PL)" >&2; exit 2; }
mkdir -p "$here/../ledger/logs"
log="$here/../ledger/logs/$(date +%Y-%m-%d-%H%M%S)-$(basename "$worktree").jsonl"
(cd "$worktree" && perl "$timeout_pl" 3600 pi -p --provider splash --model qwen4-35b-a3b \
  --thinking "$thinking" --mode json "$(cat "$brief")" < /dev/null > "$log" 2> "$log.err")
rc=$?
args=(add "$log" --project "$project" --kind "$kind" --leaves "$leaves" --task "$task" \
  --outcome pending --notes "pending: judge after integration (pi exit $rc)")
[ -n "$resume" ] && args+=(--resume-of "$resume")
python3 "$here/pi-ledger.py" "${args[@]}"
exit $rc
