#!/usr/bin/env python3
"""Ledger of pi runs: one JSON line per run in ledger/runs.jsonl.

  pi-ledger.py add <run.jsonl> --project P --kind implement|review|design|hunt|other \
      --leaves ID[,ID] --outcome pass|mixed|fail --notes "..." [--resume-of RUNID] [--task "short title"]
  pi-ledger.py judge <run id or prefix> --outcome pass|mixed|fail|unknown --notes "..."
  pi-ledger.py pending            # rows still waiting for a judgment; exit 1 if any
  pi-ledger.py report [--project P] [--kind K]

`scripts/pi-run.sh` launches a run and calls `add --outcome pending` when it exits, so no run lacks a
row; `judge` fills the judgment in after the diff is integrated. A handoff wants `pending` to print
nothing.

`add` reads the numbers from pi's `--mode json` log (session id, model, thinking level,
timestamps, per-message usage, tool calls) and appends a row; the judgment fields (kind, leaves,
outcome, notes) come from you. `wall_s` is the first to the last event timestamp, so a run
that sat waiting on a long tool call counts that wait. `tokens_in` is fresh input plus cache reads
(what the model read); `tokens_out` includes reasoning. Re-adding a session id replaces its row.
"""
import argparse, collections, json, pathlib, sys, datetime

LEDGER = pathlib.Path(__file__).resolve().parent.parent / "ledger" / "runs.jsonl"
KINDS = ("implement", "review", "design", "hunt", "other")
OUTCOMES = ("pass", "mixed", "fail", "unknown")
PENDING = "pending"  # a row `pi-run.sh` wrote: measured, not yet judged


def summarize(path):
    sid = model = cwd = None
    start = None
    last = 0
    thinking = set()
    tin = tout = cache = reasoning = fresh = 0
    turns = 0
    tools = collections.Counter()
    stops = collections.Counter()
    for line in open(path, encoding="utf-8"):
        try:
            e = json.loads(line)
        except ValueError:
            continue  # a half-written last line of a run still going
        t = e.get("type")
        if t == "session":
            sid, cwd = e.get("id"), e.get("cwd")
            start = datetime.datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00")).timestamp()
        elif t == "tool_execution_start":
            tools[e.get("toolName") or e.get("name") or "?"] += 1
        elif t == "message_end" and e["message"].get("role") == "assistant":
            m = e["message"]
            turns += 1
            u = m.get("usage", {})
            fresh += u.get("input", 0)
            cache += u.get("cacheRead", 0)
            tout += u.get("output", 0)
            reasoning += u.get("reasoning", 0)
            model = m.get("model", model)
            if m.get("thinkingLevel"):
                thinking.add(m["thinkingLevel"])
            stops[m.get("stopReason", "?")] += 1
            last = max(last, m.get("timestamp", 0) / 1000)
    if sid is None:
        sys.exit(f"{path}: no session line; is it pi's --mode json log?")
    return {
        "run": sid,
        "date": datetime.datetime.fromtimestamp(start).strftime("%Y-%m-%d"),
        "model": model,
        "thinking": "/".join(sorted(thinking)) or "?",
        "worktree": cwd,
        "wall_s": round(max(last - start, 0)),
        "turns": turns,
        "tool_calls": sum(tools.values()),
        "tools": dict(tools),
        "tokens_in": fresh + cache,
        "tokens_out": tout,
        "tokens_reasoning": reasoning,
        "log": str(pathlib.Path(path).resolve()),
        "final_stop": "length" if stops.get("length") else "ok",  # length: a turn ran out of output tokens
    }


def read_rows():
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]


def add(a):
    row = summarize(a.log)
    row.update(project=a.project, kind=a.kind, leaves=[x for x in a.leaves.split(",") if x],
               task=a.task or "", outcome=a.outcome, resume_of=a.resume_of or "", notes=a.notes)
    if a.outcome == PENDING:
        row["outcome"] = PENDING
    rows = [r for r in read_rows() if r["run"] != row["run"]] + [row]
    LEDGER.parent.mkdir(exist_ok=True)
    LEDGER.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{row['run'][:8]} {row['kind']} {row['outcome']} {row['wall_s']}s {row['tool_calls']} tool calls, "
          f"{row['tokens_out']} tokens out ({len(rows)} rows)")


def judge(a):
    rows = read_rows()
    hits = [r for r in rows if r["run"].startswith(a.run)]
    if len(hits) != 1:
        sys.exit(f"{a.run}: {len(hits)} rows match; give more of the run id")
    hits[0]["outcome"] = a.outcome
    hits[0]["notes"] = a.notes
    if a.leaves:
        hits[0]["leaves"] = [x for x in a.leaves.split(",") if x]
    LEDGER.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{hits[0]['run'][:8]} judged {a.outcome}")


def pending(a):
    rows = [r for r in read_rows() if r.get("outcome") == PENDING]
    for r in rows:
        print(f"{r['run'][:8]} {r['date']} {r['kind']} {','.join(r['leaves']) or '-'} {r.get('task', '')}  log: {r.get('log', '?')}")
    if rows:
        print(f"{len(rows)} run(s) not yet judged: pi-ledger.py judge <run> --outcome ... --notes ...", file=sys.stderr)
        sys.exit(1)


def report(a):
    rows = [r for r in read_rows() if (not a.project or r["project"] == a.project) and (not a.kind or r["kind"] == a.kind)]
    if not rows:
        print("no rows")
        return
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["thinking"])].append(r)
    print(f"{'kind':10} {'thinking':8} {'runs':>4} {'pass':>4} {'mixed':>5} {'fail':>4} {'med wall min':>12} {'med tools':>9} {'med out tok':>11}")
    def med(xs):
        xs = sorted(x for x in xs if x is not None)  # historic rows have no numbers
        return xs[len(xs) // 2] if xs else float("nan")
    for (kind, th), rs in sorted(groups.items()):
        c = collections.Counter(r["outcome"] for r in rs)
        print(f"{kind:10} {th:8} {len(rs):4} {c['pass']:4} {c['mixed']:5} {c['fail']:4} "
              f"{med([r['wall_s'] for r in rs]) / 60:12.1f} {med([r['tool_calls'] for r in rs]):9.0f} {med([r['tokens_out'] for r in rs]):11.0f}")
    print(f"\n{len(rows)} runs ({sum(1 for r in rows if r.get('source'))} historic, no measured numbers), {sum(r['wall_s'] or 0 for r in rows) / 3600:.1f} h of wall time")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
s = p.add_subparsers(dest="cmd", required=True)
x = s.add_parser("add")
x.add_argument("log")
x.add_argument("--project", required=True)
x.add_argument("--kind", required=True, choices=KINDS)
x.add_argument("--leaves", default="")
x.add_argument("--outcome", required=True, choices=OUTCOMES + (PENDING,))
x.add_argument("--notes", required=True)
x.add_argument("--task")
x.add_argument("--resume-of")
x.set_defaults(f=add)
j = s.add_parser("judge")
j.add_argument("run")
j.add_argument("--outcome", required=True, choices=OUTCOMES)
j.add_argument("--notes", required=True)
j.add_argument("--leaves")
j.set_defaults(f=judge)
q = s.add_parser("pending")
q.set_defaults(f=pending)
r = s.add_parser("report")
r.add_argument("--project")
r.add_argument("--kind", choices=KINDS)
r.set_defaults(f=report)
a = p.parse_args()
a.f(a)
