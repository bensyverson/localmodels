# Ledger of pi runs

`runs.jsonl` holds one JSON line per pi run on a local model, appended by `scripts/pi-ledger.py add`. The script reads the machine numbers from the run's `--mode json` log; the kind, leaves, outcome and notes are the person's or the delegating agent's judgment.

| Field | Meaning |
|---|---|
| `run`, `date`, `model`, `thinking`, `worktree` | pi's session id, start date, model, thinking level(s) seen, and the directory it ran in |
| `wall_s` | first to last event; includes time spent waiting on a long tool call |
| `turns`, `tool_calls`, `tools` | model turns, tool calls and the count per tool (pi wraps tools in `codemode`, so that count is turns that ran code) |
| `tokens_in` | fresh input plus cache reads: what the model read, summed over turns (it grows fast; compare runs, not to a price) |
| `tokens_out`, `tokens_reasoning` | everything generated, and the thinking part of it |
| `final_stop` | `length` if any turn ran out of output tokens |
| `project`, `kind`, `leaves`, `task` | whose work, `implement` / `review` / `design` / `hunt` / `other`, job leaf ids, a short title |
| `outcome` | `pass` (landed or a sound report with nothing reworked), `mixed` (usable but reworked, half done, or needed a resume), `fail` |
| `resume_of` | the run id this one resumed |
| `notes` | what it did well or badly; name the brief line or the limit if one mattered |

`scripts/pi-ledger.py report` groups by kind and thinking level. Add a row once a run's result is known: `scripts/pi-ledger.py add <run.jsonl> --project <p> --kind <k> --leaves <ids> --outcome <o> --notes "<...>"`. Adding the same session again replaces its row. Runs before 2026-12-15 are not backfilled; their logs were not kept.

**Historic rows** (`source` set to a document and line) were written from handoff notes, not from a log: `run` is `historic-<session>-<name>`, the measured fields are `null` unless the document gave a figure (then it is said in `notes`), and `thinking` is `?` unless written. `report` takes medians over the rows that have a number.

**Enforcement.** Launch runs with `scripts/pi-run.sh` (worktree, brief, kind, leaves, thinking): it runs pi under the 60-minute wrapper, keeps the log in `ledger/logs/` (not committed) and appends the row with the measured fields and `outcome: pending`. After the diff is integrated, `scripts/pi-ledger.py judge <run> --outcome ... --notes "..."` fills in the judgment. `scripts/pi-ledger.py pending` lists the rows still waiting and exits 1 if there are any: a handoff wants it to print nothing.
