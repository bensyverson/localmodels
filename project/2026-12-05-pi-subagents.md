# Subagents in pi

2026-12-05. Installed pi's stock `subagent` extension (pi 1.8.0) so a main pi session can dispatch to subagents — isolated-context `pi` child processes — and verified it against the live Qwen4 Splash server. Decision on approvals: none for now ("YOLO mode"); see Decisions.

## What was installed

From the installed release (`.../releases/1.8.0/node_modules/@earendil-works/pi-coding-agent/examples/extensions/subagent/`), **copied, not symlinked**:

- `~/.pi/agent/extensions/subagent/{index.ts,agents.ts}` — registers the `subagent` tool (single / parallel / chain modes; JSON-mode children; parallel caps: 8 tasks, 4 concurrent)
- `~/.pi/agent/agents/{scout,planner,reviewer,worker}.md` — agent definitions (frontmatter: `name`, `description`, `tools:`)
- `~/.pi/agent/prompts/{implement,scout-and-plan,implement-and-review}.md` — workflow presets

Copy over symlink because the release directory is versioned: a symlink into `releases/1.8.0/` dangles after a pi upgrade, and the copy won't pick up upstream fixes either — re-copy after upgrading pi if the example changes.

**The stock `model:` lines were stripped** from the four agent defs (they pinned `claude-sonnet-4-5`/`haiku-4-5`). With no `model:` an agent inherits the dispatching session's model, so everything runs on `splash/qwen4-35b-a3b` here. If a hosted provider gets added to `~/.pi/agent/models.json`, put a cheap model back on `scout` first.

## Verification

All against the live server (`serve-qwen4-35b-a3b.sh`, Splash 1.7.6, port 8080), orchestrating model Qwen4 at `--thinking medium`, one-shot `pi -p --no-session` runs from the repo root:

- **Single dispatch:** "use the subagent tool with agent 'scout'..." → scout child read README.md, parent relayed a correct one-sentence summary.
- **Parallel dispatch:** two scouts at once (README models + count of setup scripts) → both correct; **13.2 s wall** for the whole run (`time pi -p ...`). Small read-only tasks stay fast even though the server serves one request at a time at full context (serve script header) — the children's requests are short and queue behind the parent's.
- **Chain dispatch** via the `/scout-and-plan` preset (scout → planner, `{previous}` handoff): plan for adding a `--no-vision` flag to `serve-qwen4-35b-a3b.sh`, **1m49s wall**. Correct on the mechanics — and qualitatively right: the planner verified the scout's claims against the files (the script is zsh, `MMPROJ=` already implements text-only), kept the change to one file, and flagged the setup script's vision assumption as out of scope instead of widening the job.

Not tested: long/agentic children, parallel fan-out at real task size (the 50 KB/task output cap applies; full detail in tool results).

## Server behavior notes

- Subagent children are plain `pi` processes hitting the same `splash` provider — no second server, so the repo's no-concurrent-GPU-jobs rule is untouched; requests just serialize on the one server.

  > **Corrected 2026-12-05:** "requests just serialize" is wrong in both directions for ordinary use — Splash decodes concurrent requests in parallel (aggregate throughput *rises*), but serializes prompt ingestion at long contexts. See Concurrency below. The no-concurrent-GPU-jobs rule still stands (no *second* server).
- The children inherit this repo's `AGENTS.md` (they saw the delegation rules and reasoned about them), so briefs should carry the same context a repo subagent would expect.

## Concurrency: what two subagents do to tok/s

`scripts/bench-concurrent-streams.py` fires N streams at the server at once (Qwen4, Splash 1.7.6, 400 output tokens each, one run per level, 2026-12-05). The two regimes give opposite answers.

### Short prompts (~20 tokens): batching helps

| Concurrent streams | Per-stream gen tok/s | Aggregate tok/s | Worst TTFT |
|---|---|---|---|
| 1 | 118.6 | 117.6 | 0.03 s |
| 2 | 90.6 / 83.7 | 166.0 | 0.12 s |
| 3 | 74.9 / 82.3 / 68.8 | 195.1 | 0.36 s |

Splash decodes concurrent requests in parallel: aggregate throughput *rises* with concurrency (117 → 166 → 195 tok/s) while each stream slows — a lone session's generation drops ~25% with one sibling and ~37% with two. TTFT stays under 0.4 s, so nothing queues at short prompts; the cost is spread as slower decoding for everyone.

### 128k-token prompts: prefill serializes, and batching turns into contention

Same script with `--depth 131072`; each stream's prompt is a distinct rotated slice of the engine bench's pinned corpus, sized with `/tokenize`. The lone run (TTFT 62.2 s, gen 95.2 tok/s) reproduces the 2026-12-04 trial's solo 128k figures (58.8 s, 89.4) within run-to-run variance.

| Concurrent streams | Per-stream TTFT | Per-stream gen tok/s | Wall |
|---|---|---|---|
| 1 | 62.2 s | 95.2 | 66 s |
| 2 | 67.1 / 132.9 s | 33.1 / 88.0 | 137 s |
| 3 | 65.0 / 147.9 / 199.1 s | 35.6 / 51.1 / 91.7 | 203 s |

At this context the KV limit (28 GB, one full 262k context) makes prompt ingestion strictly one-at-a-time: first tokens land ~60 s apart and the level-3 wall is three sequential prefills, so aggregate throughput does *not* rise — it's linear. Decodes still run in parallel, but interleaved with another stream's prefill they fall to 33–57 tok/s (vs 88–95 solo) and recover once that prompt is ingested.

A follow-up run with `--long-output --tokens 9000` (replies forced long enough that the streams actually overlap in decode) pins the steady-state numbers: solo after ingest ~95 tok/s, decoding during another stream's 139 s ingestion ~57 tok/s, and two streams decoding simultaneously ~45–55 tok/s each (back-solved from both streams' averages over a 19 s mutual window — an estimate; per-chunk timestamps would measure it directly).

So the honest summary for a pi setup: **parallel subagents help when their prompts are short (the common agentic case — most requests are re-reads and small turns), and hurt when several long-context requests arrive together** — then each waits its turn for prefill and everyone's decode slows while a 130k prompt goes in. A session mixing both sees mostly the first regime.

Reproduce:

```sh
cd <repo> && python3 scripts/bench-concurrent-streams.py --levels 1,2,3 --tokens 400
# and the long-context regime (minutes of GPU time; sizes prompts from a pinned corpus):
python3 scripts/bench-concurrent-streams.py --depth 131072 --levels 1,2,3 --tokens 400
```

## Decisions

- **No permission gate for now (YOLO).** pi has no built-in approval mode (`docs/security.md`: it "does not ask for approval before every tool call"); the equivalent is a `tool_call`-event extension. The stock example (`examples/extensions/permission-gate.ts`) is purely regex-deterministic. Parked rather than rejected: if unsupervised runs produce a bad command, the shape is a regex floor plus a cheap hosted/classifier model above it — *not* the local 35B, whose requests would serialize behind the very session being gated. Un-park after the first incident.
- **Copied the example instead of vendoring a modified copy** — keeps `diff` against the next release's example trivial.
- **Inherited model for all agents** rather than pinning claude models this machine has no credentials for.

## Reproduce

```sh
cd <repo> && pi -p --no-session "Use the subagent tool with agent 'scout' and task 'Read README.md and report the project name in one sentence.' Then report what the subagent returned."
```

Interactive: start `pi`, then "Run 2 scouts in parallel: ..." or `/implement <query>`.