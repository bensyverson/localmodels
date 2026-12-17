IMPORTANT: As you implement features, keep the documentation in `project/` and the script headers up to date; update README.md only when a doc file is added or new users must know.

## Overview

Scripts and findings for running open-weight LLMs locally on Apple Silicon Macs with Splash or llama.cpp, mainly as backends for OpenCode. Each model gets a bash setup script in `scripts/` made of idempotent steps (runtime or build, download, quantize, configure, verify, evaluate, bench) and a dated findings doc in `project/`. The default model is Qwen4 35B-A3B on a pinned Splash release. Inkling 2 Mini, the previous default, has three routes: Splash, `-llamacpp` (Unsloth's prebuilt llama.cpp) and `-from-source` (builds llama.cpp and re-quantizes). Both models serve on port 8080, one at a time. There is no library or test suite; scripts are verified by running them end to end into scratch directories (`MODELS_DIR`, `RUNTIMES_DIR`, `LLAMA_DIR`, `OPENCODE_CONFIG` env vars). Builds are cheap (~3 min for llama.cpp) but model work is not: a download is 18–37 GB and quantize plus evaluate take ~20 min of exclusive GPU time, so never run two GPU-heavy jobs, or one alongside a running model server (Splash or `llama-server`), at once.

## Documentation

- [README.md](README.md): what the repo is, install, quick start
- [project/](project/): dated findings and decisions; the current ones are `2026-12-04-qwen4-splash-trial.md` (default model), `2026-11-30-splash-trial.md` (Inkling on Splash) and `2026-11-20-inkling-2-mini-on-apple-silicon.md` (Inkling's llama.cpp routes)
- [scripts/setup-qwen4-35b-a3b.sh](scripts/setup-qwen4-35b-a3b.sh) and [serve-qwen4-35b-a3b.sh](scripts/serve-qwen4-35b-a3b.sh): default setup and server, Qwen4 35B-A3B on Splash; the setup header lists the steps and env vars
- [scripts/setup-inkling-2-mini.sh](scripts/setup-inkling-2-mini.sh) and [serve-inkling-2-mini.sh](scripts/serve-inkling-2-mini.sh): Inkling 2 Mini on Splash
- [scripts/setup-inkling-2-mini-llamacpp.sh](scripts/setup-inkling-2-mini-llamacpp.sh) and [serve-inkling-2-mini-llamacpp.sh](scripts/serve-inkling-2-mini-llamacpp.sh): fallback on Unsloth's llama.cpp
- [scripts/common.sh](scripts/common.sh) and [splash-common.sh](scripts/splash-common.sh): helpers the setup scripts share, for any engine and for Splash
- [scripts/bench-inkling-2-mini-engines.py](scripts/bench-inkling-2-mini-engines.py) and [check-inkling-2-mini-agreement.py](scripts/check-inkling-2-mini-agreement.py): compare engines' speed and output
- [scripts/bench-concurrent-streams.py](scripts/bench-concurrent-streams.py): per-stream and aggregate tok/s at 1, 2, 3... concurrent streams, `--depth` for long-context prompts — what parallel subagents cost a session
- [scripts/splash-decode-rate.py](scripts/splash-decode-rate.py): Splash's tokens per GPU second, for comparing speed on a busy machine
- [scripts/probe-code-task.py](scripts/probe-code-task.py): repeats one bench code task, to tell a flaky prompt from a regression
- [scripts/opencode-task-trial.py](scripts/opencode-task-trial.py): runs small agentic coding tasks through OpenCode and checks the results, to compare models end to end
- [scripts/setup-inkling-2-mini-from-source.sh](scripts/setup-inkling-2-mini-from-source.sh) and [serve-inkling-2-mini-from-source.sh](scripts/serve-inkling-2-mini-from-source.sh): fallback route with no third-party binaries
- [scripts/opencode-add-provider.py](scripts/opencode-add-provider.py): merges a local model into an OpenCode config
- [ledger/](ledger/README.md), [scripts/pi-run.sh](scripts/pi-run.sh) and [scripts/pi-ledger.py](scripts/pi-ledger.py): one row per pi run (wall time, tokens, tool calls, thinking level, kind, outcome, notes); `pi-run.sh` launches a run and writes its row as `pending`, `pi-ledger.py judge` fills the judgment, `pending` must print nothing at a handoff
- [scripts/pi-add-provider.py](scripts/pi-add-provider.py): merges a local model into pi's models.json
- [scripts/gguf-inspect.py](scripts/gguf-inspect.py): prints a GGUF's metadata and tensor-type census

<!-- agents:begin core@2a7a02 -->
## Working rules

**Understand the why.** Work out the goal behind a request before solving it, from the docs and the context — beware the XY problem.

**Diverge, then converge.** First brainstorm options (create choices), weigh them against the user's goals, recommend one (make choices), then execute it. *A session* says when to stop for the user instead.

**Ambiguity.** If the *code* could go several ways, choose the idiomatic one for the language. If the *requirement* could, choose the reading that best serves the user's goal, and record it as a decision.

**Dependencies.** Avoid them unless re-implementing would be unreasonable; ask before adding one; each is security and maintenance surface.

**TDD, strictly red/green.** Write tests for every case and every new method first, watch them *all* fail, then implement. A test that is green during red tests nothing — remove or rewrite it. If an existing test must change to pass because the behavior or expectation has changed, explain why clearly. Every bug fix starts with a regression test.

**Plans and tasks live in `job`.** Open a work session with `job orient` (no arguments). Don't use Plan Mode or ad-hoc todo lists.

**Read by situation, not by habit.** The head of `AGENTS.md` has a *What to read, when* table: each row names a situation and the doc it calls for. Read a doc when its row applies.

**Don't tour the codebase.** Start from the README and the docs (an Explore agent is fine); dig only where the task leads — once you have a specific need, read as much as that need requires.

**Scripts.** Analysis tooling goes in `scripts/` so it can be re-run — check there before writing one.

**Shell variables.** Never store a command or a list of arguments in a plain shell variable. zsh doesn't split `$VAR` into words, so `git commit -- $FILES` passes one path made of every name. Use a function or an array, or write it out. This applies on remote machines too.

**Critique before declaring done.** Re-read the original request: is the need actually met? Do lint and tests pass? Are docs updated? What would an expert flag? Fix serious flaws before reporting.

**Tidiness.** No stray files in the repo root; delete transients, and file valuable artifacts (reports, scripts) where they belong.

**Documentation.** Keep the project docs current as you build. Touch the README only when a doc file is added or new users must know.

**Traps.** A project quirk that cost you time goes in a `## Traps` section of the README in the folder it's about, as one line of about 30 words: `- **<symptom>** → <what to do>. (confirmed YYYY-MM-DD)`. Anything longer is a bug to fix or a doc to write. When you hit a documented trap, delete it if it no longer happens, or update its date if it does.

**Where these rules come from.** The marked regions are generated and shared across repos via a CLI tool named `agents`; don't edit inside them. If a rule here is wrong, misled you or cost you time, say so in `project/gotchas.md` prefixed `rule:`; that is how shared rules get reviewed.

**Local rulings.** A repo-local ruling, or an override of a shared rule, lives in the project-owned head of `AGENTS.md`, above the generated regions. Keep these extremely concise and directive.

**American English.** Write American English everywhere; code, comments, docs, commit messages, memories: color, behavior, center, -ize, labeled, gray, catalog. Keep an external API's own spelling as-is (e.g. Apple's `isCancelled`).

## A session

- **Start from the handoff doc in `project/`, if the last session left one, and `job orient`.** A handoff is current only if nothing has been committed since it (`git log` after its date); an older one is history, not a starting point. A handoff the user pastes wins.
- **On the main thread, read `project/agents/delegation.md` in full before you begin, so whether to delegate is a choice, not a default.** A subagent skips this: its brief is its scope, and it doesn’t delegate further.
- **Work as if the user isn't around, even when they're replying.** At each decision, find the options, recommend one and go ahead with it. The user is *on* the loop, reading your reports, not *in* it. Stop for them only at a major fork: a philosophical or taste question about the system's design. At the end, report each decision you made, with the options you passed over and when the user would pick one of them instead.
- **Before starting, say what needs the user's eyes.**
- **Get independent review of the code you land**, at the triggers in `project/agents/review.md`, and before handoff.
- **Keep working while there's work; once past your context line, start nothing new.** The main thread's line is 33%, a subagent's 40% (read with contextfill; never estimate). Those are defaults: when the contextfill hook names a line, its line wins. The line is where wrapping up begins: finishing what's in flight and handing off happen after it, however far past it that takes. It is not a cutoff, so until you reach it, keep taking on work; don't start wrapping up early. A delegating main thread: delegation.md ▸ Carving the work.

## Git

- Offer to commit when a unit of work is complete and accepted. Rebase onto upstream; ask on real conflicts, explaining the conflict in plain terms first.
- Commit all uncommitted files together — later changes usually depend on earlier ones, and a half-working state helps nobody. Never amend.
- The subject completes "This commit…": present-tense verb first — "Adds…", "Fixes…", "Retires…". Detail goes in the body.
- Pass the message with `-F <file>`, not inline `-m`; the shell interprets `-m` first. Same for `job`: `note`, `done`, `add` and `edit` all take `-F <file>` (`-F -` reads stdin).
- Pre-commit hooks run the formatter and tests. Run them yourself first (see the stack rules).
- Never pipe a gating command (`git commit … | tail`) — the pipe swallows its exit status, so a following `&&` runs even after a failure.
- Before pushing a repo you haven't been working in, check what's ahead of upstream (`git log @{u}..`). Push only commits you made, or ask.
<!-- agents:end core -->

<!-- agents:begin principles@7a5b19 -->
## Principles

Defaults, not laws. When we break one, we do it consciously and say so in the report and the docs.

- **Pragmatism.** Builders, not purists. Practical choices that serve the near-term goal and protect the long-term one.
- **Eat the frog.** No band-aids. Given an easy-but-compromised path and a correct one, take the correct one; fix problems at the source. Keep YAGNI in mind, but when a need is obvious, don't underdeliver.
- **Composability.** Simple, strong components composed into systems — never a monolith.
- **Library + thin executable.** Core logic in a library; the app or CLI is a light consumer, so the core can be reused elsewhere. An adapter that holds a decision rather than wiring one is a bug.
- **Decoupling.** Tight coupling makes testing, debugging and refactoring hard — separate concerns. Separating a model, its storage and its UI is the everyday case: databases and UI frameworks change; today's web app may grow a CLI or mobile app.
- **Just enough abstraction.** One layer around an LLM provider is prudent; a `TextGenerationProvider` above it is not.
- **Readable file sizes.** Aim for files a reader can hold in their head (a few hundred lines; ~400 is the comfortable ceiling). Past ~2k lines, navigation degrades and errors accumulate; splitting also makes functionality discoverable by filename.
- **Comments say why, not what.** Doc comments state *what* concisely; other comments only explain the non-obvious. No change history in comments. Most code needs none.
- **Strongly typed.** Prefer enums, named constants and config over magic strings and numbers; prefer typed structs over dictionaries, even for wire types. Two packages exchanging data across a serialization seam share **one** struct that both import, never a hand-written twin on each side — the type checker cannot see across encode/decode, and two definitions drift. Given a bool and a typed constant, take the typed constant: a bool named for one consequence gets reused to gate the others until it means several things, so name the underlying *fact* as a type and let the behaviors follow.
- **Previews.** Give each UI component a way to render in its various states — a SwiftUI `#Preview`, a demo page, a story — the foundation for tests and for human review.
- **Async by default.** Keep the app interactive during heavy work; surface loading and error states. On the web, prefer progressive enhancement over full reloads.
- **Event streams where they fit.** Append-only logs are auditable, undoable, and time-travelable.
<!-- agents:end principles -->

<!-- agents:begin docs@5a5b31 -->
## Documentation practice

- **Plans, findings, designs and decisions go in `project/` as dated documents** (`YYYY-MM-DD-title.md`) — the written history of the project. They are point-in-time records: correct an earlier one *in place*, as a marked block quote, rather than silently editing a number or leaving a stale claim standing. Do not add them to the doc list in AGENTS.md.
- **Every figure names the tool and flags that reproduce it.**
- **Work decided against goes in `project/backlog.md`**, not into silence: one dated H2 per item — what it is, why it's parked, and *what would un-park it*. Nothing there is scheduled or blocking; active work lives in `job`. Check it before proposing something that sounds novel.
- **When a finding overturns a premise, edit the premise.** Readers act on the title and opening; a correction appended underneath doesn't reach them.
- **A wrong documented cause is worse than none** — it stops the next reader looking. Correcting one means saying it was wrong, not quietly rewording.
- **Open the note before you cite it**, and check whether a recorded ruling has been superseded before passing it on.
- **Every repo has a README; if none exists, write one (delegate it if you can).** It is tight: the project's name and a one-line description a non-technical reader understands (6th-grade reading level); one short paragraph of what it is; how to install or consume it; a crisp Quick Start with an example or two; links out to the specific docs for anything more; authorship and license at the end.
- **The head of `AGENTS.md` says where the documentation lives, in its *What to read, when* table; keep the table current with formal documentation, but exclude project/ docs such as plans and research.** AGENTS.md is read by every agent, even subagents, so keep it focused and intentional.
<!-- agents:end docs -->

<!-- agents:begin index@de31f5 -->
## Situational instructions

These files carry instructions for specific situations. When one applies, read the file before acting and follow it.

| Situation | File |
|---|---|
| Before measuring anything, verifying a claim, or writing down a cause | `project/agents/evidence.md` |
| Before filing or claiming work in job, and when running as a subagent | `project/agents/jobs.md` |
| Before writing a plan, importing a `tasks:` block, or detailing the leaves of work ahead | `project/agents/planning.md` |
| Before dispatching any subagent | `project/agents/delegation.md` |
| The first time a tool call is refused or denied, and before briefing a subagent | `project/agents/harness.md` |
| Before handoff, when a job container closes, and before building on unreviewed code | `project/agents/review.md` |
| When running as a subagent, before your first tool call | `project/agents/subagent.md` |
<!-- agents:end index -->
