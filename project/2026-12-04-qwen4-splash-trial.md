# Qwen4 35B-A3B against Inkling 2 Mini, both on Splash

2026-12-04. Trial on the 48 GB M5 Pro (20-core GPU), following the plan in `2026-12-03-qwen4-35b-a3b-as-inkling-replacement.md`. Job task `SGVXng`.

> Moved to Splash 1.7.8 on 2026-12-07 and 1.8.0 on 2026-12-10 (`2026-12-10-splash-1.8.0-upgrade.md`); the 1.7.6 figures below stand. The stock upgrade and the Looped Qwen4 trial are in `2026-12-07-splash-1.7.8-looped-qwen4-review.md`.

**Outcome:** Qwen4 was faster than Inkling at every context length we tried: 1.4–1.8x faster generating and 1.8–2.8x faster reading prompts. The gap widens with context. Both fit in the same 28 GB cap at 256k. On our smoke tests it did as well as Inkling or better: 29 of 30 code tasks against 28, and 6 of 6 OpenCode runs each, finished in 42% less total time (71 s against 122 s; no faster on the bugfix task). **Qwen4 is a viable replacement, and was adopted as the default route the same day** (`scripts/setup-qwen4-35b-a3b.sh`, `serve-qwen4-35b-a3b.sh`, model `splash/qwen4-35b-a3b`, port 8080). Inkling 2 Mini's routes remain. Neither server was left running.

> Corrected 2026-12-04, after review: this first said the OpenCode runs finished "in about half the time". By the table they took 42% less time in total, and the bugfix task was a tie.

## What we ran

- **Qwen4:** Splash 1.7.6 (`splash-1.7.6-arm64-macos26.tar.gz`, sha256 `c46573eb…3765`), unpacked into `~/models/runtimes/splash-1.7.6/`. The `splash` link and the Inkling setup were left alone.
  - Model: `unsloth/Qwen4-35B-A3B-GGUF` at `85a51187`, `UD-Q4_K_M` (two parts, 35.2 GB) and `mmproj-BF16.gguf`.
  - Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21` (790 MB, sha256 `50dd263e…dc9d`).
  - Every file matched its Hugging Face LFS sha256. Everything is in `~/models/Qwen4-35B-A3B/`.
- **Inkling:** its default setup, `~/models/Inkling-2-Mini/serve.sh` on Splash 1.7.4. Each run used one server on its own, on port 8080.

```sh
R=$HOME/models/runtimes/splash-1.7.6; M=$HOME/models/Qwen4-35B-A3B
HF_HUB_OFFLINE=1 "$R/python/bin/python3" "$R/install/launcher.py" serve \
  --model local/qwen4-35b-a3b --served-model-name qwen4-35b-a3b \
  --model-dir "$M/UD-Q4_K_M" --mmproj "$M/mmproj-BF16.gguf" --draft-model "$M/dflash2" \
  --max-context 256K --max-memory 28G --idle-release off --port 8080
```

These are the same limits as Inkling's serve script. Splash's startup log reported: weights `original`, KV cache `int8`, activations `bf16`, and it found the model's family from its configuration.

**Conditions:** the sweep ran with 1-minute load averages of 0.1–1.0. The other suites ran at 1.2–4.6, except Inkling's code repeats and OpenCode runs, which weren't recorded. Treat single figures as ±10%: the two sweeps of the same model gave generation speeds up to 10% apart.

## Speed by context

`scripts/bench-inkling-2-mini-engines.py --suite sweep`. Each prompt is sized with the server's `/tokenize` to within 0.5% under its target, in each model's own tokens. Each prompt is a fresh one with no cache, followed by a 400-token reply at temperature 1.0. Each figure is a single run, from the clean pair that ran back to back.

| Context (actual prompt tokens, Inkling / Qwen4) | Prompt tok/s, Inkling / Qwen4 | Time to first token, Inkling / Qwen4 | Generation tok/s, Inkling / Qwen4 |
|---|---|---|---|
| 0 (30 / 35) | n/a | 0.14 s / 0.07 s | 107.5 / **149.7** (1.4x) |
| 64k (65,439 / 65,384) | 1,377 / **2,422** (1.8x) | 47.5 s / 27.0 s | 66.8 / **98.7** (1.5x) |
| 128k (130,720 / 130,490) | 1,065 / **2,219** (2.1x) | 122.8 s / 58.8 s | 58.5 / **89.4** (1.5x) |
| 256k (259,640 / 260,284) | 737 / **2,086** (2.8x) | 352 s / 125 s | 43.9 / **80.3** (1.8x) |

- **Prompt speed falls off far less with Qwen4:** 14% from 64k to 256k, against 46% for Inkling. Qwen4 has only 10 full-attention layers in 40, and those use sparse attention; the rest use linear attention (Gated DeltaNet).
- **The 256k row is the 262,144-token window less the reply and 1,024 tokens of room.** On Qwen4, Splash keeps 253,937 tokens of KV in memory and spills the rest to the SSD cache, so this row includes a little SSD traffic.
- **Text tokenizes differently:** the same characters make about 30% more Inkling tokens than Qwen4 tokens. That's why prompts are sized in each model's own tokens.

Other suites, with all runs pooled: one run of `gen` and three of `code` per model.

| Suite | Inkling | Qwen4 |
|---|---|---|
| `gen`, four 700-token replies, generation tok/s, median (range) | 81 (64–102) | **120** (92–128) |
| `code`, generation tok/s, median (range) | 125 (104–158) | **184** (151–222) |
| `code`, tasks passed | 28 of 30 (`eval_expr` failed twice) | 29 of 30 (`anagrams` failed once) |
| Drafter acceptance, median of `draft_accepted / draft_n` | 0.50 | 0.39 |

- **Qwen4 is faster despite a weaker drafter.** RadixArk's drafter has its guesses accepted less often than incoai's Inkling drafter, so a better Qwen4 drafter could widen the gap further.
- **Qwen4 thinks by default.** Its replies include reasoning tokens (55 for a one-liner), and those count toward every tok/s figure above, as Inkling's do.

## Agentic tasks in OpenCode

`scripts/opencode-task-trial.py` (new; OpenCode 2.3.2, `opencode run --standalone --auto`) ran three tasks, twice per model. After each run, the script copies in a hidden check and runs it, along with the model's own tests. Every hidden check was confirmed to fail on the starting files and to pass with a reference solution.

| Task | Inkling, seconds (run 1, run 2) | Qwen4, seconds (run 1, run 2) |
|---|---|---|
| `merge`: write `merge_intervals` with unittest tests | 27.0, 13.9 | 10.4, 8.0 |
| `bugfix`: fix a planted off-by-one in `median` | 12.8, 7.3 | 12.5, 6.6 |
| `feature`: add `--reverse` across two CLI modules, with tests | 32.0, 29.5 | 17.1, 16.5 |

All 12 runs passed both their hidden check and the model's own tests. Both models left the shipped tests alone in the bugfix task, which the prompt required. We checked this by comparing each run's `test_stats.py` with the original (`cmp`); the script now records this itself as `shipped_tests_untouched`. Tool calls worked on Qwen4 with no parser problems, so the bugs seen in Qwen 3.5 and 3.6 didn't show up here. This is a smoke test, not a quality score: two runs of three easy tasks.

## Memory and disk

- **Footprint:** Qwen4's engine is 25 GB just after loading, 26 GB after the standard suites, and 28 GB after the 256k sweep. Inkling's is also 28 GB after its sweep (`footprint <pid>`). Both stop at the 28G `--max-memory` cap, so at 256k they cost the same.
- **What Qwen4 keeps in memory:** its routed experts (19.2 GB). The 11.5 GB n-gram table in the GGUF's second part stays on the SSD, with a 198 MiB row cache (`--ple-memory auto`). This is the Engram arrangement Unsloth describes. Splash does it by default and gives no sign of it costing speed.
- **One request at a time:** at 256k under 28G, Splash serves one request at a time, as with Inkling. Two at once would need `--max-memory 28808M`.
- **Disk:** the Qwen4 files take 37 GB in `~/models/Qwen4-35B-A3B/`. The volume now has about 42 GB free, and Splash sizes its SSD cache from that (10.5 GiB).

## Image input

The setup script's red-PNG check was answered "Red". This only shows the projector loads and works; it isn't a test of image quality.

## Decision

Qwen4 meets the bar for replacing Inkling as the default on this machine. It is faster everywhere, its smoke-test quality is equal or better, and the vendor and Artificial Analysis benchmarks favor it, Terminal-Bench above all (21.2% against 5.6%). The reasons to wait:

- **Support is one day old.** Splash's support shipped on 2026-12-04, and its drafter comes from a third party (RadixArk), not from incoai. Splash reportedly skips the model's MTP layers; this is unverified.
- **We haven't used it for real yet:** no long agentic sessions, no concurrent requests, no work near 1M context.
- **Switching takes work:** setup and serve scripts for Qwen4, an OpenCode provider entry, and pinning Splash 1.7.6. That would also move Inkling's route to 1.7.6, or keep two runtimes.

> Decided 2026-12-04: the user chose to switch. The default route is `scripts/setup-qwen4-35b-a3b.sh`, with the same limits as this trial. It installs Splash 1.7.6 into its own folder, so Inkling's route keeps 1.7.4 and its `splash` link. Moving Inkling to 1.7.6 is in `backlog.md`.

## How to reproduce

```sh
python3 -I scripts/bench-inkling-2-mini-engines.py --url http://127.0.0.1:8080 --label NAME --model MODEL --suite gen,depth,code
python3 -I scripts/bench-inkling-2-mini-engines.py --url http://127.0.0.1:8080 --label NAME --model MODEL --suite sweep
python3 -I scripts/opencode-task-trial.py --url http://127.0.0.1:8080/v1 --model MODEL --label NAME
```

The models are `inkling-2-mini` and `qwen4-35b-a3b`. The raw JSONL wasn't kept.
