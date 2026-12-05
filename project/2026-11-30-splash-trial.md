# Splash against the Unsloth llama.cpp setup for Inkling 2 Mini

2026-11-30. Trial on the 48 GB M5 Pro (20-core GPU, macOS 27.2.1) from `2026-11-20-inkling-2-mini-on-apple-silicon.md`, prompted by a post about [nanoattention](https://github.com/justrach/nanoattention).

**Outcome:** [Splash](https://github.com/incoai/splash) 1.7.4, with its DFlash2 drafter and our existing model file, generated about 3–4x faster on short prompts (2–3x in the depth suite) and read long prompts 4–6x faster than our setup, and its output matched ours as closely as ours matches itself. **Adopted the same day as the default route** (`scripts/setup-inkling-2-mini.sh`, `serve-inkling-2-mini.sh`, OpenCode provider `splash`, port 8080); the llama.cpp routes are the fallbacks. In the tables below, "our setup" and "llama-server" mean what is now `-llamacpp`.

> Superseded as the default on 2026-12-04: the default model is now Qwen4 35B-A3B on Splash 1.7.6 (`2026-12-04-qwen4-splash-trial.md`). This route, Inkling 2 Mini on Splash 1.7.4, remains as an alternative.

## What we ran

- Splash: release tarball `splash-1.7.4-arm64-macos26.tar.gz` (sha256 `189dd9fc…1b33`), unpacked into `~/models/runtimes/splash-1.7.4/`. Ad-hoc signed, not notarized, like Unsloth's build.
- Drafter: `incoai/Inkling-2-Mini-DFlash2` at `4f9088ea` (990 MB, `model.safetensors` sha256 `217980ab…54ee`), in `~/models/Inkling-2-Mini/dflash2/`.
- Model and projector: the files we already serve. Splash loaded the older `inkling2`-layout `UD-Q4_K_XL` as is.

```sh
R=$HOME/models/runtimes/splash-1.7.4/splash-1.7.4-arm64-macos26; M=$HOME/models/Inkling-2-Mini
HF_HUB_OFFLINE=1 "$R/python/bin/python3" "$R/install/launcher.py" serve \
  --model local/inkling-2-mini --served-model-name inkling-2-mini \
  --model-dir "$M/Inkling-2-Mini-UD-Q4_K_XL.gguf" --mmproj "$M/mmproj-F16.gguf" \
  --draft-model "$M/dflash2" --max-context 256K --max-memory 28G --port 8000
```

`--max-memory 28G` keeps it near our footprint; by default it takes almost the whole GPU limit. Its startup log reported weights `original`, KV cache `int8`, activations `bf16`. llama-server ran from `scripts/serve-inkling-2-mini.sh`, since renamed `serve-inkling-2-mini-llamacpp.sh` (b12649, q8_0 KV).

**Conditions were not quiet.** Rust builds ran throughout, with 1-minute load averages of 7–36. The gaps are far larger than the noise, but treat single figures as ±20%.

## Speed

`scripts/bench-inkling-2-mini-engines.py --url … --label …`, timed on the client the same way for both. llama-server ran first and again after Splash (generation suite only).

Generation, tok/s (median, range):

| Suite | llama-server | Splash |
|---|---|---|
| `code`, ten replies, temperature 0 (load 10–29 and 15–19) | 29 (24–30) | **116** (104–133) |
| `gen`, four replies, temperature 1.0 | 26 (24–28), rerun 23 (21–26) | **79** (61–88) |

The drafter helps code most; the prose prompt gave 61. Splash's `gen` runs also had lighter load (9–14) than llama-server's (12–36), so the `code` row is the fairer one.

By depth (`depth` suite):

| Prompt tokens | Time to first token, llama / Splash | Prompt tok/s, llama / Splash | Generation tok/s, llama / Splash |
|---|---|---|---|
| ~5k | 11.8 s / 3.1 s | 421 / 1609 | 27.5 / 75 |
| ~20k | 60 s / 13.7 s | 341 / 1497 | 27.2 / 73 |
| ~82k | 468 s / 75 s | 174 / 1095 | 22.4 / 46 |

Follow-up turns reused the cached prefix on both (under 1 s to first token). The load during the 82k llama-server prompt was 31, against 19 for Splash.

## Quality

Splash's API returns no token probabilities, so KL divergence can't be run against it. Instead `scripts/check-inkling-2-mini-agreement.py` (`prompts`, then `generate`, then `score`) has each engine write greedy replies of up to 300 tokens to ten prompts (eight short, one 19k tokens, one 72k), then feeds each reply back to llama-server one token at a time and counts how often llama-server's top token matches. llama-server's own replies are the control.

| Prompts | llama-server replies (control) | Splash replies |
|---|---|---|
| Eight short | 98.57% of 2032 | 98.67% of 2098 |
| 19k and 72k tokens | 97.77% of 583 | 97.90% of 571 |
| Misses where llama-server's pick led by over 1 nat | 0 | 0 |

So int8 KV and Splash's kernels show no detectable drift here, including at depth. Limits: greedy only, replies of at most 300 tokens, nothing past 72k, positions where llama-server predicted a control token are not counted, and it measures agreement with our setup, not task quality.

Other checks, all smoke tests:

- Ten small coding tasks with asserts (`--suite code`): both passed 9. Both failed `eval_expr` the same way, reasoning for all 3,000 tokens without answering.
- One OpenCode task (write `merge` and unittest tests, run them), `opencode run --standalone` with a throwaway project config: both produced 9 passing tests. Splash took 31 s, llama-server 98 s. One run each.
- Image input on Splash: the solid red PNG from the setup script's `verify` step was answered "Red".

## Memory and disk

- Splash's engine process had a 22 GB footprint after the benchmark, plus 0.4 GB for its Python server (`footprint <pid>`). We have no like-for-like figure for llama-server: `footprint` reported 7.4 GB, which evidently leaves out most of the model; its projected GPU use is 25.7 GB (2026-11-20 finding 12).
- Splash creates `~/Library/Application Support/Splash` (11 MB) and by default uses up to 32 GiB of temporary SSD cache (`--max-cache-disk`).

## The adopted setup

The serve script adds `--idle-release off` to the command above and listens on 8080. Setup was run end to end into scratch directories (fresh runtime and drafter; model and projector cloned, not downloaded) and then for real; `verify` requires a drafted reply and a correct image answer. One OpenCode task on the real config passed in 26 s. Both engines answer `/health` on the same port, so the setup scripts tell them apart by Splash's `/status`.

## Open points, as of adoption

- Greedy and seeded output varies between runs under the default `--verify-rows auto`.
- By default it frees the weights after 10 idle minutes and reloads on the next request (`--idle-release`; from its docs, not tested); the serve script turns that off.
- Not tested: long real sessions, a context near 256k, concurrent requests, image quality.
- It is a second third-party binary, from a different vendor.

To remove Splash: delete `~/models/runtimes/splash*`, `~/models/Inkling-2-Mini/dflash2` and `~/Library/Application Support/Splash`. Since its adoption that removes the default route, so switch to `serve-llamacpp.sh`.

## nanoattention, not run

Read only. Its headline ~152 tok/s is on a 60-core M3 Ultra with a drafter (about 57–60 without); its server accepts only greedy sampling and buffers replies; an [M5 Max report](https://github.com/justrach/nanoattention/issues/2) of a 3x slowdown was fixed after the v0.3.4 release. Its drafter support follows Splash's.

## Environment: `fseventsd` at 21 GB

During the trial `fseventsd` held a 21 GB footprint. In the hour checked, the OpenCode 2.3.2 background service (`opencode serve --service`) made 225 of 236 new watcher registrations (`log show --last 1h --predicate 'process == "fseventsd"'`), and its log shows it restarting its watcher on `~/.claude/skills` about 8,750 times since 2026-11-20. That it causes the memory growth is a hypothesis, not tested. `timetattle` did not appear among the registrations.
