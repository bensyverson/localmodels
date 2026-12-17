# Backlog

Work decided against, parked rather than dropped in silence. Nothing here is scheduled or blocking — active work lives in `job`. Read it before proposing something that sounds novel; it may already have been weighed and parked.

- **One dated H2 per item:** what it is, why it's parked, and *what would un-park it*.
- **Delete an item when it lands, or when it stops being plausible.** A long list is one nobody reads.
- **Something parked that turns out to be needed becomes a task in `job`** — move it, don't work it from here.

Format: one dated H2 per entry, a headline, then what it is, why it's parked, and the trigger that would revive it.

---

## 2026-11-20 Replace Unsloth's binary with upstream llama.cpp

The llama.cpp Inkling 2 Mini route (a fallback since 2026-11-30, when Splash became the default) runs a third-party, ad-hoc-signed prebuilt (Unsloth's `b12649-mix-c7059d6`) because upstream lacks three things it has: Metal NVFP4 kernels (unslothai#330), chunked Inkling attention (unslothai#385) and the loop-scale fix (#32704). Upstream already loads the same weights from Unsloth's `Mainline_Support/` files. Un-park when all three are in a llama.cpp release; then switch to a source build plus the `Mainline_Support` file, and re-run `bench` and an evaluate against the numbers in `2026-11-20-inkling-2-mini-on-apple-silicon.md`.

## 2026-11-20 Building Unsloth's llama.cpp fork from source

Would make the default route auditable without waiting for upstream. Parked because the fork applies its patches at build time from a pinned list (`scripts/unsloth/pr-set.json`) with its own tooling, which we'd have to replicate and keep in step with a fork that ships several releases a day. The from-source script covers the no-third-party-binaries case at slightly lower quality. Un-park if the prebuilt's checksum or signing ever becomes a concern, or the fork documents a one-command source build.

## 2026-11-20 Unsloth Desktop app instead of the scripts

Would track Unsloth's runtime fixes automatically and add a UI. Parked because the setup depends on three settings that keep it inside the Metal limit (ubatch 256, q8_0 KV, explicit context), and we don't know whether the app exposes them; it also runs as a resident app with PyTorch for training. Un-park if keeping the runtime pin current becomes a chore; check the app's server log against the findings doc's memory and speed tables.

## 2026-11-20 Q8_0 or Q6_K experts on the from-source route

Both measured closer to the original than Q4_K at the same speed, but cost 7–10 GB more memory, which rules out 256k context alongside Rust builds on the 48 GB Mac. Only relevant if the from-source fallback becomes the main route again. Un-park then if Q4_K shows quality problems in real sessions, or on a Mac with more memory.

## 2026-11-20 MXFP4 experts

Metal's native 4-bit format; smallest and fastest to generate, but about 8x Q8_0's drift because MXFP4's 32-wide power-of-two scaling can't represent NVFP4's 16-wide E4M3 scaling. Un-park only if ggml gains a lossless NVFP4-to-MXFP4 path or the model ships in MXFP4.

## 2026-11-20 512k context and raising Metal's memory limit

On Unsloth's runtime, 512k projects to 40.3 GB (ubatch 256), over the ~38.3 GB Metal limit; 384k fits at 34.4 GB. Prompt reading is already ~100–110 tok/s at 64k depth, so filling 512k would take most of an hour anyway. `sudo sysctl iogpu.wired_limit_mb=...` would raise the limit but takes memory from the rest of the system. Un-park when a task needs more than 384k in one session, or on a bigger Mac. (2026-11-24: the `b12649` runtime cut 384k from 34.4 to 30.3 GB, so 512k may now fit; re-measure with `-lv 4` before assuming.)

## 2026-11-20 Image input on the from-source route

The default route serves Unsloth's `mmproj-F16.gguf` for image input (findings doc, finding 11); the from-source fallback still serves text only. Parked because we haven't checked whether the llama.cpp commit that script pins has an `inkling2v` encoder in `tools/mtmd`, and the fallback exists for running without third-party binaries, not for full features. Un-park if the fallback becomes the main route, or once upstream mtmd supports `inkling2v`. Then download the projector in its `download` step, pass `--mmproj` in its serve script, and add the image check from the default `verify`.

## 2026-12-04 Move Inkling 2 Mini off Splash 1.7.4

Qwen4, the default since 2026-12-04, moved to Splash 1.8.0 on 2026-12-10. Inkling's route keeps 1.7.4 and its `splash` link, and the old 1.7.6 and 1.7.8 Qwen runtimes are still installed, so four releases sit side by side. 1.8.0 makes Inkling 2 honor thinking budgets, which is a reason to un-park if that route is used again. Parked because upgrading Inkling would mean re-running its bench and `check-inkling-2-mini-agreement.py` for a route that is no longer the default. Un-park if Inkling becomes the default again, if a Splash fix it needs lands after 1.7.4, or when we prune old runtimes. Then bump `VERSION` and `ASSET_SHA256` in `setup-inkling-2-mini.sh` and re-measure.

## 2026-12-07 Looped Qwen4 as a default option

The T=3 adapter (24.4 MB, `sliderforthewin/Looped-Qwen4-35B-A3B`) runs on our GGUF route through `LOOP_ADAPTER`, but on the 48 GB M5 Pro it is about 1.8x slower on agentic tasks at 128K and 2x at 256K, with no measured quality gain: stock 1.7.8 passed 9/9 agentic, 3/3 planner and 39/40 code checks; T=3 passed 9/9, 3/3 and 37/40. The loop's 72 layer applications against 40 cap per-token speed, and at 256K its KV/state floor pushes 9% of experts to SSD. Parked because the speed penalty needs a quality edge our suite does not show. Un-park if a real workload or a harder suite shows stock failing where T=3 succeeds, if a faster adapter or a fix removes the expert streaming, or on a Mac with enough memory to keep every expert resident. Reproduce with `LOOP_ADAPTER=~/models/Qwen4-35B-A3B/looped-t3 scripts/serve-qwen4-35b-a3b.sh` and `scripts/opencode-task-trial.py --task merge,bugfix,feature,planner`.

## 2026-12-16 Switch Qwen4 from Splash to DankAttn

DankAttn is a Metal 4 engine with a 34.5 GB Qwen4 W4 pack and a measurement-first approach; its published 296 tok/s speculative decode on M5 Ultra is from an experimental build and a 64-core GPU. Parked because our 48 GB M5 Pro has 20 GPU cores and is unverified hardware, rough scaling puts it near or below Splash's ~150 tok/s short-context decode (and Splash already serves 256K in a 28G cap), W4 quality is not shown better than Unsloth UD-Q4_K_M, and a second 34.5 GB pack is tight against 61 GiB free plus its default 40 GB prefix cache. Un-park if a trusted M5 Pro result or our own stopped-server head-to-head (after freeing disk, `DANKATTN_PCACHE=0`) shows a wall-clock or agent-task win, or if fast prefill, long-chat prefix caching or burst editing becomes a real bottleneck. See `2026-12-16-dankattn-qwen4-review.md`.
