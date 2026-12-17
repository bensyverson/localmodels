# DankAttn Qwen4 W4 against our Splash route

2026-12-16. Desk review only: DankAttn was not installed or benchmarked, and the running Splash server on port 8080 was left untouched (it was serving active pi jobs during the check). Machine: Mac mini, Apple M5 Pro, 20-core GPU, 48 GB, macOS 27.2.1.

**Outcome:** not worth switching off Splash now. DankAttn's headline Qwen4 W4 numbers are published on a 64-core-GPU M5 Ultra with 96 GB and an experimental pre-release build; our M5 Pro is not a tested target. On the available evidence, Splash is likely at least as fast for decode on this machine, already serves 256K context in a 28G cap, and is already configured and quality-checked. The possible wins are prefill throughput and DankAttn's long-chat and copy-edit features, none measured on M5 Pro. The idea is parked in `backlog.md`.

## What it is

- **Engine:** [Dankpaws/DankAttn](https://github.com/Dankpaws/DankAttn), a Metal 4 engine in Objective-C++ and Metal with an OpenAI- and Anthropic-compatible server, MIT licensed. Latest release at review: `v2026.12.13` (2026-12-13).
- **Model:** [Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64), Apache 2.0, 34.5 GB pack (`pack-w4g64-cal-dh`): W4-g64 routed experts, W8-g128 dense, 4-bit SSD-resident PLE table, DFlash2 overlay plus MTP drafter, vision sub-pack. About 21.3 GB maps into RAM.
- **Setup and support:** install is a source build (Metal 4, Xcode command line tools, Python 3.11+). `docs/install.md` sizes W4 to a **65,536-token context by default on 32–63 GB Macs**; `--cap` overrides it. W4 maps ~21.7 GB of weights and uses ~2 GB of GPU state at 64K–128K, with measurements of 30.4 GB wired at 32K and 33.5 GB at 128K (hub model card / benchmark provenance).
- **Hardware status:** the README tests M5 Ultra on every merge and some M5 paths; **other Apple Silicon, including M5 Pro, is unverified**. M4 Max had silent wrong greedy output from a cooperative-matrix layout mismatch ([issue #11](https://github.com/Dankpaws/DankAttn/issues/11)); current Qwen4 startup now refuses incompatible BF16 or INT8 layouts, though the README notes the probe does not validate the FP16 layout used by W16 dense kernels. W4's dense weights are W8, not FP16, but our chip has not been through the gate.

## Published numbers and our Splash route

DankAttn figures are from the [2026-12-13 W4 protocol v0.3 run](https://bench.dankpaws.com/run/2026-12-13-qwen4-35b-w4g64-cal-dh-df2-m5-ultra-overnight-085532z.html) (M5 Ultra, 64-core GPU, 96 GB, `--cap 131072`, DFlash2 + 3-gram lookup) and the model card/install docs. Splash figures are our own on the 48 GB M5 Pro from [2026-12-04](2026-12-04-qwen4-splash-trial.md) (1.7.6 wall clock, `scripts/bench-inkling-2-mini-engines.py`) and [2026-12-10](2026-12-10-splash-1.8.0-upgrade.md) (1.8.0 token/GPU second only; quiet-machine wall clock is still open there).

| | DankAttn W4, M5 Ultra 96 GB | Our Splash + Unsloth UD-Q4_K_M + Inco DFlash2, M5 Pro 48 GB |
|---|---|---|
| Speculative decode, short context | 296.1 tok/s median, 110 prompts (`b2d25f3` experimental overnight build) | **149.7 tok/s** generation at 0 context (1.7.6); 1.8.0 gave 153 tokens/GPU s on bench and 166 on agent turns |
| Plain decode | 146.9 tok/s | not measured separately |
| Decode at long context | 130.1 tok/s plain at 100K (144.5 at 1K) | **89.4 at 128K, 80.3 at 256K** (speculative) |
| Prefill | 9,722 tok/s at 8K; 9,080 at 100K | **2,422 at 64K; 2,219 at 128K; 2,086 at 256K** (1.7.6; 1.8.0 1–9% faster) |
| Context in default profile | 65,536 tokens on 32–63 GB Macs; 128K measured at 33.5 GB wired | **262,144 tokens** under a 28G cap; 26–28 GB footprint |
| Quality vs BF16 reference (wikitext-2, 24×512) | KL 0.0865, top-1 88.6%, PPL 6.540 against 6.504 reference | not measured locally; Splash exposes no probabilities for KL |

- **The headline run is experimental.** The 296 tok/s W4 figure is from pre-release `b2d25f3` with overnight defaults. Earlier tagged W4 runs in the changelog were 237.8 tok/s (`v2026.12.05`), 245.4 (`v2026.12.08`) and 261.6 (`v2026.12.10`), so the released path is probably nearer 240–260 tok/s on M5 Ultra.
- **Prime is the better-quality pack but not for this Mac:** KL 0.0208, top-1 94.2% on the 96 GB run, but `docs/install.md` puts Prime at 64 GB+ with a ~63 GB download and ~39.2 GB mapped weights. The 48 GB Mac's recommended pack is W4.
- **No direct quality comparison:** our UD-Q4_K_M route was not KL-scored against BF16, and Splash can't return token logprobs (noted in the Splash trial doc). Both are 4-bit-expert packs, so W4 is not evidence of a quality upgrade; our route passed 9/9 agentic, 3/3 planner and 39/40 code checks on 1.7.8.

## Why Splash is probably as fast or faster here

- **GPU size:** the only DankAttn Qwen4 measurements are on a 64-core GPU; our M5 Pro has 20 GPU cores, about 31% as many, and no M5 Pro result is published.
- **Rough speculative math:** 296.1 tok/s at 2.78 tokens kept per verify round implies ~106 rounds/s, about 9.4 ms/round on M5 Ultra. Scaling linearly to 20/64 cores gives ~30 ms/round, or ~93 tok/s on our chip. Splash 1.8.0 on our M5 Pro already takes 28.1 ms per GPU step at 4.31 tokens/step, about 153 tokens/GPU s. That is an estimate, not a measurement, and the engines could scale differently, but it does not suggest DankAttn would beat Splash in wall-clock decode here.
- **Prefill is the plausible win:** scaled the same way, DankAttn's 9–10K tok/s on M5 Ultra would be ~2.8–3K tok/s here, versus Splash's 2.1–2.4K. That is worth maybe a few percent to a quarter off prompt-reading time, not a clear reason to rebuild the route.
- **Memory/context:** DankAttn's 128K profile already reports 33.5 GB wired, against Splash serving 256K in a 28G cap. Running 256K on DankAttn would need an explicit `--cap 262144` and likely little headroom for builds or other work on a 48 GB mini; the default is only 64K.
- **Disk:** the W4 pack is ~34.5 GB. At review the volume had 61 GiB free and the existing Qwen4 files use 35 GB; both fit only tightly, and DankAttn's default SSD prefix cache has a 40 GB budget (`DANKATTN_PCACHE=0` disables it). Free space first before any trial.
- **Maturity:** the project is fast-moving (338 commits, frequent releases, one issue so far), mostly verified on one Mac Studio, and an M4 Max layout bug caused silently wrong output until a startup guard was added. Treat any run on M5 Pro as needing the hardware check, `vtest`/score, and our smoke suite before trusting it.

## What would make a trial worthwhile

Genuine DankAttn features our Splash route lacks: SSD prefix caching for sub-second long-chat resume (vendor: 227K-token resume 35.7 s → 0.6 s on M5 Ultra), burst speculative editing for copy-heavy edits (vendor: 719–1,055 tok/s on M5 Ultra), Anthropic `/v1/messages`, and multi-lane pools. Splash already covers 256K context, vision, thinking controls, OpenAI-compatible serving, and cached follow-up turns (median 54 ms TTFT on 1.7.7). If long-chat switching or copy-heavy editing becomes a real bottleneck, a controlled trial is reasonable: stop Splash (never alongside GPU work), free ~70 GB disk, install DankAttn's pinned release, pull W4 with `DANKATTN_PCACHE=0`, run the existing bench script against port 8344 at matched context, then `opencode-task-trial.py`; verify the startup guard and vtest first, and compare wall-clock and tokens per GPU second against Splash 1.8.0 on the same quiet machine.

## Sources

- [DankAttn README](https://github.com/Dankpaws/DankAttn), [install/tuning docs](https://github.com/Dankpaws/DankAttn/blob/main/docs/install.md), [support policy](https://github.com/Dankpaws/DankAttn/blob/main/docs/support.md), [CHANGELOG](https://github.com/Dankpaws/DankAttn/blob/main/CHANGELOG.md)
- [Qwen4 W4 model card](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64)
- [W4 benchmark run, 2026-12-13](https://bench.dankpaws.com/run/2026-12-13-qwen4-35b-w4g64-cal-dh-df2-m5-ultra-overnight-085532z.html) and [bench home](https://bench.dankpaws.com/)
- [Issue #11, M4 Max routed-MoE prefill](https://github.com/Dankpaws/DankAttn/issues/11)
- Local: [Qwen4 Splash trial](2026-12-04-qwen4-splash-trial.md), [Splash 1.8.0 upgrade](2026-12-10-splash-1.8.0-upgrade.md), [Looped Qwen4 review](2026-12-07-splash-1.7.8-looped-qwen4-review.md)
