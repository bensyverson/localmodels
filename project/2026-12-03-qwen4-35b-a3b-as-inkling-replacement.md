# Qwen4 35B-A3B as a replacement for Inkling 2 Mini

2026-12-03. Desk research, hours after release (about 02:00 UTC on December 4). Nothing has been run on our Mac yet.

**Outcome:** worth a trial. It beats Inkling 2 Mini on almost every published agentic and coding benchmark, but every head-to-head number comes from the vendor or from API endpoints, not from our machine. **Splash supports it as of 1.7.6 (2026-12-04)**, with vision and a third-party DFlash2 drafter, so the trial is now job task `SGVXng`. Memory on the 48 GB Mac is the open risk.

> Trial results, 2026-12-04: `2026-12-04-qwen4-splash-trial.md`. Qwen4 was faster at every context length we tried and at least as good on our smoke tests. The memory risk did not materialize: at 256k, both models fit the same 28G cap.

> Corrected 2026-12-04: this doc first said Splash did not support Qwen4 (true of 1.7.5) and parked the trial in `backlog.md`. Splash 1.7.6 shipped Qwen4 the next day; see *Runtime support*.

## The model

From the [upstream card](https://huggingface.co/Qwen/Qwen4-35B-A3B):

- MoE with 35B total parameters and 3B active, plus a 20B n-gram embedding ("Engram") and a 2B MTP head. The BF16 checkpoint is about 57B parameters. 256 experts, 8 routed plus 1 shared. 40 layers: 30 Gated DeltaNet (linear attention) and 10 Qwen Sparse Attention.
- 1M native context. Takes image and video input. Apache 2.0, not gated.
- Thinking is on by default, with `reasoning_effort` set to xhigh, high (the default), low or off.
- The reference tokenizer needs `trust_remote_code` and tiktoken. The card warns that the Jinja template in `tokenizer-compat/` can produce different token IDs. The card doesn't say how tool calls are parsed.
- Recommended sampling with thinking on: temperature 1.0, top-p 0.95, top-k 20, min-p 0.

## Against Inkling 2 Mini

| Benchmark | Qwen4 35B-A3B | Inkling 2 Mini | Source |
|---|---|---|---|
| Artificial Analysis Intelligence Index | 25 (xhigh) | 20 | [AA](https://artificialanalysis.ai/models/comparisons/qwen4-35b-a3b-vs-inkling-2-mini) |
| Terminal-Bench 4.1 | 21.2% | 5.6% | AA |
| AutomationBench-AA | 57.9% | 41.8% | AA |
| FrontierCode-AA 2.0 | 16.1% | 15.1% | AA |
| HLE-Diamond | 11.1% | 15.2% | AA |
| DeepSWE v1.1 | 61.8 | 48.2 | Qwen's chart, transcribed by [cellcog.ai](https://cellcog.ai/blog/qwen4-35b-a3b/) |
| NL2Repo | 51.7 | 41.8 | Qwen's chart |
| APEX Agents v1.1 | 59.0 | 50.9 | Qwen's chart |

- Qwen's chart has Qwen4 winning 11 of its 12 benchmarks and tying GPQA (86.9 each).
- AA shows no coding or agentic index, and no SWE-bench, tool-use or verbosity figures. AA's speeds (238 against 153 tok/s) come from API providers and say nothing about Metal.
- Inkling scored 71.6% on Terminal-Bench 2.1 in Thinking Machines' own report. That's a different version, so it can't be compared with the 4.1 figures above.
- Unsloth's quant evals ([docs](https://unsloth.ai/docs/models/qwen4)): BFCL v3 AST 0.863 at UD-Q4_K_XL and 0.870 at UD-Q8_K_XL. RULER-style scores are 0.98 to 1.0 at 128K for most quants. Unsloth published no Inkling numbers from the same harness.

## Fitting on the 48 GB Mac

- The Metal limit is about 38.3 GB. Inkling on Splash uses `--max-memory 28G` and leaves room for Rust builds (`2026-11-30-splash-trial.md`).
- Unsloth's [GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) sizes: UD-Q4_K_XL 36.2 GB, UD-IQ4_XS 32.0 GB, UD-Q3_K_XL 30.9 GB, and mmproj-F16 0.9 GB. Taken whole, Q4_K_XL plus the projector leaves almost no room for KV cache.
- Unsloth says Engram can keep the n-gram embedding on SSD, and puts 4-bit memory use at 21–25 GB. That would put Qwen4 close to Inkling's footprint. We haven't checked whether Splash or llama.cpp do this by default, or what it costs in speed.
- Unsloth's speeds are on a 128 GB M5 Max: 91 tok/s generating on llama.cpp Metal at Q4_K_XL, and 118 tok/s with MTP drafting. Nobody has reported figures for a 48 GB machine.

## Runtime support

- **Splash 1.7.6** ([release](https://github.com/incoai/splash/releases/tag/1.7.6), 2026-12-04): "adds **Qwen4-35B-A3B** with vision, a **native 1M-token context window (1,048,576 tokens)**, and RadixArk's DFlash2 draft." It is verified on all 22 Unsloth GGUF quants (IQ1_S to Q8_K_XL), on ggml-org's Q4_K_M, Q6_K and Q8_0, and on mlx-community's 3-, 4- and 6-bit builds. Its README recommends `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` and says that quant runs on Macs with 24 GB. That would put it well under our memory limit, but we haven't measured it.
  - The drafter is third-party, [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). incoai has published none of its own.
  - Vendor figures: on an M5 Pro with 64 GB at UD-Q4_K_M, up to 246 tok/s decode, and served requests averaged 149 tok/s on coding. On an M5 Pro with 48 GB using MLX 4-bit, up to 174 tok/s. PPL was 6.5715 against llama.cpp's 6.5466 on the same GGUF.
  - Caveats: MLX `-text` uploads and Unsloth's MLX 4-bit build serve text only. A user on issue #950 says Splash skips the checkpoint's MTP layers (unverified). The release notes don't mention Engram.
  - Before 1.7.6: 1.7.5 refused the model, and a collaborator had promised support "probably a few days" after release (issue #629).
- **llama.cpp:** ggml-org/llama.cpp#33626, merged 2026-12-03, first released in b12969. One code owner's review was still pending when it merged.
- **MLX:** upstream mlx-lm support hasn't merged yet.
- **Known risk:** the Qwen3.5 and 3.6 35B-A3B models had tool-call parser bugs in llama.cpp (#20260, #30118) and OpenCode (#24316). No Qwen4 bugs have been reported yet.

## What a trial would take

Job task `SGVXng`. Run the 2026-11-30 trial again on Splash 1.7.6 or later with Qwen4 in Inkling's place:

1. Start with UD-Q4_K_M, Splash's recommended quant. Load it and record memory with `footprint`, with and without Engram offload, at 256k context.
2. Run `bench-inkling-2-mini-engines.py` to measure speed.
3. Run the ten `--suite code` tasks and a few OpenCode tasks to check tool calls end to end.

The agreement check (`check-inkling-2-mini-agreement.py`) compares engines on one model, so it doesn't apply here. Comparing two models needs task results.
