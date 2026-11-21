# Inkling 2 Mini on a 48 GB Apple Silicon Mac

2026-11-20. Getting Thinking Machines' Inkling 2 Mini running well enough to use from OpenCode on an M5 Pro with 48 GB.

**Outcome:** Unsloth's own GGUF, unmodified, on Unsloth's prebuilt llama.cpp (release `b12588-mix-c0c3de8`), at 256k context with q8_0 KV cache and ubatch 256. That runs the original NVFP4 expert weights on the GPU: mean KLD 0.0017 against a CPU run of the same weights, ~390 tok/s prompt and ~30 tok/s generation on an empty context, and ~28.4 GB of the ~38.3 GB Metal limit. Set up by `scripts/setup-inkling-2-mini.sh`.

We got there by first building our own route, upstream-adjacent llama.cpp plus re-quantizing the experts, and measuring it. That route survives as `scripts/setup-inkling-2-mini-from-source.sh` (no third-party binaries), and is the fallback.

## Machine and setup

- Mac17,16, Apple M5 Pro, 48 GB unified memory, macOS (Darwin 27.2). llama.cpp reports `MTL0: 38338 MiB free` and `recommendedMaxWorkingSetSize = 40200.90 MB`; GPU allocations past ~38.3 GB fail.
- OpenCode 2.3.2, with a local provider `llamacpp` → `http://127.0.0.1:8080/v1`, model `inkling-2-mini`.
- Measurement tools are the llama.cpp ones named in each table. "KLD" is `llama-perplexity --kl-divergence` against a reference recorded with `--kl-divergence-base`, `-c 1024 -ngl 99`, on ~20k tokens of llama.cpp docs and code (`eval_corpus` in the from-source script, pinned to llama.cpp commit `29b52d3`). The reference is Unsloth's file on the from-source build, whose NVFP4 experts run on the CPU (reference PPL 2.4339 ± 0.047).

## The model

- 26.4B total parameters, 3.4B active per token (Thinking Machines' card; Unsloth's says 26.2B). Mixture of experts: 128 experts, 8 routed per token.
- **Looped**: 24 layers of weights, the middle 12 (6–17) run three times per token, 48 layer applications. Small `loop_*` control tensors mix state between passes.
- Trained end to end in NVFP4. The released checkpoint is ~20 GB of mixed NVFP4 and MXFP8. A BF16 copy would be ~52 GB (26B × 2 bytes; our arithmetic), so there is no "full precision" version to want: the 4-bit weights are the model.
- Apache 2.0, not gated. Context up to 1M per the card. Unsloth recommends temperature 1.0, top-p 1.0, top-k off, min-p 0.

## Findings

### 1. Unsloth's file names don't describe their contents

`Inkling-2-Mini-UD-Q4_K_XL.gguf` contains no Q4_K tensors (`scripts/gguf-inspect.py`):

| Type | Tensors | What they are |
|---|---|---|
| NVFP4 | 40 | experts (`ffn_gate_up_exps`, `ffn_down_exps`) in 20 of 24 layers, each with a per-expert F32 `.scale` |
| Q8_0 | 154 | attention, embeddings, output, and the experts of the other 4 layers |
| BF16 | 32 | attention sink and conv projections |
| F32 | 508 | norms, scales, `loop_*` controls |

The metadata says `general.file_type = 7` (mostly Q8_0). "UD-Q4_K_XL" names a size/quality tier. For this model Unsloth passed the trained NVFP4 experts through untouched.

### 2. Two GGUF layouts, two runtimes

The repo's root files use Unsloth's loop layout (`general.architecture = inkling2`, `loop.core_start/core_end`, 48 logical blocks) and need Unsloth's runtime. `Mainline_Support/*.gguf_file` holds the same tensors byte for byte in upstream's `inkling2_loop` layout (`loop.start/end/count`, 24 blocks); rename to `.gguf`. Unsloth's README for that folder says mainline also needs llama.cpp PR #32704, without which the second and third passes lose their per-expert NVFP4 scales (their PPL 130.43 instead of 7.6531).

What we observed, before we knew about the mainline files:

- Upstream master at `29b52d3` (with #32694, "Inkling 2 Mini") on the root file: `check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`.
- PR #32695 (Unsloth's looped-architecture PR, head `6196d98`) on the root file: `done_getting_tensors: wrong number of tensors; expected 734, got 714`. The PR branch predates #32657 ("load ffn_gate_up_exps scales"); its graph also passed no expert scales to `build_moe_ffn`. Cherry-picking `a1f4222` fixes both.

That patched build's looped passes do apply the scales: the reference run scores PPL 2.43 and the model answers coherently, not the ~130 the #32704 bug produces.

### 3. Upstream Metal can't run NVFP4

ggml has `GGML_TYPE_NVFP4`, but `ggml-metal-device.m` rejects it for matmul and `GET_ROWS` (lines 1532 and 1992 at `29b52d3`), so the experts fall back to the CPU. On the from-source build, `llama-bench -p 4096 -n 128 -ngl 99 -r 1` (ubatch 512, f16 KV) on Unsloth's file: **41.8 tok/s prompt, 19.0 tok/s generation**, with `llama-server` at ~480% CPU. OpenCode's first request is ~11k tokens, so ~4 minutes before the first token.

"NVFP4 is NVIDIA-only" is half true: it's a storage format any processor can decode in software. Blackwell GPUs compute on it in hardware. On Apple GPUs it's just another packing scheme to unpack in a kernel, like Q4_K, and upstream simply has no such Metal kernel. Unsloth's fork does (finding 7).

### 4. The from-source route: re-quantize the experts

`llama-quantize --allow-requantize --tensor-type ffn_down_exps=<t> --tensor-type ffn_gate_up_exps=<t> <src> <out> Q8_0` converts the NVFP4 experts to a type Metal runs. Two side effects we found only after measuring, both fixed in the script:

- **The base type re-quantizes everything eligible.** With base `Q8_0`, the 144 `loop_*` F32 tensors and the 32 BF16 tensors also became Q8_0 (upstream master excludes `.loop_` from quantization; the PR branch predates that rule). Pinning them with `--tensor-type 'loop_=f32' --tensor-type 'attn_sink_proj=bf16' --tensor-type 'conv_proj=bf16'` costs ~85 MB.
- **Half the "Q4_K" experts are Q5_0.** `ffn_down_exps` rows are 1152 wide, not a multiple of the 256-wide K-quant block, so llama-quantize falls back to Q5_0.

First round, all variants with the base-type side effect, measured against the same reference:

| Experts | Size | Mean KLD | 99% KLD | Same top token |
|---|---|---|---|---|
| Q8_0 | 25.8 GiB | 0.0019 | 0.020 | 99.03% |
| Q6_K | 22.1 GiB | 0.0021 | 0.024 | 98.73% |
| Q4_K, uncalibrated | 15.4 GiB | 0.0050 | 0.060 | 97.85% |
| Q4_K, imatrix | 15.4 GiB | 0.0047 | 0.053 | 98.04% |
| MXFP4 | 13.7 GiB | 0.0163 | 0.185 | 96.22% |

Revised (loop, sink and conv tensors at their original types), same reference:

| Experts | Size | Mean KLD | 99% KLD | Same top token |
|---|---|---|---|---|
| Q8_0 | 25.8 GiB | 0.0017 | 0.020 | 98.97% |
| Q4_K, imatrix | 15.5 GiB | **0.0046** | 0.054 | 98.01% |

- **The side effect barely mattered:** Q8_0 drift fell ~12%, and Q4_K's change is inside the error bars (±0.00024). Q4_K's cost is rounding the experts from one 4-bit grid onto another.
- **The importance matrix helped a little:** −6% mean KLD, −11% at the 99th percentile. Calibration works best on high-precision sources; here the source is already 4-bit. Computed with `llama-imatrix -c 1024 -ngl 99` on the Q8_0-experts copy over ~140 KB of other llama.cpp docs and code (`calib_corpus`, disjoint from the eval text); one expert in layer 18 was never routed to (`partial data (99.22%)`).
- **MXFP4**, Metal's native 4-bit format, drifts ~8× Q8_0, because its 32-wide power-of-two scales can't represent NVFP4's 16-wide E4M3 scales.

### 5. Speed barely tracks size

`llama-bench -ub 256 -ngl 99 -p 4096 -n 128 -d 0,16384 -r 2`, f16 KV, first-round variants (tok/s):

| Experts | Prompt @0 | Gen @0 | Prompt @16k | Gen @16k |
|---|---|---|---|---|
| Q8_0 | 390 | 26.1 | 231 | 23.1 |
| Q6_K | 382 | 28.6 | 232 | 26.5 |
| Q4_K | 392 | 28.0 | 219 | 27.0 |
| MXFP4 | 392 | 31.3 | 225 | 24.9 |

> Correction: before measuring, we predicted 4-bit experts would generate ~35–40 tok/s against Q8_0's 26, assuming generation is memory-bandwidth bound. It isn't here: the gain is ~10%. Our hypothesis, not verified, is that 48 layer applications per token make per-layer compute and kernel overhead dominate. Prompt reading is flat across types, and ubatch 512 was no faster than 256 for Q8_0 (387 vs 390).

### 6. Memory: the attention scratch buffer, not the weights

The Metal compute buffer (scratch for one ubatch, rebuilt every step; not a cache) scales with ubatch × context. From-source build, `llama-server ... -lv 4` startup lines (`sched_reserve: MTL0 compute buffer size`, `llama_kv_cache: MTL0 KV buffer size`, `projected to use`):

| Build, model | Context | ubatch | KV | Compute | Projected total |
|---|---|---|---|---|---|
| from-source, Q8_0 experts | 128k | 512 | 4.3 GB f16 | 13.1 GB | ~43 GB, Metal OOM at warmup |
| from-source, Q8_0 experts | 128k | 256 | 4.3 GB f16 | 6.5 GB | 36.8 GB |
| from-source, Q4_K experts | 256k | 256 | 8.4 GB f16 | 13.0 GB | 36.7 GB |
| from-source, Q4_K experts | 256k | 256 | 4.5 GB q8_0 | 13.0 GB | 32.8 GB |
| from-source, Q4_K experts | 384k | 128 | 6.6 GB q8_0 | 9.7 GB | 31.7 GB |
| from-source, Q4_K experts | 512k | 128 | 8.8 GB q8_0 | 13.0 GB | 37.1 GB |

> Correction: during the session we first blamed this buffer on flash attention being disabled. The log says `Flash Attention enabled`. The likelier cause, inferred from the scaling and from the title of Unsloth's fix (unslothai#385, "attention chunked over query rows once the dense rel[ative bias]..."), is a dense relative-position-bias tensor per query × key. We did not read the graph code to confirm.

When the buffers don't fit, the warmup logs `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` but the server still prints `listening on`, and requests fail with `Compute error.` (see `gotchas.md`).

### 7. Unsloth's runtime fixes both problems at the source

Unsloth's fork (`unslothai/llama.cpp`) keeps a pinned patch set applied at build time (`scripts/unsloth/pr-set.json`) instead of merging into its tree, so its `master` source still shows upstream's NVFP4 exclusion. The release `b12588-mix-c0c3de8` (2026-11-20 23:22 UTC) postdates the pins for:

- unslothai#330: Metal NVFP4 `mul_mv`, `mul_mv_id`, `mul_mm`, `mul_mm_id` and `get_rows` kernels
- unslothai#385: Inkling 2 attention chunked over query rows
- unslothai#386: banded flash attention for the sliding-window layers
- unslothai#389: the looped-layer commit `6196d98`, the same as PR #32695

Its macOS arm64 asset is ad-hoc signed (not notarized), sha256 `229def18…ceb8`, matching the release's published digest.

Quality, same reference: **mean KLD 0.0017, 99% 0.021, same top token 99.03%**, identical to the revised Q8_0. Since these are the reference's own weights, 0.0017 is GPU-vs-CPU arithmetic, which also settles what the Q8_0 rows above were measuring.

> Correction: we earlier called Q8_0's 0.0019 "mostly CPU-vs-GPU noise" without evidence; it was ~12% side effect (finding 4). The original weights on the GPU now confirm the remaining 0.0017 is the noise floor.

Speed, `llama-bench -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -p 4096 -n 128 -d 0,16384,65536 -r 2` (tok/s):

| Context depth | Unsloth runtime, ub 256 | Unsloth runtime, ub 512 | From-source revised Q4_K, ub 256 |
|---|---|---|---|
| 0, prompt | **394** | 344 | 371 |
| 0, generation | **30.3** | 28.5 | 26.9 |
| 16k, prompt | **240** | 209 | 224 |
| 16k, generation | **28.4** | 26.1 | 28.1 |
| 64k, prompt | 101 ± 5 | **109** | 105 |
| 64k, generation | 18.5 ± 2.6 | **23.4** | 21.9 |

The banded attention didn't visibly help long contexts. We didn't check when it engages. The ub 256 64k generation row is noisy across its two repetitions.

Memory, `llama-server ... -ctk q8_0 -ctv q8_0 -fa on -lv 4`:

| Context | ubatch | KV | Compute | Projected total |
|---|---|---|---|---|
| 256k | 256 | 4.5 GB | **7.6 GB** | **28.4 GB** |
| 256k | 512 | 4.5 GB | 12.1 GB | 32.9 GB |
| 384k | 256 | 6.6 GB | 11.4 GB | 34.4 GB |
| 512k | 256 | 8.8 GB | 15.2 GB | 40.3 GB, Metal OOM |
| 512k | 512 | 8.8 GB | 24.7 GB | 49.9 GB, Metal OOM |

Against the from-source route at 256k: better quality, equal or faster to 16k, 4.4 GB less memory despite a ~1 GB larger file. Hence the switch.

### 8. Long contexts are slow before they are full

Prompt reading falls as context grows: ~390 tok/s empty, ~240 at 16k, ~100–110 at 64k (both builds, tables above). We didn't measure past 64k. OpenCode re-sends the conversation but llama-server reuses the cached prefix, so each turn pays only for new tokens; still, a 5k-token tool output deep in a session costs about a minute. We chose 256k over 384k for headroom (alongside the user's Rust builds), not speed; `CTX=393216` fits.

### 9. OpenCode

- OpenCode 2.3.2's schema marks `provider` deprecated in favor of `providers`, but only the old form takes `options.baseURL`, so `scripts/opencode-add-provider.py` writes `provider.llamacpp` with `@ai-sdk/openai-compatible`.
- llama-server's default `--jinja` template returns reasoning in `reasoning_content`, separate from the answer; we set `"reasoning": true` on the model.
- Test: `opencode run -m llamacpp/inkling-2-mini "Create a file fizzbuzz.py that prints FizzBuzz for 1 to 15, then run it with python3 and tell me the output."` Passed on every setup we served: 69 s on the from-source Q8_0 setup (64k context), 55 s on the final one. The first request carries ~11k tokens of system prompt and tool definitions; later turns reuse the cached prefix (one follow-up read 36 new tokens on an 11,110-token context).
- Not measured: agentic task quality, or the model card's warning about repetitive reasoning loops. An HN commenter called its Terminal Bench numbers "pretty abysmal".

### 10. Environment: other processes take GPU memory

The first 128k attempt failed with Backblaze's `bzserv` holding a 23 GB memory footprint (`top -o mem`; only ~330 MB resident, the rest compressed). Unified memory means any process's footprint shrinks what Metal can allocate. Backblaze was uninstalled.

## Reproduce

```sh
scripts/setup-inkling-2-mini.sh                  # default route (Unsloth runtime)
scripts/setup-inkling-2-mini.sh bench            # speed, with the server stopped
scripts/setup-inkling-2-mini-from-source.sh      # fallback route
KEEP_INTERMEDIATE=1 EVAL_EXTRA="<other.gguf>" scripts/setup-inkling-2-mini-from-source.sh download evaluate bench
```

The from-source run was verified end to end into scratch directories (fresh clone and build, download, quantize, serve link, OpenCode config, chat request, evaluate, bench); its calibration text came out byte-identical (141,397 bytes) to the session's. The default route was verified by running it for real.

## Open questions

- When #32704 and Unsloth's Metal NVFP4 and chunked-attention patches land upstream, mainline llama.cpp with the `Mainline_Support` files could replace the third-party binary (`backlog.md`).
- Effect of q8_0 KV cache on quality is unmeasured.
- Quality past 64k context, and in real OpenCode sessions, is untested.
- The from-source script's partial-file handling (outputs are written to `*.partial.*` and renamed) has not been exercised by an actual interruption: the test's quantize finished before the kill landed.
