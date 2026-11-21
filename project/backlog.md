# Backlog

Work decided against, parked rather than dropped in silence. Nothing here is scheduled or blocking — active work lives in `job`. Read it before proposing something that sounds novel; it may already have been weighed and parked.

- **One dated H2 per item:** what it is, why it's parked, and *what would un-park it*.
- **Delete an item when it lands, or when it stops being plausible.** A long list is one nobody reads.
- **Something parked that turns out to be needed becomes a task in `job`** — move it, don't work it from here.

Format: one dated H2 per entry, a headline, then what it is, why it's parked, and the trigger that would revive it.

---

## 2026-11-20 Switch Inkling 2 Mini to upstream llama.cpp

We build PR #32695 plus a cherry-pick because upstream master (with #32694) can't load Unsloth's GGUF: it uses different loop metadata keys and expects 48 physical layers. Parked until upstream can load a published Inkling GGUF. Un-park when #32695 (or a successor) merges, or Unsloth re-uploads a file in master's `inkling2_loop` format; then drop the pins in `setup-inkling-2-mini.sh` and re-run `evaluate`.

## 2026-11-20 Q8_0 or Q6_K experts for Inkling 2 Mini

Both measured closer to the original than Q4_K at the same speed (see the findings doc), but cost 7-10 GB more memory, which rules out 256k context alongside Rust builds on the 48 GB Mac. Un-park if Q4_K shows quality problems in real OpenCode sessions, or on a Mac with more memory.

## 2026-11-20 MXFP4 experts

Metal's native 4-bit format; smallest and fastest to generate, but about 8x Q8_0's drift because MXFP4's 32-wide power-of-two scaling can't represent NVFP4's 16-wide E4M3 scaling. Un-park only if ggml gains a lossless NVFP4-to-MXFP4 path or the model ships in MXFP4.

## 2026-11-20 512k context and raising Metal's memory limit

512k with q8_0 KV and ubatch 128 projects to ~37.1 GB of the ~38.3 GB Metal limit, and prompt reading is already ~109 tok/s at 64k depth, so filling it would take most of an hour. `sudo sysctl iogpu.wired_limit_mb=...` would raise the limit but takes memory from the rest of the system. Un-park when a task needs more than 256k in one session, or on a bigger Mac.

## 2026-11-20 Running the original NVFP4 weights on the GPU

Unsloth's file stores the experts in their native NVFP4 format, but ggml's Metal backend doesn't support NVFP4 (`ggml-metal-device.m` rejects it for matmul and get_rows), so they run on the CPU at ~42 tok/s prompt processing. Un-park when ggml adds Metal NVFP4 kernels; then the original file would need no conversion.
