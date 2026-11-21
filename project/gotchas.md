# Gotchas

Project-specific traps that cost real time and that no general rule predicts. Read at session start; append when you hit one.

- **Fix at the source when you can.** A gotcha is a bug report on our tooling, not a permanent fact — if it can be fixed in code, file it in `job` and fix it instead of recording it here.
- **Delete anything that becomes obvious, gets fixed, or stops recurring.** Keep this list short; a long list is one nobody reads.
- **Feedback about `AGENTS.md` itself** — a rule that was wrong, misread, or cost time — goes here too, prefixed `rule:`. It is harvested when the shared rules are reviewed.

Format: one dated H2 headline, then one paragraph. If an entry needs more than that, it's a finding — write it as a dated doc under `project/` and link it from the paragraph.

---

## 2026-11-20 llama-server says "listening" after a Metal out-of-memory

When the KV cache and compute buffers exceed Metal's limit (~38.3 GB on a 48 GB Mac), the warmup pass logs `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)`, yet the server still prints `listening on` and every request then fails with `Compute error.` Grep the log for `Insufficient Memory`, not just for the ready line; the `verify` step of both Inkling setup scripts does this. Details in `2026-11-20-inkling-2-mini-on-apple-silicon.md`.

## 2026-11-20 llama-quantize's base type re-quantizes tensors you didn't name

`--tensor-type` overrides only add to the base type's work: with base `Q8_0` and `--allow-requantize`, every eligible tensor is converted, including small F32/BF16 tensors a model author kept at high precision on purpose (Inkling's `loop_*` controls). Pin those with `--tensor-type '<pattern>=f32'` and diff the result with `scripts/gguf-inspect.py --tensors`.
