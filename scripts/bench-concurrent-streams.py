#!/usr/bin/env python3
"""Measures per-stream and aggregate tok/s of one server at several concurrency levels.

Usage: bench-concurrent-streams.py [--url http://127.0.0.1:8080]
       [--model qwen4-35b-a3b] [--levels 1,2,3] [--tokens 400]
       [--depth 131072] [--out FILE.jsonl]

Answers "what happens to tok/s when several sessions (or pi subagent children)
hit the same server at once?". At each level, N streams of comparable prompts
are fired at the same instant, each streamed and timed on the client like
bench-inkling-2-mini-engines.py: generation tok/s = (output tokens - 1) /
time from first to last token. A level's aggregate tok/s is the sum of its
streams' output tokens over the wall time from the first stream starting to
the last one finishing, so serialization shows up as a full aggregate and
each stream's tok/s and TTFT, while batching shows up in both.

Prompts differ per stream (six code/prose prompts of similar size) so no
stream rides another's prefix cache. --depth sizes every stream's prompt to
that many of the model's own tokens, from the engine bench's pinned corpus,
rotated per stream so their prefixes never coincide — that tests how the
server handles several long contexts at once (memory, SSD cache, slots),
which short prompts cannot. One warm-up request runs first, outside every
level. Qwen4's reasoning tokens count toward every figure.

Run with only the server under test loaded; the 1-minute load average of each
level is recorded so contention from other work is visible in the output.
"""
import argparse
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.request
import uuid

# Six prompts of comparable size, distinct so prefix caches don't overlap.
PROMPTS = {
    "iso8601": "Write a Python function that parses an ISO 8601 date string without any libraries, with docstring and three tests.",
    "intervals": "Write a Rust function that merges overlapping intervals, with unit tests.",
    "btree": "Explain how a B-tree insert splits a full node, with a short example in C.",
    "prose": "Describe, in flowing prose with no lists or code, how a small town might change after a railway arrives.",
    "quicksort": "Write a Python implementation of quicksort with a one-line comment per step.",
    "fib": "Write a Go function that returns the nth Fibonacci number, iteratively, with a benchmark.",
}


def load_avg():
    return round(os.getloadavg()[0], 2)


def engine_bench():
    """Imports bench-inkling-2-mini-engines.py (dashed name, main-guarded) for corpus/fit."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench-inkling-2-mini-engines.py")
    spec = importlib.util.spec_from_file_location("engine_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def long_prompts(base, depth, count, long_output=False):
    """Returns count (name, prompt) pairs sized to --depth tokens each, on distinct corpus slices."""
    bench = engine_bench()
    text = bench.corpus(bench.SWEEP_FILES)
    # The plain summary ends after a few hundred tokens; with a long output
    # budget the reply must run for minutes so concurrent streams overlap in
    # decode, not just in prefill.
    tail = ("Summarize what this code does. Be exhaustive: walk through every function in "
            "order and write at least several thousand tokens." if long_output
            else "Summarize what this code does.")
    prompts = []
    for i in range(count):
        # Rotate the corpus per stream: same material, but no two streams share
        # a prefix from position 0, so no stream rides another's prefix cache.
        rot = (i * len(text) // max(count, 1)) % len(text)
        body = bench.fit(base, f"Session {uuid.uuid4()}\n\n{text[rot:]}{text[:rot]}", depth)
        prompts.append((f"ctx{depth // 1024}k-{i}", f"{body}\n\n{tail}"))
    return prompts


def chat(base, model, prompt, max_tokens):
    """Streams one reply and returns token counts and client timings."""
    body = dict(model=model, max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                stream=True, stream_options={"include_usage": True})
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    usage, first, last = {}, None, None
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    last = time.monotonic()
                    first = first or last
    prompt_tokens = usage.get("prompt_tokens", 0)
    output = usage.get("completion_tokens", 0)
    span = (last - first) if first else 0
    end = time.monotonic()
    return dict(prompt_tokens=prompt_tokens, output_tokens=output,
                ttft_s=round((first or start) - start, 2),
                gen_tps=round((output - 1) / span, 1) if span > 0 else None,
                start_s=start,  # absolute; the runner makes it relative to the level's t0
                total_s=round(end - start, 2))


def run_level(base, model, prompts, max_tokens):
    """Fires all streams at once; returns their results plus wall-clock bounds."""
    results, errors = [None] * len(prompts), []
    t0 = time.monotonic()

    def worker(i, prompt):
        try:
            r = chat(base, model, prompt, max_tokens)
            r["start_s"] = round(r["start_s"] - t0, 2)
            results[i] = r
        except Exception as e:  # keep the level's other streams' numbers usable
            errors.append(f"stream {i}: {e}")

    threads = [threading.Thread(target=worker, args=(i, p))
               for i, (_, p) in enumerate(prompts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    return results, errors, wall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--levels", default="1,2,3", help="comma-separated stream counts")
    ap.add_argument("--tokens", type=int, default=400, help="max output tokens per stream")
    ap.add_argument("--depth", type=int, default=0, help="size every prompt to this many tokens (0 = short prompts)")
    ap.add_argument("--long-output", action="store_true",
                    help="with --depth, demand an exhaustive multi-thousand-token reply so streams overlap in decode")
    ap.add_argument("--out", help="append one JSON line per stream to this file")
    args = ap.parse_args()

    prompts = list(PROMPTS.items())
    levels = [int(x) for x in args.levels.split(",")]
    if max(levels) > len(prompts):
        sys.exit(f"--levels up to {max(levels)} needs at least that many prompts")

    print(f"# {time.ctime()}  {sys.argv[0]} --url {args.url} --model {args.model} "
          f"--levels {args.levels} --tokens {args.tokens} --depth {args.depth}")
    # Warm-up outside every level: settles speculative decoding and disk caches.
    warm = chat(args.url, args.model, prompts[0][1], 64)
    print(f"# warm-up: {warm['output_tokens']} tokens, {warm['total_s']} s\n")

    out = open(args.out, "a") if args.out else None
    for level in levels:
        batch = long_prompts(args.url, args.depth, level, args.long_output) if args.depth else prompts[:level]
        results, errors, wall = run_level(args.url, args.model, batch, args.tokens)
        total_out = sum(r["output_tokens"] for r in results if r)
        span = max((r["start_s"] + r["total_s"] for r in results if r), default=0) - \
            min((r["start_s"] for r in results if r), default=0)
        agg = round(total_out / span, 1) if span > 0 else None
        print(f"## concurrency {level}  (load 1m {load_avg()}, wall {wall:.1f} s)")
        for (name, _), r in zip(batch, results):
            if not r:
                print(f"  {name:10s} ERROR")
                continue
            row = dict(level=level, name=name, load_1m=load_avg(), wall_s=round(wall, 1), **r)
            print(f"  {name:10s} {r['prompt_tokens']:6d}->{r['output_tokens']:4d} tok  TTFT {r['ttft_s']:6.1f} s  "
                  f"gen {r['gen_tps']:6.1f} tok/s  total {r['total_s']:6.1f} s  (start +{r['start_s']} s)")
            if out:
                out.write(json.dumps(row) + "\n")
        print(f"  aggregate {agg} tok/s over {total_out} tokens\n")
        for e in errors:
            print(f"  ! {e}")
    if out:
        out.close()


if __name__ == "__main__":
    main()