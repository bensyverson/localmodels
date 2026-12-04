#!/usr/bin/env python3
"""Benchmarks a running OpenAI-compatible server, so two engines can be compared.

Usage: bench-inkling-2-mini-engines.py --url http://127.0.0.1:8080 --label NAME
           [--model inkling-2-mini] [--suite gen,depth,code] [--out FILE.jsonl]
           [--window 262144]

Everything is timed on the client from a streamed reply, the same way for every
engine: prompt tok/s = uncached prompt tokens / time to first token, generation
tok/s = (output tokens - 1) / time from first to last token.

Suites:
  gen    four 700-token replies (three code, one prose), seed 1, temperature 1.0
  depth  prompts of about 5k, 20k and 82k tokens, then a follow-up turn on each
  code   ten small functions at temperature 0, checked by running asserts under
         sandbox-exec (no network, writes or signals to other processes). A smoke
         test, not a quality score.
  sweep  (not in the default) prompts of about 0, 64k, 128k and 256k tokens of
         the model's own tokenizer, each with a 400-token reply. Each prompt is
         sized with the server's /tokenize to within 0.5% under its target, so two
         models with different tokenizers read the same number of their own
         tokens. The largest is --window (the server's context limit) less the
         reply and 1024 tokens of room for the chat template.

Each result records the 1-minute load average, since other work moves the numbers.
Run with only the server under test loaded on the GPU.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid

CORPUS_REF = "29b52d398b294509746ec0a3f28948a3107c0213"
CORPUS_FILES = ("src/llama-model.cpp", "convert_hf_to_gguf.py", "common/arg.cpp",
                "src/llama-graph.cpp", "common/chat.cpp")
CHARS_PER_TOKEN = 3.5
DEPTHS = (4096, 16384, 65536)
# The sweep needs about 1M characters: the depth corpus plus four more files.
SWEEP_FILES = CORPUS_FILES + ("ggml/src/ggml-cpu/ops.cpp", "tools/server/server-context.cpp",
                              "tools/mtmd/mtmd.cpp", "tests/test-chat.cpp")
SWEEP_DEPTHS = (0, 65536, 131072, 262144)
SWEEP_OUTPUT = 400

GEN_PROMPTS = {
    "iso8601": "Write a Python function that parses an ISO 8601 date string without any libraries, with docstring and three tests.",
    "intervals": "Write a Rust function that merges overlapping intervals, with unit tests.",
    "btree": "Explain how a B-tree insert splits a full node, with a short example in C.",
    "prose": "Describe, in flowing prose with no lists or code, how a small town might change after a railway arrives.",
}

CODE_TASKS = {
    "merge_intervals": ("merge(intervals) that merges overlapping or touching [start, end] lists and returns them sorted",
                        "assert merge([[8,10],[1,3],[2,6],[10,12]]) == [[1,6],[8,12]]\nassert merge([]) == []"),
    "roman": ("roman_to_int(s) that converts a Roman numeral to an int",
              "assert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('III') == 3"),
    "balanced": ("balanced(s) that returns True if (), [] and {} in s are correctly nested, ignoring other characters",
                 "assert balanced('a(b[c]{d})')\nassert not balanced('(]')\nassert not balanced('((')"),
    "lru": ("a class LRUCache(capacity) with get(key) returning -1 on a miss, and put(key, value)",
            "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; assert c.get(3)==3"),
    "primes": ("primes_below(n) that returns the list of primes less than n",
               "assert primes_below(30)==[2,3,5,7,11,13,17,19,23,29]\nassert primes_below(2)==[]\nassert len(primes_below(100000))==9592"),
    "topo": ("topo_sort(n, edges) over nodes 0..n-1 with (before, after) edges, returning an order, or None on a cycle",
             "o=topo_sort(4,[(0,1),(1,2),(0,3)]); assert o.index(0)<o.index(1)<o.index(2) and o.index(0)<o.index(3) and len(o)==4\nassert topo_sort(2,[(0,1),(1,0)]) is None"),
    "rle": ("rle_encode(s) returning a list of (char, count) tuples, and rle_decode(pairs) reversing it",
            "assert rle_encode('aaabcc')==[('a',3),('b',1),('c',2)]\nassert rle_decode(rle_encode('xxyz'))=='xxyz'\nassert rle_encode('')==[]"),
    "eval_expr": ("evaluate(expr) for a string of non-negative integers, + - * / (integer division truncating toward zero), parentheses and spaces, without using eval",
                  "assert evaluate('2+3*4')==14\nassert evaluate('(2+3)*4')==20\nassert evaluate('7 - 10 / 3')==4\nassert evaluate('(0-7)/2')==-3"),
    "binary_search": ("first_at_least(a, x) returning the first index in sorted list a whose value is >= x, or len(a)",
                      "assert first_at_least([1,3,3,5],3)==1\nassert first_at_least([1,3],9)==2\nassert first_at_least([],1)==0"),
    "anagrams": ("group_anagrams(words) returning a list of groups, each sorted, with the groups sorted",
                 "assert group_anagrams(['tea','tan','ate','nat','bat'])==[['ate','tea'],['bat'],['nat','tan']]"),
}


def chat(base, model, messages, **options):
    """Streams one reply and returns its text, token counts and client timings."""
    body = dict(model=model, messages=messages, stream=True,
                stream_options={"include_usage": True}, **options)
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    content, usage, timings, first, last = [], {}, {}, None, None
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    last = time.monotonic()
                    first = first or last
                content.append(delta.get("content") or "")
    prompt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cache_n", 0))
    output = usage.get("completion_tokens", 0)
    ttft = (first or time.monotonic()) - start
    span = (last - first) if first else 0
    return dict(text="".join(content), prompt_tokens=prompt, cached_tokens=cached, output_tokens=output,
                ttft_s=round(ttft, 2), prompt_tps=round((prompt - cached) / ttft, 1),
                gen_tps=round((output - 1) / span, 1) if span > 0 else None,
                draft_n=timings.get("draft_n"), draft_accepted=timings.get("draft_n_accepted"),
                total_s=round(time.monotonic() - start, 2))


def user(text):
    return [{"role": "user", "content": text}]


def suite_gen(run):
    for name, prompt in GEN_PROMPTS.items():
        run("gen", name, user(prompt), max_tokens=700, temperature=1.0, seed=1)


def corpus(files=CORPUS_FILES):
    parts = []
    for path in files:
        url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{CORPUS_REF}/{path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            parts.append(response.read().decode("utf-8", "replace"))
    return "\n".join(parts)


def suite_depth(run):
    text = corpus()
    for depth in DEPTHS:
        size = int(depth * CHARS_PER_TOKEN)
        if len(text) < size:
            sys.exit(f"corpus too short for depth {depth}")
        # A fresh first line keeps any prefix cache from skipping the work.
        messages = user(f"Session {uuid.uuid4()}\n\n{text[:size]}\n\nSummarize what this code does.")
        first = run("depth", f"{depth}", messages, max_tokens=300, temperature=1.0, seed=1)
        messages += [{"role": "assistant", "content": first["text"] or "(no answer)"},
                     {"role": "user", "content": "Name three functions from it."}]
        run("followup", f"{depth}", messages, max_tokens=200, temperature=1.0, seed=1)


def tokens(base, text):
    """Counts text's tokens with the server's /tokenize (Splash and llama-server)."""
    request = urllib.request.Request(base + "/tokenize", json.dumps({"content": text}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return len(json.loads(response.read())["tokens"])


def fit(base, text, target):
    """Returns a prefix of text within 0.5% under target tokens."""
    size = min(int(target * 3.5), len(text))
    for _ in range(12):
        count = tokens(base, text[:size])
        if target * 0.995 <= count <= target:
            return text[:size]
        if count < target and size == len(text):
            sys.exit(f"sweep corpus too short for {target} tokens")
        size = min(int(size * target * 0.9975 / count), len(text))
    sys.exit(f"could not size a prompt of {target} tokens")


def sweep(base, window):
    def suite_sweep(run):
        text = corpus(SWEEP_FILES)
        for depth in SWEEP_DEPTHS:
            # The largest depth is the window, less the reply and room for the chat template.
            target = min(depth, window - SWEEP_OUTPUT - 1024)
            if depth == 0:
                messages = user(GEN_PROMPTS["intervals"])
            else:
                # A fresh first line keeps any prefix cache from skipping the work.
                body = fit(base, f"Session {uuid.uuid4()}\n\n{text}", target)
                messages = user(f"{body}\n\nSummarize what this code does.")
            # Named for the target, which the window may have capped.
            run("sweep", f"{target}", messages, max_tokens=SWEEP_OUTPUT, temperature=1.0, seed=1)
    return suite_sweep


def passes(code, asserts):
    profile = ("(version 1)(allow default)(deny network*)(deny file-write*)"
               "(deny signal)(allow signal (target same-sandbox))")
    # The code can exit with status 0 before the asserts, so require proof they ran.
    done = uuid.uuid4().hex
    program = f"{code}\n{asserts}\nprint('{done}', flush=True)"
    try:
        result = subprocess.run(["sandbox-exec", "-p", profile, sys.executable, "-I", "-B", "-c", program],
                                capture_output=True, timeout=30, cwd="/")
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0 and done.encode() in result.stdout


def suite_code(run):
    for name, (spec, asserts) in CODE_TASKS.items():
        prompt = f"Write Python: {spec}. Reply with one ```python code block containing only the definitions."
        run("code", name, user(prompt), max_tokens=3000, temperature=0.0, seed=1,
            check=lambda text, a=asserts: bool(blocks := re.findall(r"```(?:python)?\n(.*?)```", text, re.S))
            and passes(blocks[-1], a))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("--suite", default="gen,depth,code")
    parser.add_argument("--out")
    parser.add_argument("--window", type=int, default=262144, help="the server's context limit")
    args = parser.parse_args()
    suites = {"gen": suite_gen, "depth": suite_depth, "code": suite_code, "sweep": sweep(args.url, args.window)}

    def run(suite, name, messages, check=None, **options):
        result = chat(args.url, args.model, messages, **options)
        row = dict(label=args.label, suite=suite, name=name, load=round(os.getloadavg()[0], 1), **result)
        if check:
            row["passed"] = check(result["text"])
        shown = {k: v for k, v in row.items() if k != "text" and v is not None}
        print(json.dumps(shown), flush=True)
        if args.out:
            with open(args.out, "a") as stream:
                stream.write(json.dumps(row) + "\n")
        return result

    for suite in args.suite.split(","):
        suites[suite](run)


if __name__ == "__main__":
    main()
