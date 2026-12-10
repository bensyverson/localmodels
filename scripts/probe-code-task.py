#!/usr/bin/env python3
"""Repeats one task of the bench's code suite, to tell a flaky prompt from a
regression.

Usage: probe-code-task.py --task anagrams [--runs 40] [--model ID] [--url URL]

Each run is at temperature 0 with a fresh cache_salt, so Splash does not answer a
repeat from its prefix cache. Tasks and checks are CODE_TASKS in
bench-inkling-2-mini-engines.py.
"""
import argparse
import importlib.util
import pathlib
import re
import sys
import uuid

sys.dont_write_bytecode = True
path = pathlib.Path(__file__).with_name("bench-inkling-2-mini-engines.py")
spec = importlib.util.spec_from_file_location("bench", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=sorted(bench.CODE_TASKS))
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    what, asserts = bench.CODE_TASKS[args.task]
    prompt = f"Write Python: {what}. Reply with one ```python code block containing only the definitions."
    failed = 0
    for _ in range(args.runs):
        reply = bench.chat(args.url, args.model, bench.user(prompt), max_tokens=3000, temperature=0.0,
                           seed=1, cache_salt=str(uuid.uuid4()))
        code = re.findall(r"```(?:python)?\n(.*?)```", reply["text"], re.S)
        failed += not (code and bench.passes(code[-1], asserts))
    print(f"{args.task}: failed {failed} of {args.runs}")


if __name__ == "__main__":
    main()
