#!/usr/bin/env python3
"""Runs a few small agentic coding tasks through OpenCode against a local model,
so two models (or engines) can be compared end to end, tool calls included.

Usage: opencode-task-trial.py --url http://127.0.0.1:8080/v1 --model MODEL_ID
           --label NAME [--task merge,bugfix,feature] [--work DIR] [--out FILE.jsonl]

Each task gets a fresh folder under --work (default: a temp dir) holding its
starting files and a project opencode.json that defines one provider, "trial",
for MODEL_ID at --url. OpenCode runs once per task (`opencode run --standalone
--auto`), then this script checks the result itself by running a hidden test
file it copies in afterwards, so the model cannot pass by editing the check.

Tasks:
  merge    write merge_intervals() in merge.py plus unittest tests, and run them
  bugfix   fix the planted bug in stats.py so the shipped tests pass
  feature  add a --reverse flag to a two-module CLI, with a test

A smoke test of tool use, not a quality score: one run per task.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

TASKS = {
    "merge": {
        "files": {},
        "prompt": "Create merge.py with a function merge_intervals(intervals) that takes a list of "
                  "[start, end] pairs and returns them merged and sorted. Add test_merge.py with "
                  "unittest tests covering overlaps, touching intervals, empty input and unsorted "
                  "input. Run the tests with python3 -m unittest and fix anything that fails.",
        "check": {
            "check_merge.py": """import unittest
from merge import merge_intervals
class T(unittest.TestCase):
    def test(self):
        self.assertEqual(merge_intervals([[5,6],[1,3],[2,4]]), [[1,4],[5,6]])
        self.assertEqual(merge_intervals([[1,2],[2,3]]), [[1,3]])
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals([[1,10],[2,3]]), [[1,10]])
""",
        },
    },
    "bugfix": {
        "files": {
            "stats.py": '''"""Small statistics helpers."""


def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid] + s[mid + 1]) / 2


def mode(xs):
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)
''',
            "test_stats.py": '''import unittest
from stats import mean, median, mode


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)

    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_mode(self):
        self.assertEqual(mode([1, 2, 2, 3]), 2)
''',
        },
        "prompt": "The tests in test_stats.py fail. Find and fix the bug in stats.py (not in the "
                  "tests), then run python3 -m unittest to confirm everything passes.",
        "check": {
            "check_stats.py": """import unittest
from stats import median
class T(unittest.TestCase):
    def test(self):
        self.assertEqual(median([1,2]), 1.5)
        self.assertEqual(median([10,1,7,3,5,2]), 4.0)
        self.assertEqual(median([5]), 5)
""",
        },
    },
    "feature": {
        "files": {
            "textstat/__init__.py": "",
            "textstat/counting.py": '''def word_counts(text):
    """Returns {word: count} for the lowercase words in text."""
    counts = {}
    for word in text.lower().split():
        word = word.strip(".,;:!?\\"'()")
        if word:
            counts[word] = counts.get(word, 0) + 1
    return counts


def top_words(counts, n):
    """Returns the n most common (word, count) pairs, most common first, ties by word."""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
''',
            "textstat/cli.py": '''import argparse
import sys

from textstat.counting import top_words, word_counts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print the most common words in a file.")
    parser.add_argument("path")
    parser.add_argument("-n", type=int, default=5)
    args = parser.parse_args(argv)
    with open(args.path) as f:
        counts = word_counts(f.read())
    for word, count in top_words(counts, args.n):
        print(f"{count} {word}")


if __name__ == "__main__":
    sys.exit(main())
''',
        },
        "prompt": "Add a --reverse flag to the textstat CLI (python3 -m textstat.cli) that prints "
                  "the n LEAST common words instead, least common first, ties broken alphabetically. "
                  "Put the selection logic in textstat/counting.py as a function bottom_words(counts, n), "
                  "and add unittest tests for it in tests/test_counting.py. Run the tests.",
        "check": {
            "check_feature.py": """import io, os, tempfile, unittest
from contextlib import redirect_stdout
from textstat.counting import bottom_words
from textstat.cli import main
class T(unittest.TestCase):
    def test_fn(self):
        self.assertEqual(bottom_words({"a": 3, "b": 1, "c": 1, "d": 2}, 3), [("b", 1), ("c", 1), ("d", 2)])
    def test_cli(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("x x x y y z")
        out = io.StringIO()
        with redirect_stdout(out):
            main([f.name, "-n", "2", "--reverse"])
        os.unlink(f.name)
        self.assertEqual(out.getvalue().split("\\n")[:2], ["1 z", "2 y"])
""",
        },
    },
}


def write_files(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


def project_config(url, model):
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {"trial": {"npm": "@ai-sdk/openai-compatible", "name": "Trial",
                               "options": {"baseURL": url},
                               "models": {model: {"name": model}}}},
    }


def run_task(name, task, args):
    root = os.path.join(args.work, f"{args.label}-{name}")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    write_files(root, task["files"])
    with open(os.path.join(root, "opencode.json"), "w") as f:
        json.dump(project_config(args.url, args.model), f, indent=2)
    start = time.monotonic()
    agent = subprocess.run(
        ["opencode", "run", "--standalone", "--auto", "-m", f"trial/{args.model}", task["prompt"]],
        # OpenCode finds the project (and its opencode.json) from $PWD, not
        # from the process's working directory.
        cwd=root, env={**os.environ, "PWD": root},
        capture_output=True, text=True, timeout=args.timeout)
    elapsed = time.monotonic() - start
    with open(os.path.join(root, "opencode.log"), "w") as f:
        f.write(agent.stdout + "\n--- stderr ---\n" + agent.stderr)
    write_files(root, task["check"])
    check = subprocess.run([sys.executable, "-m", "unittest", *[c[:-3] for c in task["check"]]],
                           cwd=root, capture_output=True, text=True, timeout=120)
    # The model's own tests, wherever it put them: discover skips folders that
    # are not packages.
    own_tests = sorted(os.path.relpath(os.path.join(d, f), root)
                       for d, _, names in os.walk(root) for f in names
                       if f.startswith("test") and f.endswith(".py"))
    own = subprocess.run([sys.executable, "-m", "unittest", *own_tests],
                         cwd=root, capture_output=True, text=True, timeout=120)
    return {"label": args.label, "task": name, "seconds": round(elapsed, 1),
            "opencode_exit": agent.returncode, "check_passed": check.returncode == 0,
            "all_tests_passed": own.returncode == 0,
            "tests_line": (own.stderr.strip().splitlines() or [""])[-3:], "dir": root}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", default=",".join(TASKS))
    parser.add_argument("--work")
    parser.add_argument("--out")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    args.work = args.work or tempfile.mkdtemp(prefix="opencode-trial-")
    out = open(args.out, "a") if args.out else None
    for name in args.task.split(","):
        result = run_task(name, TASKS[name], args)
        line = json.dumps(result)
        print(line, flush=True)
        if out:
            out.write(line + "\n")


if __name__ == "__main__":
    main()
