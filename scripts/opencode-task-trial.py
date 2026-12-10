#!/usr/bin/env python3
"""Runs a few small agentic coding tasks through OpenCode against a local model,
so two models (or engines) can be compared end to end, tool calls included.

Usage: opencode-task-trial.py --url http://127.0.0.1:8080/v1 --model MODEL_ID
           --label NAME [--task merge,bugfix,feature] [--work DIR] [--out FILE.jsonl]

Each task gets a fresh folder under --work (default: a temp dir) holding its
starting files and a project opencode.json that defines one provider, "trial",
for MODEL_ID at --url. OpenCode runs once per task (`opencode run --standalone
--auto`), then this script checks the result itself by running a hidden test
file it copies in afterwards, so the model cannot pass by editing the check. It
also runs the model's own tests (a pass needs at least one test, none skipped),
records whether the shipped test files were left as they were, and records a
timeout as a failed row rather than stopping.

Tasks:
  merge    write merge_intervals() in merge.py plus unittest tests, and run them
  bugfix   fix the planted bug in stats.py so the shipped tests pass
  feature  add a --reverse flag to a two-module CLI, with a test
  planner  implement a dependency scheduler with priority, ties and retries

A smoke test of tool use, not a quality score: one run per task.
"""
import argparse
import json
import os
import re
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
    "planner": {
        "files": {},
        "prompt": "Create planner.py with two functions. plan_steps(tasks, done, running=()) "
                  "returns the ids ready to start now: not in done or running, and every dep in "
                  "done. tasks is a list of dicts with id, deps (a list of ids) and priority (an "
                  "int); sort ready ids by priority descending, ties by the task's position in the "
                  "list. run_all(tasks, execute) runs ready tasks one at a time: it calls "
                  "execute(task), which returns True for success and False for failure; a task is "
                  "retried up to 3 attempts total, then marked failed, and tasks that depend on it "
                  "never run. It returns {id: 'done' or 'failed'} for every task that ran (blocked "
                  "tasks are omitted). Add unittest tests covering dependency order, priority and "
                  "tie order, retry success, permanent failure, and a blocked dependent. Run the "
                  "tests.",
        "check": {
            "check_planner.py": """import unittest
from planner import plan_steps, run_all
class T(unittest.TestCase):
    def test_order(self):
        tasks = [
            {"id": "a", "deps": [], "priority": 1},
            {"id": "b", "deps": ["a"], "priority": 9},
            {"id": "c", "deps": [], "priority": 5},
            {"id": "d", "deps": ["a"], "priority": 5},
            {"id": "e", "deps": [], "priority": 5},
        ]
        self.assertEqual(plan_steps(tasks, set()), ["c", "e", "a"])
        self.assertEqual(plan_steps(tasks, {"a"}), ["b", "c", "d", "e"])
        self.assertEqual(plan_steps(tasks, {"a"}, {"c"}), ["b", "d", "e"])
    def test_retry_success(self):
        n = {"n": 0}
        def execute(task):
            n["n"] += 1
            return n["n"] == 2
        self.assertEqual(run_all([{"id": "x", "deps": [], "priority": 1}], execute), {"x": "done"})
        self.assertEqual(n["n"], 2)
    def test_failure_blocks(self):
        calls = []
        def execute(task):
            calls.append(task["id"])
            return task["id"] != "fail"
        tasks = [
            {"id": "fail", "deps": [], "priority": 2},
            {"id": "ok", "deps": [], "priority": 1},
            {"id": "child", "deps": ["fail"], "priority": 0},
        ]
        self.assertEqual(run_all(tasks, execute), {"fail": "failed", "ok": "done"})
        self.assertEqual(calls, ["fail", "fail", "fail", "ok"])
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
    shipped = {rel: text for rel, text in task["files"].items() if os.path.basename(rel).startswith("test")}
    start = time.monotonic()
    try:
        agent = subprocess.run(
            ["opencode", "run", "--standalone", "--auto", "-m", f"trial/{args.model}", task["prompt"]],
            # OpenCode finds the project (and its opencode.json) from $PWD, not
            # from the process's working directory.
            cwd=root, env={**os.environ, "PWD": root},
            capture_output=True, text=True, timeout=args.timeout)
        opencode_exit, log = agent.returncode, agent.stdout + "\n--- stderr ---\n" + agent.stderr
    except subprocess.TimeoutExpired as e:
        opencode_exit, log = "timeout", f"timed out after {args.timeout} s\n{e.stdout or ''}"
    elapsed = time.monotonic() - start
    with open(os.path.join(root, "opencode.log"), "w") as f:
        f.write(log if isinstance(log, str) else log.decode("utf-8", "replace"))
    untouched = all(read(root, rel) == text for rel, text in shipped.items())
    write_files(root, task["check"])
    check_passed, _ = run_tests(root, [c[:-3] for c in task["check"]])
    own_passed, own_summary = run_tests(root, own_test_files(root))
    return {"label": args.label, "task": name, "seconds": round(elapsed, 1),
            "opencode_exit": opencode_exit, "check_passed": check_passed,
            "all_tests_passed": own_passed, "shipped_tests_untouched": untouched,
            "tests_line": own_summary, "dir": root}


def read(root, rel):
    try:
        with open(os.path.join(root, rel)) as f:
            return f.read()
    except OSError:
        return None


def own_test_files(root):
    """The model's own test files, wherever it put them (discover skips folders
    that are not packages), leaving out hidden folders and installed packages."""
    found = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules")]
        found += [os.path.relpath(os.path.join(folder, f), root)
                  for f in names if f.startswith("test") and f.endswith(".py")]
    return sorted(found)


def run_tests(root, targets):
    """Runs unittest on targets; passes only if at least one test ran and none
    failed or was skipped. Parsed from the summary, since unittest exits 0 on zero
    tests before Python 3.12."""
    if not targets:
        return False, ["no test files"]
    try:
        result = subprocess.run([sys.executable, "-m", "unittest", *targets],
                                cwd=root, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, ["tests timed out after 120 s"]
    lines = result.stderr.strip().splitlines()
    ran = re.search(r"^Ran (\d+) tests?", result.stderr, re.M)
    passed = (result.returncode == 0 and ran is not None and int(ran.group(1)) > 0
              and bool(lines) and lines[-1] == "OK")
    return passed, lines[-3:]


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
