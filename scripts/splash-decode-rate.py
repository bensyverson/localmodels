#!/usr/bin/env python3
"""Tokens per GPU second of Splash's decode, which other CPU work moves far less
than wall-clock speed does.

Usage: splash-decode-rate.py --segment SERVER.log BEFORE.json AFTER.json [--segment ...]

A segment is the requests a server completed between two saved readings of its
/status: curl -s http://127.0.0.1:8080/status > BEFORE.json. Segments are pooled.
Tokens per decode step is the "tok/cycle" of each "Done" line in the server log,
weighted by output tokens; GPU time per step is the change in
model_timing.decode.total_gpu_ms over the change in scheduler.decode_batches.
Run one request at a time, so that a step belongs to one request.
"""
import argparse
import json
import re
import sys

DONE = re.compile(r"Done · request (\d+) · .*?output ([\d,]+) .*?([\d.]+) tok/cycle")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segment", nargs=3, action="append", required=True, metavar=("LOG", "BEFORE", "AFTER"))
    args = parser.parse_args()
    requests = output = steps = gpu_ms = batches = accepted = drafted = 0
    for log, before, after in args.segment:
        with open(before) as a, open(after) as b:
            old, new = json.load(a), json.load(b)
        with open(log) as stream:
            for match in filter(None, map(DONE.search, stream)):
                if old["requests"]["completed"] < int(match[1]) <= new["requests"]["completed"]:
                    tokens = int(match[2].replace(",", ""))
                    requests, output, steps = requests + 1, output + tokens, steps + tokens / float(match[3])
        gpu_ms += new["model_timing"]["decode"]["total_gpu_ms"] - old["model_timing"]["decode"]["total_gpu_ms"]
        batches += new["scheduler"]["decode_batches"] - old["scheduler"]["decode_batches"]
        accepted += new["metrics"]["accepted_draft_tokens"] - old["metrics"]["accepted_draft_tokens"]
        drafted += new["metrics"]["drafted_tokens"] - old["metrics"]["drafted_tokens"]
    if not (steps and gpu_ms and batches and drafted):
        sys.exit("no decode work found in these segments")
    per_step, step_ms = output / steps, gpu_ms / batches
    print(f"requests={requests} output={output} tokens/step={per_step:.2f} gpu_ms/step={step_ms:.1f} "
          f"tokens/gpu_s={1000 * per_step / step_ms:.0f} acceptance={accepted / drafted:.0%}")


if __name__ == "__main__":
    main()
