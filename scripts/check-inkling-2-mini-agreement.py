#!/usr/bin/env python3
"""Measures how often llama-server would pick the same next token another engine did.

Neither Splash nor its API exposes token probabilities, so this replays text:

  prompts  --llama URL --file P.json
           renders and tokenizes a fixed prompt set with llama-server
  generate --url URL --file P.json --out G.json [--llama-native]
           greedy continuations from a server whose /v1/completions takes token
           IDs (Splash), or with --llama-native from llama-server, the control
  score    --llama URL --file P.json --generated G.json
           feeds each continuation back to llama-server one token at a time and
           counts how often its top token matches

Run the llama-server control through the same three steps: its score is the
ceiling this method can reach (tokenizing decoded text is not always exact).
Control tokens are missing from decoded text, so where llama-server predicts
one, it is inserted and not counted.
"""
import argparse
import json
import math
import urllib.request

CORPUS_URL = ("https://raw.githubusercontent.com/ggml-org/llama.cpp/"
              "29b52d398b294509746ec0a3f28948a3107c0213/src/llama-model.cpp")
FIRST_CONTROL_ID = 200000
NEW_TOKENS = 300
QUESTIONS = (
    "Write a Python class for a bank account with deposits, withdrawals and a history, then explain it.",
    "Write a Rust function that parses a simple key=value config file, handling comments.",
    "Explain how a hash map resolves collisions, comparing chaining and open addressing.",
    "A train leaves at 14:10 going 80 km/h and another at 14:40 going 110 km/h on the same route. When does the second catch up?",
    "Describe, in flowing prose, a walk through a city market early in the morning.",
    "What are the trade-offs between SQLite and PostgreSQL for a small web application?",
    "Translate into French and then German: 'The meeting was moved to Thursday because the room was double booked.'",
    "Write a bash script that finds the ten largest files under a directory, with safe quoting.",
)
LONG_PROMPT_CHARS = (55_000, 200_000)  # about 19k and 72k tokens


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def tokenize(llama, text):
    return post(llama + "/tokenize", dict(content=text, add_special=False, parse_special=True))["tokens"]


def make_prompts(args):
    with urllib.request.urlopen(CORPUS_URL, timeout=60) as response:
        corpus = response.read().decode("utf-8", "replace")
    questions = [(f"short-{i}", q) for i, q in enumerate(QUESTIONS)]
    questions += [(f"long-{n}", f"{corpus[:n]}\n\nExplain in detail what the last part of this code does.")
                  for n in LONG_PROMPT_CHARS]
    prompts = []
    for index, (name, question) in enumerate(questions):
        rendered = post(args.llama + "/apply-template", dict(messages=[dict(role="user", content=question)]))["prompt"]
        # Open the model's turn here, so the continuation is plain text.
        channel = "<|content_thinking|>" if index % 2 else "<|content_text|>"
        prompts.append(dict(name=name, tokens=tokenize(args.llama, rendered + "<|message_model|>" + channel)))
    with open(args.file, "w") as stream:
        json.dump(prompts, stream)
    print({p["name"]: len(p["tokens"]) for p in prompts})


def generate(args):
    out = {}
    for prompt in json.load(open(args.file)):
        if args.llama_native:
            reply = post(args.url + "/completion", dict(prompt=prompt["tokens"], n_predict=NEW_TOKENS,
                                                        temperature=0, seed=1))
            text, read = reply["content"], reply["tokens_evaluated"]
        else:
            reply = post(args.url + "/v1/completions", dict(model="inkling-2-mini", prompt=prompt["tokens"],
                                                            max_tokens=NEW_TOKENS, temperature=0, seed=1))
            text, read = reply["choices"][0]["text"], reply["usage"]["prompt_tokens"]
        out[prompt["name"]] = text
        print(prompt["name"], "prompt", read, "of", len(prompt["tokens"]), "characters", len(text), flush=True)
    with open(args.out, "w") as stream:
        json.dump(out, stream)


def score(args):
    generated = json.load(open(args.generated))
    totals = {}
    for prompt in json.load(open(args.file)):
        name = prompt["name"]
        context, expected = list(prompt["tokens"]), tokenize(args.llama, generated[name])
        position = matched = scored = inserted = 0
        log_ratio = []
        while position < len(expected):
            reply = post(args.llama + "/completion", dict(prompt=context, n_predict=1, temperature=0,
                                                          cache_prompt=True, return_tokens=True, n_probs=40))
            best = reply["tokens"][0]
            if best >= FIRST_CONTROL_ID and inserted < 20:
                context.append(best)
                inserted += 1
                continue
            wanted = expected[position]
            scored += 1
            if best == wanted:
                matched += 1
            else:
                top = reply["completion_probabilities"][0]["top_logprobs"]
                found = next((t["logprob"] for t in top if t["id"] == wanted), None)
                log_ratio.append(math.inf if found is None else top[0]["logprob"] - found)
            context.append(wanted)
            position += 1
        far = sum(1 for r in log_ratio if r > 1.0)
        group = name.split("-")[0]
        total = totals.setdefault(group, [0, 0, 0])
        total[0] += matched
        total[1] += scored
        total[2] += far
        print(f"{name:12} prompt {len(prompt['tokens']):6}  agree {matched}/{scored}  "
              f"misses over 1 nat {far}  control tokens inserted {inserted}", flush=True)
    for group, (matched, scored, far) in totals.items():
        print(f"TOTAL {group}: {100 * matched / scored:.2f}% of {scored}; misses over 1 nat: {far}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prompts", "generate", "score"))
    parser.add_argument("--llama", default="http://127.0.0.1:8080")
    parser.add_argument("--url")
    parser.add_argument("--llama-native", action="store_true")
    parser.add_argument("--file", required=True)
    parser.add_argument("--out")
    parser.add_argument("--generated")
    args = parser.parse_args()
    {"prompts": make_prompts, "generate": generate, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
