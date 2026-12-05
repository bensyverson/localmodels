#!/usr/bin/env python3
"""Adds or updates a local OpenAI-compatible model in pi's models.json.

Merges into the existing config (other providers and models are kept)
and makes one dated backup per day before the first change.

Usage:
  python3 -I scripts/pi-add-provider.py CONFIG PROVIDER_ID BASE_URL MODEL_ID NAME CONTEXT [OUTPUT] [FLAGS]
  --provider-name is the label pi shows for the provider (default: PROVIDER_ID).
  --image declares image input (the server must load a vision projector, --mmproj).
  --reasoning declares thinking support; pi then offers thinking levels.
  --thinking-format sets compat.thinkingFormat, the request field pi uses for
    thinking: "qwen" sends top-level enable_thinking plus reasoning_effort,
    which is what Splash's Qwen4 server accepts (it rejects reasoning_effort
    "off"; pi's off level sends enable_thinking false instead).
  --thinking-levels is a JSON object mapping pi thinking levels to the values
    the server accepts. A null hides the level; xhigh and max are offered only
    when mapped to a string. Example: '{"xhigh": "xhigh"}'.
Example:
  python3 -I scripts/pi-add-provider.py ~/.pi/agent/models.json \
      splash http://127.0.0.1:8080/v1 qwen4-35b-a3b "Qwen4 35B-A3B (Splash, 256k)" 262144 16384 \
      --image --reasoning --provider-name "Splash (local)" \
      --thinking-format qwen --thinking-levels '{"xhigh": "xhigh"}'
"""

import datetime
import json
import os
import shutil
import sys

DEFAULT_OUTPUT_TOKENS = 16384
SCHEMA = "https://pi.dev/schemas/models.schema.json"
API = "openai-completions"

IMAGE_FLAG = "--image"
REASONING_FLAG = "--reasoning"
NAME_FLAG = "--provider-name"
FORMAT_FLAG = "--thinking-format"
LEVELS_FLAG = "--thinking-levels"


def take_flag(args, flag):
    if flag not in args:
        return None
    args.remove(flag)
    return True


def take_value(args, flag):
    if flag not in args:
        return None
    at = args.index(flag)
    if at + 1 == len(args):
        sys.exit(__doc__)
    value = args[at + 1]
    del args[at:at + 2]
    return value


def main():
    args = sys.argv[1:]
    image = take_flag(args, IMAGE_FLAG)
    reasoning = take_flag(args, REASONING_FLAG)
    provider_name = take_value(args, NAME_FLAG)
    thinking_format = take_value(args, FORMAT_FLAG)
    thinking_levels = take_value(args, LEVELS_FLAG)
    if len(args) not in (6, 7):
        sys.exit(__doc__)
    path, provider_id, base_url, model_id, name, context = args[:6]
    output = int(args[6]) if len(args) == 7 else DEFAULT_OUTPUT_TOKENS
    if thinking_levels:
        thinking_levels = json.loads(thinking_levels)

    cfg = {"$schema": SCHEMA}
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        backup = f"{path}.bak-{datetime.date.today():%Y%m%d}"
        if not os.path.exists(backup):
            shutil.copy2(path, backup)
            print(f"backup: {backup}")

    provider = cfg.setdefault("providers", {}).setdefault(provider_id, {})
    provider.update({
        "name": provider_name or provider_id,
        "baseUrl": base_url,
        "api": API,
        "apiKey": "local",  # a dummy key; the local server ignores it
    })

    model = {
        "id": model_id,
        "name": name,
        "reasoning": bool(reasoning),
        "input": ["text", "image"] if image else ["text"],
        "contextWindow": int(context),
        "maxTokens": output,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    }
    if thinking_format:
        model["compat"] = {"thinkingFormat": thinking_format}
    if thinking_levels is not None:
        model["thinkingLevelMap"] = thinking_levels

    models = provider.setdefault("models", [])
    for at, existing in enumerate(models):
        if existing.get("id") == model_id:
            models[at] = model
            break
    else:
        models.append(model)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"model: {provider_id}/{model_id}")


if __name__ == "__main__":
    main()