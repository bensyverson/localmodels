#!/usr/bin/env python3
"""Adds or updates a local OpenAI-compatible model in an OpenCode config.

Merges into the existing config (other providers, plugins and models are kept)
and makes one dated backup per day before the first change.

Usage:
  python3 -I scripts/opencode-add-provider.py CONFIG PROVIDER_ID BASE_URL MODEL_ID NAME CONTEXT [OUTPUT] [--image] [--provider-name NAME]
  --provider-name is the label OpenCode shows for the provider (default: PROVIDER_ID).
  --image declares image input (the server must load a vision projector, --mmproj).
Example:
  python3 -I scripts/opencode-add-provider.py ~/.config/opencode/opencode.json \\
      splash http://127.0.0.1:8080/v1 inkling-2-mini "Inkling 2 Mini" 262144 --image \\
      --provider-name "Splash (local)"
"""

import datetime
import json
import os
import shutil
import sys

DEFAULT_OUTPUT_TOKENS = 16384
SCHEMA = "https://opencode.ai/config.json"


IMAGE_FLAG = "--image"
NAME_FLAG = "--provider-name"


def main():
    args = sys.argv[1:]
    image = IMAGE_FLAG in args
    args = [a for a in args if a != IMAGE_FLAG]
    provider_name = None
    if NAME_FLAG in args:
        at = args.index(NAME_FLAG)
        if at + 1 == len(args):
            sys.exit(__doc__)
        provider_name = args[at + 1]
        del args[at:at + 2]
    if len(args) not in (6, 7):
        sys.exit(__doc__)
    path, provider_id, base_url, model_id, name, context = args[:6]
    output = int(args[6]) if len(args) == 7 else DEFAULT_OUTPUT_TOKENS

    cfg = {"$schema": SCHEMA}
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        backup = f"{path}.bak-{datetime.date.today():%Y%m%d}"
        if not os.path.exists(backup):
            shutil.copy2(path, backup)
            print(f"backup: {backup}")

    # OpenCode 2.x still accepts the deprecated "provider" key, and only it takes a baseURL.
    provider = cfg.setdefault("provider", {}).setdefault(provider_id, {})
    provider.update({
        "npm": "@ai-sdk/openai-compatible",
        "name": provider_name or provider_id,
        "options": {"baseURL": base_url, "apiKey": "local"},
    })
    model = {
        "name": name,
        "tool_call": True,
        "reasoning": True,
        "temperature": True,
        "limit": {"context": int(context), "output": output},
    }
    if image:
        # OpenCode only passes image attachments to models that declare them.
        model["attachment"] = True
        model["modalities"] = {"input": ["text", "image"], "output": ["text"]}
    provider.setdefault("models", {})[model_id] = model

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"model: {provider_id}/{model_id}")


if __name__ == "__main__":
    main()
