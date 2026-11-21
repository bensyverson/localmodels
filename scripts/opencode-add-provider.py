#!/usr/bin/env python3
"""Adds or updates a local OpenAI-compatible model in an OpenCode config.

Merges into the existing config (other providers, plugins and models are kept)
and makes one dated backup per day before the first change.

Usage:
  python3 -I scripts/opencode-add-provider.py CONFIG PROVIDER_ID BASE_URL MODEL_ID NAME CONTEXT [OUTPUT]
Example:
  python3 -I scripts/opencode-add-provider.py ~/.config/opencode/opencode.json \\
      llamacpp http://127.0.0.1:8080/v1 inkling-2-mini "Inkling 2 Mini" 262144
"""

import datetime
import json
import os
import shutil
import sys

DEFAULT_OUTPUT_TOKENS = 16384
SCHEMA = "https://opencode.ai/config.json"


def main():
    if len(sys.argv) not in (7, 8):
        sys.exit(__doc__)
    path, provider_id, base_url, model_id, name, context = sys.argv[1:7]
    output = int(sys.argv[7]) if len(sys.argv) == 8 else DEFAULT_OUTPUT_TOKENS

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
        "name": "llama.cpp (local)",
        "options": {"baseURL": base_url, "apiKey": "local"},
    })
    provider.setdefault("models", {})[model_id] = {
        "name": name,
        "tool_call": True,
        "reasoning": True,
        "temperature": True,
        "limit": {"context": int(context), "output": output},
    }

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"model: {provider_id}/{model_id}")


if __name__ == "__main__":
    main()
