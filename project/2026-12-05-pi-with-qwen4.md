# Qwen4 35B-A3B from pi

2026-12-05. Setup on the 48 GB M5 Pro, with pi 1.8.0 (`~/.local/bin/pi`) against the default Qwen4 route: Splash 1.7.6 serving `qwen4-35b-a3b` on port 8080 (`serve-qwen4-35b-a3b.sh`).

**Outcome:** pi works with the Qwen4 server. Pi speaks plain OpenAI chat completions for endpoints like this, so the whole integration is an entry in its `models.json` — no provider extension. Verified end to end: `pi --list-models`, a generation, a tool-call round trip (read a file and report its contents), and thinking off and xhigh.

## Setup

`scripts/pi-add-provider.py` merges a model into pi's models.json (same shape as `opencode-add-provider.py`: keeps other providers and models, one dated backup per day). The Qwen4 setup script grew a matching optional step:

```sh
scripts/setup-qwen4-35b-a3b.sh pi    # writes ~/.pi/agent/models.json
```

The step is **not** part of `all`, like `bench`: the setup script's default flow stays OpenCode-only. It would be a one-line change to add `pi` to the default list if we want fresh installs configured for both.

The model entry it writes: provider `splash` at `http://127.0.0.1:8080/v1`, api `openai-completions`, dummy `apiKey` (`local`; the server ignores auth), `reasoning: true`, image input, context 262144, max output 16384, `compat.thinkingFormat: "qwen"`, `thinkingLevelMap: {"xhigh": "xhigh"}`.

## What the server accepts

Verified 2026-12-05 against the live server with curl, one variable at a time (`-d '{"model":"qwen4-35b-a3b",...}'` to `/v1/chat/completions`):

| Field | Result |
|---|---|
| `reasoning_effort: low / minimal / medium / high / xhigh` | Accepted, thinking on (`reasoning_content` returned, `reasoning_tokens` counted) |
| `reasoning_effort: off` or any other value (`banana`) | Rejected: `invalid reasoning_effort` |
| `enable_thinking: false` (top level) | Accepted; thinking off (0 reasoning tokens) |
| `enable_thinking: true` + `reasoning_effort: low` together | Accepted (the combination pi sends at every non-off level) |
| `max_completion_tokens`, `max_tokens` | Both accepted |
| `store`, `stream` + `stream_options.include_usage` | Both accepted; usage arrives in the final chunk |

Note `/v1/models` lists efforts `low, high, xhigh` only, but `minimal` and `medium` pass validation too. The model card (`2026-12-03-qwen4-35b-a3b-as-inkling-replacement.md`) says `xhigh, high, low or off`; the server disagrees about `off` — thinking off goes through `enable_thinking`, which is exactly pi's `qwen` thinking format.

## Decisions

- **`thinkingFormat: "qwen"`** — pi's auto-detection for this endpoint would pick `openai` (bare `reasoning_effort`), which fails silently here: at the `off` level pi sends no reasoning field, and the server's default keeps thinking on at high — and sending `reasoning_effort: "off"` explicitly is rejected (table above). The qwen format sends `enable_thinking` plus `reasoning_effort`, verified above.
- **`thinkingLevelMap: {"xhigh": "xhigh"}`** — pi offers off/minimal/low/medium/high to any reasoning model and opts into xhigh and max only through the map. The server accepts minimal/low/medium/high as effort values and turns thinking off through `enable_thinking` (all verified above); xhigh is the model's top effort (its benchmark numbers are at xhigh), so it is mapped. `max` stays hidden: it is not in the model card's effort list, and it was not tested.
- **No `samplingParams`** — the server already applies Qwen's recommended defaults (temperature 1.0, top-p 0.95, top-k 20; see the serve script header), and pi sends no sampling fields unless configured, so behavior is identical with nothing to keep in sync. That is Qwen's *thinking-mode* set: at the `off` level the server still uses it, where Qwen publishes temperature 0.7, top-p 0.80 and presence 1.5 for non-thinking. Add `samplingParams` to the model entry if thinking-off quality matters.
- **The step is optional** (not in `all`), per above.

## Verification

- `pi --list-models` shows `splash qwen4-35b-a3b`, 262.1K context, thinking yes, images yes.
- `pi -p --no-session --model splash/qwen4-35b-a3b "Reply with exactly: ok"` → `ok`.
- Tool round trip: asked to read a file containing "The secret phrase is platypus-42." and report it → it used the read tool and answered correctly.
- `--thinking off` and `--thinking xhigh` runs completed without error. That they reached the server is the observation; that `off` truly disables thinking is the direct curl above (0 reasoning tokens), not the pi runs — pi's `-p` output showed no usage figures.
- Not tested: image input through pi, and the Inkling 2 Mini server (`pi-add-provider.py` is generic; the Inkling route would need its own entry). The strawberry riddle answers "3" at both thinking levels — a model-quality quirk, not a setup problem: what the runs show is that both requests were accepted and answered, where a mis-sent `off` would have come back as a server error.