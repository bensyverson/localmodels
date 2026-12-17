# localmodels

Run open AI models on your own Mac, and use them from coding tools like OpenCode or pi.

This repo holds the scripts and notes for getting open-weight language models running well on Apple Silicon Macs, with Splash or llama.cpp: which files to download, how to convert them so they run fast on the GPU, how to fit them into memory, and how to plug them into coding tools like OpenCode and pi. Each model gets a setup script and a dated write-up of what we measured.

## Install

You need an Apple Silicon Mac, [Homebrew](https://brew.sh), and:

```sh
brew install uv opencode
```

## Quick start: Qwen4 35B-A3B (the default)

```sh
scripts/setup-qwen4-35b-a3b.sh       # get Splash and the model, configure OpenCode (~37 GB download)
~/models/Qwen4-35B-A3B/serve.sh      # start the local server on port 8080
opencode                             # pick "Splash (local)" → Qwen4 35B-A3B
scripts/setup-qwen4-35b-a3b.sh pi    # optional: also configure pi (~/.pi/agent/models.json)
```

This uses [Splash](https://github.com/incoai/splash), pinned to one release and checked against its checksum. It needs an M3 or newer and macOS 26.4 or newer; the settings were sized on a 48 GB Mac. Run single steps with `scripts/setup-qwen4-35b-a3b.sh <step>`; the script header lists them. Measure speed with `scripts/setup-qwen4-35b-a3b.sh bench`.

## Inkling 2 Mini (the previous default)

```sh
scripts/setup-inkling-2-mini.sh      # get Splash and the model, configure OpenCode (~5 min, 19 GB download)
~/models/Inkling-2-Mini/serve.sh     # start the local server on port 8080
opencode                             # pick "Splash (local)" → Inkling 2 Mini
```

Both models use port 8080, so only one server runs at a time: stop one (`pkill -f 'server\.server'`) before starting the other. Inkling keeps its own Splash release, so setting up one never changes the other.

Two Inkling fallbacks run on llama.cpp. `scripts/setup-inkling-2-mini-llamacpp.sh` uses Unsloth's prebuilt llama.cpp (slower; serve with `~/models/Inkling-2-Mini/serve-llamacpp.sh` and pick "llama.cpp (local)"). To avoid third-party binaries, `scripts/setup-inkling-2-mini-from-source.sh` builds llama.cpp yourself and converts the model to run on it (~30 min, needs `brew install cmake`). Its quality is slightly lower; the findings doc has the numbers.

## Docs

- [project/2026-11-20-inkling-2-mini-on-apple-silicon.md](project/2026-11-20-inkling-2-mini-on-apple-silicon.md): what we learned setting up Inkling 2 Mini, with every measurement
- [project/2026-11-30-splash-trial.md](project/2026-11-30-splash-trial.md): why Splash is the default, with its speed and quality measurements
- [project/2026-12-04-qwen4-splash-trial.md](project/2026-12-04-qwen4-splash-trial.md): Qwen4 35B-A3B against Inkling 2 Mini on Splash, with speed by context length
- [project/2026-12-05-pi-with-qwen4.md](project/2026-12-05-pi-with-qwen4.md): running Qwen4 from pi, and what the server accepts
- [project/2026-12-07-splash-1.7.8-looped-qwen4-review.md](project/2026-12-07-splash-1.7.8-looped-qwen4-review.md): Splash 1.7.7/1.7.8 changes and the Looped Qwen4 option, against Qwen's guidance
- [project/2026-12-10-splash-1.8.0-upgrade.md](project/2026-12-10-splash-1.8.0-upgrade.md): the move to Splash 1.8.0 and Inco's drafter, and how to go back
- [project/2026-12-16-splash-1.8.2-upgrade.md](project/2026-12-16-splash-1.8.2-upgrade.md): the move to Splash 1.8.2, paired benches and the concurrency checks
- [project/2026-12-16-dankattn-qwen4-review.md](project/2026-12-16-dankattn-qwen4-review.md): desk review of DankAttn Qwen4 W4 against our Splash route
- [scripts/](scripts/): setup, serve and inspection tools

## Traps

- **`opencode run` says "Model unavailable" for a model in the project's `opencode.json`** → OpenCode finds the project from `$PWD`, not the working directory; set `PWD` when launching it from a script. (confirmed 2026-12-04)
- **Splash refuses to start with "already serving" after a killed server** → if the old PID is gone and the port is free, remove `~/Library/Application Support/Splash/runtime/serve-<port>.json`. (confirmed 2026-12-07)

## Author and license

By Ben Syverson. MIT licensed; see [LICENSE](LICENSE).
