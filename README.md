# localmodels

Run open AI models on your own Mac, and use them from coding tools like OpenCode.

This repo holds the scripts and notes for getting open-weight language models running well on Apple Silicon Macs with llama.cpp: which files to download, how to convert them so they run fast on the GPU, how to fit them into memory, and how to plug them into OpenCode. Each model gets a setup script and a dated write-up of what we measured.

## Install

You need an Apple Silicon Mac, [Homebrew](https://brew.sh), and:

```sh
brew install uv opencode
```

## Quick start: Inkling 2 Mini

```sh
scripts/setup-inkling-2-mini.sh      # get the runtime and model, configure OpenCode (~5 min, 18 GB download)
~/models/Inkling-2-Mini/serve.sh     # start the local server on port 8080
opencode                             # pick "llama.cpp (local)" → Inkling 2 Mini
```

This uses Unsloth's prebuilt llama.cpp, pinned to one release and checked against its checksum. Run single steps with `scripts/setup-inkling-2-mini.sh <step>`; the script header lists them. Measure speed with the server stopped:

```sh
scripts/setup-inkling-2-mini.sh bench
```

To avoid third-party binaries, `scripts/setup-inkling-2-mini-from-source.sh` builds llama.cpp yourself and converts the model to run on it (~30 min, needs `brew install cmake`). Its quality is slightly lower; the findings doc has the numbers.

## Docs

- [project/2026-11-20-inkling-2-mini-on-apple-silicon.md](project/2026-11-20-inkling-2-mini-on-apple-silicon.md): what we learned setting up Inkling 2 Mini, with every measurement
- [project/2026-11-30-splash-trial.md](project/2026-11-30-splash-trial.md): a trial of Splash, a much faster engine for the same model, not yet adopted
- [scripts/](scripts/): setup, serve and inspection tools

## Author and license

By Ben Syverson. No license has been chosen yet.
