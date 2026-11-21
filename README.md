# localmodels

Run open AI models on your own Mac, and use them from coding tools like OpenCode.

This repo holds the scripts and notes for getting open-weight language models running well on Apple Silicon Macs with llama.cpp: which files to download, how to convert them so they run fast on the GPU, how to fit them into memory, and how to plug them into OpenCode. Each model gets a setup script and a dated write-up of what we measured.

## Install

You need an Apple Silicon Mac, [Homebrew](https://brew.sh), and:

```sh
brew install cmake uv opencode
```

## Quick start: Inkling 2 Mini

```sh
scripts/setup-inkling-2-mini.sh      # build llama.cpp, download, quantize, configure OpenCode (~30 min)
~/models/Inkling-2-Mini/serve.sh     # start the local server on port 8080
opencode                             # pick "llama.cpp (local)" → Inkling 2 Mini
```

Run single steps with `scripts/setup-inkling-2-mini.sh <step>`; the script header lists them. To measure quality and speed yourself:

```sh
KEEP_INTERMEDIATE=1 scripts/setup-inkling-2-mini.sh download evaluate bench
```

## Docs

- [project/2026-11-20-inkling-2-mini-on-apple-silicon.md](project/2026-11-20-inkling-2-mini-on-apple-silicon.md): what we learned setting up Inkling 2 Mini, with every measurement
- [scripts/](scripts/): setup, serve and inspection tools

## Author and license

By Ben Syverson. No license has been chosen yet.
