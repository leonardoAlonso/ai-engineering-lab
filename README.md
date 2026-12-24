# AI Engineering Labs

Hands-on Python labs for learning AI engineering. Each module contains a runnable example and a README with instructions for running it and its tests.

## Modules

| Module | What you'll learn |
| --- | --- |
| [01 · Inference](modules/01-inference/README.md) | Generate text one token at a time using next-token probabilities, greedy decoding, and an end-of-sequence marker. |

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Run commands from the module's directory so `uv` uses that module's Python version and dependencies. The commands below start from the repository root.

```bash
cd modules/01-inference
uv sync --locked
uv run python main.py
uv run pytest
```

