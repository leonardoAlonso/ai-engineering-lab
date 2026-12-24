# 01 · Inference

This lab implements a text generation loop with a fixed table of next-token probabilities. It runs locally using the Python standard library.

## How generation works

1. `predict_next_token()` looks up possible continuations for the current token in `TRANSITIONS`.
2. `select_next_token()` picks the candidate with the highest probability. This is greedy decoding.
3. `generate()` repeats the lookup and selection until it reaches `<EOS>`, the end-of-sequence marker. The prompt must be a single token listed in `TRANSITIONS`.

For the prompt `Python`, the loop picks `is`, then `powerful`, then `<EOS>`. The returned text is `Python is powerful`. The token count includes the end-of-sequence marker, which is omitted from the returned text. The current implementation stops at `<EOS>` even when `max_new_tokens` is set, and `latency_ms` is fixed at `0`.


## Run the example

The module uses Python 3.9, as specified in [`.python-version`](.python-version). Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and run the commands below from the repository root.

```bash
cd modules/01-inference
uv sync --locked
uv run python main.py
```

The script prints this result.

```text
GenerationResult(text='Python is powerful', generated_tokens=3, latency_ms=0, finish_reason='stop')
```

## Run the tests

Run the test suite from this module's directory.

```bash
uv run pytest
```

[`main.py`](main.py) contains the transition table and generation loop. [`test_inference.py`](test_inference.py) checks the candidates returned for `Python` and the selection of the highest-probability token.
