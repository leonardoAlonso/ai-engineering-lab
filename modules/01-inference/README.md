# 01 · Inference

This lab implements a text generation loop with a fixed table of next-token probabilities. It runs locally using the Python standard library.

## How generation works

1. `predict_next_token()` looks up possible continuations for the current token in `TRANSITIONS`. To generate a continuation, use a prompt that exactly matches a token in the table.
2. `select_next_token()` picks the candidate with the highest probability. This is greedy decoding.
3. `generate()` repeats the lookup and selection until it selects `<EOS>` (the end-of-sequence marker) or reaches `max_new_tokens`. The default budget is 10.

`GenerationResult` includes the prompt and continuation in `text`, the number of appended tokens in `generated_tokens`, and the elapsed generation time in milliseconds in `latency_ms`. The prompt and a selected `<EOS>` do not count toward the budget. The selected `<EOS>` is omitted from the text.

For the prompt `Python`, the budget determines when generation stops.

| `max_new_tokens` | `text` | `generated_tokens` | `finish_reason` |
| --- | --- | ---: | --- |
| 0 | `Python` | 0 | `length` |
| 1 | `Python is` | 1 | `length` |
| 2 | `Python is powerful` | 2 | `length` |
| 3 or more | `Python is powerful` | 2 | `stop` |

Reaching the budget returns `length` immediately. With a budget of 2, the loop returns after appending `powerful`, before looking up its `<EOS>` transition. Empty or space-only prompts and negative budgets raise `ValueError`.

## Run the example

The module uses Python 3.9, as specified in [`.python-version`](.python-version). Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and run the commands below from the repository root.

```bash
cd modules/01-inference
uv sync --locked
uv run python -c 'from main import generate; result = generate("Python"); print(result.text, result.generated_tokens, result.finish_reason)'
```

The example prints the text, generated token count, and finish reason.

```text
Python is powerful 2 stop
```

Running `python main.py` also calls `generate("")` after the successful example, which raises `ValueError`.

## Run the tests

Run the test suite from this module's directory.

```bash
uv run pytest
```

[`main.py`](main.py) contains the transition table and generation loop. [`test_inference.py`](test_inference.py) covers candidate lookup, greedy selection, end-of-sequence handling, token budgets, and invalid inputs. The zero-budget case currently fails because it expects `stop`, while `generate()` returns `length`.
