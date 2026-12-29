# 02 · Agent Context Manager

This lab explores how to build a reusable Python library that helps AI agents manage context across different large language model (LLM) providers.

The lab uses Python 3.14, as pinned in [`.python-version`](.python-version).

## The problem

On every turn, an agent sends the model its instructions, the full conversation history, tool definitions, and tool results. As the conversation grows, the agent spends more tokens on each request just to resend earlier information.

The model's context window must accommodate both the input and the response. If the agent skips the token budget check, it may only discover that the request is too large when the provider rejects it. Trimming the oldest messages can free up space, but it can also discard a constraint the user gave at the start of the conversation.

When each agent implements its own provider-specific rules, switching models requires updating those rules in several places. Production failures are also harder to diagnose when developers can't see how many tokens each part of the request used or how many the agent reserved for the response.

## Model limits

[`ModelCapabilities`](src/_02_agent_context_manager/domain/models.py) describes the model and its token limits.

| Field | Meaning |
| --- | --- |
| `provider` | Name of the LLM provider |
| `model_id` | Model identifier in the provider's catalog |
| `context_window` | Total number of tokens available for input and output |
| `max_output_tokens` | Maximum number of tokens the model can generate in one response |
| `tokenizer_id` | Identifier of the tokenizer used to count tokens |

For example, if the context window holds 16,500 tokens and the agent reserves 1,000 for the response, **15,500 tokens remain** for instructions, conversation history, tool definitions, and tool results.

### Validation rules

When you create a `ModelCapabilities` instance, `__post_init__` raises `ValueError` if any of these rules fail.

- `provider`, `model_id`, and `tokenizer_id` must each contain at least one non-whitespace character. The model rejects `None`, empty strings, and strings containing only spaces or tabs.
- `context_window` and `max_output_tokens` must both be positive.
- `max_output_tokens` must be less than or equal to `context_window`.

The output limit is a ceiling. If it equals the context window, the configuration is valid, but reserving the entire limit would leave no room for input.

## Why is `ModelCapabilities` a Value Object?

In domain-driven design, a Value Object is defined by its attributes. The `model_id` identifies a model in the provider's catalog, but the same model can have different limits over time.

The frozen dataclass generates equality and hashing from all five fields. Two `ModelCapabilities` instances with matching fields compare equal, have the same hash, and occupy one entry in a set. Changing any field, including `tokenizer_id`, produces a different value.

Suppose a provider expands the context window from 16,500 to 32,000 tokens. Because `@dataclass(frozen=True)` prevents field reassignment, you can use `replace` to create a new configuration and keep the original intact.

```python
from dataclasses import replace

from _02_agent_context_manager.domain.models import ModelCapabilities

original = ModelCapabilities(
    provider="gpt",
    model_id="sol",
    context_window=16_500,
    max_output_tokens=1_000,
    tokenizer_id="test_tokenizer",
)
copy = replace(original)
expanded = replace(original, context_window=32_000)

assert original == copy
assert hash(original) == hash(copy)
assert original != expanded
assert len({original, copy, expanded}) == 2
```

The [unit tests](tests/unit/test_models.py) cover identifier validation, token limits, immutability, equality, and hashing.
