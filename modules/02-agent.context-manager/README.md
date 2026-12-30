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

## Context budget

[`ContextBudget`](src/_02_agent_context_manager/domain/models.py) calculates how many input tokens a request can use. Its `max_input_tokens` property subtracts the tokens reserved for the response and a safety margin from the model's context window.

With the `original` model above, reserving one token for output leaves 16,499 tokens for input. A safety margin of 200 reduces that limit to **16,299 tokens**.

```python
from _02_agent_context_manager.domain.models import ContextBudget

budget = ContextBudget(model=original, reserved_output_tokens=1, safety_margin=0)
assert budget.max_input_tokens == 16_499
assert replace(budget, safety_margin=200).max_input_tokens == 16_299
```

### Validation rules

The constructor raises `ValueError` if any of these rules fail.

- Reserve at least one output token and at most `model.max_output_tokens`.
- Set the safety margin to zero or more.
- Keep the reservation plus the safety margin within the context window.

**Zero input tokens is a valid result.** If the reservation and margin exceed the window, construction fails before you can read `max_input_tokens`.

These examples use the 16,500-token context window from the [unit tests](tests/unit/test_models.py).

| Reserved output | Safety margin | `max_input_tokens` or construction error |
| ---: | ---: | ---: |
| 1 | 0 | 16,499 |
| 1 | 200 | 16,299 |
| 500 | 200 | 15,800 |
| 1,000 | 0 | 15,500 |
| 1,000 | 15,499 | 1 |
| 1,000 | 15,500 | 0 |
| 1,000 | 15,501 | `ValueError` |
| 1,000 | 15,502 | `ValueError` |

### Architectural questions

#### 1. Composition vs. inheritance

**Why should `ContextBudget` contain a `ModelCapabilities` instance instead of inheriting from it? What problems would inheritance introduce?**

A model's capabilities describe what the model supports. A budget describes how an agent allocates that capacity for one request. Several requests can share the same model limits while reserving different amounts of space for their responses.

Inheritance would let callers pass a request budget anywhere they expect model capabilities. It would also tie the budget's constructor to the model's fields. Composition makes the relationship explicit and lets each budget reuse the same immutable `ModelCapabilities` instance.

#### 2. Immutability and object lifetime

An agent needs to adjust its output reservation on each iteration.

**Why create a new `ContextBudget` instead of modifying the existing one? What are the trade-offs?**

Each iteration gets a snapshot of its own limits. If an earlier request is still running, changing the next request's reservation cannot affect it. Creating a new budget also runs the constructor's validation rules again.

The trade-off is a small allocation per iteration. Each budget can reuse the same model capabilities, and Python can reclaim old budgets once nothing references them. Keeping a history of every budget will use more memory as the history grows.

#### 3. Cohesion and coupling

**Since `ContextBudget` knows the maximum input size, should it also count the tokens in a prompt? Explain your reasoning in terms of cohesion, coupling, and the Dependency Inversion Principle.**

No. The budget calculates how many tokens are available. Counting how many tokens a prompt uses requires knowledge of the tokenizer and how the request is formatted. Keeping these responsibilities separate means a change in tokenization does not require a change to the budget.

A `ContextManager` could accept a `TokenCounter` interface and compare the count it returns with `budget.max_input_tokens`. This applies dependency inversion because the manager depends on an abstraction, allowing each provider to supply its own implementation.

#### 4. Derived properties

This bonus question tests your ability to spot inconsistent states in the domain.

**What could go wrong if callers supplied `max_input_tokens` when constructing a budget instead of letting the property calculate it?**

Callers could supply a value that contradicts the other fields. For example, a 16,500-token window with 1,000 tokens reserved for output and a 200-token safety margin leaves 15,300 tokens for input. A caller who supplies 15,500 would use up the entire safety margin.

Calculating the property keeps the formula in one place. Whenever the property returns a value, the input limit, output reservation, and safety margin add up to the context window.
