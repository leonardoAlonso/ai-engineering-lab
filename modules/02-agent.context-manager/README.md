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

When you create a `ModelCapabilities` instance, `__post_init__` raises `InvalidModelCapabilitiesError` if any of these rules fail.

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

The constructor raises `InvalidContextBudgetError` if any of these rules fail.

- Reserve at least one output token and at most `model.max_output_tokens`.
- Set the safety margin to zero or more.
- Leave **at least one token for input** after subtracting the output reservation and safety margin from the context window.

These examples use the 16,500-token context window from the [unit tests](tests/unit/test_models.py).

| Reserved output | Safety margin | `max_input_tokens` or construction error |
| ---: | ---: | ---: |
| 1 | 0 | 16,499 |
| 1 | 200 | 16,299 |
| 500 | 200 | 15,800 |
| 1,000 | 0 | 15,500 |
| 1,000 | 15,499 | 1 |
| 1,000 | 15,500 | `InvalidContextBudgetError` |
| 1,000 | 15,501 | `InvalidContextBudgetError` |
| 1,000 | 15,502 | `InvalidContextBudgetError` |

## Handling validation errors

The [exception hierarchy](src/_02_agent_context_manager/domain/exceptions.py) lets callers choose how narrowly to handle a failure.

| Catch | When to use it |
| --- | --- |
| `InvalidModelCapabilitiesError` | A model identifier or token limit needs correction. |
| `InvalidContextBudgetError` | A request's output reservation or safety margin needs adjustment. |
| `ContextValidationError` | Both validation failures share the same recovery logic. |
| `ContextManagerError` | One handler covers all domain errors, including validation failures. |

Existing `except ValueError` handlers still catch both validation exceptions because `ContextValidationError` inherits from both `ContextManagerError` and `ValueError`. A general `ContextManagerError` falls outside that handler. Place specific handlers before broader ones.

Use `error.code` to decide how to respond and `error.field` to identify the affected field. `str(error)` returns only the explanation stored in `error.message`.

With the `original` model above, reserving 1,000 tokens and setting a 15,500-token margin leaves no room for input. This example handles that specific failure and re-raises any other budget error.

```python
from _02_agent_context_manager.domain.exceptions import (
    ErrorCodes,
    InvalidContextBudgetError,
)

try:
    ContextBudget(model=original, reserved_output_tokens=1_000, safety_margin=15_500)
except InvalidContextBudgetError as error:
    if error.code is not ErrorCodes.INSUFFICIENT_INPUT_BUDGET:
        raise
    assert error.field == "max_input_tokens"
    print(error)
```

## Running the tests

Run `uv run pytest` from the module directory to check both suites.

- [Model tests](tests/unit/test_models.py) verify construction, validation boundaries, derived values, immutability, equality, and the code and field reported for each invalid input.
- [Exception tests](tests/unit/test_exceptions.py) verify that all ten error codes convert to strings and back, that exceptions preserve their details and formatting, and that shared handlers catch the original exception. They also check that a general domain error remains distinct from a validation failure.

## Architectural questions

### ContextBudget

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

### Custom domain exceptions

#### 1. Exception granularity

**Why use one exception per category with structured error codes instead of a separate exception for each invariant?**

The exception type tells callers which part of the domain rejected the input. The code identifies the rule that failed, and the field identifies the affected attribute. A caller can handle all budget errors together or inspect the code when it needs to distinguish between them.

For example, a reservation of zero and a reservation above the model limit both affect `reserved_output_tokens`. The codes `INVALID_RESERVED_OUTPUT_TOKENS` and `RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT` tell the caller which correction to make.

**When would a more specialized exception be useful?**

A separate exception makes sense when callers need a distinct recovery strategy. For example, a future `TokenCountingError` could let an agent switch to a fallback tokenizer without changing an otherwise valid budget.

#### 2. Backward compatibility

**How can callers catch validation failures through either `ContextManagerError` or `ValueError`?**

`ContextValidationError` inherits from both classes. Its subclasses, `InvalidModelCapabilitiesError` and `InvalidContextBudgetError`, therefore work with existing `except ValueError` handlers and with handlers for the library's domain errors.

**What are the implications of this hierarchy?**

Callers can catch both validation failures through `ContextValidationError` while leaving other domain errors to a broader handler. Python runs the first matching handler, so a caller that can adjust a budget should catch `InvalidContextBudgetError` before `ValueError` or `ContextManagerError`. Otherwise, the broader handler will run first.

#### 3. Error codes vs. messages

**Why should an error code remain stable even when its message changes?**

Callers use codes to make decisions. A code is part of the library's public contract, so changing it can break existing integrations. A message explains the failure to a person and can be rewritten or translated without changing the recovery policy.

**What happens if a caller uses the message to choose a recovery strategy?**

Python still catches the exception by type, but a comparison against the old wording can silently skip the recovery step. Checking `error.code is ErrorCodes.INSUFFICIENT_INPUT_BUDGET` keeps that decision independent of the message.

#### 4. Separation of responsibilities

**Should `InvalidContextBudgetError` know which HTTP status code to return to a client?**

No. The exception describes a violated budget rule. The appropriate response depends on how the application receives the request and who supplied the invalid values.

**Where should that translation happen in a FastAPI application, a worker, or a CLI?**

The application decides whether it can recover. The adapter for each entry point translates that decision into an action.

| Entry point | Adapter responsibility |
| --- | --- |
| FastAPI | Choose an HTTP status and format the response body. |
| Worker | Acknowledge, retry, or route the message to a dead-letter queue. |
| CLI | Display an explanation and return an exit code. |

#### 5. Error recovery

**Should the agent orchestrator respond the same way to a negative context window and an output reservation above the model limit?**

No. Both failures occur in the domain layer, but the orchestrator needs to change different inputs to recover.

| Situation | Error code | Recovery |
| --- | --- | --- |
| A model declares a negative context window. | `INVALID_CONTEXT_WINDOW` | Correct the model configuration or select another valid model. Stop if neither option is available. |
| An agent reserves more output tokens than the model allows. | `RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT` | Reduce the reservation if the task permits it, then build a new budget and check that the prompt still fits. |

**When should the orchestrator correct a configuration, recalculate a budget, retry, or stop immediately?**

Correct invalid model limits before calculating a budget. Recalculate when the model, reservation, or safety margin changes. Retrying either validation failure with identical inputs will produce the same result.

A bounded retry can help when the cause is transient, such as a timeout while fetching model limits. If no valid configuration or allocation can satisfy the task, stop the operation and propagate the error so the caller can decide what to change.

### TokenCounter Abstraction

`TokenCounter` defines how the application requests a token count. Its `count(text, model)` method accepts the input text and a `ModelCapabilities` value and returns an integer. The word and character counters implement this contract, and the tests use a fixed counter to verify that callers can use a different implementation through the same interface.

#### 1. Protocol vs. ABC

**Why use `typing.Protocol` here instead of an abstract base class (ABC)?**

**What are the benefits and limitations of structural typing? When would an ABC be preferable?**

Using a protocol helps keep the architecture loosely coupled. An ABC would require implementations to inherit from it explicitly, which can be useful when stricter type checks are needed.

#### 2. Dependency inversion

Imagine adding five LLM providers, each with a different tokenization mechanism.

**How does your architecture let you support each new provider without changing `ContextManager`?**

The `TokenCounter` interface defines the contract for `count`. Each new tokenizer can implement `count` with the same signature, and `ContextManager` can continue accepting any implementation of `TokenCounter` without modification.

#### 3. Model-aware tokenization

**Why does `count` accept `ModelCapabilities` when the current implementations have no use for it?**

**Would the provider name alone be enough? What happens if the agent falls back to a different model?**

A model-aware counter uses `ModelCapabilities.tokenizer_id` to select the tokenizer. Models from the same provider can use different tokenizers, and the same input can produce different token counts depending on the tokenizer.

When the agent falls back to another model, it must count the full input again using the fallback model's `ModelCapabilities`. It then checks the new count against the fallback model's input budget before sending the request.

#### 4. Determinism and test doubles

**Why do we use artificial counters in unit tests?**

A test double such as `FixedTokenCounter` returns the value configured by the test. This lets us verify that `measure_input` returns the count produced by the counter it receives and simulate counts just below, at, or above `max_input_tokens` in budget tests. The tests are reproducible and can run without loading a model's vocabulary.

**What defects could go undetected if we relied exclusively on these counters?**

The test double returns the same number regardless of the text or model it receives. A test can pass even if the application selects the wrong model encoding, counts different text from what it sends, or leaves out fields when formatting the request. Integration tests with the real tokenizer and representative requests help catch these errors.

#### 5. Context composition

| Component | Tokens counted separately |
| --- | ---: |
| System prompt | 1,000 |
| Conversation history | 5,000 |
| Tool definitions | 2,000 |
| Tool results | 3,000 |

**Does adding the individual counts guarantee that the full request uses exactly 11,000 input tokens?**

The 11,000 tokens are the subtotal of the components counted separately. When preparing the model input, the provider may add role markers, separators, and structure for tool definitions and results. Tokenization may also change at the boundaries between fragments when they are processed together.

To check whether the request fits the budget, use the provider's count for the full request when available. When counting locally, use the model's tokenizer and approximate the format the model receives. The safety margin helps cover differences between the estimate and actual usage.

#### 6. Failure policy

A real tokenizer fails while counting the tokens in a request. A developer proposes catching the exception and returning zero so the agent can continue.

**Would you accept this proposal? How would it affect the operational safety guarantees established in lesson 1.2?**

Returning zero after a counting failure would let the request pass the budget check without verifying that it fits within the model's context window.
