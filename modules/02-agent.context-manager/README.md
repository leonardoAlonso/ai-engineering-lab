# 02 · Agent Context Manager

This lab explores how to build a reusable Python library that helps AI agents manage context across different large language model (LLM) providers.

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

## Why is `ModelCapabilities` a Value Object?

In domain-driven design (DDD), an Entity retains its identity as its attributes change. A Value Object is defined by its attributes.

`ModelCapabilities` has no independent identity. The `model_id` field identifies the model in the provider's catalog. Two `ModelCapabilities` instances are equal only when all five fields match, as defined by `__eq__`.

Suppose a provider expands a model's context window from 16,500 to 32,000 tokens while keeping the same `model_id`. The two configurations represent different values. Because `@dataclass(frozen=True)` prevents field reassignment, the agent creates a new instance to represent the updated limits.

Both Entities and Value Objects can enforce business rules. When a `ModelCapabilities` instance is created, `__post_init__` checks three domain invariants.

- `provider` and `model_id` must each contain at least one non-whitespace character.
- Both token limits must be positive.
- `max_output_tokens` must be smaller than `context_window` so that reserving the maximum output still leaves room for input.
