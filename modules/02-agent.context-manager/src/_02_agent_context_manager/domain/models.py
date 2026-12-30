from __future__ import annotations

from dataclasses import dataclass

from .exceptions import (
    ErrorCodes,
    InvalidContextBudgetError,
    InvalidModelCapabilitiesError,
)


def is_set(value: str | None) -> bool:
    return value is not None and value.strip() != ""


def is_bigger_than_zero(value: int | None) -> bool:
    return value is not None and value > 0


def calculate_input_budget(
    context_window: int, reserved_output_tokens: int, safety_margin: int
) -> int:
    return context_window - reserved_output_tokens - safety_margin


@dataclass(frozen=True)  # capabilities are immutable
class ModelCapabilities:
    provider: str
    model_id: str
    context_window: int
    max_output_tokens: int
    tokenizer_id: str

    def __post_init__(self) -> None:
        if not is_bigger_than_zero(self.context_window):
            raise InvalidModelCapabilitiesError(
                ErrorCodes.INVALID_CONTEXT_WINDOW,
                "context_window",
                "Context window must be positive",
            )

        if not is_bigger_than_zero(self.max_output_tokens):
            raise InvalidModelCapabilitiesError(
                ErrorCodes.INVALID_MAX_OUTPUT_TOKENS,
                "max_output_tokens",
                "Max output tokens must be positive",
            )

        if self.max_output_tokens > self.context_window:
            raise InvalidModelCapabilitiesError(
                ErrorCodes.MAX_OUTPUT_EXCEEDS_CONTEXT_WINDOW,
                "max_output_tokens",
                "Max output tokens cannot exceed the context window",
            )

        for field, value, code in (
            ("provider", self.provider, ErrorCodes.INVALID_PROVIDER),
            ("model_id", self.model_id, ErrorCodes.INVALID_MODEL_ID),
            ("tokenizer_id", self.tokenizer_id, ErrorCodes.INVALID_TOKENIZER_ID),
        ):
            if not is_set(value):
                raise InvalidModelCapabilitiesError(
                    code, field, f"{field} must contain a non-whitespace character"
                )


@dataclass(frozen=True)
class ContextBudget:
    model: ModelCapabilities
    reserved_output_tokens: int
    safety_margin: int

    def __post_init__(self) -> None:
        if self.reserved_output_tokens <= 0:
            raise InvalidContextBudgetError(
                ErrorCodes.INVALID_RESERVED_OUTPUT_TOKENS,
                "reserved_output_tokens",
                "Reserved output tokens must be positive",
            )

        if self.safety_margin < 0:
            raise InvalidContextBudgetError(
                ErrorCodes.INVALID_SAFETY_MARGIN,
                "safety_margin",
                "Safety margin must be at least zero",
            )

        if self.reserved_output_tokens > self.model.max_output_tokens:
            raise InvalidContextBudgetError(
                ErrorCodes.RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT,
                "reserved_output_tokens",
                "Reserved output cannot exceed max_output_tokens",
            )

        if (
            calculate_input_budget(
                self.model.context_window,
                self.reserved_output_tokens,
                self.safety_margin,
            )
            <= 0
        ):
            raise InvalidContextBudgetError(
                ErrorCodes.INSUFFICIENT_INPUT_BUDGET,
                "max_input_tokens",
                "Input budget must be greater than zero",
            )

    @property
    def max_input_tokens(self) -> int:
        return calculate_input_budget(
            self.model.context_window, self.reserved_output_tokens, self.safety_margin
        )
