from __future__ import annotations

from dataclasses import dataclass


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
        # context window bigger than 0 RF-02
        if not is_bigger_than_zero(self.context_window):
            raise ValueError("Context window must be bigger than 0")

        # max_output_tokens bigger than 0 RF-03
        if not is_bigger_than_zero(self.max_output_tokens):
            raise ValueError("Max output tokens must be bigger than 0")

        # output is not bigger than context_window # RF-04
        if self.max_output_tokens > self.context_window:
            raise ValueError("max_output_tokens can not be bigger than context_window")

        # non empty values on identifiers RF-05
        if (
            not is_set(self.provider)
            or not is_set(self.model_id)
            or not is_set(self.tokenizer_id)
        ):
            raise ValueError(
                f"All identifiers must be set, current data: provider: {self.provider} model_id: {self.model_id} tokenizer_id: {self.tokenizer_id}"
            )


@dataclass(frozen=True)
class ContextBudget:
    model: ModelCapabilities
    reserved_output_tokens: int
    safety_margin: int

    def __post_init__(self) -> None:
        if self.reserved_output_tokens <= 0:
            raise ValueError(
                "Reserved output tokens must be positive"
            )

        if self.safety_margin < 0:
            raise ValueError(
                "safety margin must be at least zero"
            )


        if self.reserved_output_tokens > self.model.max_output_tokens:
            raise ValueError("Reserved output cannot exceed max_output_tokens")

        if calculate_input_budget(self.model.context_window, self.reserved_output_tokens, self.safety_margin) <= 0:
            raise ValueError("Input budget must be greater than zero")

    @property
    def max_input_tokens(self) -> int:
        return calculate_input_budget(
            self.model.context_window, self.reserved_output_tokens, self.safety_margin
        )
