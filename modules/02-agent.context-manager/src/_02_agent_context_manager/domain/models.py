from dataclasses import dataclass


def is_set(value: str) -> bool:
    return value is not None and value.strip() != ""


def is_bigger_than_zero(value: int) -> bool:
    return value is not None and value > 0


@dataclass(frozen=True)  # capabilities are inmutable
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
        if self.max_output_tokens >= self.context_window:
            raise ValueError("max_output_tokens can not be biiger than context_window")

        # non empty values on identifiers RF-05
        if not is_set(self.provider) or not is_set(self.model_id):
            raise ValueError(
                f"All identifiers must be set, current data: provider: {self.provider} model_id: {self.model_id}"
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelCapabilities):
            return NotImplemented

        return (
            self.provider == other.provider
            and self.model_id == other.model_id
            and self.max_output_tokens == other.max_output_tokens
            and self.context_window == other.context_window
            and self.tokenizer_id == other.tokenizer_id
        )
