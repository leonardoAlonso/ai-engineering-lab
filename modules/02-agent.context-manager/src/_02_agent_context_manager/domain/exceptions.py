from enum import Enum


class ErrorCodes(str, Enum):
    INVALID_CONTEXT_WINDOW = "INVALID_CONTEXT_WINDOW"
    INVALID_MAX_OUTPUT_TOKENS = "INVALID_MAX_OUTPUT_TOKENS"
    MAX_OUTPUT_EXCEEDS_CONTEXT_WINDOW = "MAX_OUTPUT_EXCEEDS_CONTEXT_WINDOW"
    INVALID_PROVIDER = "INVALID_PROVIDER"
    INVALID_MODEL_ID = "INVALID_MODEL_ID"
    INVALID_TOKENIZER_ID = "INVALID_TOKENIZER_ID"
    INVALID_RESERVED_OUTPUT_TOKENS = "INVALID_RESERVED_OUTPUT_TOKENS"
    RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT = "RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT"
    INVALID_SAFETY_MARGIN = "INVALID_SAFETY_MARGIN"
    INSUFFICIENT_INPUT_BUDGET = "INSUFFICIENT_INPUT_BUDGET"

    def __str__(self) -> str:
        return self.value


class ContextManagerError(Exception):
    """Base error for the context manager."""


class ContextValidationError(ContextManagerError, ValueError):
    """A domain validation failure that callers can catch as ValueError."""

    def __init__(self, code: ErrorCodes, field: str, message: str) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.code = code

    def __str__(self) -> str:
        return self.message


class InvalidModelCapabilitiesError(ContextValidationError):
    """The model configuration violates a capability constraint."""


class InvalidContextBudgetError(ContextValidationError):
    """The requested token allocation is invalid."""
