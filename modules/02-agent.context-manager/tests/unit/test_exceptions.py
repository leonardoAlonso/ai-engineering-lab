import pytest

from _02_agent_context_manager.domain.exceptions import (
    ContextManagerError,
    ContextValidationError,
    ErrorCodes,
    InvalidContextBudgetError,
    InvalidModelCapabilitiesError,
)


@pytest.mark.parametrize("code", list(ErrorCodes))
def test_error_codes_round_trip_as_strings(code):
    assert str(code) == code.name
    assert ErrorCodes(str(code)) is code


@pytest.mark.parametrize(
    "error_type,code,field,message",
    [
        (
            InvalidModelCapabilitiesError,
            ErrorCodes.INVALID_PROVIDER,
            "provider",
            "Provider is required",
        ),
        (
            InvalidContextBudgetError,
            ErrorCodes.INVALID_SAFETY_MARGIN,
            "safety_margin",
            "Safety margin cannot be negative",
        ),
    ],
)
def test_validation_error_preserves_details(error_type, code, field, message):
    error = error_type(code=code, field=field, message=message)

    assert error.code is code
    assert error.field == field
    assert error.message == message
    assert error.args == (message,)
    assert str(error) == error.message


@pytest.mark.parametrize(
    "handler", [ContextValidationError, ContextManagerError, ValueError]
)
@pytest.mark.parametrize(
    "error_type,code,field",
    [
        (InvalidModelCapabilitiesError, ErrorCodes.INVALID_MODEL_ID, "model_id"),
        (
            InvalidContextBudgetError,
            ErrorCodes.INSUFFICIENT_INPUT_BUDGET,
            "max_input_tokens",
        ),
    ],
)
def test_shared_handlers_preserve_specific_error(handler, error_type, code, field):
    error = error_type(code, field, "Invalid configuration")

    with pytest.raises(handler) as caught:
        raise error

    assert caught.value is error
    assert caught.value.code is code
    assert caught.value.field == field


def test_general_domain_error_is_not_a_validation_error():
    error = ContextManagerError("Context unavailable")

    assert not isinstance(error, ValueError)
    assert not isinstance(error, ContextValidationError)
