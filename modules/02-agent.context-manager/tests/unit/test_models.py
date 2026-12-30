import dataclasses
from contextlib import contextmanager

import pytest

from _02_agent_context_manager.domain.exceptions import (
    ContextManagerError,
    ErrorCodes,
    InvalidContextBudgetError,
    InvalidModelCapabilitiesError,
)
from _02_agent_context_manager.domain.models import ContextBudget, ModelCapabilities


@contextmanager
def validation_expectation(error_type, code, field):
    if code is None:
        yield
        return

    with pytest.raises(error_type) as caught:
        yield

    error = caught.value
    assert error.code is code
    assert error.field == field
    assert error.message
    assert str(error) == error.message


@pytest.mark.parametrize(
    "inp,code,field",
    [
        (16_600, None, None),
        (0, ErrorCodes.INVALID_CONTEXT_WINDOW, "context_window"),
        (-1, ErrorCodes.INVALID_CONTEXT_WINDOW, "context_window"),
    ],
)
def test_context_window_capabilities(inp, code, field):
    with validation_expectation(InvalidModelCapabilitiesError, code, field):
        ModelCapabilities(
            provider="openai",
            model_id="gpt-sol",
            context_window=inp,
            max_output_tokens=1_000,
            tokenizer_id="test_tokenizer",
        )


@pytest.mark.parametrize(
    "inp,code,field",
    [
        (16_600, None, None),
        (0, ErrorCodes.INVALID_MAX_OUTPUT_TOKENS, "max_output_tokens"),
        (-1, ErrorCodes.INVALID_MAX_OUTPUT_TOKENS, "max_output_tokens"),
    ],
)
def test_max_output_capabilities(inp, code, field):
    with validation_expectation(InvalidModelCapabilitiesError, code, field):
        ModelCapabilities(
            provider="openai",
            model_id="gpt-sol",
            context_window=20_000,
            max_output_tokens=inp,
            tokenizer_id="test_tokenizer",
        )


@pytest.mark.parametrize(
    "inp,code,field",
    [
        ((16_600, 1_000), None, None),
        ((16_600, 16_600), None, None),
        (
            (16_600, 17_000),
            ErrorCodes.MAX_OUTPUT_EXCEEDS_CONTEXT_WINDOW,
            "max_output_tokens",
        ),
    ],
)
def test_max_output_is_not_context_window_capabilities(inp, code, field):

    ctx = inp[0]
    out = inp[1]

    with validation_expectation(InvalidModelCapabilitiesError, code, field):
        ModelCapabilities(
            provider="openai",
            model_id="gpt-sol",
            context_window=ctx,
            max_output_tokens=out,
            tokenizer_id="test_tokenizer",
        )


@pytest.mark.parametrize(
    "inp,code,field",
    [
        (("gpt", "sol", "tokenizer"), None, None),
        (("", "sol", "tokenizer"), ErrorCodes.INVALID_PROVIDER, "provider"),
        (("gpt", "", "tokenizer"), ErrorCodes.INVALID_MODEL_ID, "model_id"),
        (("gpt", "sol", ""), ErrorCodes.INVALID_TOKENIZER_ID, "tokenizer_id"),
        (("  ", "sol", "tokenizer"), ErrorCodes.INVALID_PROVIDER, "provider"),
        (("gpt", "\t", "tokenizer"), ErrorCodes.INVALID_MODEL_ID, "model_id"),
        (("gpt", "sol", "  "), ErrorCodes.INVALID_TOKENIZER_ID, "tokenizer_id"),
        (("gpt", "sol", "\t"), ErrorCodes.INVALID_TOKENIZER_ID, "tokenizer_id"),
        (("", "sol", ""), ErrorCodes.INVALID_PROVIDER, "provider"),
        (("", "", "tokenizer"), ErrorCodes.INVALID_PROVIDER, "provider"),
        ((None, "", "tokenizer"), ErrorCodes.INVALID_PROVIDER, "provider"),
        (("", None, "tokenizer"), ErrorCodes.INVALID_PROVIDER, "provider"),
        ((None, "sol", "tokenizer"), ErrorCodes.INVALID_PROVIDER, "provider"),
        (("gpt", None, "tokenizer"), ErrorCodes.INVALID_MODEL_ID, "model_id"),
        (("gpt", "sol", None), ErrorCodes.INVALID_TOKENIZER_ID, "tokenizer_id"),
    ],
)
def test_identifiers_capabilities(inp, code, field):
    provider, model, tokenizer_id = inp

    with validation_expectation(InvalidModelCapabilitiesError, code, field):
        ModelCapabilities(
            provider=provider,
            model_id=model,
            context_window=16_600,
            max_output_tokens=1_000,
            tokenizer_id=tokenizer_id,
        )


def test_capatibilies_are_inmutable():
    c = ModelCapabilities(
        provider="gpt",
        model_id="sol",
        context_window=16_600,
        max_output_tokens=1_000,
        tokenizer_id="test_tokenizer",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.model_id = "astra"


def test_equal_capabilities():
    c = ModelCapabilities(
        provider="gpt",
        model_id="sol",
        context_window=16_600,
        max_output_tokens=1_000,
        tokenizer_id="test_tokenizer",
    )
    d = ModelCapabilities(
        provider="gpt",
        model_id="sol",
        context_window=16_600,
        max_output_tokens=1_000,
        tokenizer_id="test_tokenizer",
    )

    assert c == d


def test_equal_capabilities_have_the_same_hash():
    original = ModelCapabilities("gpt", "sol", 16_600, 1_000, "test_tokenizer")
    copy = dataclasses.replace(original)

    assert original == copy
    assert hash(original) == hash(copy)
    assert len({original, copy}) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider", "another-provider"),
        ("model_id", "astra"),
        ("context_window", 32_000),
        ("max_output_tokens", 2_000),
        ("tokenizer_id", "another-tokenizer"),
    ],
)
def test_capabilities_differ_when_one_field_changes(field, value):
    original = ModelCapabilities("gpt", "sol", 16_600, 1_000, "test_tokenizer")
    changed = dataclasses.replace(original, **{field: value})

    assert original != changed


@pytest.mark.parametrize("other", [None, object()])
def test_capabilities_are_unequal_to_unrelated_types(other):
    capabilities = ModelCapabilities("gpt", "sol", 16_600, 1_000, "test_tokenizer")

    assert capabilities != other
    assert other != capabilities


@pytest.fixture
def budget_model():
    return ModelCapabilities("gpt", "sol", 16_500, 1_000, "test_tokenizer")


@pytest.mark.parametrize(
    "reserved,margin,code,field",
    [
        (1, 0, None, None),
        (500, 100, None, None),
        (-1, 0, ErrorCodes.INVALID_RESERVED_OUTPUT_TOKENS, "reserved_output_tokens"),
        (1, -1, ErrorCodes.INVALID_SAFETY_MARGIN, "safety_margin"),
        (0, 0, ErrorCodes.INVALID_RESERVED_OUTPUT_TOKENS, "reserved_output_tokens"),
        (1_000, 0, None, None),
        (
            1_001,
            0,
            ErrorCodes.RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT,
            "reserved_output_tokens",
        ),
    ],
)
def test_context_budget_validation(budget_model, reserved, margin, code, field):
    with validation_expectation(InvalidContextBudgetError, code, field):
        ContextBudget(budget_model, reserved, margin)


@pytest.mark.parametrize(
    "reserved,margin,expected",
    [
        (1, 0, 16_499),
        (1_000, 0, 15_500),
        (1, 200, 16_299),
        (500, 200, 15_800),
        (1_000, 15_499, 1),
    ],
)
def test_max_input_tokens(budget_model, reserved, margin, expected):
    budget = ContextBudget(budget_model, reserved, margin)

    assert budget.max_input_tokens == expected


@pytest.mark.parametrize(
    "margin,code,field",
    [
        (15_500, ErrorCodes.INSUFFICIENT_INPUT_BUDGET, "max_input_tokens"),
        (15_501, ErrorCodes.INSUFFICIENT_INPUT_BUDGET, "max_input_tokens"),
        (15_502, ErrorCodes.INSUFFICIENT_INPUT_BUDGET, "max_input_tokens"),
    ],
)
def test_max_input_tokens_rejects_nonpositive_budget(budget_model, margin, code, field):
    with validation_expectation(InvalidContextBudgetError, code, field):
        ContextBudget(budget_model, 1_000, margin)


@pytest.fixture
def context_budget(budget_model):
    return ContextBudget(budget_model, 500, 100)


@pytest.fixture(
    params=[
        ("model", ModelCapabilities("gpt", "astra", 16_500, 1_000, "test_tokenizer")),
        ("reserved_output_tokens", 600),
        ("safety_margin", 200),
    ],
    ids=["model", "reserved_output_tokens", "safety_margin"],
)
def budget_field_change(request):
    return request.param


def test_context_budget_is_immutable(context_budget, budget_field_change):
    field, value = budget_field_change

    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(context_budget, field, value)


def test_context_budgets_differ_when_one_field_changes(
    context_budget, budget_field_change
):
    field, value = budget_field_change
    changed = dataclasses.replace(context_budget, **{field: value})

    assert context_budget != changed


@pytest.mark.parametrize("other", [None, object()])
def test_context_budgets_are_unequal_to_unrelated_types(context_budget, other):
    assert context_budget != other
    assert other != context_budget


def test_equivalent_context_budgets_are_equal(context_budget):
    equivalent_model = dataclasses.replace(context_budget.model)
    equivalent = ContextBudget(equivalent_model, 500, 100)

    assert context_budget == equivalent
    assert hash(context_budget) == hash(equivalent)


def test_max_input_tokens_is_read_only(context_budget):
    with pytest.raises(dataclasses.FrozenInstanceError):
        context_budget.max_input_tokens = 1


def test_context_budget_accepts_keyword_arguments(budget_model):
    budget = ContextBudget(
        safety_margin=100, model=budget_model, reserved_output_tokens=500
    )

    assert budget.model == budget_model
    assert budget.reserved_output_tokens == 500
    assert budget.safety_margin == 100
    assert budget.max_input_tokens == 15_900


def test_equal_model_limits_allow_a_partial_reservation(budget_model):
    model = dataclasses.replace(budget_model, context_window=1_000)

    budget = ContextBudget(model, 999, 0)

    assert budget.max_input_tokens == 1


def test_equal_model_limits_reject_a_full_reservation(budget_model):
    model = dataclasses.replace(budget_model, context_window=1_000)

    with validation_expectation(
        InvalidContextBudgetError,
        ErrorCodes.INSUFFICIENT_INPUT_BUDGET,
        "max_input_tokens",
    ):
        ContextBudget(model, 1_000, 0)


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("context_window", 0, ErrorCodes.INVALID_CONTEXT_WINDOW),
        ("max_output_tokens", 0, ErrorCodes.INVALID_MAX_OUTPUT_TOKENS),
        ("max_output_tokens", 16_501, ErrorCodes.MAX_OUTPUT_EXCEEDS_CONTEXT_WINDOW),
        ("provider", " ", ErrorCodes.INVALID_PROVIDER),
        ("model_id", "", ErrorCodes.INVALID_MODEL_ID),
        ("tokenizer_id", None, ErrorCodes.INVALID_TOKENIZER_ID),
    ],
)
def test_model_validation_error(budget_model, field, value, code):
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(budget_model, **{field: value})

    error = caught.value
    assert isinstance(error, InvalidModelCapabilitiesError)
    assert isinstance(error, ContextManagerError)
    assert error.code is code
    assert error.field == field
    assert error.message
    assert str(error) == error.message


@pytest.mark.parametrize(
    "reserved,margin,field,code",
    [
        (0, 0, "reserved_output_tokens", ErrorCodes.INVALID_RESERVED_OUTPUT_TOKENS),
        (
            1_001,
            0,
            "reserved_output_tokens",
            ErrorCodes.RESERVED_OUTPUT_EXCEEDS_MODEL_LIMIT,
        ),
        (1, -1, "safety_margin", ErrorCodes.INVALID_SAFETY_MARGIN),
        (1_000, 15_500, "max_input_tokens", ErrorCodes.INSUFFICIENT_INPUT_BUDGET),
    ],
)
def test_budget_validation_error(budget_model, reserved, margin, field, code):
    with pytest.raises(ValueError) as caught:
        ContextBudget(budget_model, reserved, margin)

    error = caught.value
    assert isinstance(error, InvalidContextBudgetError)
    assert isinstance(error, ContextManagerError)
    assert error.code is code
    assert error.field == field
    assert error.message
    assert str(error) == error.message
