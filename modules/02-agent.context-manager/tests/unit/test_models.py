import dataclasses
from contextlib import nullcontext as does_not_raise

import pytest

from _02_agent_context_manager.domain.models import ModelCapabilities


@pytest.mark.parametrize(
    "inp,expectation",
    [
        (16_600, does_not_raise()),
        (0, pytest.raises(ValueError)),
        (-1, pytest.raises(ValueError)),
    ],
)
def test_context_window_capabilities(inp, expectation):
    with expectation:
        ModelCapabilities(
            provider="openai",
            model_id="gpt-sol",
            context_window=inp,
            max_output_tokens=1_000,
            tokenizer_id="test_tokenizer",
        )


@pytest.mark.parametrize(
    "inp,expectation",
    [
        (16_600, does_not_raise()),
        (0, pytest.raises(ValueError)),
        (-1, pytest.raises(ValueError)),
    ],
)
def test_max_output_capabilities(inp, expectation):
    with expectation:
        ModelCapabilities(
            provider="openai",
            model_id="gpt-sol",
            context_window=20_000,
            max_output_tokens=inp,
            tokenizer_id="test_tokenizer",
        )


@pytest.mark.parametrize(
    "inp,expectation",
    [
        ((16_600, 1_000), does_not_raise()),
        ((16_600, 16_600), does_not_raise()),
        ((16_600, 17_000), pytest.raises(ValueError)),
    ],
)
def test_max_output_is_not_context_window_capabilities(inp, expectation):

    ctx = inp[0]
    out = inp[1]

    with expectation:
        ModelCapabilities(
            provider="openai",
            model_id="gpt-sol",
            context_window=ctx,
            max_output_tokens=out,
            tokenizer_id="test_tokenizer",
        )


@pytest.mark.parametrize(
    "inp,expectation",
    [
        (("gpt", "sol", "tokenizer"), does_not_raise()),
        (("", "sol", "tokenizer"), pytest.raises(ValueError)),
        (("gpt", "", "tokenizer"), pytest.raises(ValueError)),
        (("gpt", "sol", ""), pytest.raises(ValueError)),
        (("  ", "sol", "tokenizer"), pytest.raises(ValueError)),
        (("gpt", "\t", "tokenizer"), pytest.raises(ValueError)),
        (("gpt", "sol", "  "), pytest.raises(ValueError)),
        (("gpt", "sol", "\t"), pytest.raises(ValueError)),
        (("", "sol", ""), pytest.raises(ValueError)),
        (("", "", "tokenizer"), pytest.raises(ValueError)),
        ((None, "", "tokenizer"), pytest.raises(ValueError)),
        (("", None, "tokenizer"), pytest.raises(ValueError)),
        ((None, "sol", "tokenizer"), pytest.raises(ValueError)),
        (("gpt", None, "tokenizer"), pytest.raises(ValueError)),
        (("gpt", "sol", None), pytest.raises(ValueError)),
    ],
)
def test_identifiers_capabilities(inp, expectation):
    provider, model, tokenizer_id = inp

    with expectation:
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
