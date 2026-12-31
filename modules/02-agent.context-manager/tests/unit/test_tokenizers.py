import pytest

from _02_agent_context_manager.application.ports import TokenCounter
from _02_agent_context_manager.domain.models import ModelCapabilities
from _02_agent_context_manager.infrastructure.tokenizers import (
    CharacterTokenCounter,
    WordTokenCounter,
)


def measure_input(counter: TokenCounter, text: str, model: ModelCapabilities) -> int:
    return counter.count(text, model)


class FixedTokenCounter:
    def __init__(self, tokens: int) -> None:
        self.tokens = tokens

    def count(self, text: str, model: ModelCapabilities) -> int:
        return self.tokens


@pytest.fixture
def word_tokenizer() -> WordTokenCounter:
    return WordTokenCounter()


@pytest.fixture
def character_tokenizer() -> CharacterTokenCounter:
    return CharacterTokenCounter()


@pytest.fixture
def capabilities() -> ModelCapabilities:
    return ModelCapabilities(
        provider="gpt",
        model_id="sol",
        context_window=15_600,
        max_output_tokens=3000,
        tokenizer_id="demo",
    )


def test_is_instance_of_token_counter(
    word_tokenizer: WordTokenCounter, character_tokenizer: CharacterTokenCounter
) -> None:
    assert isinstance(word_tokenizer, TokenCounter)
    assert isinstance(character_tokenizer, TokenCounter)


@pytest.mark.parametrize("tokens", [0, 7])
def test_measure_input_returns_fixed_token_count(
    capabilities: ModelCapabilities, tokens: int
) -> None:
    counter = FixedTokenCounter(tokens)

    assert measure_input(counter, "hello world", capabilities) == tokens


def test_measure_input_counts_words(
    word_tokenizer: WordTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert measure_input(word_tokenizer, "hello world", capabilities) == 2


def test_measure_input_counts_characters(
    character_tokenizer: CharacterTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert measure_input(character_tokenizer, "hello world", capabilities) == 11


@pytest.mark.parametrize("counter_type", [WordTokenCounter, CharacterTokenCounter])
def test_count_returns_nonnegative_int(
    counter_type: type[TokenCounter], capabilities: ModelCapabilities
) -> None:
    counter = counter_type()

    count = counter.count("hello world", capabilities)
    empty_count = counter.count("", capabilities)

    assert type(count) is int
    assert count > 0
    assert type(empty_count) is int
    assert empty_count == 0


def test_empty_text_is_zero(
    word_tokenizer: WordTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert word_tokenizer.count("   ", capabilities) == 0
    assert word_tokenizer.count("", capabilities) == 0


def test_count_words(
    word_tokenizer: WordTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert word_tokenizer.count("helo", capabilities) == 1
    assert word_tokenizer.count("hello world", capabilities) == 2
    assert word_tokenizer.count("hello  world", capabilities) == 2


def test_count_tabs_line_break(
    word_tokenizer: WordTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert word_tokenizer.count("hello\nworld", capabilities) == 2
    assert word_tokenizer.count("hello\tworld", capabilities) == 2


def test_count_special_chars(
    word_tokenizer: WordTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert word_tokenizer.count("hello, world", capabilities) == 2


def test_character_empty_text(
    character_tokenizer: CharacterTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert character_tokenizer.count("   ", capabilities) == 3
    assert character_tokenizer.count("", capabilities) == 0


def test_character_count_ascii(
    character_tokenizer: CharacterTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert character_tokenizer.count("hello world!", capabilities) == 12


def test_character_accent_chars(
    character_tokenizer: CharacterTokenCounter, capabilities: ModelCapabilities
) -> None:
    text = "niño, póco,"
    assert character_tokenizer.count(text, capabilities) == 11


def test_character_emoji(
    character_tokenizer: CharacterTokenCounter, capabilities: ModelCapabilities
) -> None:
    text = "niño 👦"
    assert character_tokenizer.count(text, capabilities) == 6


def test_char_count_tabs_line_break(
    character_tokenizer: CharacterTokenCounter, capabilities: ModelCapabilities
) -> None:
    assert character_tokenizer.count("hello\nworld", capabilities) == 11
    assert character_tokenizer.count("hello\tworld", capabilities) == 11
