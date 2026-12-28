import pytest

from main import generate, predict_next_token, select_next_token


class TestInference:
    def test_predict_next_token_returns_probabilities(self):
        probabilities = predict_next_token("Python")

        assert probabilities == {
            "is": 0.7,
            "supports": 0.2,
            "uses": 0.1,
        }

    def test_next_token(self):
        next_token = select_next_token(
            {
                "is": 0.7,
                "supports": 0.2,
                "uses": 0.1,
            }
        )
        assert "is" == next_token

    def test_generate_stops_at_end_of_sequence(self):
        result = generate("Python")

        assert result.text == "Python is powerful"
        assert result.generated_tokens == 2
        assert result.finish_reason == "stop"
        assert result.latency_ms >= 0

    @pytest.mark.parametrize(
        "max_new_tokens, expected_text, expected_finish_reason",
        [
            pytest.param(0, "Python", "length", id="zero-budget"),
            pytest.param(1, "Python is", "length", id="truncated"),
            pytest.param(2, "Python is powerful", "length", id="exact-budget"),
        ],
    )
    def test_generate_respects_token_budget(
        self, max_new_tokens, expected_text, expected_finish_reason
    ):
        result = generate("Python", max_new_tokens=max_new_tokens)

        assert result.text == expected_text
        assert result.generated_tokens == max_new_tokens
        assert result.finish_reason == expected_finish_reason

    @pytest.mark.parametrize(
        "prompt, max_new_tokens, error_message",
        [
            pytest.param("", 10, "valid prompt", id="empty-prompt"),
            pytest.param("   ", 10, "valid prompt", id="blank-prompt"),
            pytest.param("Unknown", 10, "No next token", id="unknown-prompt"),
            pytest.param("Python", -1, "Set at least", id="negative-budget"),
        ],
    )
    def test_generate_rejects_invalid_input(self, prompt, max_new_tokens, error_message):
        with pytest.raises(ValueError, match=error_message):
            generate(prompt, max_new_tokens=max_new_tokens)
