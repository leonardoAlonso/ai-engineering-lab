import pytest
from main import predict_next_token, select_next_token


class TestInference:
    def test_max_probability(self):
        next_token = predict_next_token("Python")
        assert ["is", "supports", "uses"] == list(next_token.keys())

    def test_next_token(self):
        next_token = select_next_token(
            {
                "is": 0.7,
                "supports": 0.2,
                "uses": 0.1,
            }
        )
        assert "is" == next_token
