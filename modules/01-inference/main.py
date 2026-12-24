TRANSITIONS: dict[str, dict[str, float]] = {
    "Python": {
        "is": 0.7,
        "supports": 0.2,
        "uses": 0.1,
    },
    "is": {
        "powerful": 0.6,
        "popular": 0.3,
        "simple": 0.1,
    },
    "powerful": {
        "<EOS>": 1.0,
    },
    "popular": {
        "<EOS>": 1.0,
    },
    "simple": {
        "<EOS>": 1.0,
    },
    "supports": {
        "concurrency": 1.0,
    },
    "uses": {
        "objects": 1.0,
    },
    "concurrency": {
        "<EOS>": 1.0,
    },
    "objects": {
        "<EOS>": 1.0,
    },
}

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class GenerationResult:
    text: str
    generated_tokens: int
    latency_ms: float
    finish_reason: Literal["stop", "length"]


def predict_next_token(
    current_token: str,
) -> dict[str, float]:
    next_token = TRANSITIONS.get(current_token)
    if not next_token:
        raise ValueError("No next token found")
    return next_token


def select_next_token(
    probabilities: dict[str, float],
) -> str:
    return max(probabilities, key=probabilities.get)


def generate(
    prompt: str,
    max_new_tokens: int = 10,
) -> GenerationResult:
    last_token = prompt
    full_text = prompt
    generated_tokens = 0
    while last_token != "<EOS>":
        next_probabilities = predict_next_token(last_token)
        next_word = select_next_token(next_probabilities)
        last_token = next_word
        if next_word != "<EOS>":
            full_text += f" {next_word}"
        generated_tokens += 1

    return GenerationResult(
        text=full_text,
        finish_reason="stop",
        generated_tokens=generated_tokens,
        latency_ms=0,
    )


def main():
    print(generate("Python"))


if __name__ == "__main__":
    main()
