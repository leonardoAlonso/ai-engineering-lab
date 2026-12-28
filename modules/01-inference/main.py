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
import time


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
        
    start = time.perf_counter()
    
    if max_new_tokens < 0:
        raise ValueError("Set at least 1 as max_nex_tokens")

    if prompt.strip(" ") == "":
        raise ValueError("Specify a valid prompt")

    if max_new_tokens == 0:
        return GenerationResult(
        text=prompt,
        finish_reason="length",
        generated_tokens=0,
        latency_ms=(time.perf_counter() - start) * 1000
    )

    last_token = prompt
    full_text = prompt
    generated_tokens = 0
    while last_token != "<EOS>" and generated_tokens <= max_new_tokens:
        next_probabilities = predict_next_token(last_token)
        next_word = select_next_token(next_probabilities)
        last_token = next_word
        if next_word != "<EOS>":
            full_text += f" {next_word}"
            generated_tokens += 1
            if generated_tokens == max_new_tokens:
                return GenerationResult(
                    text=full_text,
                    generated_tokens=generated_tokens,
                    finish_reason="length",
                    latency_ms=(time.perf_counter() - start) * 1000
                )

    return GenerationResult(
        text=full_text,
        finish_reason="stop",
        generated_tokens=generated_tokens,
        latency_ms=(time.perf_counter() - start) * 1000
    )


def main():
    print(generate("Python"))
    print(generate(""))


if __name__ == "__main__":
    main()
