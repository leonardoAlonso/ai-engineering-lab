from typing import Protocol, runtime_checkable

from _02_agent_context_manager.domain.models import ModelCapabilities


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text: str, model: ModelCapabilities) -> int: ...
