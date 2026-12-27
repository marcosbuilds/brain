"""Provider-neutral contracts for bounded model calls in Brain."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class AgentCompletion:
    """Normalized JSON chat completion returned by a model provider."""

    content: str = field(repr=False)
    model: str
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class AgentDecision:
    """Normalized structured-choice response returned by a model provider."""

    payload: dict[str, Any] = field(repr=False)
    model: str
    input_tokens: int | None
    output_tokens: int | None


@runtime_checkable
class ChatJsonProvider(Protocol):
    """Provider interface for bounded JSON chat completions."""

    def complete_chat(
        self, model: str, messages: list[dict[str, str]], max_tokens: int = 512,
    ) -> AgentCompletion: ...


@runtime_checkable
class StructuredChoiceProvider(Protocol):
    """Provider interface for structured choice decisions."""

    def decide(
        self, model: str, state: str, questions: dict[str, Any],
    ) -> AgentDecision: ...


@runtime_checkable
class AgentModelProvider(ChatJsonProvider, StructuredChoiceProvider, Protocol):
    """Provider implementing both Brain model-call contracts."""
