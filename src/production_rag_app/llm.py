from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TypedDict

from production_rag_app.generation_models import LLMResponse


class ChatMessage(TypedDict):
    role: str
    content: str


class LLM(ABC):
    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
    ) -> LLMResponse:
        """Generate a response from a sequence of chat messages."""
        raise NotImplementedError