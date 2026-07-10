from __future__ import annotations

from abc import ABC, abstractmethod

from production_rag_app.relevance_models import RelevanceDecision
from production_rag_app.retrieval_models import RetrievedChunk


class RelevanceGate(ABC):
    @abstractmethod
    def evaluate(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> RelevanceDecision:
        """Determine whether retrieved evidence is sufficient."""
        raise NotImplementedError