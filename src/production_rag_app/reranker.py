from __future__ import annotations

from abc import ABC, abstractmethod

from production_rag_app.retrieval_models import RetrievedChunk


class Reranker(ABC):
    @abstractmethod
    def rerank(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        limit: int,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved chunks for the supplied query."""
        raise NotImplementedError