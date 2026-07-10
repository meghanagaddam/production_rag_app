from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from production_rag_app.retrieval_models import RetrievedChunk


class VectorStore(ABC):
    @abstractmethod
    def search(
        self,
        query_vector: Sequence[float],
        *,
        limit: int = 5,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Return chunks most similar to the supplied query vector."""
        raise NotImplementedError