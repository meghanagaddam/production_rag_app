from __future__ import annotations

from typing import Any

from production_rag_app.embeddings import EmbeddingService
from production_rag_app.retrieval_models import RetrievedChunk
from production_rag_app.vector_store import VectorStore


class SemanticRetriever:
    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        *,
        limit: int = 5,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        query_vector = self.embedding_service.embed_query(
            cleaned_query
        )

        return self.vector_store.search(
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            filters=filters,
        )