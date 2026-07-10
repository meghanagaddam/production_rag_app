from __future__ import annotations

from typing import Any

from production_rag_app.config import (
    FINAL_CONTEXT_COUNT,
    RETRIEVAL_CANDIDATE_COUNT,
)
from production_rag_app.reranker import Reranker
from production_rag_app.retrieval_models import RetrievedChunk
from production_rag_app.retriever import SemanticRetriever


class RetrievalPipeline:
    def __init__(
        self,
        *,
        retriever: SemanticRetriever,
        reranker: Reranker,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        candidate_count: int = RETRIEVAL_CANDIDATE_COUNT,
        final_count: int = FINAL_CONTEXT_COUNT,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if candidate_count <= 0:
            raise ValueError(
                "Candidate count must be greater than zero."
            )

        if final_count <= 0:
            raise ValueError(
                "Final count must be greater than zero."
            )

        if final_count > candidate_count:
            raise ValueError(
                "Final count cannot exceed candidate count."
            )

        candidates = self.retriever.retrieve(
            query=query,
            limit=candidate_count,
            score_threshold=score_threshold,
            filters=filters,
        )

        return self.reranker.rerank(
            query=query,
            chunks=candidates,
            limit=final_count,
        )