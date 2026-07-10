from __future__ import annotations

from production_rag_app.config import (
    MIN_RELEVANT_CHUNKS,
    RERANKER_RELEVANCE_THRESHOLD,
)
from production_rag_app.relevance_gate import RelevanceGate
from production_rag_app.relevance_models import RelevanceDecision
from production_rag_app.retrieval_models import RetrievedChunk


class ThresholdRelevanceGate(RelevanceGate):
    def __init__(
        self,
        *,
        reranker_threshold: float = RERANKER_RELEVANCE_THRESHOLD,
        min_relevant_chunks: int = MIN_RELEVANT_CHUNKS,
    ) -> None:
        if min_relevant_chunks <= 0:
            raise ValueError(
                "Minimum relevant chunks must be greater than zero."
            )

        self.reranker_threshold = reranker_threshold
        self.min_relevant_chunks = min_relevant_chunks

    def evaluate(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> RelevanceDecision:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        if not chunks:
            return RelevanceDecision(
                is_relevant=False,
                reason="No document chunks were retrieved.",
            )

        accepted_chunks: list[RetrievedChunk] = []
        rejected_chunks: list[RetrievedChunk] = []

        for chunk in chunks:
            score = chunk.reranker_score

            if (
                score is not None
                and score >= self.reranker_threshold
            ):
                accepted_chunks.append(chunk)
            else:
                rejected_chunks.append(chunk)

        is_relevant = (
            len(accepted_chunks) >= self.min_relevant_chunks
        )

        if is_relevant:
            reason = (
                f"{len(accepted_chunks)} chunk(s) met the "
                f"reranker threshold of "
                f"{self.reranker_threshold:.4f}."
            )
        else:
            best_score = self._best_reranker_score(chunks)

            reason = (
                "Insufficient relevant evidence. "
                f"Required at least {self.min_relevant_chunks} "
                f"chunk(s) with a reranker score of "
                f"{self.reranker_threshold:.4f} or higher. "
                f"Best score: {self._format_score(best_score)}."
            )

        return RelevanceDecision(
            is_relevant=is_relevant,
            reason=reason,
            accepted_chunks=accepted_chunks,
            rejected_chunks=rejected_chunks,
        )

    @staticmethod
    def _best_reranker_score(
        chunks: list[RetrievedChunk],
    ) -> float | None:
        scores = [
            chunk.reranker_score
            for chunk in chunks
            if chunk.reranker_score is not None
        ]

        if not scores:
            return None

        return max(scores)

    @staticmethod
    def _format_score(score: float | None) -> str:
        if score is None:
            return "not available"

        return f"{score:.4f}"