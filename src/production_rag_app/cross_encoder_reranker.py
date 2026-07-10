from __future__ import annotations

from sentence_transformers import CrossEncoder

from production_rag_app.config import RERANKER_MODEL_NAME
from production_rag_app.reranker import Reranker
from production_rag_app.retrieval_models import RetrievedChunk


class CrossEncoderReranker(Reranker):
    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
    ) -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        limit: int,
    ) -> list[RetrievedChunk]:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        if limit <= 0:
            raise ValueError("Reranking limit must be greater than zero.")

        if not chunks:
            return []

        query_chunk_pairs = [
            (
                cleaned_query,
                self._create_reranking_text(chunk),
            )
            for chunk in chunks
        ]

        scores = self.model.predict(
            query_chunk_pairs,
            show_progress_bar=False,
        )

        scored_chunks: list[RetrievedChunk] = []

        for chunk, score in zip(
            chunks,
            scores,
            strict=True,
        ):
            updated_chunk = chunk.model_copy(
                update={
                    "reranker_score": float(score),
                }
            )
            scored_chunks.append(updated_chunk)

        scored_chunks.sort(
            key=lambda chunk: (
                chunk.reranker_score
                if chunk.reranker_score is not None
                else float("-inf")
            ),
            reverse=True,
        )

        return scored_chunks[:limit]

    @staticmethod
    def _create_reranking_text(
        chunk: RetrievedChunk,
    ) -> str:
        sections: list[str] = []

        if chunk.headings:
            sections.append(
                " > ".join(chunk.headings)
            )

        sections.append(chunk.text)

        return "\n\n".join(sections)