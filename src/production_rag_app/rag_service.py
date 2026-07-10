from __future__ import annotations

from production_rag_app.generation_models import RAGResponse
from production_rag_app.llm import LLM
from production_rag_app.prompt_builder import RAGPromptBuilder
from production_rag_app.retrieval_pipeline import RetrievalPipeline


class RAGService:
    def __init__(
        self,
        *,
        retrieval_pipeline: RetrievalPipeline,
        llm: LLM,
        prompt_builder: RAGPromptBuilder,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.llm = llm
        self.prompt_builder = prompt_builder

    def answer(
        self,
        query: str,
        *,
        candidate_count: int = 20,
        final_context_count: int = 5,
        score_threshold: float | None = None,
    ) -> RAGResponse:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        retrieved_chunks = self.retrieval_pipeline.retrieve(
            query=cleaned_query,
            candidate_count=candidate_count,
            final_count=final_context_count,
            score_threshold=score_threshold,
        )

        if not retrieved_chunks:
            return self._empty_retrieval_response(cleaned_query)

        messages = self.prompt_builder.build_messages(
            query=cleaned_query,
            chunks=retrieved_chunks,
        )

        llm_response = self.llm.generate(messages)

        return RAGResponse(
            query=cleaned_query,
            answer=llm_response.content,
            sources=retrieved_chunks,
            metrics=llm_response.metrics,
        )

    def _empty_retrieval_response(
        self,
        query: str,
    ) -> RAGResponse:
        from production_rag_app.config import LLM_MODEL_NAME
        from production_rag_app.generation_models import (
            GenerationMetrics,
        )

        return RAGResponse(
            query=query,
            answer=(
                "I could not find enough information "
                "in the provided documents."
            ),
            sources=[],
            metrics=GenerationMetrics(
                model=LLM_MODEL_NAME,
            ),
        )