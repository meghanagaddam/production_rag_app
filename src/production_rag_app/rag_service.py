from __future__ import annotations

from production_rag_app.config import (
    ABSTENTION_MESSAGE,
    LLM_MODEL_NAME,
)
from production_rag_app.generation_models import (
    GenerationMetrics,
    RAGResponse,
)
from production_rag_app.llm import LLM
from production_rag_app.prompt_builder import RAGPromptBuilder
from production_rag_app.relevance_gate import RelevanceGate
from production_rag_app.retrieval_pipeline import RetrievalPipeline


class RAGService:
    def __init__(
        self,
        *,
        retrieval_pipeline: RetrievalPipeline,
        relevance_gate: RelevanceGate,
        llm: LLM,
        prompt_builder: RAGPromptBuilder,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.relevance_gate = relevance_gate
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

        relevance_decision = self.relevance_gate.evaluate(
            query=cleaned_query,
            chunks=retrieved_chunks,
        )

        if not relevance_decision.is_relevant:
            return self._abstention_response(
                query=cleaned_query,
                reason=relevance_decision.reason,
                sources=retrieved_chunks,
            )

        accepted_chunks = relevance_decision.accepted_chunks

        messages = self.prompt_builder.build_messages(
            query=cleaned_query,
            chunks=accepted_chunks,
        )

        llm_response = self.llm.generate(messages)

        return RAGResponse(
            query=cleaned_query,
            answer=llm_response.content,
            sources=accepted_chunks,
            metrics=llm_response.metrics,
            abstained=False,
            relevance_reason=relevance_decision.reason,
        )

    @staticmethod
    def _abstention_response(
        *,
        query: str,
        reason: str,
        sources: list,
    ) -> RAGResponse:
        return RAGResponse(
            query=query,
            answer=ABSTENTION_MESSAGE,
            sources=sources,
            metrics=GenerationMetrics(
                model=LLM_MODEL_NAME,
            ),
            abstained=True,
            relevance_reason=reason,
        )