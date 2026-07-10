from __future__ import annotations

from pydantic import BaseModel, Field

from production_rag_app.retrieval_models import RetrievedChunk


class GenerationMetrics(BaseModel):
    model: str

    total_duration_seconds: float | None = None
    load_duration_seconds: float | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None

    prompt_eval_duration_seconds: float | None = None
    generation_duration_seconds: float | None = None

    output_tokens_per_second: float | None = None


class LLMResponse(BaseModel):
    content: str
    metrics: GenerationMetrics


class RAGResponse(BaseModel):
    query: str
    answer: str

    sources: list[RetrievedChunk] = Field(default_factory=list)

    metrics: GenerationMetrics

    abstained: bool = False
    relevance_reason: str | None = None