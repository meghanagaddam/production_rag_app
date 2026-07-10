from __future__ import annotations

from pydantic import BaseModel, Field

from production_rag_app.retrieval_models import RetrievedChunk


class RelevanceDecision(BaseModel):
    is_relevant: bool
    reason: str

    accepted_chunks: list[RetrievedChunk] = Field(
        default_factory=list
    )
    rejected_chunks: list[RetrievedChunk] = Field(
        default_factory=list
    )