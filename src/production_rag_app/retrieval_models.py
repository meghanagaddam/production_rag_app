from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    point_id: str

    retrieval_score: float
    reranker_score: float | None = None

    text: str
    source_file: str

    document_id: str | None = None
    chunk_id: str | None = None
    chunk_index: int | None = None

    page_numbers: list[int] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)