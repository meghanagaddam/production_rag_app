from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid4()))

    text: str

    source_file: str
    source_path: str

    document_id: str
    chunk_index: int

    page_numbers: list[int] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @classmethod
    def from_source(
        cls,
        *,
        text: str,
        source_path: Path,
        document_id: str,
        chunk_index: int,
        page_numbers: list[int] | None = None,
        headings: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "DocumentChunk":
        return cls(
            text=text.strip(),
            source_file=source_path.name,
            source_path=str(source_path),
            document_id=document_id,
            chunk_index=chunk_index,
            page_numbers=page_numbers or [],
            headings=headings or [],
            metadata=metadata or {},
        )