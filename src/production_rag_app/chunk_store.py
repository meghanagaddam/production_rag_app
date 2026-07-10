from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from production_rag_app.models import DocumentChunk


def load_chunks(path: Path) -> list[DocumentChunk]:
    if not path.exists():
        raise FileNotFoundError(
            f"Chunks file does not exist: {path}. "
            "Run the ingestion pipeline first."
        )

    chunks: list[DocumentChunk] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            cleaned_line = line.strip()

            if not cleaned_line:
                continue

            try:
                raw_chunk = json.loads(cleaned_line)
                chunk = DocumentChunk.model_validate(raw_chunk)
                chunks.append(chunk)

            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid chunk at line {line_number} in {path}: {exc}"
                ) from exc

    return chunks


def iter_chunk_batches(
    chunks: list[DocumentChunk],
    batch_size: int,
) -> Iterator[list[DocumentChunk]]:
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    for start_index in range(0, len(chunks), batch_size):
        yield chunks[start_index : start_index + batch_size]