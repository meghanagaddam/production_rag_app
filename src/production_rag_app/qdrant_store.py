from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from production_rag_app.config import (
    COLLECTION_NAME,
    VECTOR_DB_DIR,
)
from production_rag_app.retrieval_models import RetrievedChunk
from production_rag_app.vector_store import VectorStore


class QdrantVectorStore(VectorStore):
    def __init__(
        self,
        *,
        client: QdrantClient | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.client = client or QdrantClient(
            path=str(VECTOR_DB_DIR)
        )
        self.collection_name = collection_name

    def search(
        self,
        query_vector: Sequence[float],
        *,
        limit: int = 5,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not query_vector:
            raise ValueError("Query vector cannot be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be greater than zero.")

        query_filter = self._build_filter(filters)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        return [
            self._to_retrieved_chunk(point)
            for point in response.points
        ]

    @staticmethod
    def _build_filter(
        filters: dict[str, Any] | None,
    ) -> models.Filter | None:
        if not filters:
            return None

        conditions: list[models.FieldCondition] = []

        for field_name, expected_value in filters.items():
            conditions.append(
                models.FieldCondition(
                    key=field_name,
                    match=models.MatchValue(
                        value=expected_value
                    ),
                )
            )

        return models.Filter(must=conditions)

    @staticmethod
    def _to_retrieved_chunk(
        point: models.ScoredPoint,
    ) -> RetrievedChunk:
        payload = point.payload or {}

        return RetrievedChunk(
            point_id=str(point.id),
            retrieval_score=float(point.score),
            text=str(payload.get("text", "")),
            source_file=str(
                payload.get("source_file", "unknown")
            ),
            document_id=QdrantVectorStore._optional_string(
                payload.get("document_id")
            ),
            chunk_id=QdrantVectorStore._optional_string(
                payload.get("chunk_id")
            ),
            chunk_index=QdrantVectorStore._optional_int(
                payload.get("chunk_index")
            ),
            page_numbers=QdrantVectorStore._integer_list(
                payload.get("page_numbers")
            ),
            headings=QdrantVectorStore._string_list(
                payload.get("headings")
            ),
            metadata=QdrantVectorStore._dictionary(
                payload.get("metadata")
            ),
        )

    @staticmethod
    def _optional_string(value: Any) -> str | None:
        if value is None:
            return None

        return str(value)

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value is None:
            return None

        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []

        return [
            str(item)
            for item in value
            if item is not None
        ]

    @staticmethod
    def _integer_list(value: Any) -> list[int]:
        if not isinstance(value, list):
            return []

        values: list[int] = []

        for item in value:
            try:
                values.append(int(item))
            except (TypeError, ValueError):
                continue

        return values

    @staticmethod
    def _dictionary(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            return {}

        return value