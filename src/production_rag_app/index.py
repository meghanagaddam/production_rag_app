from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models
from rich import print

from production_rag_app.chunk_store import (
    iter_chunk_batches,
    load_chunks,
)
from production_rag_app.config import (
    CHUNKS_FILE,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    QDRANT_UPSERT_BATCH_SIZE,
    VECTOR_DB_DIR,
    create_data_directories,
)
from production_rag_app.embeddings import EmbeddingService
from production_rag_app.models import DocumentChunk


class QdrantIndexer:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        client: QdrantClient | None = None,
    ) -> None:
        self.embedding_service = embedding_service

        self.client = client or QdrantClient(
            path=str(VECTOR_DB_DIR)
        )

    def ensure_collection(self) -> None:
        if self.client.collection_exists(COLLECTION_NAME):
            self._validate_existing_collection()
            return

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=self.embedding_service.embedding_dimension,
                distance=models.Distance.COSINE,
            ),
        )

        print(
            f"[green]Created Qdrant collection:[/green] "
            f"{COLLECTION_NAME}"
        )

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> int:
        if not chunks:
            return 0

        indexed_count = 0

        batches = iter_chunk_batches(
            chunks=chunks,
            batch_size=QDRANT_UPSERT_BATCH_SIZE,
        )

        for batch_number, chunk_batch in enumerate(
            batches,
            start=1,
        ):
            texts = [
                self._create_embedding_text(chunk)
                for chunk in chunk_batch
            ]

            embeddings = self.embedding_service.embed_documents(texts)

            points = [
                models.PointStruct(
                    id=self._create_point_id(chunk),
                    vector=embedding.tolist(),
                    payload=self._create_payload(chunk),
                )
                for chunk, embedding in zip(
                    chunk_batch,
                    embeddings,
                    strict=True,
                )
            ]

            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True,
            )

            indexed_count += len(points)

            print(
                f"[cyan]Indexed batch {batch_number}:[/cyan] "
                f"{len(points)} chunks "
                f"({indexed_count}/{len(chunks)})"
            )

        return indexed_count

    def _validate_existing_collection(self) -> None:
        collection = self.client.get_collection(
            collection_name=COLLECTION_NAME
        )

        vectors_config = collection.config.params.vectors

        existing_dimension = getattr(vectors_config, "size", None)

        if (
            existing_dimension is not None
            and existing_dimension
            != self.embedding_service.embedding_dimension
        ):
            raise ValueError(
                "Existing Qdrant collection has an incompatible "
                f"vector dimension. Existing: {existing_dimension}; "
                f"embedding model: "
                f"{self.embedding_service.embedding_dimension}. "
                "Delete or migrate the collection before continuing."
            )

    @staticmethod
    def _create_point_id(chunk: DocumentChunk) -> str:
        stable_key = (
            f"{chunk.document_id}:{chunk.chunk_index}"
        )

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                stable_key,
            )
        )

    @staticmethod
    def _create_embedding_text(
        chunk: DocumentChunk,
    ) -> str:
        sections: list[str] = []

        if chunk.headings:
            sections.append(
                " > ".join(chunk.headings)
            )

        sections.append(chunk.text)

        return "\n\n".join(sections)

    @staticmethod
    def _create_payload(
        chunk: DocumentChunk,
    ) -> dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "source_file": chunk.source_file,
            "source_path": chunk.source_path,
            "page_numbers": chunk.page_numbers,
            "headings": chunk.headings,
            "metadata": chunk.metadata,
            "embedding_model": EMBEDDING_MODEL_NAME,
        }


def main() -> None:
    create_data_directories()

    print(
        f"[bold cyan]Loading chunks from:[/bold cyan] "
        f"{CHUNKS_FILE}"
    )

    chunks = load_chunks(CHUNKS_FILE)

    print(f"Chunks loaded: {len(chunks)}")
    print(
        f"Embedding model: {EMBEDDING_MODEL_NAME}"
    )

    embedding_service = EmbeddingService()

    print(
        f"Embedding dimension: "
        f"{embedding_service.embedding_dimension}"
    )

    indexer = QdrantIndexer(
        embedding_service=embedding_service
    )

    indexer.ensure_collection()

    indexed_count = indexer.index_chunks(chunks)

    collection_info = indexer.client.get_collection(
        collection_name=COLLECTION_NAME
    )

    print()
    print("[bold green]Vector indexing completed.[/bold green]")
    print(f"Chunks indexed: {indexed_count}")
    print(
        f"Collection: {COLLECTION_NAME}"
    )
    print(
        f"Qdrant directory: {VECTOR_DB_DIR}"
    )
    print(
        f"Collection points: "
        f"{collection_info.points_count}"
    )


if __name__ == "__main__":
    main()