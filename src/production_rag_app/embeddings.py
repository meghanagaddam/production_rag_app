from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from production_rag_app.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
)


class EmbeddingService:
    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

        self.model = SentenceTransformer(model_name)

        embedding_dimension = self.model.get_sentence_embedding_dimension()

        if embedding_dimension is None:
            raise ValueError(
                f"Could not determine embedding dimension for {model_name}"
            )

        self.embedding_dimension = embedding_dimension

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        if not texts:
            return np.empty(
                shape=(0, self.embedding_dimension),
                dtype=np.float32,
            )

        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> list[float]:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            cleaned_query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.astype(np.float32).tolist()