"""Common interface so Databricks and local Qdrant can be swapped without touching the pipeline."""
from __future__ import annotations

from abc import ABC, abstractmethod

# Columns pushed to the store (everything in CHUNK_COLUMNS plus the vector).
MODALITY_OF = {"text": "text", "table": "text", "picture": "visual", "drawing": "visual"}


def modality_of(chunk: dict) -> str:
    return MODALITY_OF[chunk["chunk_type"]]


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[dict], vectors: dict[str, list[float]]) -> dict:
        """Write chunks (+ their vectors) for both modalities. Returns counts."""

    @abstractmethod
    def ensure_index(self) -> dict:
        """Create / sync the search indexes. Returns status per modality."""

    @abstractmethod
    def hybrid_search(self, query: str, query_vector: list[float], modality: str, k: int = 10,
                      filters: dict | None = None) -> list[dict]:
        """BM25 + vector with rank fusion. Returns chunk dicts with a `score` key."""
