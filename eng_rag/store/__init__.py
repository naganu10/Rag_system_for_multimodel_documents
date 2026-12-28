"""Vector store backends. `get_store("databricks" | "qdrant")`."""
from __future__ import annotations

from eng_rag.store.base import VectorStore


def get_store(name: str) -> VectorStore:
    if name == "databricks":
        from eng_rag.store.databricks import DatabricksStore

        return DatabricksStore()
    if name == "qdrant":
        from eng_rag.store.qdrant_local import QdrantLocalStore

        return QdrantLocalStore()
    raise ValueError(f"unknown store {name!r}")
