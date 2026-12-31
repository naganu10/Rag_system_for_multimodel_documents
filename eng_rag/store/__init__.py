"""Vector store backends. `get_store("databricks" | "qdrant")`."""
from __future__ import annotations

from eng_rag.store.base import VectorStore


_CACHE: dict[str, "VectorStore"] = {}


def get_store(name: str, cached: bool = True) -> VectorStore:
    """Clients are expensive to build (Databricks ~3 s); keep one per process."""
    if cached and name in _CACHE:
        return _CACHE[name]
    st = _build_store(name)
    if cached:
        _CACHE[name] = st
    return st


def _build_store(name: str) -> VectorStore:
    if name == "databricks":
        from eng_rag.store.databricks import DatabricksStore

        return DatabricksStore()
    if name == "qdrant":
        from eng_rag.store.qdrant_local import QdrantLocalStore

        return QdrantLocalStore()
    raise ValueError(f"unknown store {name!r}")
