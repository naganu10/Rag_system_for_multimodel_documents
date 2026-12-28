"""Local Qdrant backend (no server, no Docker): dense + BM25-style sparse vectors with RRF fusion.

Two collections, one per embedding model: eng_rag_text, eng_rag_visual.
"""
from __future__ import annotations

import hashlib
import re
import uuid
from collections import Counter

from qdrant_client import QdrantClient, models

from eng_rag import config
from eng_rag.store.base import VectorStore, modality_of

COLLECTIONS = {"text": "eng_rag_text", "visual": "eng_rag_visual"}
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.\-]*[a-z0-9]|[a-z0-9]")
_STOP = set("the a an of and or to in on for by with is are be as at from that this it its".split())


def _tokens(text: str) -> list[str]:
    toks = _TOKEN_RE.findall((text or "").lower())
    return [t for t in toks if t not in _STOP]


def sparse_vector(text: str) -> models.SparseVector:
    """Term-frequency sparse vector; Qdrant applies IDF via Modifier.IDF on the collection."""
    counts = Counter(_tokens(text))
    if not counts:
        return models.SparseVector(indices=[], values=[])
    idx, val = [], []
    for tok, n in counts.items():
        idx.append(int(hashlib.md5(tok.encode()).hexdigest()[:8], 16) % (2**31 - 1))
        val.append(float(n))
    return models.SparseVector(indices=idx, values=val)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantLocalStore(VectorStore):
    def __init__(self, path=None):
        config.QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(path or config.QDRANT_DIR))

    def _ensure_collection(self, name: str):
        if self.client.collection_exists(name):
            return
        self.client.create_collection(
            collection_name=name,
            vectors_config={"dense": models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )

    def upsert(self, chunks: list[dict], vectors: dict[str, list[float]]) -> dict:
        counts = {"text": 0, "visual": 0, "missing_vector": 0}
        by_mod: dict[str, list[models.PointStruct]] = {"text": [], "visual": []}
        for c in chunks:
            vec = vectors.get(c["chunk_id"])
            if vec is None:
                counts["missing_vector"] += 1
                continue
            mod = modality_of(c)
            by_mod[mod].append(models.PointStruct(
                id=_point_id(c["chunk_id"]),
                vector={"dense": vec, "bm25": sparse_vector(c["embed_text"])},
                payload=c,
            ))
        for mod, points in by_mod.items():
            if not points:
                continue
            self._ensure_collection(COLLECTIONS[mod])
            for i in range(0, len(points), 256):
                self.client.upsert(COLLECTIONS[mod], points=points[i:i + 256])
            counts[mod] = len(points)
        return counts

    def ensure_index(self) -> dict:
        out = {}
        for mod, name in COLLECTIONS.items():
            if self.client.collection_exists(name):
                out[mod] = {"status": "ready", "count": self.client.count(name).count}
            else:
                out[mod] = {"status": "missing", "count": 0}
        return out

    def hybrid_search(self, query, query_vector, modality="text", k=10, filters=None):
        name = COLLECTIONS[modality]
        if not self.client.collection_exists(name):
            return []
        qfilter = None
        if filters:
            qfilter = models.Filter(must=[models.FieldCondition(key=f, match=models.MatchValue(value=v))
                                          for f, v in filters.items()])
        res = self.client.query_points(
            collection_name=name,
            prefetch=[
                models.Prefetch(query=query_vector, using="dense", limit=k * 4, filter=qfilter),
                models.Prefetch(query=sparse_vector(query), using="bm25", limit=k * 4, filter=qfilter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )
        out = []
        for p in res.points:
            row = dict(p.payload)
            row["score"] = p.score
            out.append(row)
        return out
