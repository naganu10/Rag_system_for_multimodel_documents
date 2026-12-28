"""Step 4: Voyage embeddings. text/table chunks -> voyage-3.5; picture/drawing chunks -> voyage-multimodal-3.

Cache: EMBED_DIR/<doc_id>.parquet  (chunk_id, embedding_model, embedding[list<float>])
Only chunks missing from the cache (or whose embed_text changed) are sent.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from eng_rag import config
from eng_rag.settings import get_settings

MAX_IMAGE_SIDE = 1024   # multimodal inputs: keep crops small enough for the token budget


def _text_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _cache_path(doc_id: str) -> Path:
    return config.EMBED_DIR / f"{doc_id}.parquet"


def load_embeddings(doc_id: str) -> dict[str, dict]:
    """chunk_id -> {embedding_model, text_hash, embedding}"""
    path = _cache_path(doc_id)
    if not path.exists():
        return {}
    table = pq.read_table(path).to_pylist()
    return {r["chunk_id"]: r for r in table}


def _write(doc_id: str, rows: dict[str, dict]):
    schema = pa.schema([
        ("chunk_id", pa.string()),
        ("embedding_model", pa.string()),
        ("text_hash", pa.string()),
        ("embedding", pa.list_(pa.float32())),
    ])
    table = pa.Table.from_pylist(list(rows.values()), schema=schema)
    pq.write_table(table, _cache_path(doc_id))


class Voyage:
    def __init__(self):
        import voyageai

        self.client = voyageai.Client(api_key=get_settings().voyage_api_key)

    def _retry(self, fn, what: str):
        delay = 5.0
        for attempt in range(5):
            try:
                return fn()
            except Exception as e:
                print(f"    voyage {what} error ({str(e)[:100]}), retry in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"voyage {what}: gave up")

    def embed_text(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), config.TEXT_EMBED_BATCH):
            batch = texts[i:i + config.TEXT_EMBED_BATCH]
            r = self._retry(lambda: self.client.embed(batch, model=config.TEXT_EMBED_MODEL,
                                                      input_type=input_type, truncation=True), "embed")
            out.extend(r.embeddings)
        return out

    def embed_multimodal(self, inputs: list[list], input_type: str = "document") -> list[list[float]]:
        """inputs: list of [str, ..., PIL.Image] interleaved lists."""
        out: list[list[float]] = []
        for i in range(0, len(inputs), config.VISUAL_EMBED_BATCH):
            batch = inputs[i:i + config.VISUAL_EMBED_BATCH]
            r = self._retry(lambda: self.client.multimodal_embed(batch, model=config.VISUAL_EMBED_MODEL,
                                                                 input_type=input_type), "multimodal_embed")
            out.extend(r.embeddings)
        return out

    def embed_query(self, query: str, modality: str) -> list[float]:
        if modality == "visual":
            return self.embed_multimodal([[query]], input_type="query")[0]
        return self.embed_text([query], input_type="query")[0]


def _load_image(path: str | None):
    if not path or not Path(path).exists():
        return None
    from PIL import Image

    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = MAX_IMAGE_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    return img


def embed_chunks(doc_id: str, chunks: list[dict], dry_run: bool = False) -> dict[str, dict]:
    """Embed every chunk not yet cached. Returns the full cache for this doc."""
    cache = load_embeddings(doc_id)
    text_todo, visual_todo = [], []
    for c in chunks:
        h = _text_hash(c["embed_text"])
        hit = cache.get(c["chunk_id"])
        if hit and hit["text_hash"] == h and hit["embedding_model"] == c["embedding_model"]:
            continue
        (visual_todo if c["chunk_type"] in ("picture", "drawing") else text_todo).append(c)

    print(f"[embed] {len(cache)} cached, {len(text_todo)} text + {len(visual_todo)} visual to embed")
    if dry_run or not (text_todo or visual_todo):
        return cache

    vo = Voyage()
    if text_todo:
        vecs = vo.embed_text([c["embed_text"] for c in text_todo])
        for c, v in zip(text_todo, vecs):
            cache[c["chunk_id"]] = {"chunk_id": c["chunk_id"], "embedding_model": config.TEXT_EMBED_MODEL,
                                    "text_hash": _text_hash(c["embed_text"]), "embedding": [float(x) for x in v]}
    if visual_todo:
        inputs = []
        for c in visual_todo:
            parts: list = [c["embed_text"][:6000]]
            img = _load_image(c.get("image_path"))
            if img is not None:
                parts.append(img)
            inputs.append(parts)
        vecs = vo.embed_multimodal(inputs)
        for c, v in zip(visual_todo, vecs):
            cache[c["chunk_id"]] = {"chunk_id": c["chunk_id"], "embedding_model": config.VISUAL_EMBED_MODEL,
                                    "text_hash": _text_hash(c["embed_text"]), "embedding": [float(x) for x in v]}
    _write(doc_id, cache)
    print(f"[embed] wrote {len(cache)} vectors -> {_cache_path(doc_id).name}")
    return cache
