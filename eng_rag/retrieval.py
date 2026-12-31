"""Minimal retrieval + answer layer used by the Streamlit viewer and the eval CLI.

retrieve()  -> hybrid search on the text index and the visual index, merged by fused score
answer()    -> Gemini reads the retrieved chunks (and crops for visual chunks) and cites them
dense_rank() / neighbors() / pca_2d() -> helpers to inspect the raw embeddings
"""
from __future__ import annotations

import json
import re
import math
from pathlib import Path

import numpy as np

from eng_rag import config
from eng_rag.chunking import load_chunks
from eng_rag.embeddings import Voyage, load_embeddings
from eng_rag.settings import get_settings

QUESTIONS_PATH = config.ROOT / "eval" / "questions.json"


# ---------------------------------------------------------------- local corpus helpers
def list_doc_ids() -> list[str]:
    return sorted(p.stem for p in config.CHUNKS_DIR.glob("*.jsonl"))


def all_chunks(doc_ids: list[str] | None = None) -> list[dict]:
    out = []
    for d in doc_ids or list_doc_ids():
        out.extend(load_chunks(d))
    return out


def all_embeddings(doc_ids: list[str] | None = None) -> dict[str, dict]:
    out = {}
    for d in doc_ids or list_doc_ids():
        out.update(load_embeddings(d))
    return out


def _matrix(chunks: list[dict], emb: dict[str, dict]):
    ids = [c["chunk_id"] for c in chunks if c["chunk_id"] in emb]
    if not ids:
        return ids, np.zeros((0, config.EMBED_DIM), dtype=np.float32)
    m = np.array([emb[i]["embedding"] for i in ids], dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    return ids, m


# ---------------------------------------------------------------- retrieval
def retrieve(question: str, store_name: str = "qdrant", k_text: int = 6, k_visual: int = 4,
             doc_id: str | None = None) -> dict:
    """Run hybrid search on both indexes. Returns {'text': [...], 'visual': [...], 'merged': [...]}."""
    from eng_rag.store import get_store

    store = get_store(store_name)
    vo = Voyage()
    filters = {"doc_id": doc_id} if doc_id else None
    out = {}
    for modality, k in (("text", k_text), ("visual", k_visual)):
        if k <= 0:
            out[modality] = []
            continue
        qv = vo.embed_query(question, modality)
        hits = store.hybrid_search(question, qv, modality=modality, k=k, filters=filters)
        for h in hits:
            h["modality"] = modality
        out[modality] = hits
    merged = sorted(out["text"] + out["visual"], key=lambda h: -(h.get("score") or 0))
    out["merged"] = merged
    return out


def dense_rank(question: str, modality: str, chunks: list[dict], emb: dict[str, dict], top: int = 20) -> list[tuple[str, float]]:
    """Pure cosine ranking from the cached vectors, so you can see what the embedding alone finds."""
    sub = [c for c in chunks if (c["chunk_type"] in ("picture", "drawing")) == (modality == "visual")]
    ids, m = _matrix(sub, emb)
    if not ids:
        return []
    q = np.array(Voyage().embed_query(question, modality), dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-9
    sims = m @ q
    order = np.argsort(-sims)[:top]
    return [(ids[i], float(sims[i])) for i in order]


def neighbors(chunk_id: str, chunks: list[dict], emb: dict[str, dict], k: int = 5) -> list[tuple[str, float]]:
    """k nearest chunks (cosine) within the same modality as `chunk_id`."""
    by_id = {c["chunk_id"]: c for c in chunks}
    me = by_id.get(chunk_id)
    if me is None or chunk_id not in emb:
        return []
    visual = me["chunk_type"] in ("picture", "drawing")
    sub = [c for c in chunks if (c["chunk_type"] in ("picture", "drawing")) == visual]
    ids, m = _matrix(sub, emb)
    q = m[ids.index(chunk_id)]
    sims = m @ q
    order = [i for i in np.argsort(-sims) if ids[i] != chunk_id][:k]
    return [(ids[i], float(sims[i])) for i in order]


def pca_2d(chunks: list[dict], emb: dict[str, dict]) -> list[dict]:
    """Project one modality's vectors to 2-D for plotting (SVD, no sklearn needed)."""
    ids, m = _matrix(chunks, emb)
    if len(ids) < 3:
        return []
    c = m - m.mean(axis=0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    xy = c @ vt[:2].T
    by_id = {ch["chunk_id"]: ch for ch in chunks}
    return [{"chunk_id": i, "x": float(x), "y": float(y), "chunk_type": by_id[i]["chunk_type"],
             "heading": (by_id[i].get("heading_path_str") or "")[:40], "page": by_id[i]["page_start"],
             "file": by_id[i]["file_name"][:25]} for i, (x, y) in zip(ids, xy)]


# ---------------------------------------------------------------- answer
ANSWER_PROMPT = """You answer questions about engineering documents using ONLY the numbered context chunks below.
Each chunk has a type: text, table (HTML), picture (chart/flowchart/description) or drawing (structured JSON).
Rules:
- Cite every fact with the chunk number in square brackets, e.g. [2]. Cite the page too when useful.
- If the chunks do not contain the answer, say so plainly and name the closest chunk.
- The chunk header shows which file each chunk comes from. For a comparison, state what each document's chunks
  say; if only one of the named documents is represented, answer for that one and say which document has no
  retrieved content, rather than declaring the whole question unanswered.
- Keep numbers, units and identifiers exactly as written in the chunks.
- Answer in at most 8 sentences, then a line "Sources:" listing the chunk numbers used.
- If earlier conversation is given, use it only to understand what the user means (units they prefer, the
  document they are working with); every fact in the answer must still come from the context chunks.
{conversation}
Question: {question}

Context:
{context}
"""


def _chunk_block(i: int, h: dict) -> str:
    head = f"[{i}] type={h.get('chunk_type')} file={h.get('file_name')} page={h.get('page_start')} section={h.get('heading_path_str') or ''}"
    body = (h.get("content") or "")[:6000]
    return f"{head}\n{body}\n"


def cited_hits(answer_text: str, hits: list[dict]) -> list[dict]:
    """Hits whose chunk number appears as a [n] citation in the answer, in citation order."""
    seen, out = set(), []
    for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer_text or ""):
        for n in re.split(r"\s*,\s*", m.group(1)):
            i = int(n)
            if 1 <= i <= len(hits) and i not in seen:
                seen.add(i)
                out.append(hits[i - 1])
    return out


def _answer_parts(question: str, hits: list[dict], max_images: int, conversation: str) -> list:
    from PIL import Image

    context = "\n".join(_chunk_block(i, h) for i, h in enumerate(hits, 1))
    conv = f"\nEarlier conversation:\n{conversation[-2500:]}\n" if conversation and conversation != "(none)" else ""
    parts: list = [ANSWER_PROMPT.format(question=question, context=context, conversation=conv)]
    n_img = 0
    for i, h in enumerate(hits, 1):
        p = h.get("image_path")
        if n_img < max_images and p and Path(str(p)).exists() and h.get("chunk_type") in ("picture", "drawing"):
            parts.append(f"Image for chunk [{i}]:")
            parts.append(Image.open(p).convert("RGB"))
            n_img += 1
    return parts


def answer(question: str, hits: list[dict], max_images: int = 3, conversation: str = "") -> str:
    from google import genai
    from google.genai import types

    s = get_settings()
    client = genai.Client(api_key=s.gemini_api_key)
    resp = client.models.generate_content(model=s.gemini_model,
                                          contents=_answer_parts(question, hits, max_images, conversation),
                                          config=types.GenerateContentConfig(temperature=0.1))
    return resp.text or ""


def answer_stream(question: str, hits: list[dict], max_images: int = 3, conversation: str = ""):
    """Same as answer() but yields text pieces as Gemini produces them (for st.write_stream)."""
    from google import genai
    from google.genai import types

    s = get_settings()
    client = genai.Client(api_key=s.gemini_api_key)
    for ev in client.models.generate_content_stream(model=s.gemini_model,
                                                    contents=_answer_parts(question, hits, max_images, conversation),
                                                    config=types.GenerateContentConfig(temperature=0.1)):
        if ev.text:
            yield ev.text


# ---------------------------------------------------------------- eval CLI
def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def run_eval(*args, **kwargs):
    """Kept for backwards compatibility: the eval harness lives in eng_rag.evals."""
    from eng_rag.evals import run_eval as _run

    return _run(*args, **kwargs)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="eng_rag.retrieval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--store", default="qdrant", choices=["qdrant", "databricks"])
    a.add_argument("--k-text", type=int, default=5)
    a.add_argument("--k-visual", type=int, default=3)
    a.add_argument("--no-answer", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--store", default="qdrant", choices=["qdrant", "databricks"])
    e.add_argument("--no-answer", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "ask":
        r = retrieve(args.question, args.store, args.k_text, args.k_visual)
        for i, h in enumerate(r["merged"], 1):
            print(f"[{i}] {h['modality']:6s} {h['chunk_type']:8s} score={h.get('score', 0):.4f} "
                  f"{h['file_name'][:30]} p{h['page_start']} | {(h.get('heading_path_str') or '')[:60]}")
        if not args.no_answer:
            print("\n" + answer(args.question, r["merged"]))
    else:
        from eng_rag.evals import run_eval as _run

        _run(args.store, "retrieval" if args.no_answer else "full")

if __name__ == "__main__":
    main()
