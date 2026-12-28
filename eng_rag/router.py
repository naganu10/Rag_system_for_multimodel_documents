"""Agentic retrieval: a router decides *how* to search, then the plan is executed deterministically.

    plan = plan_query(question)                     # Gemini -> RetrievalPlan
    hits, trace = agentic_retrieve(question, store) # executes the plan, fuses, reranks with Voyage

The router only makes decisions that change which chunks come back (indexes, k, document filter,
query rewrites). The search itself stays in the vector store. Every decision is recorded in `trace`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from eng_rag import config
from eng_rag.embeddings import Voyage
from eng_rag.parse_docling import load_meta
from eng_rag.retrieval import list_doc_ids
from eng_rag.settings import get_settings

RERANK_MODEL = "rerank-2.5"
INTENTS = ["fact", "table_lookup", "visual", "procedure", "compare", "out_of_scope"]


@dataclass
class RetrievalPlan:
    intent: str = "fact"
    modalities: list[str] = field(default_factory=lambda: ["text", "visual"])
    k_text: int = 5
    k_visual: int = 3
    doc_id: str | None = None             # restrict to one document when the question names it
    doc_key: str = "any"
    queries: list[str] = field(default_factory=list)   # original + <=2 rewrites
    rerank: bool = True
    reason: str = ""
    source: str = "router"                # router | fixed | fallback


def fixed_plan(question: str, k_text: int = 5, k_visual: int = 3) -> RetrievalPlan:
    """The non-agentic baseline: both indexes, fixed k, no filter, no rewrites."""
    return RetrievalPlan(k_text=k_text, k_visual=k_visual, queries=[question], source="fixed",
                         reason="fixed plan (router disabled)")


ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "modalities": {"type": "array", "items": {"type": "string", "enum": ["text", "visual"]}},
        "k_text": {"type": "integer"},
        "k_visual": {"type": "integer"},
        "doc_key": {"type": "string",
                    "description": "key of the single document the question is about, or 'any'"},
        "rewrites": {"type": "array", "items": {"type": "string"},
                     "description": "0-2 alternative phrasings using the vocabulary engineering standards use"},
        "reason": {"type": "string", "description": "one sentence"},
    },
    "required": ["intent", "modalities", "k_text", "k_visual", "doc_key", "rewrites", "reason"],
}

ROUTER_PROMPT = """You route questions over a corpus of engineering drawing standards.
Two search indexes exist:
- text: paragraphs and tables (tables are HTML; best for numbers, sizes, tolerances, lists of requirements)
- visual: figures, flowcharts (as Mermaid), engineering drawing sheets and symbols, embedded together with the image

Documents available (key: file name):
{docs}

Decide:
- intent: fact (prose), table_lookup (a value from a table), visual (what a figure/symbol/drawing shows, or a
  flowchart decision), procedure (steps / when-to), compare (across documents or sections), out_of_scope
  (not about engineering drawings / these documents).
- modalities: which indexes to query. Both when unsure. visual only when the question is clearly about a figure,
  symbol, drawing sheet or flowchart. text only for pure prose or table lookups.
- k_text and k_visual: 0-8 each (0 for an index you skip). Table lookups need few text hits (3-4); comparisons
  need more (6-8).
- doc_key: ONLY when the question explicitly names a document or its agency. NASA / KSC / GP-435 / Kennedy ->
  the gp435 key; USACE / Army Corps / A/E/C graphics standard -> the usace key. Never infer the document from
  the topic (e.g. "symbol", "title block", "CUI" appear in several documents). Otherwise "any".
- rewrites: up to 2 alternative queries in the words a standard would use (e.g. "letter height" for "font size",
  "sheet size" for "paper size", "revision block" for "change history"). Empty if the question is already precise.

Question: {question}
"""


def docs_catalog() -> dict[str, str]:
    """alias -> doc_id for every parsed document (aliases from config, else the file stem)."""
    by_file = {load_meta(d)["file_name"]: d for d in list_doc_ids()}
    out = {}
    for alias, fname in config.DOC_ALIASES.items():
        if fname in by_file:
            out[alias] = by_file.pop(fname)
    for fname, d in by_file.items():
        out[fname.rsplit(".", 1)[0][:30]] = d
    return out


def plan_query(question: str) -> RetrievalPlan:
    """Ask Gemini for a plan; fall back to the fixed plan if anything goes wrong."""
    from google import genai
    from google.genai import types

    cat = docs_catalog()
    s = get_settings()
    plan = RetrievalPlan(queries=[question])
    try:
        client = genai.Client(api_key=s.gemini_api_key)
        docs_txt = "\n".join(f"- {k}: {load_meta(v)['file_name']}" for k, v in cat.items())
        resp = client.models.generate_content(
            model=s.gemini_model,
            contents=ROUTER_PROMPT.format(docs=docs_txt, question=question),
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_schema=ROUTER_SCHEMA, temperature=0.0),
        )
        r = json.loads(resp.text)
        plan.intent = r["intent"] if r["intent"] in INTENTS else "fact"
        mods = [m for m in r["modalities"] if m in ("text", "visual")] or ["text", "visual"]
        plan.modalities = mods
        plan.k_text = max(0, min(8, int(r["k_text"]))) if "text" in mods else 0
        plan.k_visual = max(0, min(8, int(r["k_visual"]))) if "visual" in mods else 0
        if plan.k_text == 0 and plan.k_visual == 0:
            plan.k_text, plan.k_visual = 5, 3
        # Never drop the visual index entirely: many tables and charts in scanned reports exist only as
        # pictures, and the router cannot know that from the question. Two visual hits cost almost nothing.
        if plan.intent != "out_of_scope" and plan.k_visual == 0:
            plan.k_visual = config.ROUTER_MIN_K_VISUAL
            if "visual" not in plan.modalities:
                plan.modalities.append("visual")
        plan.doc_key = r.get("doc_key") or "any"
        plan.doc_id = cat.get(plan.doc_key)
        rewrites = [q.strip() for q in r.get("rewrites", []) if q and q.strip().lower() != question.lower()]
        plan.queries = [question] + rewrites[:2]
        plan.reason = r.get("reason", "")
    except Exception as e:  # the router must never block retrieval
        plan = fixed_plan(question)
        plan.source = "fallback"
        plan.reason = f"router failed, fixed plan used ({type(e).__name__}: {str(e)[:80]})"
    return plan


def rrf(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal rank fusion across several hit lists (different queries and modalities)."""
    score: dict[str, float] = {}
    best: dict[str, dict] = {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, 1):
            cid = h["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
            best.setdefault(cid, h)
    out = []
    for cid, sc in sorted(score.items(), key=lambda kv: -kv[1]):
        h = dict(best[cid])
        h["fused_score"] = sc
        out.append(h)
    return out


def rerank(question: str, hits: list[dict], top_k: int) -> list[dict]:
    """Voyage rerank-2.5 over embed_text; visual chunks carry caption + description there."""
    if not hits:
        return hits
    docs = [(h.get("embed_text") or h.get("content") or "")[:4000] for h in hits]
    res = Voyage().client.rerank(question, docs, model=RERANK_MODEL, top_k=min(top_k, len(docs)))
    out = []
    for r in res.results:
        h = dict(hits[r.index])
        h["rerank_score"] = float(r.relevance_score)
        out.append(h)
    return out


def agentic_retrieve(question: str, store_name: str = "qdrant", plan: RetrievalPlan | None = None,
                     final_k: int = 8, use_router: bool = True) -> tuple[list[dict], dict]:
    """plan -> search each (query, modality) -> RRF -> rerank. Returns (hits, trace)."""
    from eng_rag.store import get_store

    if plan is None:
        plan = plan_query(question) if use_router else fixed_plan(question)
    store = get_store(store_name)
    vo = Voyage()
    filters = {"doc_id": plan.doc_id} if plan.doc_id else None
    lists, searched = [], []
    # Safety net: when a document filter is set, the original question is also searched unfiltered, so a
    # wrong filter cannot hide the answer (filtered hits still win the fusion because they appear twice).
    jobs = [(q, filters) for q in plan.queries]
    if filters:
        jobs.append((plan.queries[0], None))
    qv_cache: dict[tuple[str, str], list[float]] = {}
    for q, flt in jobs:
        for modality, k in (("text", plan.k_text), ("visual", plan.k_visual)):
            if k <= 0:
                continue
            key = (q, modality)
            if key not in qv_cache:
                qv_cache[key] = vo.embed_query(q, modality)
            hits = store.hybrid_search(q, qv_cache[key], modality=modality, k=k, filters=flt)
            for h in hits:
                h["modality"] = modality
                h["found_by"] = q + ("" if flt else " (unfiltered)")
            lists.append(hits)
            searched.append({"query": q, "modality": modality, "k": k, "filter": flt, "returned": len(hits)})
    fused = rrf(lists)
    for i, h in enumerate(fused, 1):
        h["rank_before_rerank"] = i
    final = rerank(question, fused, final_k) if plan.rerank else fused[:final_k]
    for h in final:
        h["score"] = h.get("rerank_score", h.get("fused_score"))
    trace = {"plan": asdict(plan), "searches": searched, "fused_candidates": len(fused),
             "order_before_rerank": [h["chunk_id"] for h in fused[:final_k]],
             "order_after_rerank": [h["chunk_id"] for h in final]}
    return final, trace
