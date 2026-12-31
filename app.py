"""Streamlit viewer: chunks on the page, retrieval per question, embedding inspection.

    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from eng_rag import config
from eng_rag import retrieval as R
from eng_rag.chunking import load_chunks
from eng_rag.embeddings import load_embeddings
from eng_rag.parse_docling import load_meta, page_image_path

st.set_page_config(page_title="Engineering RAG inspector", layout="wide")

COLORS = {"text": (46, 125, 255), "table": (0, 160, 90), "picture": (230, 120, 0), "drawing": (200, 0, 120)}


# ---------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def _docs() -> dict[str, dict]:
    return {d: load_meta(d) for d in R.list_doc_ids()}


@st.cache_data(show_spinner=False)
def _chunks(doc_id: str) -> list[dict]:
    return load_chunks(doc_id)


@st.cache_data(show_spinner=False)
def _emb(doc_id: str) -> dict:
    return load_embeddings(doc_id)


@st.cache_data(show_spinner=False)
def _page_pts(doc_id: str, page_no: int) -> tuple[float, float]:
    import fitz

    pdf = fitz.open(load_meta(doc_id)["doc_path"])
    r = pdf[page_no - 1].rect
    return (r.width, r.height)


def _page_img(doc_id: str, page_no: int) -> Image.Image | None:
    p = page_image_path(doc_id, page_no)
    return Image.open(p).convert("RGB") if p else None


def _bboxes(c: dict) -> list[dict]:
    b = c.get("bboxes") or []
    if isinstance(b, str):
        try:
            b = json.loads(b)
        except Exception:
            b = []
    return b


def draw_boxes(doc_id: str, page_no: int, chunks: list[dict], selected: set[str]) -> Image.Image | None:
    img = _page_img(doc_id, page_no)
    if img is None:
        return None
    pw, ph = _page_pts(doc_id, page_no)
    sx, sy = img.width / pw, img.height / ph
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for c in chunks:
        for b in _bboxes(c):
            if b["page"] != page_no:
                continue
            if "BOTTOM" in str(b.get("origin", "")).upper():
                y0, y1 = (ph - b["t"]) * sy, (ph - b["b"]) * sy
            else:
                y0, y1 = b["t"] * sy, b["b"] * sy
            x0, x1 = b["l"] * sx, b["r"] * sx
            col = COLORS.get(c["chunk_type"], (120, 120, 120))
            sel = c["chunk_id"] in selected
            d.rectangle([x0, min(y0, y1), x1, max(y0, y1)], outline=col + (255,), width=6 if sel else 2,
                        fill=col + (70 if sel else 18,))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def chunk_label(c: dict) -> str:
    return f"p{c['page_start']} · {c['chunk_type']} · {(c.get('heading_path_str') or '')[:45]} · {c['chunk_id'][:6]}"


def show_content(c: dict):
    ct = c.get("content") or ""
    if c["chunk_type"] == "table" and ct.lstrip().startswith("<table"):
        st.markdown(ct, unsafe_allow_html=True)
    elif "```mermaid" in ct:
        st.markdown(ct)
    else:
        st.write(ct)


def chunk_card(c: dict, emb: dict | None = None):
    cols = st.columns([1, 1, 1, 1, 1])
    cols[0].metric("type", c["chunk_type"])
    cols[1].metric("source", c["source"])
    cols[2].metric("page", c["page_start"])
    cols[3].metric("chars", c["char_count"])
    cols[4].metric("review flag", str(c["review_flag"]))
    hp = c.get("heading_path") or []
    if isinstance(hp, str):
        try:
            hp = json.loads(hp)
        except Exception:
            hp = [hp]
    st.caption("heading path: " + (" › ".join(hp) or "(none)"))
    if c.get("image_path") and Path(str(c["image_path"])).exists():
        st.image(str(c["image_path"]), caption="crop sent to Gemini / Voyage", width=420)
    st.markdown("**content** (what the answer model reads)")
    show_content(c)
    with st.expander("embed_text (what is embedded and BM25-indexed)"):
        st.code(c.get("embed_text") or "", language="text")
    with st.expander("keywords / standards / identifiers"):
        st.write({"keywords": c.get("keywords"), "standards": c.get("standards"),
                  "drawing_number": c.get("drawing_number"), "revision": c.get("revision"),
                  "picture_class": c.get("picture_class"), "class_confidence": c.get("class_confidence"),
                  "element_refs": c.get("element_refs"), "chunk_id": c["chunk_id"]})


# ---------------------------------------------------------------- sidebar
docs = _docs()
if not docs:
    st.error("No parsed documents in data/chunks. Run the pipeline first.")
    st.stop()
st.sidebar.title("Engineering RAG")
store_name = st.sidebar.selectbox("Search backend", ["databricks", "qdrant"],
                                  help="databricks = Vector Search indexes with all 104 documents; "
                                       "qdrant = local copy, only the documents pushed to it (the first 5)")
if store_name == "qdrant":
    st.sidebar.warning("qdrant holds only the documents pushed to it locally (5 of 104). Use databricks for the full corpus.")


@st.cache_resource(show_spinner=False)
def _warm(name: str) -> bool:
    """Once per server process: build the search clients in the background so the first question is fast."""
    import threading

    from eng_rag.router import warm_up

    threading.Thread(target=warm_up, args=(name,), daemon=True).start()
    return True


_warm(store_name)
_doc_labels = {docs[d]["file_name"]: d for d in docs}
doc_id = _doc_labels[st.sidebar.selectbox("Document", list(_doc_labels))]
chunks = _chunks(doc_id)
emb = _emb(doc_id)
st.sidebar.caption(f"{docs[doc_id]['num_pages']} pages · {len(chunks)} chunks · {len(emb)} vectors")
by_type = pd.Series([c["chunk_type"] for c in chunks]).value_counts()
st.sidebar.dataframe(by_type.rename("chunks"), width=200)

tab_chunks, tab_ask, tab_emb, tab_eval, tab_chat = st.tabs(
    ["1 · Chunks on the page", "2 · Ask / retrieval", "3 · Embeddings", "4 · Evals", "5 · Chat"])

# ---------------------------------------------------------------- tab 1
with tab_chunks:
    left, right = st.columns([1.1, 1])
    with left:
        page_no = st.slider("Page", 1, docs[doc_id]["num_pages"], 1)
        on_page = [c for c in chunks if c["page_start"] <= page_no <= c["page_end"]]
        choice = st.selectbox("Chunk on this page", ["(all)"] + [chunk_label(c) for c in on_page])
        selected = {c["chunk_id"] for c in on_page if chunk_label(c) == choice}
        img = draw_boxes(doc_id, page_no, on_page, selected)
        if img is not None:
            st.image(img, width='stretch')
        st.caption("blue = text · green = table · orange = picture · pink = drawing. Thick outline = selected chunk.")
    with right:
        if selected:
            chunk_card(next(c for c in on_page if c["chunk_id"] in selected), emb)
        else:
            st.markdown(f"**{len(on_page)} chunks on page {page_no}**")
            for c in on_page:
                with st.expander(chunk_label(c)):
                    show_content(c)

# ---------------------------------------------------------------- tab 2
with tab_ask:
    qs = R.load_questions() if R.QUESTIONS_PATH.exists() else []
    preset = st.selectbox("Test question", ["(type your own)"] + [f"[{q['kind']}] {q['question']}" for q in qs])
    default = "" if preset.startswith("(") else preset.split("] ", 1)[1]
    question = st.text_input("Question", value=default)
    c0, c1, c2, c3, c4 = st.columns(5)
    use_agent = c0.checkbox("use retrieval agent", value=True,
                            help="Gemini plans which indexes, how many hits, document filter and query rewrites; "
                                 "then reciprocal-rank fusion and Voyage rerank-2.5. Off = fixed 5 text + 3 visual.")
    k_text = c1.number_input("text/table hits", 0, 20, 5, disabled=use_agent)
    k_visual = c2.number_input("picture/drawing hits", 0, 20, 3, disabled=use_agent)
    only_this_doc = c3.checkbox("restrict to selected document", value=False, disabled=use_agent)
    want_answer = c4.checkbox("generate answer with Gemini", value=True)

    if st.button("Retrieve", type="primary") and question.strip():
        import time as _time
        _t0 = _time.perf_counter()
        if use_agent:
            from eng_rag.router import agentic_retrieve

            with st.spinner("planning + hybrid search + rerank…"):
                hits, trace = agentic_retrieve(question, store_name)
            st.session_state["trace"] = trace
        else:
            with st.spinner("hybrid search…"):
                res = R.retrieve(question, store_name, int(k_text), int(k_visual), doc_id if only_this_doc else None)
            hits = res["merged"]
            st.session_state["trace"] = None
        st.session_state["last"] = (question, hits)
        _t_search = _time.perf_counter() - _t0
        if want_answer and hits:
            with st.spinner("Gemini answering…"):
                st.session_state["answer"] = R.answer(question, hits)
        else:
            st.session_state["answer"] = ""
        st.session_state["ask_timing"] = (round(_t_search, 1), round(_time.perf_counter() - _t0, 1))

    if "last" in st.session_state:
        question, hits = st.session_state["last"]
        if st.session_state.get("ask_timing"):
            _s, _t = st.session_state["ask_timing"]
            st.caption(f"⏱ {_t} s total · {_s} s retrieval · {round(_t - _s, 1)} s answer")
        if st.session_state.get("answer"):
            st.markdown("### Answer")
            st.markdown(st.session_state["answer"])
            # figures/drawings the answer actually cites, shown with the answer
            cited = [h for h in R.cited_hits(st.session_state["answer"], hits)
                     if h.get("chunk_type") in ("picture", "drawing")]
            if cited:
                st.markdown("**Figures used in the answer**")
                cols = st.columns(min(len(cited), 3))
                for j, h in enumerate(cited):
                    n = hits.index(h) + 1
                    with cols[j % len(cols)]:
                        shown = False
                        pth = h.get("image_path")
                        if pth and Path(str(pth)).exists():
                            st.image(str(pth), width='stretch'); shown = True
                        else:
                            img = draw_boxes(h["doc_id"], int(h["page_start"]), [{**h}], {h["chunk_id"]})
                            if img is not None:
                                st.image(img, width='stretch'); shown = True
                        cap = f"[{n}] {h['chunk_type']} · {h['file_name'][:30]} p{h['page_start']}"
                        st.caption(cap if shown else cap + " (no image available)")
        trace = st.session_state.get("trace")
        if trace:
            p = trace["plan"]
            with st.container(border=True):
                st.markdown("**Agent plan**  ·  source: `" + str(p.get("source")) + "`")
                pc = st.columns(4)
                pc[0].metric("intent", p["intent"])
                pc[1].metric("indexes", " + ".join(p["modalities"]))
                pc[2].metric("k text / visual", f"{p['k_text']} / {p['k_visual']}")
                pc[3].metric("document filter", p.get("doc_key") or "any")
                st.caption("reason: " + (p.get("reason") or ""))
                st.caption("queries searched: " + " | ".join(p["queries"]))
                st.caption(f"{trace['fused_candidates']} candidates after fusion → reranked to {len(hits)}")
        st.markdown(f"### Retrieved chunks ({len(hits)})  —  backend: `{store_name}`")
        # dense-only ranking on the local vectors, to compare with the hybrid order
        all_chunks = R.all_chunks()
        all_emb = R.all_embeddings()
        dense_t = {cid: i for i, (cid, _) in enumerate(R.dense_rank(question, "text", all_chunks, all_emb, 50), 1)}
        dense_v = {cid: i for i, (cid, _) in enumerate(R.dense_rank(question, "visual", all_chunks, all_emb, 50), 1)}
        rows = []
        for i, h in enumerate(hits, 1):
            dr = (dense_t if h["modality"] == "text" else dense_v).get(h["chunk_id"])
            row = {"#": i, "modality": h["modality"], "type": h["chunk_type"], "file": h["file_name"][:28],
                   "page": h["page_start"], "section": (h.get("heading_path_str") or "")[:45],
                   "score": round(h.get("score") or 0, 4), "vector-only rank": str(dr) if dr else ">50"}
            if trace:
                row["rank before rerank"] = h.get("rank_before_rerank")
                row["found by query"] = (h.get("found_by") or "")[:40]
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.caption("`score` is the Voyage rerank relevance when the agent is on, else the hybrid RRF score. "
                   "`vector-only rank` is the position from cosine similarity alone (local vectors): a chunk with a good "
                   "score but a poor vector-only rank was found by BM25 keywords, and vice versa. "
                   "`rank before rerank` shows how much the reranker moved it.")
        for i, h in enumerate(hits, 1):
            with st.expander(f"[{i}] {h['modality']} · {h['chunk_type']} · {h['file_name'][:30]} p{h['page_start']} · {(h.get('heading_path_str') or '')[:50]}"):
                hc = {**h}
                a, b = st.columns([1, 1])
                with a:
                    img = draw_boxes(h["doc_id"], int(h["page_start"]), [hc], {h["chunk_id"]})
                    if img is not None:
                        st.image(img, width='stretch')
                with b:
                    show_content(h)
                    with st.expander("embed_text"):
                        st.code(h.get("embed_text") or "", language="text")

# ---------------------------------------------------------------- tab 3
with tab_emb:
    st.markdown(
        "An embedding is a 1024-number vector. You cannot read it, but you can check it two ways: "
        "**(a)** the nearest neighbours of a chunk should be about the same topic, and "
        "**(b)** chunks from the same section should sit near each other on the 2-D map below. "
        "Tab 2 adds the third check: the vector-only rank of the chunk that actually answers the question."
    )
    modality = st.radio("Modality", ["text (voyage-3.5)", "visual (voyage-multimodal-3)"], horizontal=True)
    visual = modality.startswith("visual")
    sub = [c for c in chunks if (c["chunk_type"] in ("picture", "drawing")) == visual]
    if not sub:
        st.info("no chunks of this modality in this document")
    else:
        pick = st.selectbox("Chunk", [chunk_label(c) for c in sub])
        me = next(c for c in sub if chunk_label(c) == pick)
        st.markdown("**Selected chunk**")
        show_content(me)
        st.markdown("**Nearest neighbours (cosine)**")
        nb = R.neighbors(me["chunk_id"], chunks, emb, k=6)
        by_id = {c["chunk_id"]: c for c in chunks}
        st.dataframe(pd.DataFrame([{"cosine": round(s, 3), "page": by_id[i]["page_start"], "type": by_id[i]["chunk_type"],
                                    "section": (by_id[i].get("heading_path_str") or "")[:50],
                                    "preview": by_id[i]["content"][:90].replace("\n", " ")} for i, s in nb]),
                     hide_index=True, width='stretch')
        pts = R.pca_2d(sub, emb)
        if pts:
            df = pd.DataFrame(pts)
            df["selected"] = df["chunk_id"] == me["chunk_id"]
            df["size"] = df["selected"].map({True: 220, False: 40})
            st.markdown("**2-D projection (PCA) of this modality's vectors, coloured by chunk type**")
            st.scatter_chart(df, x="x", y="y", color="chunk_type", size="size", height=450)
            with st.expander("points table (heading per dot)"):
                st.dataframe(df[["page", "chunk_type", "heading", "x", "y"]], hide_index=True, width='stretch')


# ---------------------------------------------------------------- tab 4
with tab_eval:
    from eng_rag.evals import RESULTS_DIR

    files = sorted(RESULTS_DIR.glob("*.json"), reverse=True)
    if not files:
        st.info("No eval runs yet. Run:  python -m eng_rag.evals run --store qdrant --mode full")
    else:
        ca, cb = st.columns(2)
        by_name = {p.name: p for p in files}
        fa = by_name[ca.selectbox("Run", list(by_name))]
        fb_name = cb.selectbox("Compare with (optional)", ["—"] + list(by_name))
        fb = by_name.get(fb_name)
        A = json.loads(Path(fa).read_text(encoding="utf-8"))
        st.caption(f"store={A['run']['store']} · mode={A['run']['mode']} · router={A['run']['router']} · {A['run']['timestamp']}")
        summ = A["summary"]
        if fb is not None:
            B = json.loads(Path(fb).read_text(encoding="utf-8"))
            keys = [k for k in summ if k != "n_questions"]
            st.dataframe(pd.DataFrame([{"metric": k, "selected run": summ.get(k), "other run": B["summary"].get(k),
                                        "delta": (round(summ[k] - B["summary"][k], 3)
                                                  if isinstance(summ.get(k), (int, float)) and isinstance(B["summary"].get(k), (int, float)) else None)}
                                       for k in keys]), hide_index=True, width="stretch")
        else:
            mcols = st.columns(min(6, len(summ)))
            for i, (k, v) in enumerate(summ.items()):
                mcols[i % len(mcols)].metric(k, v if v is not None else "—")
        st.markdown(
            "**Reading the numbers.** hit@5 / MRR / recall / precision are computed from `expected_pages` with no LLM. "
            "faithfulness = share of answer claims the judge found supported by the retrieved chunks; "
            "answer_correctness = judge score against the human reference; context_relevance = share of retrieved chunks the "
            "judge found useful. router_* say whether the plan included the expected index and document. "
            "rerank_mean_delta > 0 means the reranker moved the correct chunk up."
        )
        rows = []
        for r in A["rows"]:
            j = r.get("judge", {})
            rows.append({"id": r["id"], "kind": r["kind"], "hit rank": r["retrieval"]["hit_rank"],
                         "p@5": r["retrieval"]["precision_at_k"], "intent": r["router"]["intent"],
                         "indexes": "+".join(r["router"]["modalities"]), "doc": r["router"]["doc_key"],
                         "rerank": f"{r['router']['rank_before_rerank']}→{r['router']['rank_after_rerank']}",
                         "faithful": (j.get("faithfulness") or {}).get("score"),
                         "correct": (j.get("correctness") or {}).get("score"),
                         "ctx relev": (j.get("context_relevance") or {}).get("score"),
                         "refusal ok": r.get("refusal_ok"), "s": r.get("seconds")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for r in A["rows"]:
            with st.expander(f"{r['id']} · {r['question'][:90]}"):
                st.markdown(f"**plan**: {r['plan']['intent']} · indexes {'+'.join(r['plan']['modalities'])} · "
                            f"k {r['plan']['k_text']}/{r['plan']['k_visual']} · doc {r['plan'].get('doc_key')} · "
                            f"queries: {' | '.join(r['plan']['queries'])}")
                st.caption(r["plan"].get("reason") or "")
                if "answer" in r:
                    a1, a2 = st.columns(2)
                    a1.markdown("**answer**"); a1.markdown(r["answer"])
                    a2.markdown("**reference**"); a2.write(r.get("reference_answer", ""))
                    j = r.get("judge", {})
                    c = j.get("correctness", {})
                    st.markdown(f"**judge · correctness** {c.get('score')} ({c.get('verdict')}): {c.get('reason', '')}"
                                + (f"  · missing: {c['missing']}" if c.get("missing") else "")
                                + (f"  · wrong: {c['wrong']}" if c.get("wrong") else ""))
                    claims = (j.get("faithfulness") or {}).get("claims") or []
                    if claims:
                        st.markdown(f"**judge · faithfulness** {j['faithfulness']['score']}")
                        st.dataframe(pd.DataFrame(claims), hide_index=True, width="stretch")
                    rel = (j.get("context_relevance") or {}).get("chunks") or []
                    if rel:
                        st.markdown(f"**judge · context relevance** {j['context_relevance']['score']}")
                        st.dataframe(pd.DataFrame(rel), hide_index=True, width="stretch")
                st.markdown("**retrieved chunks**")
                st.dataframe(pd.DataFrame([{"#": i, "modality": h["modality"], "type": h["chunk_type"], "file": (h["file_name"] or "")[:28],
                                            "page": h["page_start"], "section": (h.get("heading_path_str") or "")[:45],
                                            "score": round(h["score"] or 0, 3), "before rerank": h.get("rank_before_rerank"),
                                            "found by": (h.get("found_by") or "")[:40]} for i, h in enumerate(r["hits"], 1)]),
                             hide_index=True, width="stretch")


# ---------------------------------------------------------------- tab 5
with tab_chat:
    from eng_rag.chat import ChatState, chat_turn

    if "chat_state" not in st.session_state:
        st.session_state["chat_state"] = ChatState()
        st.session_state["chat_results"] = {}     # index in history -> full result (hits, figures, trace)
    cs: ChatState = st.session_state["chat_state"]

    top = st.columns([3, 1, 1])
    top[0].caption("Multi-turn chat. Follow-ups like *and for USACE?* are resolved from the conversation memory; "
                   "the assistant asks one clarifying question when the request is ambiguous.")
    allow_clar = top[1].checkbox("ask clarifying questions", value=True)
    if top[2].button("Reset chat"):
        st.session_state["chat_state"] = ChatState(); st.session_state["chat_results"] = {}; st.rerun()

    with st.expander("working memory", expanded=False):
        st.json(cs.memory_view())

    for i, turn in enumerate(cs.history):
        with st.chat_message(turn["role"]):
            if turn.get("kind") == "clarify":
                st.markdown("❓ " + turn["content"])
            else:
                st.markdown(turn["content"])
            res = st.session_state["chat_results"].get(i)
            if res:
                if res.get("cited_figures"):
                    cols = st.columns(min(len(res["cited_figures"]), 3))
                    for j, h in enumerate(res["cited_figures"]):
                        with cols[j % len(cols)]:
                            pth = h.get("image_path")
                            if pth and Path(str(pth)).exists():
                                st.image(str(pth), width='stretch')
                            else:
                                img = draw_boxes(h["doc_id"], int(h["page_start"]), [{**h}], {h["chunk_id"]})
                                if img is not None:
                                    st.image(img, width='stretch')
                            st.caption(f"{h['chunk_type']} · {h['file_name'][:30]} p{h['page_start']}")
                tm = res.get("timing")
                if tm:
                    st.caption(f"⏱ {tm['total_s']} s total · {tm['search_s']} s memory + search · "
                               f"{round(tm['total_s'] - tm['search_s'], 1)} s answer")
                with st.expander(f"searched as: {res.get('standalone_question', '')[:90]}"):
                    p = (res.get("trace") or {}).get("plan")
                    if p:
                        st.caption(f"intent {p['intent']} · indexes {' + '.join(p['modalities'])} · "
                                   f"document filter {p.get('doc_key') or 'any'} · memory via {res.get('state_source')}")
                    if res.get("reason"):
                        st.caption("memory note: " + res["reason"])
                    for n, h in enumerate(res.get("hits") or [], 1):
                        st.markdown(f"**[{n}]** {h['modality']} · {h['chunk_type']} · {h['file_name'][:35]} p{h['page_start']} · "
                                    f"{(h.get('heading_path_str') or '')[:60]}")

    msg = st.chat_input("Ask about the documents…")
    if msg:
        with st.chat_message("user"):
            st.markdown(msg)
        with st.chat_message("assistant"):
            import time as _time
            _t0 = _time.perf_counter()
            with st.spinner("searching…"):
                res = chat_turn(cs, msg, store_name, allow_clarification=allow_clar,
                                viewing=docs[doc_id]["file_name"] if doc_id in docs else "", stream=True)
            _t_search = _time.perf_counter() - _t0
            if res["type"] == "answer_stream":
                text = st.write_stream(res["stream"])          # tokens appear as they arrive
                res = res["finalize"](text if isinstance(text, str) else "".join(map(str, text)))
            res["timing"] = {"search_s": round(_t_search, 1), "total_s": round(_time.perf_counter() - _t0, 1)}
        st.session_state["chat_results"][len(cs.history) - 1] = res
        st.rerun()
