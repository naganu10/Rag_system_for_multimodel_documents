"""Step 3: DoclingDocument + vision results -> typed chunks (text | table | picture | drawing).

Every chunk has the same columns (see CHUNK_COLUMNS). `content` is what the answer LLM reads,
`embed_text` is what gets embedded / BM25-indexed.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from datetime import datetime, timezone

from langchain_text_splitters import RecursiveCharacterTextSplitter

from eng_rag import config
from eng_rag.keywords import extract_drawing_numbers, extract_keywords, extract_standards
from eng_rag.parse_docling import bbox_dict, item_image_path, load_document, load_meta
from eng_rag.routing import picture_kind, table_stats
from eng_rag.vision import load_vision

CHUNK_COLUMNS = [
    "chunk_id", "doc_id", "file_name", "doc_title",
    "chunk_type", "source", "review_flag",
    "page_start", "page_end", "bboxes", "element_refs",
    "heading_path", "heading_path_str", "section_number",
    "content", "embed_text", "keywords", "image_path",
    "table_index", "row_range", "n_rows", "n_cols", "has_spans",
    "picture_class", "class_confidence", "drawing_number", "revision", "standards",
    "embedding_model", "char_count", "created_at",
]

TEXT_LABELS = {"text", "paragraph", "list_item", "footnote", "code", "formula", "checkbox_selected",
               "checkbox_unselected", "reference", "handwritten_text"}
HEADER_LABELS = {"section_header", "title"}
SKIP_LABELS = {"page_header", "page_footer", "caption", "document_index", "marker", "empty_value"}

_TAG_RE = re.compile(r"<[^>]+>")
_TR_RE = re.compile(r"<tr\b.*?</tr>", re.S | re.I)
_SECTION_NO_RE = re.compile(r"^\s*((?:\d+|[A-Z])(?:\.\d+)+\.?|\d+\.?)\s+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _chunk_id(doc_id: str, refs: list[str], extra: str = "") -> str:
    return hashlib.sha256(f"{doc_id}|{'|'.join(refs)}|{extra}".encode()).hexdigest()[:32]


def _label(item) -> str:
    return str(getattr(item, "label", "")).split(".")[-1].lower()


def _is_body(item) -> bool:
    layer = str(getattr(item, "content_layer", "body")).split(".")[-1].lower()
    return layer == "body"


def html_to_text(s: str) -> str:
    s = re.sub(r"</t[dh]>", " | ", s, flags=re.I)
    s = re.sub(r"</tr>", "\n", s, flags=re.I)
    s = _TAG_RE.sub("", s)
    return html_lib.unescape(re.sub(r"[ \t]+", " ", s)).strip()


def _base_row(doc_id: str, meta: dict, chunk_type: str, source: str, refs: list[str], provs: list,
              heading_path: list[str]) -> dict:
    pages = sorted({p.page_no for p in provs}) or [None]
    section_number = None
    for h in reversed(heading_path):
        m = _SECTION_NO_RE.match(h)
        if m:
            section_number = m.group(1).rstrip(".")
            break
    return {
        "chunk_id": None, "doc_id": doc_id, "file_name": meta["file_name"], "doc_title": meta.get("doc_title"),
        "chunk_type": chunk_type, "source": source, "review_flag": False,
        "page_start": pages[0], "page_end": pages[-1],
        "bboxes": json.dumps([bbox_dict(p) for p in provs]), "element_refs": refs,
        "heading_path": heading_path, "heading_path_str": " > ".join(heading_path), "section_number": section_number,
        "content": "", "embed_text": "", "keywords": [], "image_path": None,
        "table_index": None, "row_range": None, "n_rows": None, "n_cols": None, "has_spans": None,
        "picture_class": None, "class_confidence": None, "drawing_number": None, "revision": None, "standards": [],
        "embedding_model": None, "char_count": 0, "created_at": _now(),
    }


def _finish(row: dict, embed_base: str) -> dict:
    kw = extract_keywords(embed_base + "\n" + (row["content"] or ""))
    row["keywords"] = kw
    row["standards"] = extract_standards(embed_base + "\n" + (row["content"] or ""))
    row["embed_text"] = (embed_base.strip() + ("\n\nKeywords: " + ", ".join(kw) if kw else "")).strip()
    row["char_count"] = len(row["content"] or "")
    row["embedding_model"] = config.VISUAL_EMBED_MODEL if row["chunk_type"] in ("picture", "drawing") else config.TEXT_EMBED_MODEL
    return row


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def split_html_table(html: str, max_chars: int = config.MAX_TABLE_CHARS) -> list[tuple[str, tuple[int, int]]]:
    """Keep whole if it fits; else split body rows, repeating the header rows. Returns [(html, (row_from,row_to))]."""
    if len(html) <= max_chars:
        return [(html, (0, html.count("<tr")))]
    rows = _TR_RE.findall(html)
    if not rows:
        return [(html, (0, 0))]
    header, body = [], []
    for r in rows:
        if not body and "<th" in r.lower():
            header.append(r)
        else:
            body.append(r)
    if not header:
        header, body = rows[:1], rows[1:]
    head_html = "".join(header)
    parts, cur, size, start = [], [], len(head_html), 0
    for i, r in enumerate(body):
        if cur and size + len(r) > max_chars:
            parts.append((f"<table>{head_html}{''.join(cur)}</table>", (start, i)))
            cur, size, start = [], len(head_html), i
        cur.append(r)
        size += len(r)
    if cur:
        parts.append((f"<table>{head_html}{''.join(cur)}</table>", (start, len(body))))
    return parts


def _referring_sentence(caption: str, nearby_texts: list[str]) -> str:
    """Sentence in nearby body text that mentions this table/figure number."""
    m = re.match(r"\s*((?:Table|Figure|Fig\.)\s*[\dA-Z]+(?:[.\-]\d+)*)", caption or "", re.I)
    if not m:
        return ""
    pat = re.compile(re.escape(m.group(1)) + r"\b", re.I)
    for t in nearby_texts:
        if pat.search(t):
            for sent in re.split(r"(?<=[.;:])\s+", t):
                if pat.search(sent):
                    return sent.strip()[:400]
    return ""


def _safe_caption(item, doc) -> str:
    try:
        return (item.caption_text(doc) or "").strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_chunks(doc_id: str) -> list[dict]:
    doc = load_document(doc_id)
    meta = load_meta(doc_id)
    vision = load_vision(doc_id)
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)

    chunks: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    section_items: list = []                      # consecutive text items under the current heading path
    section_heading: list[str] = []
    texts_by_heading: dict[str, list[str]] = {}   # for referring-sentence lookup
    headers_by_page: dict[int, list[str]] = {}    # fallback heading path for items outside the body tree
    visited: set[str] = set()
    state = {"table_counter": 0}

    def heading_path() -> list[str]:
        return [h for _, h in heading_stack]

    def flush_text():
        nonlocal section_items
        if not section_items:
            return
        hp = list(section_heading)
        texts = [t.text.strip() for t in section_items]
        body = "\n\n".join(texts)
        texts_by_heading.setdefault(" > ".join(hp), []).extend(texts)
        spans, pos = [], 0
        for t, txt in zip(section_items, texts):
            spans.append((pos, pos + len(txt), t))
            pos += len(txt) + 2
        search_from = 0
        for piece in splitter.split_text(body):
            if len(piece.strip()) < config.MIN_CHUNK_CHARS:
                continue
            start = body.find(piece, search_from)
            if start < 0:
                start = max(body.find(piece), 0)
            end = start + len(piece)
            search_from = start + 1
            items = [t for (a, b, t) in spans if a < end and b > start] or [section_items[0]]
            refs = [t.self_ref for t in items]
            provs = [p for t in items for p in (t.prov or [])]
            row = _base_row(doc_id, meta, "text", "docling", refs, provs, hp)
            row["content"] = piece.strip()
            row["chunk_id"] = _chunk_id(doc_id, refs, f"{start}:{end}")
            chunks.append(_finish(row, f"{row['heading_path_str']}\n{piece.strip()}"))
        section_items = []

    def handle_table(item, hp: list[str]):
        visited.add(item.self_ref)
        state["table_counter"] += 1
        caption = _safe_caption(item, doc)
        vrec = vision.get(item.self_ref)
        st = table_stats(item)
        if vrec and "html" in (vrec.get("result") or {}):
            html, source, review = vrec["result"]["html"], "vision", bool(vrec.get("review_flag"))
            desc = vrec["result"].get("description", "")
        else:
            try:
                html = item.export_to_html(doc, add_caption=False)
            except Exception:
                html = ""
            source, review, desc = "docling", False, ""
        if not html.strip():
            return
        nearby = texts_by_heading.get(" > ".join(hp), []) + [t.text for t in section_items]
        refer = _referring_sentence(caption, nearby)
        pieces = split_html_table(html)
        for html_part, (r0, r1) in pieces:
            row = _base_row(doc_id, meta, "table", source, [item.self_ref], item.prov or [], hp)
            row.update({
                "content": html_part, "review_flag": review, "table_index": state["table_counter"],
                "row_range": f"{r0}-{r1}" if len(pieces) > 1 else None,
                "n_rows": st["n_rows"], "n_cols": st["n_cols"], "has_spans": st["spans"] > 0,
                "image_path": item_image_path(item, doc_id),
            })
            row["chunk_id"] = _chunk_id(doc_id, [item.self_ref], f"{r0}-{r1}")
            embed_base = "\n".join(x for x in [row["heading_path_str"], caption, refer, desc, html_to_text(html_part)] if x)
            chunks.append(_finish(row, embed_base))

    def handle_picture(item, hp: list[str]):
        visited.add(item.self_ref)
        kind, cls, cconf = picture_kind(item, doc)
        if kind == "skip":
            return
        vrec = vision.get(item.self_ref)
        res = (vrec or {}).get("result") or {}
        caption = _safe_caption(item, doc)
        desc = res.get("description", "")
        chunk_type = "drawing" if kind == "drawing" else "picture"
        if kind == "chart":
            content = "\n\n".join(x for x in [desc, res.get("html_table", "")] if x)
        elif kind == "flowchart":
            mer = ("```mermaid\n" + res["mermaid"] + "\n```") if res.get("mermaid") else ""
            content = "\n\n".join(x for x in [desc, mer] if x)
        elif kind == "drawing":
            fields = {k: v for k, v in res.items() if k != "description" and v and not k.startswith("_")}
            content = "\n\n".join(x for x in [desc, json.dumps(fields, ensure_ascii=False, indent=1) if fields else ""] if x)
        else:
            content = "\n\n".join(x for x in [desc, res.get("text_in_image", "")] if x)
        if not content.strip():
            content = caption or f"[figure without description, class={cls}]"
        row = _base_row(doc_id, meta, chunk_type, "vision" if vrec else "docling", [item.self_ref], item.prov or [], hp)
        row.update({
            "content": content.strip(), "image_path": item_image_path(item, doc_id),
            "picture_class": cls, "class_confidence": round(cconf, 3),
        })
        if kind == "drawing":
            row["drawing_number"] = res.get("drawing_number") or (extract_drawing_numbers(caption + " " + desc) or [None])[0]
            row["revision"] = res.get("revision") or None
        row["chunk_id"] = _chunk_id(doc_id, [item.self_ref])
        embed_base = "\n".join(x for x in [row["heading_path_str"], caption, desc,
                                             " ".join(res.get("part_numbers") or []),
                                             " ".join(res.get("notes") or [])] if x)
        chunks.append(_finish(row, embed_base))

    # ---- reading-order walk ------------------------------------------------
    for item, _level in doc.iterate_items(with_groups=False):
        label = _label(item)
        if not _is_body(item) or label in SKIP_LABELS:
            continue

        if label in HEADER_LABELS:
            flush_text()
            level = int(getattr(item, "level", 1) or 1) if label == "section_header" else 0
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            text = (item.text or "").strip()
            if text:
                heading_stack.append((level, text))
                if item.prov:
                    headers_by_page.setdefault(item.prov[0].page_no, []).append(text)
            section_heading[:] = heading_path()
            continue

        if label in TEXT_LABELS:
            if not (item.text or "").strip():
                continue
            if section_heading != heading_path():
                flush_text()
                section_heading[:] = heading_path()
            section_items.append(item)
            continue

        if label == "table":
            handle_table(item, heading_path())
        elif label == "picture":
            handle_picture(item, heading_path())

    flush_text()

    # ---- tables / pictures the body tree did not reach (e.g. contents pages) --
    def fallback_hp(item) -> list[str]:
        if not item.prov:
            return []
        page = item.prov[0].page_no
        for p in range(page, 0, -1):
            if headers_by_page.get(p):
                return [headers_by_page[p][-1]]
        return []

    for tbl in doc.tables:
        if tbl.self_ref not in visited and _is_body(tbl):
            handle_table(tbl, fallback_hp(tbl))
    for pic in doc.pictures:
        if pic.self_ref not in visited and _is_body(pic):
            handle_picture(pic, fallback_hp(pic))

    # ---- whole-page vision fallbacks (scanned pages) -> text chunks --------
    for ref, vrec in vision.items():
        if vrec.get("kind") != "page" or not (vrec.get("result") or {}).get("markdown"):
            continue
        page_no = int(vrec["page"])
        for i, piece in enumerate(splitter.split_text(vrec["result"]["markdown"])):
            if len(piece.strip()) < config.MIN_CHUNK_CHARS:
                continue
            row = _base_row(doc_id, meta, "text", "vision", [ref], [], [])
            row.update({"page_start": page_no, "page_end": page_no, "content": piece.strip()})
            row["chunk_id"] = _chunk_id(doc_id, [ref], str(i))
            chunks.append(_finish(row, piece))

    # ---- propagate drawing_number to tables on the same page (parts lists) --
    by_page = {}
    for c in chunks:
        if c["chunk_type"] == "drawing" and c["drawing_number"]:
            by_page.setdefault(c["page_start"], c["drawing_number"])
    for c in chunks:
        if c["chunk_type"] == "table" and not c["drawing_number"] and c["page_start"] in by_page:
            c["drawing_number"] = by_page[c["page_start"]]

    chunks.sort(key=lambda c: (c["page_start"] or 0, c["chunk_type"] != "text"))
    return chunks


def write_chunks(doc_id: str, chunks: list[dict]):
    path = config.CHUNKS_DIR / f"{doc_id}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return path


def load_chunks(doc_id: str) -> list[dict]:
    path = config.CHUNKS_DIR / f"{doc_id}.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(chunks: list[dict]) -> str:
    from collections import Counter
    c = Counter((x["chunk_type"], x["source"], x["review_flag"]) for x in chunks)
    lines = [f"{len(chunks)} chunks"]
    for (t, s, r), n in sorted(c.items()):
        lines.append(f"  {t:8s} {s:8s} review={r!s:5s} {n}")
    return "\n".join(lines)
