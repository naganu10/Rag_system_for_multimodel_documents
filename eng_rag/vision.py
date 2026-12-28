"""Step 2: send routed elements (pictures, hard tables, unreadable pages) to Gemini.

Results are cached in VISION_DIR/<doc_id>.jsonl keyed by Docling self_ref, so reruns are free.
Each record: {self_ref, kind, page, model, result: {...}, reasons: [...]}
"""
from __future__ import annotations

import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

from eng_rag import config
from eng_rag.keywords import numeric_tokens
from eng_rag.parse_docling import (
    item_image, item_image_path, load_confidence, load_document, load_meta, page_image, page_image_path, page_scores,
)
from eng_rag.routing import picture_kind, table_needs_vision, page_needs_vision
from eng_rag.settings import get_settings

# ---------------------------------------------------------------------------
# Prompts + JSON schemas (one per kind)
# ---------------------------------------------------------------------------

SCHEMAS: dict[str, dict] = {
    "table": {
        "type": "object",
        "properties": {
            "html": {"type": "string", "description": "Corrected HTML <table> with thead/tbody, rowspan/colspan where cells merge. All values exactly as printed."},
            "description": {"type": "string", "description": "One or two sentences: what the table lists and its units."},
            "changed_cells": {"type": "integer", "description": "How many cells you changed relative to the draft."},
        },
        "required": ["html", "description", "changed_cells"],
    },
    "chart": {
        "type": "object",
        "properties": {
            "html_table": {"type": "string", "description": "HTML <table> of the plotted data: one row per data point or category, one column per series. Include units in headers."},
            "description": {"type": "string", "description": "What the chart shows, axes, trend, notable values."},
            "chart_type": {"type": "string"},
        },
        "required": ["html_table", "description", "chart_type"],
    },
    "flowchart": {
        "type": "object",
        "properties": {
            "mermaid": {"type": "string", "description": "Mermaid flowchart (graph TD) reproducing nodes and edges with their labels."},
            "description": {"type": "string"},
        },
        "required": ["mermaid", "description"],
    },
    "drawing": {
        "type": "object",
        "properties": {
            "drawing_number": {"type": "string", "description": "Drawing number from the title block only (e.g. 79K12345). Empty if the image has no title block. Never a figure label or document number."},
            "revision": {"type": "string", "description": "Revision letter from the title block only; empty otherwise."},
            "title": {"type": "string"},
            "sheet": {"type": "string"},
            "scale": {"type": "string"},
            "part_numbers": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "array", "items": {"type": "string"}},
            "dimensions": {"type": "array", "items": {"type": "string"}, "description": "Key dimensions and tolerances exactly as written, e.g. '2.500 ±0.005', 'Ø 0.250 THRU'"},
            "standards": {"type": "array", "items": {"type": "string"}},
            "symbols": {"type": "array", "items": {"type": "string"}, "description": "GD&T / weld / surface finish symbols present, in words"},
            "description": {"type": "string", "description": "Paragraph describing the drawing or sheet: views, components, what it depicts."},
        },
        "required": ["description"],
    },
    "other": {
        "type": "object",
        "properties": {
            "description": {"type": "string", "description": "Detailed description of the figure, including any text visible in it."},
            "text_in_image": {"type": "string"},
        },
        "required": ["description"],
    },
    "page": {
        "type": "object",
        "properties": {
            "markdown": {"type": "string", "description": "Full transcription of the page as Markdown. Keep headings, lists and tables (as HTML). Do not summarise."},
        },
        "required": ["markdown"],
    },
}

PROMPTS: dict[str, str] = {
    "table": (
        "You are checking a table extracted from an engineering standard.\n"
        "Below is a DRAFT HTML produced by a layout model. Compare it with the image and output a corrected HTML table "
        "that matches the image EXACTLY: same rows, same columns, merged cells as rowspan/colspan, every value and unit "
        "exactly as printed. Blank cells stay blank. Do not add or infer values.\n\nDRAFT:\n{draft}\n\nContext: {context}"
    ),
    "chart": (
        "This is a chart from an engineering document. Read the plotted values as precisely as the image allows and return "
        "them as an HTML table plus a description. Caption/context: {context}"
    ),
    "flowchart": (
        "This is a flowchart or block diagram from an engineering document. Reproduce it as Mermaid (graph TD) keeping every "
        "node label and edge label, and describe it. Caption/context: {context}"
    ),
    "drawing": (
        "This is an engineering drawing sheet or a drawing example from a drafting standard. Extract the title block fields, "
        "part numbers, notes, dimensions with tolerances, referenced standards and symbols exactly as written. If a field is not "
        "present leave it empty. Then describe what the drawing depicts. Nearby text on the page: {context}"
    ),
    "other": (
        "Describe this figure from an engineering document in detail so that a search engine could find it from a text query. "
        "Transcribe any text visible in it. Caption/context: {context}"
    ),
    "page": (
        "Transcribe this scanned page to Markdown. Keep headings, paragraphs, lists. Render tables as HTML. Do not summarise."
    ),
}


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------

class Gemini:
    def __init__(self):
        from google import genai

        from google.genai import types

        s = get_settings()
        # 90 s per request: without a timeout a network outage can hang every worker for many minutes.
        self.client = genai.Client(api_key=s.gemini_api_key, http_options=types.HttpOptions(timeout=90_000))
        self.model = s.gemini_model

    def ask(self, image, kind: str, context: str = "", draft: str = "") -> dict:
        from google.genai import types

        prompt = PROMPTS[kind].format(context=(context or "")[:3000], draft=(draft or "")[:12000])
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SCHEMAS[kind],
            max_output_tokens=config.VISION_MAX_OUTPUT_TOKENS,
            temperature=0.0,
        )
        delay = config.VISION_RETRY_BASE_SECONDS
        last_err = None
        for attempt in range(config.VISION_MAX_RETRIES):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=[image, prompt], config=cfg)
                text = resp.text or "{}"
                return json.loads(text)
            except json.JSONDecodeError as e:
                last_err = e
                return {"_raw": text, "_error": f"bad json: {e}"}
            except Exception as e:  # rate limit / transient
                last_err = e
                msg = str(e)
                wait = delay * (2 ** attempt)
                print(f"    gemini error ({msg[:80]}...), retry in {wait:.0f}s")
                time.sleep(wait)
        return {"_error": f"gave up: {last_err}"}



class RateLimiter:
    """Thread-safe sliding-window limiter: at most `rpm` acquisitions in any 60 s window."""

    def __init__(self, rpm: int):
        self.rpm = max(1, int(rpm))
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self):
        while True:
            with self._lock:
                now = time.monotonic()
                while self._times and now - self._times[0] >= 60.0:
                    self._times.popleft()
                if len(self._times) < self.rpm:
                    self._times.append(now)
                    return
                wait = 60.0 - (now - self._times[0])
            time.sleep(max(0.05, wait))


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _cache_path(doc_id: str) -> Path:
    return config.VISION_DIR / f"{doc_id}.jsonl"


def load_vision(doc_id: str) -> dict[str, dict]:
    path = _cache_path(doc_id)
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["self_ref"]] = rec
    # Failed calls (network, 429, bad JSON) are kept in the file for the record but are not treated as
    # cached, so the next run retries them.
    return {k: v for k, v in out.items() if "_error" not in (v.get("result") or {})}


def _append(doc_id: str, rec: dict):
    with _cache_path(doc_id).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------

def _texts_on_page(doc, page_no: int, limit: int = 2500) -> str:
    parts = []
    for t in doc.texts:
        if t.prov and t.prov[0].page_no == page_no and (t.text or "").strip():
            parts.append(t.text.strip())
    return "\n".join(parts)[:limit]


def _caption(item, doc) -> str:
    try:
        return item.caption_text(doc) or ""
    except Exception:
        return ""


def table_review_flag(draft_html: str, vision_html: str) -> tuple[bool, float]:
    a, b = set(numeric_tokens(draft_html)), set(numeric_tokens(vision_html))
    if not a and not b:
        return False, 0.0
    diff = len(a ^ b) / max(len(a | b), 1)
    return diff > config.NUMBER_DIFF_FLAG_FRAC, round(diff, 3)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def enrich_document(doc_id: str, dry_run: bool = False) -> dict:
    """Route + call Gemini for everything not yet cached. Returns summary counts."""
    doc = load_document(doc_id)
    meta = load_meta(doc_id)
    conf = load_confidence(doc_id)
    cache = load_vision(doc_id)
    gemini = None if dry_run else Gemini()

    todo: list[tuple[str, str, object, str, str, list[str]]] = []  # (self_ref, kind, item, context, draft, reasons)

    for pic in doc.pictures:
        if pic.self_ref in cache or not pic.prov:
            continue
        kind, cls, cconf = picture_kind(pic, doc)
        if kind == "skip":
            continue
        page = pic.prov[0].page_no
        context = _caption(pic, doc)
        if kind == "drawing":
            context = (context + "\n" + _texts_on_page(doc, page)).strip()
        todo.append((pic.self_ref, kind, pic, context, "", [f"class={cls}:{cconf:.2f}"]))

    for tbl in doc.tables:
        if tbl.self_ref in cache or not tbl.prov:
            continue
        page = tbl.prov[0].page_no
        needs, reasons = table_needs_vision(tbl, doc, page_scores(conf, page))
        if not needs:
            continue
        try:
            draft = tbl.export_to_html(doc, add_caption=False)
        except Exception:
            draft = ""
        todo.append((tbl.self_ref, "table", tbl, _caption(tbl, doc), draft, reasons))

    # whole-page fallback for unreadable scans
    for page_no in sorted(doc.pages):
        ref = f"#/pages/{page_no}"
        if ref in cache:
            continue
        n_chars = len(_texts_on_page(doc, page_no, limit=10_000))
        if page_needs_vision(page_scores(conf, page_no), n_chars):
            todo.append((ref, "page", None, "", "", ["page parse poor"]))

    summary = {"doc_id": doc_id, "file_name": meta["file_name"], "cached": len(cache), "planned": len(todo), "done": 0, "failed": 0}
    print(f"[vision] {meta['file_name']}: {len(cache)} cached, {len(todo)} to send")
    for ref, kind, item, context, draft, reasons in todo:
        print(f"    {kind:9s} {ref:18s} ({'; '.join(reasons)})")
    if dry_run:
        return summary

    # Render every crop in the main thread (PyMuPDF is not thread-safe), then call Gemini in parallel.
    jobs = []
    for ref, kind, item, context, draft, reasons in todo:
        if kind == "page":
            page_no = int(ref.rsplit("/", 1)[-1])
            path = page_image_path(doc_id, page_no)
        else:
            page_no = item.prov[0].page_no
            path = item_image_path(item, doc_id)
        if path is None:
            print(f"    !! no image for {ref}, skipping")
            summary["failed"] += 1
            continue
        jobs.append((ref, kind, page_no, path, context, draft, reasons))

    limiter = RateLimiter(config.VISION_MAX_RPM)
    lock = threading.Lock()

    def work(job):
        ref, kind, page_no, path, context, draft, reasons = job
        from PIL import Image

        with Image.open(path) as im:
            image = im.convert("RGB")
        limiter.acquire()
        result = gemini.ask(image, kind, context=context, draft=draft)
        rec = {"self_ref": ref, "kind": kind, "page": page_no, "model": gemini.model, "reasons": reasons, "result": result}
        if kind == "table" and "html" in result:
            flag, diff = table_review_flag(draft, result["html"])
            rec["review_flag"], rec["number_diff"] = flag, diff
        if config.VISION_SLEEP_SECONDS:
            time.sleep(config.VISION_SLEEP_SECONDS)
        return rec

    workers = max(1, min(config.VISION_WORKERS, len(jobs))) if jobs else 1
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(work, jobs):
            with lock:
                _append(doc_id, rec)
                cache[rec["self_ref"]] = rec
                if "_error" in rec["result"]:
                    summary["failed"] += 1
                else:
                    summary["done"] += 1
    if jobs:
        print(f"[vision] {len(jobs)} calls with {workers} workers in {time.time() - t0:.0f}s")

    print(f"[vision] done: {summary['done']} ok, {summary['failed']} failed")
    return summary
