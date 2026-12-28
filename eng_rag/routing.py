"""Pure decision functions: what goes to the vision model and as which kind.

Kinds: table | chart | flowchart | drawing | other | page
"""
from __future__ import annotations

from eng_rag import config
from eng_rag.parse_docling import page_size

CHART_CLASSES = {
    "bar_chart", "line_chart", "pie_chart", "scatter_chart", "stacked_bar_chart",
    "bar_code", "histogram", "heatmap", "chart",
}
FLOW_CLASSES = {"flow_chart", "flowchart", "diagram", "block_diagram"}
DRAWING_CLASSES = {"technical_drawing", "engineering_drawing", "map", "schematic", "cad_drawing", "floor_plan"}
SKIP_CLASSES = {"logo", "signature", "icon", "qr_code"}


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------

def picture_class(pic) -> tuple[str | None, float]:
    """Top predicted class from Docling's picture classifier, if present."""
    for ann in getattr(pic, "annotations", []) or []:
        preds = getattr(ann, "predicted_classes", None)
        if preds:
            top = max(preds, key=lambda p: p.confidence)
            return str(top.class_name).lower(), float(top.confidence)
    return None, 0.0


def picture_area_fraction(pic, doc) -> float:
    if not pic.prov:
        return 0.0
    prov = pic.prov[0]
    w, h = page_size(doc, prov.page_no)
    b = prov.bbox
    area = abs(b.r - b.l) * abs(b.t - b.b)
    return area / max(w * h, 1.0)


def picture_kind(pic, doc) -> tuple[str, str | None, float]:
    """Returns (kind, class_name, class_confidence). kind 'skip' = do not send."""
    cls, conf = picture_class(pic)
    frac = picture_area_fraction(pic, doc)
    if frac >= config.DRAWING_PAGE_AREA_FRAC:
        return "drawing", cls, conf
    if cls in DRAWING_CLASSES and conf >= config.PICTURE_CLASS_MIN_CONF:
        return "drawing", cls, conf
    if cls in SKIP_CLASSES and conf >= 0.8:
        return "skip", cls, conf
    if conf < config.PICTURE_CLASS_MIN_CONF or cls is None:
        return "other", cls, conf
    if cls in CHART_CLASSES:
        return "chart", cls, conf
    if cls in FLOW_CLASSES:
        return "flowchart", cls, conf
    return "other", cls, conf


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table_stats(table) -> dict:
    cells = list(getattr(table.data, "table_cells", []) or [])
    n = len(cells)
    spans = sum(1 for c in cells if (c.row_span or 1) > 1 or (c.col_span or 1) > 1)
    header_rows = len({c.start_row_offset_idx for c in cells if getattr(c, "column_header", False)})
    empty = sum(1 for c in cells if not (c.text or "").strip())
    return {
        "n_rows": int(getattr(table.data, "num_rows", 0) or 0),
        "n_cols": int(getattr(table.data, "num_cols", 0) or 0),
        "n_cells": n,
        "spans": spans,
        "header_rows": header_rows,
        "empty_frac": (empty / n) if n else 1.0,
    }


def _overlaps(a, b) -> bool:
    return not (a.r < b.l or b.r < a.l or min(a.t, a.b) > max(b.t, b.b) or min(b.t, b.b) > max(a.t, a.b))


def table_needs_vision(table, doc, page_conf: dict) -> tuple[bool, list[str]]:
    """Return (decision, reasons)."""
    reasons = []
    st = table_stats(table)
    ts = page_conf.get("table_score")
    if ts is not None and ts < config.TABLE_SCORE_MIN:
        reasons.append(f"table_score {ts:.2f} < {config.TABLE_SCORE_MIN}")
    if page_conf.get("low_grade") == config.PAGE_PARSE_POOR_GRADE:
        reasons.append("page low_grade poor")
    if st["spans"] > config.TABLE_MAX_SPANS:
        reasons.append(f"{st['spans']} spanning cells")
    if st["header_rows"] > config.TABLE_MAX_HEADER_ROWS:
        reasons.append(f"{st['header_rows']} header rows")
    if st["n_cells"] and st["empty_frac"] > config.TABLE_EMPTY_CELL_FRAC:
        reasons.append(f"{st['empty_frac']:.0%} empty cells")
    if table.prov:
        tp = table.prov[0]
        for pic in doc.pictures:
            if pic.prov and pic.prov[0].page_no == tp.page_no and _overlaps(pic.prov[0].bbox, tp.bbox):
                reasons.append("picture overlaps table")
                break
    return (len(reasons) > 0), reasons


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_needs_vision(page_conf: dict, n_text_chars_on_page: int) -> bool:
    """Whole-page fallback for scans whose text layer is unusable."""
    grade = page_conf.get("low_grade")
    ps = page_conf.get("parse_score")
    poor = grade == config.PAGE_PARSE_POOR_GRADE or (ps is not None and ps < 0.3)
    return poor and n_text_chars_on_page < 200
