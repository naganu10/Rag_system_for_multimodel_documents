"""Step 1: PDF -> DoclingDocument JSON (+ referenced crops / page images) + confidence report.

Outputs (all under config.DOCLING_DIR):
    <doc_id>.json               DoclingDocument (image_mode=REFERENCED)
    <doc_id>_artifacts/         PNG crops of pictures / tables and page renders
    <doc_id>.confidence.json    per-page parse/layout/table/ocr scores + grades
    <doc_id>.meta.json          file name, page count, doc_id
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from eng_rag import config


def doc_id_for(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _json_safe(obj):
    """model_dump can contain NaN; JSON has no NaN."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def has_text_layer(pdf_path: Path, min_chars: int = config.DOCLING_TEXT_LAYER_MIN_CHARS) -> bool:
    """True when the first pages carry real text (born-digital PDF); False for scans."""
    import fitz

    with fitz.open(pdf_path) as pdf:
        chars = sum(len(pdf[i].get_text()) for i in range(min(5, len(pdf))))
    return chars >= min_chars


def ocr_for(pdf_path: Path) -> bool:
    mode = str(config.DOCLING_OCR_MODE).lower()
    if mode == "on":
        return True
    if mode == "off":
        return False
    return not has_text_layer(pdf_path)


_CONVERTERS: dict[bool, object] = {}


def build_converter(do_ocr: bool = True):
    """One converter per OCR setting (models load once per process)."""
    if do_ocr in _CONVERTERS:
        return _CONVERTERS[do_ocr]
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = do_ocr
    opts.do_table_structure = True
    opts.table_structure_options.mode = (TableFormerMode.ACCURATE if str(config.DOCLING_TABLE_MODE).lower() == "accurate"
                                         else TableFormerMode.FAST)
    opts.table_structure_options.do_cell_matching = True
    opts.do_picture_classification = True
    # No image generation inside Docling (see config.CROP_DPI note); crops are rendered on demand.
    opts.generate_picture_images = False
    opts.generate_page_images = False
    opts.generate_table_images = False
    opts.images_scale = config.IMAGES_SCALE
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    _CONVERTERS[do_ocr] = conv
    return conv


def parse_pdf(pdf_path: Path, max_pages: int = 0, force: bool = False) -> dict:
    """Run Docling on one PDF. Returns the meta dict. Skips work if outputs exist."""
    from docling_core.types.doc import ImageRefMode

    pdf_path = Path(pdf_path)
    doc_id = doc_id_for(pdf_path)
    out_json = config.DOCLING_DIR / f"{doc_id}.json"
    out_conf = config.DOCLING_DIR / f"{doc_id}.confidence.json"
    out_meta = config.DOCLING_DIR / f"{doc_id}.meta.json"
    artifacts = config.DOCLING_DIR / f"{doc_id}_artifacts"

    if out_json.exists() and out_meta.exists() and not force:
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        if meta.get("max_pages", 0) == max_pages:
            print(f"[docling] cached  {pdf_path.name} -> {doc_id}")
            return meta

    do_ocr = ocr_for(pdf_path)
    print(f"[docling] parsing {pdf_path.name} (max_pages={max_pages or 'all'}, ocr={'on' if do_ocr else 'off'}, "
          f"tables={config.DOCLING_TABLE_MODE}) ...")
    converter = build_converter(do_ocr)
    kwargs = {}
    if max_pages > 0:
        kwargs["page_range"] = (1, max_pages)
    result = converter.convert(str(pdf_path), **kwargs)
    doc = result.document

    artifacts.mkdir(parents=True, exist_ok=True)
    doc.save_as_json(out_json, artifacts_dir=artifacts, image_mode=ImageRefMode.REFERENCED)

    conf = getattr(result, "confidence", None)
    conf_dump = _json_safe(conf.model_dump(mode="json")) if conf is not None else {}
    out_conf.write_text(json.dumps(conf_dump, indent=2), encoding="utf-8")

    meta = {
        "doc_id": doc_id, "ocr": do_ocr, "table_mode": config.DOCLING_TABLE_MODE,
        "file_name": pdf_path.name,
        "doc_path": str(pdf_path),
        "doc_title": (doc.name or pdf_path.stem),
        "num_pages": len(doc.pages),
        "max_pages": max_pages,
        "status": str(result.status),
        "n_texts": len(doc.texts),
        "n_tables": len(doc.tables),
        "n_pictures": len(doc.pictures),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[docling] done    {pdf_path.name}: {meta['num_pages']} pages, "
          f"{meta['n_texts']} texts, {meta['n_tables']} tables, {meta['n_pictures']} pictures")
    return meta


# ---------------------------------------------------------------------------
# Loading helpers used by later stages
# ---------------------------------------------------------------------------

def load_document(doc_id: str):
    from docling_core.types.doc import DoclingDocument

    return DoclingDocument.load_from_json(config.DOCLING_DIR / f"{doc_id}.json")


def load_meta(doc_id: str) -> dict:
    return json.loads((config.DOCLING_DIR / f"{doc_id}.meta.json").read_text(encoding="utf-8"))


def load_confidence(doc_id: str) -> dict:
    """Returns {page_no(int): {parse_score, layout_score, table_score, ocr_score, mean_grade, low_grade}}."""
    path = config.DOCLING_DIR / f"{doc_id}.confidence.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    pages = raw.get("pages", {}) or {}
    out = {}
    for k, v in pages.items():
        try:
            out[int(k)] = v
        except ValueError:
            continue
    return out


def page_scores(confidence: dict, page_no: int) -> dict:
    """Safe accessor; missing values become None."""
    p = confidence.get(page_no, {}) or {}
    return {
        "parse_score": p.get("parse_score"),
        "layout_score": p.get("layout_score"),
        "table_score": p.get("table_score"),
        "ocr_score": p.get("ocr_score"),
        "mean_grade": _grade(p.get("mean_grade")),
        "low_grade": _grade(p.get("low_grade")),
    }


def _grade(value):
    if value is None:
        return None
    return str(value).lower().replace("qualitygrade.", "")


# ---------------------------------------------------------------------------
# On-demand rendering with PyMuPDF (Docling generates no images, to keep RAM flat)
# ---------------------------------------------------------------------------

_PDF_CACHE: dict[str, object] = {}


def _open_pdf(doc_id: str):
    if doc_id not in _PDF_CACHE:
        import fitz

        _PDF_CACHE[doc_id] = fitz.open(load_meta(doc_id)["doc_path"])
    return _PDF_CACHE[doc_id]


def _artifact_path(doc_id: str, name: str) -> Path:
    d = config.DOCLING_DIR / f"{doc_id}_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def render_crop_path(doc_id: str, prov, name: str) -> Path | None:
    """Render the bbox of `prov` to PNG (cached). Handles Docling's BOTTOMLEFT origin."""
    out = _artifact_path(doc_id, name)
    if out.exists():
        return out
    import fitz

    pdf = _open_pdf(doc_id)
    if prov.page_no < 1 or prov.page_no > len(pdf):
        return None
    page = pdf[prov.page_no - 1]
    b = prov.bbox
    origin = str(getattr(b, "coord_origin", "")).upper()
    h = page.rect.height
    if "BOTTOM" in origin:
        y0, y1 = h - b.t, h - b.b
    else:
        y0, y1 = b.t, b.b
    pad = config.CROP_PAD_PT
    rect = fitz.Rect(min(b.l, b.r) - pad, min(y0, y1) - pad, max(b.l, b.r) + pad, max(y0, y1) + pad) & page.rect
    if rect.is_empty or rect.width < 4 or rect.height < 4:
        return None
    page.get_pixmap(dpi=config.CROP_DPI, clip=rect).save(out)
    return out


def render_page_path(doc_id: str, page_no: int) -> Path | None:
    out = _artifact_path(doc_id, f"page_{page_no:04d}.png")
    if out.exists():
        return out
    pdf = _open_pdf(doc_id)
    if page_no < 1 or page_no > len(pdf):
        return None
    pdf[page_no - 1].get_pixmap(dpi=config.CROP_DPI).save(out)
    return out


def _ref_name(item) -> str:
    return item.self_ref.strip("#/").replace("/", "_")


def item_image_path(item, doc_id: str) -> str | None:
    """PNG path for a picture/table item (rendered on first use). Used as chunk.image_path."""
    # Docling-generated REFERENCED image, if an older parse produced one
    ref = getattr(item, "image", None)
    uri = str(getattr(ref, "uri", "") or "") if ref is not None else ""
    if uri and not uri.startswith("data:"):
        uri = uri.replace("file://", "")
        for c in (Path(uri), config.DOCLING_DIR / uri, config.DOCLING_DIR / f"{doc_id}_artifacts" / Path(uri).name):
            if c.exists():
                return str(c.resolve())
    if not getattr(item, "prov", None):
        return None
    p = render_crop_path(doc_id, item.prov[0], f"{_ref_name(item)}.png")
    return str(p.resolve()) if p else None


def item_image(item, doc, doc_id: str):
    """PIL image for a picture/table item."""
    from PIL import Image

    p = item_image_path(item, doc_id)
    return Image.open(p) if p else None


def page_image_path(doc_id: str, page_no: int) -> str | None:
    p = render_page_path(doc_id, page_no)
    return str(p.resolve()) if p else None


def page_image(doc_id: str, page_no: int):
    from PIL import Image

    p = page_image_path(doc_id, page_no)
    return Image.open(p) if p else None


def bbox_dict(prov) -> dict:
    b = prov.bbox
    return {"page": prov.page_no, "l": round(b.l, 2), "t": round(b.t, 2), "r": round(b.r, 2), "b": round(b.b, 2),
            "origin": str(getattr(b, "coord_origin", "")).split(".")[-1]}


def page_size(doc, page_no: int) -> tuple[float, float]:
    page = doc.pages.get(page_no)
    if page is None or page.size is None:
        return (612.0, 792.0)
    return (page.size.width, page.size.height)
