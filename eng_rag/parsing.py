"""PDF -> elements (text blocks, tables as Markdown, page images)."""
import os
import fitz  # PyMuPDF

MIN_TEXT_CHARS = 200      # below this a page is treated as having no text layer
MIN_TEXT_QUALITY = 0.80   # share of letters/digits/spaces; old OCR layers score low
IMAGE_DPI = 150


def text_quality(text):
    """Share of characters that are letters, digits or whitespace."""
    if not text:
        return 0.0
    good = sum(1 for ch in text if ch.isalnum() or ch.isspace())
    return good / len(text)


def table_to_markdown(table):
    rows = table.extract()
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def parse_pdf(path, image_dir, max_pages=0):
    """Return a list of element dicts for one PDF."""
    file_name = os.path.basename(path)
    doc_image_dir = os.path.join(image_dir, os.path.splitext(file_name)[0])
    elements = []
    doc = fitz.open(path)
    n_pages = len(doc) if max_pages <= 0 else min(len(doc), max_pages)

    for page_index in range(n_pages):
        page = doc[page_index]
        page_number = page_index + 1
        page_text = page.get_text().strip()
        has_images = bool(page.get_images())
        needs_ocr = len(page_text) < MIN_TEXT_CHARS or text_quality(page_text) < MIN_TEXT_QUALITY
        idx = 0

        def add(element_type, content=None, image_path=None):
            nonlocal idx
            elements.append({
                "doc_path": path,
                "file_name": file_name,
                "page_number": page_number,
                "element_index": idx,
                "element_type": element_type,
                "content": content,
                "image_path": image_path,
                "needs_ocr": needs_ocr,
                "char_count": len(content) if content else 0,
            })
            idx += 1

        # Tables (only reliable on pages with a real text layer)
        table_boxes = []
        if not needs_ocr:
            try:
                for table in page.find_tables().tables:
                    md = table_to_markdown(table)
                    if md:
                        table_boxes.append(fitz.Rect(table.bbox))
                        add("table", md)
            except Exception:
                pass

        # Text blocks, skipping text that already sits inside a table
        if not needs_ocr:
            for x0, y0, x1, y1, text, _no, block_type in page.get_text("blocks"):
                if block_type != 0 or not text.strip():
                    continue
                centre = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
                if any(box.contains(centre) for box in table_boxes):
                    continue
                add("text", text.strip())

        # Page image for scans and for pages that carry figures
        if needs_ocr or has_images:
            os.makedirs(doc_image_dir, exist_ok=True)
            image_path = os.path.join(doc_image_dir, f"page_{page_number:04d}.png")
            page.get_pixmap(dpi=IMAGE_DPI).save(image_path)
            add("page_image", None, image_path)

    doc.close()
    return elements
