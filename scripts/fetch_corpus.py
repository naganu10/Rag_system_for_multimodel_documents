"""Fetch public-domain engineering reports from NASA NTRS into the raw_docs folder.

    python scripts/fetch_corpus.py --n 100 --min-pages 20 --max-pages 120

Keeps only PUBLIC records with a PDF, within the page range, with extractable text (scans are skipped
unless --allow-scanned), and writes raw_docs/manifest.csv (ntrs id, title, pages, size, url).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import time
from pathlib import Path

import fitz  # PyMuPDF
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eng_rag import config  # noqa: E402

API = "https://ntrs.nasa.gov/api/citations/search"
BASE = "https://ntrs.nasa.gov"
QUERIES = [
    "engineering drawing practices", "drawing standard dimensioning tolerancing", "design standard fasteners",
    "structural design criteria handbook", "welding specification requirements", "pressure vessel design requirements",
    "configuration management requirements", "ground support equipment design standard", "electrical wiring standard",
    "mechanical design handbook", "materials and processes specification", "quality assurance requirements standard",
    "thermal design handbook", "test requirements specification", "safety standard requirements", "CAD model standard",
    "technical standard mechanical systems", "flight hardware design requirements", "manufacturing process specification",
    "systems engineering handbook", "fracture control requirements", "fastener design manual", "piping design standard",
    "metrology calibration requirements", "nondestructive evaluation standard",
]
HEADERS = {"User-Agent": "eng-rag-corpus-fetch/1.0"}


def slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s[:n].rstrip("_")


def search(q: str, size: int = 100) -> list[dict]:
    r = requests.get(API, params={"q": q, "page[size]": size, "disseminated": "DOCUMENT_AND_METADATA"},
                     headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json().get("results", [])


def pdf_link(rec: dict) -> str | None:
    for dl in rec.get("downloads", []):
        link = (dl.get("links") or {}).get("pdf")
        if link:
            return BASE + link
    return None


def inspect(path: Path) -> tuple[int, bool]:
    """(page count, has_text) — has_text = at least 200 chars on the first 5 pages."""
    with fitz.open(path) as pdf:
        n = len(pdf)
        chars = sum(len(pdf[i].get_text()) for i in range(min(5, n)))
    return n, chars >= 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-pages", type=int, default=20)
    ap.add_argument("--max-pages", type=int, default=120)
    ap.add_argument("--max-mb", type=float, default=40)
    ap.add_argument("--allow-scanned", action="store_true")
    ap.add_argument("--out", default=str(config.RAW_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    have = {}
    if manifest.exists():
        with manifest.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                have[row["ntrs_id"]] = row
    existing_pdfs = len(list(out.glob("*.pdf")))
    target = args.n
    seen_ids = set(have)
    seen_sha = set()
    added = 0
    rows = list(have.values())

    def save_manifest():
        with manifest.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["ntrs_id", "file_name", "title", "pages", "size_mb", "url", "has_text", "sti_type", "center"])
            w.writeheader()
            w.writerows(rows)

    for q in QUERIES:
        if added >= target:
            break
        try:
            recs = search(q)
        except Exception as e:
            print(f"[search] {q!r} failed: {e}")
            continue
        print(f"[search] {q!r}: {len(recs)} records")
        for rec in recs:
            if added >= target:
                break
            rid = str(rec["id"])
            if rid in seen_ids or rec.get("distribution") != "PUBLIC" or not rec.get("downloadsAvailable", True):
                continue
            url = pdf_link(rec)
            if not url:
                continue
            seen_ids.add(rid)
            fname = f"ntrs_{rid}_{slug(rec.get('title', ''))}.pdf"
            dest = out / fname
            try:
                time.sleep(0.5)
                r = requests.get(url, headers=HEADERS, timeout=180, stream=True)
                if r.status_code != 200 or "pdf" not in r.headers.get("content-type", "").lower():
                    continue
                data = r.content
            except Exception as e:
                print(f"  [skip] {rid} download failed: {e}")
                continue
            size_mb = len(data) / 1e6
            if size_mb > args.max_mb or size_mb < 0.05:
                continue
            sha = hashlib.sha256(data).hexdigest()
            if sha in seen_sha:
                continue
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            try:
                pages, has_text = inspect(tmp)
            except Exception:
                tmp.unlink(missing_ok=True)
                continue
            if not (args.min_pages <= pages <= args.max_pages) or (not has_text and not args.allow_scanned):
                tmp.unlink(missing_ok=True)
                print(f"  [skip] {rid} pages={pages} text={has_text} {rec.get('title','')[:60]}")
                continue
            tmp.rename(dest)
            seen_sha.add(sha)
            added += 1
            rows.append({"ntrs_id": rid, "file_name": fname, "title": rec.get("title", ""), "pages": pages,
                         "size_mb": round(size_mb, 1), "url": url, "has_text": has_text,
                         "sti_type": rec.get("stiType", ""), "center": (rec.get("center") or {}).get("code", "")})
            save_manifest()
            print(f"  [{added:3d}/{target}] {pages:3d}p {size_mb:5.1f}MB {rec.get('title','')[:70]}")
    save_manifest()
    print(f"\ndone: added {added} PDFs (folder had {existing_pdfs} before). manifest: {manifest}")


if __name__ == "__main__":
    main()
