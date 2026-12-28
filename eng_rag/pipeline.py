"""CLI for the ingestion pipeline.

  python -m eng_rag.pipeline run --docs gp435 usace --until chunk
  python -m eng_rag.pipeline run --docs gp435 --max-pages 12 --until embed
  python -m eng_rag.pipeline run --docs gp435 usace --until push --store databricks
  python -m eng_rag.pipeline vision-plan --docs gp435          # what would be sent to Gemini, no calls
  python -m eng_rag.pipeline search "ASME Y14.5 dimensioning" --store qdrant --modality text
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eng_rag import config

STAGES = ["parse", "vision", "chunk", "embed", "push"]


def resolve_docs(names: list[str]) -> list[Path]:
    out = []
    for n in names:
        if n == "all":  # every PDF dropped into the local raw_docs folder
            out.extend(sorted(config.RAW_DIR.glob("*.pdf")))
        elif n in config.DOC_ALIASES:
            out.append(config.RAW_DIR / config.DOC_ALIASES[n])
        elif Path(n).exists():
            out.append(Path(n))
        elif (config.RAW_DIR / n).exists():
            out.append(config.RAW_DIR / n)
        else:
            sys.exit(f"unknown document {n!r}; aliases: {', '.join(config.DOC_ALIASES)}")
    return out


def _parse_one(args_tuple):
    pdf, max_pages = args_tuple
    from eng_rag.parse_docling import parse_pdf

    meta = parse_pdf(pdf, max_pages=max_pages)
    return pdf.name, meta["num_pages"]


def _parallel_parse(pdfs: list[Path], max_pages: int, workers: int):
    """Run Docling for the PDFs that are not parsed yet, `workers` processes at a time (each ~3-5 GB RAM)."""
    from concurrent.futures import ProcessPoolExecutor

    from eng_rag.parse_docling import doc_id_for

    pending = [p for p in pdfs if not (config.DOCLING_DIR / f"{doc_id_for(p)}.meta.json").exists()]
    if not pending:
        return
    print(f"[parse] {len(pending)} documents to parse with {workers} processes")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, n in ex.map(_parse_one, [(p, max_pages) for p in pending]):
            print(f"[parse] done {name} ({n} pages)")


def run(args):
    from eng_rag.chunking import build_chunks, load_chunks, summarize, write_chunks
    from eng_rag.embeddings import embed_chunks
    from eng_rag.parse_docling import parse_pdf
    from eng_rag.vision import enrich_document

    until = STAGES.index(args.until)
    all_chunks, all_vectors = [], {}

    pdfs = resolve_docs(args.docs)
    workers = args.parse_workers or config.PARSE_WORKERS
    if workers > 1 and not args.force_parse:
        _parallel_parse(pdfs, args.max_pages, workers)

    seen_doc_ids: set[str] = set()
    for pdf in pdfs:
        print(f"\n===== {pdf.name} =====")
        meta = parse_pdf(pdf, max_pages=args.max_pages, force=args.force_parse)
        doc_id = meta["doc_id"]
        if doc_id in seen_doc_ids:
            print(f"[skip] {pdf.name} is byte-identical to a document already processed in this run")
            continue
        seen_doc_ids.add(doc_id)
        if until < 1:
            continue

        enrich_document(doc_id, dry_run=args.dry_run)
        if until < 2:
            continue

        chunks = build_chunks(doc_id)
        write_chunks(doc_id, chunks)
        print("[chunk] " + summarize(chunks).replace("\n", "\n        "))
        if until < 3:
            continue

        vectors = embed_chunks(doc_id, chunks, dry_run=args.dry_run)
        all_chunks.extend(chunks)
        all_vectors.update({k: v["embedding"] for k, v in vectors.items()})

    if until >= 4 and all_chunks:
        from eng_rag.store import get_store

        store = get_store(args.store)
        print(f"\n[push] {args.store}: {len(all_chunks)} chunks, {len(all_vectors)} vectors")
        if hasattr(store, "upload_source_pdfs"):
            store.upload_source_pdfs(resolve_docs(args.docs))
        print(json.dumps(store.upsert(all_chunks, all_vectors), indent=1))
        print(json.dumps(store.ensure_index(), indent=1, default=str))


def upload_raw(args):
    """Copy every PDF in the local raw_docs folder to the Databricks raw_docs Volume."""
    from eng_rag.store.databricks import DatabricksStore

    DatabricksStore().upload_source_pdfs(resolve_docs(args.docs))


def vision_plan(args):
    from eng_rag.parse_docling import doc_id_for
    from eng_rag.vision import enrich_document

    for pdf in resolve_docs(args.docs):
        enrich_document(doc_id_for(pdf), dry_run=True)


def search(args):
    from eng_rag.embeddings import Voyage
    from eng_rag.store import get_store

    store = get_store(args.store)
    qv = Voyage().embed_query(args.query, args.modality)
    hits = store.hybrid_search(args.query, qv, modality=args.modality, k=args.k)
    for i, h in enumerate(hits, 1):
        print(f"\n#{i}  score={h.get('score'):.4f}  {h.get('chunk_type')}  {h.get('file_name')}  p{h.get('page_start')}"
              f"  [{h.get('heading_path_str', '')[:70]}]")
        print("   " + (h.get("content") or "")[:300].replace("\n", " / "))


def main(argv=None):
    p = argparse.ArgumentParser(prog="eng_rag.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the ingestion stages")
    r.add_argument("--docs", nargs="+", default=["gp435", "usace"])
    r.add_argument("--until", choices=STAGES, default="chunk")
    r.add_argument("--max-pages", type=int, default=0, help="0 = all pages")
    r.add_argument("--store", choices=["databricks", "qdrant"], default="qdrant")
    r.add_argument("--dry-run", action="store_true", help="no Gemini / Voyage calls; show what would be sent")
    r.add_argument("--force-parse", action="store_true", help="re-run Docling even if cached")
    r.add_argument("--parse-workers", type=int, default=0, help=f"Docling processes in parallel (default config.PARSE_WORKERS={config.PARSE_WORKERS})")
    r.set_defaults(fn=run)

    u = sub.add_parser("upload-raw", help="copy local raw PDFs to the Databricks raw_docs volume")
    u.add_argument("--docs", nargs="+", default=["all"])
    u.set_defaults(fn=upload_raw)
    v = sub.add_parser("vision-plan", help="list elements that would go to the vision model")
    v.add_argument("--docs", nargs="+", default=["gp435", "usace"])
    v.set_defaults(fn=vision_plan)

    s = sub.add_parser("search", help="hybrid search against a store (verification only)")
    s.add_argument("query")
    s.add_argument("--store", choices=["databricks", "qdrant"], default="qdrant")
    s.add_argument("--modality", choices=["text", "visual"], default="text")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=search)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
