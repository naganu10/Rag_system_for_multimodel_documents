"""Generate golden eval questions from the chunks of each document.

    python -m eng_rag.golden_gen --per-doc 3 --out eval/questions_generated.json
    python -m eng_rag.golden_gen --docs 2ef9490c603dde9e --per-doc 3 --out eval/q_test.json

For every document it samples one text chunk, one table chunk and one picture/drawing chunk (when present),
asks Gemini for a question that is answerable ONLY from that chunk plus a reference answer, and writes rows
in the same schema as eval/questions.json with `expected_chunk_ids` and `generated: true`.
Review them in the viewer (tab 4 / tab 1) before trusting them: a generated question is a draft.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from eng_rag import config
from eng_rag.chunking import load_chunks
from eng_rag.retrieval import list_doc_ids
from eng_rag.router import docs_catalog
from eng_rag.settings import get_settings

SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "reference_answer": {"type": "string"},
        "answer_contains": {"type": "array", "items": {"type": "string"},
                            "description": "1-3 short strings copied verbatim from the chunk that a correct answer must include"},
        "answerable": {"type": "boolean", "description": "false if the chunk has no specific fact worth asking about"},
    },
    "required": ["question", "reference_answer", "answer_contains", "answerable"],
}

PROMPT = """You write evaluation questions for a retrieval system over engineering standards.
Below is ONE chunk from the document "{title}", section "{heading}", page {page}, chunk type {ctype}.
Write a question that
- a real engineer might ask without having seen this document (do not say "in this chunk/table/figure"),
- names the subject precisely enough that it points to this content (mention the standard, item, symbol or quantity),
- is answerable from this chunk alone with a specific fact (a number, a rule, a definition, a decision),
and a reference answer of 1-3 sentences that copies numbers, units and identifiers exactly as written.
answer_contains: 1-3 short strings copied verbatim from the chunk that any correct answer must contain.
If the chunk is boilerplate (contents page, headers, signatures, references list, empty description) set answerable=false.

CHUNK:
{content}
"""

SKIP_HEADINGS = ("contents", "figures", "tables", "abbreviations", "acronyms", "references", "record of revisions", "signature")


def _ok_heading(c: dict) -> bool:
    hp = (c.get("heading_path_str") or "").lower()
    return not any(k in hp for k in SKIP_HEADINGS)


def pick_chunks(chunks: list[dict], per_doc: int, rng: random.Random) -> list[dict]:
    texts = [c for c in chunks if c["chunk_type"] == "text" and c["char_count"] >= 400 and _ok_heading(c)]
    tables = [c for c in chunks if c["chunk_type"] == "table" and c["char_count"] >= 200 and _ok_heading(c)]
    visual = [c for c in chunks if c["chunk_type"] in ("picture", "drawing") and c["char_count"] >= 250
              and (c.get("picture_class") or "") not in ("logo", "icon", "signature")]
    pools = [texts, tables, visual]
    out = []
    i = 0
    while len(out) < per_doc and any(pools):
        pool = pools[i % 3]
        i += 1
        if pool:
            out.append(pool.pop(rng.randrange(len(pool))))
    return out


def generate(doc_ids: list[str], per_doc: int, seed: int = 7, sleep: float = 1.0,
             out_path=None, existing: list[dict] | None = None) -> list[dict]:
    """Writes `out_path` after every document so an interrupted run keeps its progress and can resume."""
    from google import genai
    from google.genai import types

    s = get_settings()
    client = genai.Client(api_key=s.gemini_api_key, http_options=types.HttpOptions(timeout=90_000))
    rng = random.Random(seed)
    key_of = {v: k for k, v in docs_catalog().items()}
    rows = list(existing or [])
    done_docs = {r["id"].split("_")[1] for r in rows if r.get("generated")}
    for d in doc_ids:
        if d[:8] in done_docs:
            continue
        chunks = load_chunks(d)
        if not chunks:
            continue
        title = chunks[0]["doc_title"]
        picked = pick_chunks(chunks, per_doc, rng)
        for c in picked:
            prompt = PROMPT.format(title=title, heading=c.get("heading_path_str") or "", page=c["page_start"],
                                   ctype=c["chunk_type"], content=(c["content"] or "")[:6000])
            try:
                r = client.models.generate_content(
                    model=s.gemini_model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=SCHEMA,
                                                       temperature=0.3))
                g = json.loads(r.text)
            except Exception as e:
                print(f"  [skip] {d} {c['chunk_id'][:8]} gemini failed: {str(e)[:80]}")
                continue
            time.sleep(sleep)
            if not g.get("answerable"):
                continue
            rows.append({
                "id": f"gen_{d[:8]}_{c['chunk_id'][:8]}",
                "kind": f"{c['chunk_type']} (generated)",
                "question": g["question"],
                "file_prefix": c["file_name"].rsplit(".", 1)[0][:40],
                "expected_pages": list(range(int(c["page_start"]), int(c["page_end"]) + 1)),
                "expected_chunk_ids": [c["chunk_id"]],
                "expected_modality": "visual" if c["chunk_type"] in ("picture", "drawing") else "text",
                "expected_doc": key_of.get(d, "any"),
                "expected_answer_contains": [x for x in g.get("answer_contains", []) if x][:3],
                "reference_answer": g["reference_answer"],
                "generated": True,
                "source_heading": c.get("heading_path_str"),
                "source_preview": (c["content"] or "")[:160],
            })
            print(f"  [{len(rows):3d}] {c['file_name'][:28]} p{c['page_start']} {c['chunk_type']:8s} {g['question'][:70]}", flush=True)
        if out_path is not None:
            Path(out_path).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main(argv=None):
    import sys

    # Windows consoles default to cp1252; question text can contain Greek letters, degree signs, etc.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="eng_rag.golden_gen")
    ap.add_argument("--docs", nargs="*", help="doc_ids (default: every parsed document)")
    ap.add_argument("--per-doc", type=int, default=3)
    ap.add_argument("--out", default=str(config.ROOT / "eval" / "questions_generated.json"))
    ap.add_argument("--append", action="store_true", help="add to an existing file instead of replacing it")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    doc_ids = args.docs or list_doc_ids()
    out = Path(args.out) if Path(args.out).is_absolute() else config.ROOT / args.out
    existing = json.loads(out.read_text(encoding="utf-8")) if (args.append and out.exists()) else []
    rows = generate(doc_ids, args.per_doc, args.seed, out_path=out, existing=existing)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {len(rows)} questions -> {out}", flush=True)


if __name__ == "__main__":
    main()
