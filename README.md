# eng_rag — ingestion pipeline for engineering documents

PDF → Docling (layout, tables, pictures, confidence) → Gemini vision for the elements that need it
→ typed chunks → Voyage embeddings → Delta tables + Vector Search (or local Qdrant).

## Setup

```
pip install -r requirement.txt
copy .env.example .env      # fill in keys
```

## Run

```
# parse + route + chunk, no paid calls (shows what would go to Gemini)
python -m eng_rag.pipeline run --docs gp435 usace --until chunk --dry-run

# everything, local Qdrant store (no Docker)
python -m eng_rag.pipeline run --docs gp435 usace --until push --store qdrant

# everything, Databricks Delta + Vector Search
python -m eng_rag.pipeline run --docs gp435 usace --until push --store databricks

# verification search
python -m eng_rag.pipeline search "ASME Y14.5 dimensioning" --store qdrant --modality text
python -m eng_rag.pipeline search "title block layout" --store qdrant --modality visual
```

Document aliases are in `eng_rag/config.py` (`DOC_ALIASES`); any PDF path also works.
Stages: `parse → vision → chunk → embed → push`; each is cached under `data/` so reruns do not
re-call Docling, Gemini or Voyage unless inputs changed.

## Stages

| Stage | Module | Output |
|---|---|---|
| parse | `eng_rag/parse_docling.py` | `data/docling/<doc_id>.json`, `_artifacts/` crops, `.confidence.json` |
| vision | `eng_rag/routing.py`, `eng_rag/vision.py` | `data/vision/<doc_id>.jsonl` (per self_ref, cached) |
| chunk | `eng_rag/chunking.py`, `eng_rag/keywords.py` | `data/chunks/<doc_id>.jsonl` |
| embed | `eng_rag/embeddings.py` | `data/embeddings/<doc_id>.parquet` |
| push | `eng_rag/store/{databricks,qdrant_local}.py` | Delta tables + indexes, or `data/qdrant/` |

### Routing (what goes to Gemini)

- All pictures, except logos/signatures. Kind from Docling's picture class: `chart`, `flowchart`,
  `drawing` (also any picture covering ≥60% of the page), else `other`.
- Tables only if: page `table_score` < 0.7, page low grade `poor`, > 3 spanning cells, > 1 header row,
  > 30% empty cells, or a picture overlaps the table. Gemini receives the crop **and** Docling's HTML
  as a draft to correct. If > 10% of the numbers differ afterwards the chunk gets `review_flag = true`.
- Whole page to Gemini only if the page's parse grade is `poor` and it has almost no text (scans).

### Chunks

One schema for all types (`CHUNK_COLUMNS` in `chunking.py`). `content` is what the answer model
reads (HTML for tables/charts, Mermaid for flowcharts, JSON + prose for drawings). `embed_text` is
heading path + caption + description + flattened text + extracted keywords (standards, drawing
numbers, numbers with units, figure/table refs) and is what gets embedded and BM25-indexed.

- text: per section, recursive split 900/150, never crosses a heading.
- table: whole if ≤ 3000 chars, else row-split with header repeated (`row_range`).
- picture / drawing: one chunk per figure; embedded with `voyage-multimodal-3` (text + image).
- text / table: embedded with `voyage-3.5`.

### Databricks objects

`eng_rag.poc.gold_chunks_text`, `eng_rag.poc.gold_chunks_visual` (Delta, CDF on), view
`eng_rag.poc.gold_chunks`, Vector Search endpoint `eng_rag_vs` with Delta Sync indexes
`gold_chunks_text_idx` / `gold_chunks_visual_idx` (self-managed embeddings, hybrid search).
Images are uploaded to `/Volumes/eng_rag/poc/artifacts/<doc_id>/`.

`rag_tools/` and `notebooks/` are the previous PyMuPDF/Gemini-per-10-pages approach and are kept
only for reference.

## Inspecting results: viewer, test questions, retrieval

```bash
streamlit run app.py                                   # http://localhost:8501
python -m eng_rag.retrieval ask "your question" --store qdrant|databricks
python -m eng_rag.retrieval eval --store databricks    # runs eval/questions.json, prints hit rank + answer
```

The viewer has three tabs:

1. **Chunks on the page** – page image with one box per chunk (blue text, green table, orange picture,
   pink drawing). Pick a chunk to see its content (HTML table / Mermaid / JSON), the exact `embed_text`
   that was embedded and BM25-indexed, keywords, source (docling vs vision) and review flag.
2. **Ask / retrieval** – type a question or pick a test question. Shows the Gemini answer with chunk
   citations, the retrieved chunks highlighted on their pages, the hybrid score, and the
   *vector-only rank* (cosine on the cached vectors). If vector-only rank is poor but the hybrid rank is
   good, BM25 keywords found the chunk; the reverse means the embedding found it.
3. **Embeddings** – nearest neighbours of a chunk (should be the same topic) and a PCA map of all vectors
   of one modality, coloured by chunk type. Vectors cannot be read, but these three checks (neighbours,
   clusters, and the rank of the known-correct chunk per test question) are how you judge them.

Test questions live in `eval/questions.json` (paragraph, two tables, flowchart, drawing, cross-document).
Each has `expected_pages`; `eval` reports the rank at which the expected page first appears.

## Adding more documents

1. Drop the PDF into `Volumes/eng_rag/poc/raw_docs/` (local folder, git-ignored) or give its path.
2. Run the pipeline for **all** documents, because the push rebuilds the Delta tables from the chunks
   passed on the command line:
   ```bash
   python -m eng_rag.pipeline run --docs all --until push --store databricks
   ```
   Already-processed documents are served from the on-disk caches (no new Docling, Gemini or Voyage
   calls), so only the new PDF costs anything. The push also copies every source PDF into the
   `eng_rag.poc.raw_docs` Volume and re-triggers both Vector Search indexes.
3. Open the viewer; the new document appears in the sidebar.

Processing happens on this machine, not in Databricks: Docling runs on CPU here and the workspace only
receives chunks, vectors and images. Uploading PDFs to the Volume alone does not index them.

## Retrieval agent

`eng_rag/router.py`. One Gemini call turns the question into a plan: intent, which indexes to query
(text, visual or both) and how many hits each, a document filter when the question names a document,
and up to two query rewrites in the vocabulary standards use. Each (query, index) pair is searched with
the hybrid store, results are merged by reciprocal rank fusion and reordered with Voyage `rerank-2.5`.
If the router call fails the fixed plan (5 text + 3 visual, no filter) is used, so retrieval never
breaks. The plan and the order before/after rerank are returned as a trace, shown in the viewer's Ask tab.

```python
from eng_rag.router import agentic_retrieve
hits, trace = agentic_retrieve("minimum letter height on a D size sheet", store_name="databricks")
```

- The agent always fetches at least `ROUTER_MIN_K_VISUAL` (default 2) hits from the visual index, even for text-looking questions. Many tables and charts in scanned reports exist only as pictures; this rule lifted figure hit@5 from 0.66 to 0.94 on the 309-question generated set (`eval/results/*generated104*`).

## Evals

`eng_rag/evals.py` runs the golden set in `eval/questions.json` through the agent, computes hit@5, MRR,
recall, precision and router checks without an LLM, and in `--mode full` adds a Gemini judge for
faithfulness, answer correctness and context relevance. Results are saved under `eval/results/` and shown
in tab 4 of the viewer. See `eval/README.md` for metric definitions and how to add questions.

## Scaling the corpus (runbook)

### 1. Fetch documents
```bash
python scripts/fetch_corpus.py --n 100 --min-pages 20 --max-pages 120
```
Downloads public-domain NASA NTRS reports into `Volumes/eng_rag/poc/raw_docs/` and writes
`manifest.csv` (id, title, pages, size, url). Scanned PDFs are skipped unless `--allow-scanned`.
Re-running adds to the folder; nothing is downloaded twice.

### 2. Copy the sources to Databricks
```bash
python -m eng_rag.pipeline upload-raw
```
Puts every local PDF in the `eng_rag.poc.raw_docs` Volume (skips files already there).

### 3. Ingest everything and build the indexes
Run it in the background with a log; it resumes from the on-disk caches if interrupted:
```powershell
Start-Process -NoNewWindow python -ArgumentList "-m eng_rag.pipeline run --docs all --until push --store databricks" -RedirectStandardOutput ingest.log -RedirectStandardError ingest.err
Get-Content ingest.log -Wait   # follow progress
```
Stages per document: Docling parse → Gemini vision (routed elements only) → chunks → Voyage embeddings.
The push at the end rebuilds both Delta tables from all documents and re-syncs both Vector Search indexes.

Speed settings (all in `eng_rag/config.py`, measured on this laptop, CPU only):

| setting | default | effect |
|---|---|---|
| `DOCLING_OCR_MODE` | `auto` | OCR only for PDFs without a text layer (scans). Born-digital PDFs skip OCR: ~40 % faster parse |
| `DOCLING_TABLE_MODE` | `fast` | TableFormer FAST; complex tables are corrected by Gemini anyway |
| `VISION_WORKERS` / `VISION_MAX_RPM` | 8 / 600 | parallel Gemini calls with a shared rate limiter (paid tier 1). 13 calls in 5 s |
| `VISION_SLEEP_SECONDS` | 0 | set 4.0 again on a free-tier key |
| `--parse-workers N` | 1 | extra Docling processes; little gain on CPU because PyTorch already uses all cores |

Measured: ~1.2 s per page for Docling (OCR off, FAST tables), vision a few seconds per document.
Budget for the 104 documents / ~5,900 pages: **about 2 hours** end to end, then ~10 minutes for the
Databricks push and index sync. Every stage is cached, so an interrupted run resumes with the same command.

### 4. Ask questions
```bash
python -m eng_rag.retrieval ask "allowable text height for titles" --store databricks
streamlit run app.py
```

### 5. Build the eval set for the new documents
```bash
python -m eng_rag.golden_gen --per-doc 3 --out eval/questions_generated.json      # ~300 questions
python -m eng_rag.evals run --store databricks --mode retrieval --golden eval/questions_generated.json --tag generated
python -m eng_rag.evals run --store databricks --mode full --golden eval/questions.json eval/questions_generated.json --tag all
```
`golden_gen` samples one paragraph, one table and one figure chunk per document and asks Gemini for a
question answerable only from that chunk, with a reference answer and verbatim `answer_contains` strings.
Rows carry `expected_chunk_ids`, so retrieval is scored at chunk level. Generated questions tend to name
the document, which makes routing easier than real user questions: keep the hand-written
`eval/questions.json` as the harder benchmark and review generated rows in the viewer before trusting them.

## Latency

Measured on one chat turn against Databricks from a laptop (Dec 2026):

| stage | before | after |
|---|---|---|
| memory update + router | 4.1 s + 2.2 s (two Gemini calls) | 1.5 s (one call returns memory, standalone question and plan) |
| Databricks client / index handles | 3.2 s every question | once per process (`warm_up`, started in a background thread when the app starts) |
| vector searches | 8 sequential, ~8 s | 4–6 in parallel (`SEARCH_WORKERS`), ~3 s; `ROUTER_MAX_REWRITES = 1` |
| answer | 1.7 s, shown when complete | streamed; first words after ~1.3 s |
| **turn, end to end** | **~21 s** | **~6–8 s to the full answer** |

`ROUTER_MODEL` can point routing at a lighter Gemini model; measured, `gemini-3.5-flash-lite` was not faster
than `gemini-2.5-flash` for this short structured output, so it is left empty (uses `MODEL`).

## Chat (tab 5, `python -m eng_rag.chat`)

Multi-turn chat with a small working memory (goal, confirmed constraints, unresolved variables) instead of the
raw transcript. Each turn: one Gemini call updates the memory, rewrites the message as a standalone question
and returns the retrieval plan; retrieval runs; a clarifying question is asked only when the results are split
across several documents and the user named none (search first, then decide). The document selected in the
sidebar is passed as a hint for "the drawing" / "this table". Cited figures are shown under the answer.
