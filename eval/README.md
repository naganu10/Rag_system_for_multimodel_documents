# Evals

## Files
- `questions.json` – the golden set. One object per question:

  | field | meaning |
  |---|---|
  | `id`, `kind` | stable id; kind = paragraph / table / flowchart / drawing / compare / out of scope |
  | `question` | what a user would type |
  | `file_prefix` | start of the file name that holds the answer (`""` = any document) |
  | `expected_pages` | PDF page numbers that contain the answer (empty for out-of-scope) |
  | `expected_modality` | `text`, `visual` or `none` – the index the answer lives in (router check) |
  | `expected_doc` | document alias (`gp435`, `usace`) or `any` (router filter check) |
  | `reference_answer` | human-written answer, 1–3 sentences; the judge grades against it |
  | `expected_answer_contains` | strings that must appear in the answer (cheap check) |
  | `expect_refusal` | `true` when the right answer is "not in the documents" |
  | `expected_chunk_ids` | optional; when present, relevance is judged per chunk instead of per page |

- `results/<timestamp>_<store>_<mode>[_norouter].json` – one file per run: `run` (settings),
  `summary` (macro averages), `rows` (per question: metrics, plan, hits, answer, judge verdicts).

## Running
```bash
python -m eng_rag.evals run --store qdrant --mode retrieval              # no LLM, seconds
python -m eng_rag.evals run --store qdrant --mode retrieval --no-router  # fixed-plan baseline
python -m eng_rag.evals run --store databricks --mode full               # router + answer + judge
python -m eng_rag.evals run --store qdrant --mode full --only q02_table_spans_letter_height
python -m eng_rag.evals compare eval/results/A.json eval/results/B.json
```
Or open tab 4 of `streamlit run app.py`.

## Metrics
Retrieval (deterministic, from `expected_pages`, k = 5):
- **hit@5** – a relevant chunk is in the top 5. **MRR** – 1 / rank of the first relevant chunk.
- **recall@5** – share of expected pages found in the top 5.
- **precision@5** – share of the top 5 that are on an expected page. Bounded by how many chunks the
  answer page has, so 0.2–0.4 is normal for a single-table answer; watch the trend, not the level.

Router (from the plan): **modality_ok** – plan queried the index that holds the answer;
**doc_filter_ok** – filter matches `expected_doc` (or none when `any`); **rerank_delta** – rank of the
first relevant chunk before minus after rerank (positive = reranker helped).

Generation (Gemini judge, temperature 0, JSON output):
- **faithfulness** – answer split into claims; share supported by the retrieved chunks. Catches invention.
- **answer_correctness** – 0–1 against `reference_answer`, with verdict and what is missing / wrong.
- **context_relevance** – share of retrieved chunks the judge finds useful. Low = router pulls noise.
- **refusal_ok** – for `expect_refusal` questions, the answer declined instead of inventing.

## Adding a question
1. In the viewer, tab 1, find the chunk that holds the fact. Note file, page, chunk type.
2. Write the question the way a user would ask it, and a reference answer from the chunk (not from memory).
3. Add the object to `questions.json` with `expected_pages`, `expected_modality`, `expected_doc`.
4. Run `--mode retrieval` first (fast), then `--mode full` for the judge scores.

Aim for 30–50 questions spread over kinds and documents before trusting averages; with 10, read the
per-question rows.

## Judge caveat
The judge is Gemini, the same family as the answerer, which tends to be lenient on its own phrasing.
Calibrate once: open ~10 questions in tab 4, read the claim-by-claim verdicts and the correctness reason,
and check you agree. If not, tighten the prompts in `eng_rag/evals.py` or swap `Judge` for another model.
