"""Eval harness: golden questions -> retrieval metrics (deterministic) -> answer -> LLM judge.

    python -m eng_rag.evals run --store qdrant --mode retrieval            # seconds, no LLM calls
    python -m eng_rag.evals run --store qdrant --mode retrieval --no-router # fixed-plan baseline
    python -m eng_rag.evals run --store databricks --mode full              # router + answer + judge
    python -m eng_rag.evals compare eval/results/a.json eval/results/b.json

Results land in eval/results/<utc timestamp>_<store>_<mode>[_norouter].json.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from eng_rag import config
from eng_rag.retrieval import answer
from eng_rag.router import agentic_retrieve

GOLDEN_PATH = config.ROOT / "eval" / "questions.json"
RESULTS_DIR = config.ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REFUSAL_MARKERS = ("do not contain", "does not contain", "not contain", "no information", "not found",
                   "cannot be answered", "not covered", "not mentioned", "not provided", "don't contain")


def load_golden(paths: list[Path] | None = None) -> list[dict]:
    rows = []
    for p in (paths or [GOLDEN_PATH]):
        rows.extend(json.loads(Path(p).read_text(encoding="utf-8")))
    return rows


# ---------------------------------------------------------------- retrieval metrics (no LLM)
def _is_relevant(hit: dict, q: dict) -> bool:
    if not q.get("expected_pages"):
        return False
    if q.get("expected_chunk_ids"):
        return hit["chunk_id"] in q["expected_chunk_ids"]
    return (hit.get("file_name", "").startswith(q.get("file_prefix", ""))
            and int(hit.get("page_start", -1)) in set(q["expected_pages"]))


def retrieval_metrics(hits: list[dict], q: dict, k: int = 5) -> dict:
    rel = [_is_relevant(h, q) for h in hits]
    first = next((i for i, r in enumerate(rel, 1) if r), None)
    expected = set(q.get("expected_pages", []))
    found_pages = {int(h["page_start"]) for h, r in zip(hits, rel) if r}
    topk = rel[:k]
    return {
        "hit_rank": first,
        "hit_at_k": bool(first and first <= k),
        "mrr": (1.0 / first) if first else 0.0,
        "recall_at_k": (len({int(h["page_start"]) for h, r in zip(hits[:k], rel[:k]) if r}) / len(expected)) if expected else None,
        "precision_at_k": (sum(topk) / len(topk)) if topk else 0.0,
        "n_hits": len(hits),
        "found_pages": sorted(found_pages),
    }


def router_metrics(trace: dict, q: dict) -> dict:
    plan = trace["plan"]
    exp_mod = q.get("expected_modality", "none")
    exp_doc = q.get("expected_doc", "any")
    first_before = next((i for i, cid in enumerate(trace["order_before_rerank"], 1)
                         if cid in trace.get("_relevant_ids", set())), None)
    first_after = next((i for i, cid in enumerate(trace["order_after_rerank"], 1)
                        if cid in trace.get("_relevant_ids", set())), None)
    return {
        "intent": plan["intent"],
        "modalities": plan["modalities"],
        "modality_ok": (exp_mod == "none") or (exp_mod in plan["modalities"]),
        "doc_key": plan.get("doc_key", "any"),
        "doc_filter_ok": (exp_doc == "any" and plan["doc_id"] is None) or (exp_doc != "any" and plan.get("doc_key") in (exp_doc, "any")),
        "n_queries": len(plan["queries"]),
        "rank_before_rerank": first_before,
        "rank_after_rerank": first_after,
        "rerank_delta": (first_before - first_after) if (first_before and first_after) else None,
        "plan_source": plan.get("source"),
    }


# ---------------------------------------------------------------- judge
FAITH_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {"type": "object", "properties": {
    "claim": {"type": "string"}, "supported": {"type": "boolean"}, "evidence_chunk": {"type": "integer"},
    "note": {"type": "string"}}, "required": ["claim", "supported", "evidence_chunk", "note"]}}}, "required": ["claims"]}
CORRECT_SCHEMA = {"type": "object", "properties": {"score": {"type": "number"}, "verdict": {"type": "string", "enum": ["correct", "partially_correct", "incorrect", "refused"]},
    "missing": {"type": "string"}, "wrong": {"type": "string"}, "reason": {"type": "string"}}, "required": ["score", "verdict", "missing", "wrong", "reason"]}
RELEV_SCHEMA = {"type": "object", "properties": {"chunks": {"type": "array", "items": {"type": "object", "properties": {
    "chunk": {"type": "integer"}, "relevant": {"type": "boolean"}, "why": {"type": "string"}}, "required": ["chunk", "relevant", "why"]}}}, "required": ["chunks"]}

FAITH_PROMPT = """You are a strict grader checking an answer against its source context.
Break the ANSWER into atomic factual claims (one fact each; ignore the 'Sources:' line and citations).
For each claim decide whether it is directly supported by the numbered CONTEXT chunks. A claim is supported
only if the context states it or it follows arithmetically from stated numbers. Paraphrase is fine; new
facts, numbers or conditions not in the context are NOT supported. Give the chunk number that supports it
(0 if none).

QUESTION: {question}

ANSWER:
{answer}

CONTEXT:
{context}
"""
CORRECT_PROMPT = """You grade an ANSWER against a human REFERENCE answer for the QUESTION.
score 1.0 = all facts in the reference are present and nothing contradicts it; 0.5 = key facts present but some
missing or an extra wrong detail; 0.0 = wrong or unrelated. Extra correct detail is not penalised.
Verdict 'refused' (score 1.0) is allowed ONLY when the REFERENCE itself says the documents do not contain the
information and the answer declines. If the REFERENCE contains a real answer and the ANSWER says the information
is not available, that is 'incorrect' with score 0.0.

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}
"""
RELEV_PROMPT = """For each numbered CONTEXT chunk, decide whether it contains information that helps answer the
QUESTION (relevant=true) or is unrelated / only shares vocabulary (relevant=false). One short reason each.

QUESTION: {question}

CONTEXT:
{context}
"""


def _ctx(hits: list[dict], limit: int = 3000) -> str:
    return "\n".join(f"[{i}] type={h.get('chunk_type')} file={h.get('file_name')} page={h.get('page_start')}\n"
                     f"{(h.get('content') or '')[:limit]}\n" for i, h in enumerate(hits, 1))


class Judge:
    def __init__(self):
        from google import genai

        from eng_rag.settings import get_settings

        s = get_settings()
        self.client = genai.Client(api_key=s.gemini_api_key)
        self.model = s.gemini_model

    def _ask(self, prompt: str, schema: dict) -> dict:
        from google.genai import types

        for attempt in range(3):
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json",
                                                       response_schema=schema, temperature=0.0))
                return json.loads(r.text)
            except Exception as e:
                if attempt == 2:
                    return {"error": f"{type(e).__name__}: {str(e)[:120]}"}
                time.sleep(2 * (attempt + 1))

    def faithfulness(self, question: str, ans: str, hits: list[dict]) -> dict:
        r = self._ask(FAITH_PROMPT.format(question=question, answer=ans, context=_ctx(hits)), FAITH_SCHEMA)
        claims = r.get("claims", [])
        score = (sum(1 for c in claims if c.get("supported")) / len(claims)) if claims else None
        return {"score": score, "claims": claims, "error": r.get("error")}

    def correctness(self, question: str, ans: str, reference: str) -> dict:
        r = self._ask(CORRECT_PROMPT.format(question=question, reference=reference, answer=ans), CORRECT_SCHEMA)
        if "score" in r:
            r["score"] = max(0.0, min(1.0, float(r["score"])))
        return r

    def context_relevance(self, question: str, hits: list[dict]) -> dict:
        if not hits:
            return {"score": None, "chunks": []}
        r = self._ask(RELEV_PROMPT.format(question=question, context=_ctx(hits, 1500)), RELEV_SCHEMA)
        ch = r.get("chunks", [])
        score = (sum(1 for c in ch if c.get("relevant")) / len(hits)) if ch else None
        return {"score": score, "chunks": ch, "error": r.get("error")}


# ---------------------------------------------------------------- runner
def evaluate_question(q: dict, store: str, mode: str, use_router: bool, judge: Judge | None, k: int = 5) -> dict:
    t0 = time.time()
    hits, trace = agentic_retrieve(q["question"], store, use_router=use_router)
    t_retrieve = time.time() - t0
    trace["_relevant_ids"] = {h["chunk_id"] for h in hits if _is_relevant(h, q)}
    row = {"id": q["id"], "kind": q["kind"], "question": q["question"], "expected_pages": q.get("expected_pages", []),
           "reference_answer": q.get("reference_answer", ""),
           "retrieval": retrieval_metrics(hits, q, k), "router": router_metrics(trace, q),
           "plan": trace["plan"], "searches": trace["searches"],
           "hits": [{k2: h.get(k2) for k2 in ("chunk_id", "doc_id", "file_name", "page_start", "chunk_type", "modality",
                                              "heading_path_str", "score", "rank_before_rerank", "found_by", "content")} for h in hits]}
    trace.pop("_relevant_ids", None)
    row["timing"] = {"retrieve_s": round(t_retrieve, 2), "answer_s": None, "judge_s": None, "total_s": None}
    if mode == "full":
        t1 = time.time()
        ans = answer(q["question"], hits) if hits else "The retrieved documents contain no relevant information."
        row["timing"]["answer_s"] = round(time.time() - t1, 2)
        row["answer"] = ans
        row["contains_ok"] = all(s.lower() in ans.lower() for s in q.get("expected_answer_contains", []))
        row["refused"] = any(m in ans.lower() for m in REFUSAL_MARKERS)
        if q.get("expect_refusal"):
            row["refusal_ok"] = row["refused"]
        t2 = time.time()
        corr = judge.correctness(q["question"], ans, q.get("reference_answer", ""))
        if row["refused"] and not q.get("expect_refusal") and corr.get("score", 0) > 0:
            # hard rule, independent of the judge: declining when the corpus has the answer is a miss
            corr = {**corr, "score": 0.0, "verdict": "incorrect",
                    "reason": "answer declined although the reference has an answer (rule override). " + corr.get("reason", "")}
        row["judge"] = {
            "faithfulness": judge.faithfulness(q["question"], ans, hits) if hits else {"score": None, "claims": []},
            "correctness": corr,
            "context_relevance": judge.context_relevance(q["question"], hits),
        }
        row["timing"]["judge_s"] = round(time.time() - t2, 2)
    row["seconds"] = round(time.time() - t0, 1)
    row["timing"]["total_s"] = round(time.time() - t0, 2)
    return row


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)] + [float(v) for v in vals if isinstance(v, bool)]
    return round(sum(vals) / len(vals), 3) if vals else None


def _pct(xs: list[float], p: float):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))
    return round(xs[i], 2)


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["expected_pages"]]            # out-of-scope rows have no retrieval target
    s = {
        "n_questions": len(rows),
        "hit_at_5": _mean([r["retrieval"]["hit_at_k"] for r in scored]),
        "mrr": _mean([r["retrieval"]["mrr"] for r in scored]),
        "recall_at_5": _mean([r["retrieval"]["recall_at_k"] for r in scored]),
        "precision_at_5": _mean([r["retrieval"]["precision_at_k"] for r in scored]),
        "router_modality_ok": _mean([r["router"]["modality_ok"] for r in rows]),
        "router_doc_filter_ok": _mean([r["router"]["doc_filter_ok"] for r in rows]),
        "rerank_mean_delta": _mean([r["router"]["rerank_delta"] for r in scored if r["router"]["rerank_delta"] is not None]),
        "time_mean_s": _mean([r["timing"]["total_s"] for r in rows if r.get("timing", {}).get("total_s") is not None]),
        "time_p95_s": _pct([r["timing"]["total_s"] for r in rows if r.get("timing", {}).get("total_s") is not None], 95),
        "time_retrieve_mean_s": _mean([r["timing"]["retrieve_s"] for r in rows if r.get("timing", {}).get("retrieve_s") is not None]),
    }
    if any("judge" in r for r in rows):
        s.update({
            "faithfulness": _mean([r["judge"]["faithfulness"]["score"] for r in rows if "judge" in r]),
            "answer_correctness": _mean([r["judge"]["correctness"].get("score") for r in rows if "judge" in r]),
            "context_relevance": _mean([r["judge"]["context_relevance"]["score"] for r in rows if "judge" in r]),
            "contains_ok": _mean([r.get("contains_ok") for r in rows if "contains_ok" in r and r["expected_pages"]]),
            "refusal_ok": _mean([r["refusal_ok"] for r in rows if "refusal_ok" in r]),
        })
    return s


def run_eval(store: str = "qdrant", mode: str = "retrieval", use_router: bool = True, k: int = 5,
             only: list[str] | None = None, golden_paths: list[Path] | None = None, tag: str = "") -> Path:
    golden = [q for q in load_golden(golden_paths) if not only or q["id"] in only]
    judge = Judge() if mode == "full" else None
    rows = []
    for q in golden:
        try:
            row = evaluate_question(q, store, mode, use_router, judge, k)
        except Exception as ex:  # one bad question must not lose the whole run
            print(f"[{q['id']:32s}] ERROR {type(ex).__name__}: {str(ex)[:100]}")
            rows.append({"id": q["id"], "kind": q["kind"], "question": q["question"], "expected_pages": q.get("expected_pages", []),
                         "reference_answer": q.get("reference_answer", ""), "error": f"{type(ex).__name__}: {str(ex)[:200]}",
                         "retrieval": {"hit_rank": None, "hit_at_k": False, "mrr": 0.0, "recall_at_k": 0.0, "precision_at_k": 0.0, "n_hits": 0, "found_pages": []},
                         "router": {"intent": "error", "modalities": [], "modality_ok": False, "doc_key": "?", "doc_filter_ok": False,
                                    "n_queries": 0, "rank_before_rerank": None, "rank_after_rerank": None, "rerank_delta": None, "plan_source": "error"},
                         "plan": {"intent": "error", "modalities": [], "k_text": 0, "k_visual": 0, "doc_key": "?", "queries": [], "reason": str(ex)[:200]},
                         "searches": [], "hits": []})
            continue
        rows.append(row)
        r = row["retrieval"]
        tm = row.get("timing") or {}
        print(f"[{row['id']:32s}] {tm.get('total_s', 0):5.1f}s rank={r['hit_rank']} mrr={r['mrr']:.2f} p@5={r['precision_at_k']:.2f} "
              f"intent={row['router']['intent']:12s} mods={'+'.join(row['router']['modalities']):11s} "
              f"doc={row['router']['doc_key']:6s} rerank {row['router']['rank_before_rerank']}->{row['router']['rank_after_rerank']}"
              + (f" | faith={row['judge']['faithfulness']['score']} corr={row['judge']['correctness'].get('score')} "
                 f"ctx={row['judge']['context_relevance']['score']}" if mode == "full" else ""))
    out = {"run": {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "store": store, "mode": mode,
                   "router": use_router, "k": k, "golden": [Path(p).name for p in (golden_paths or [GOLDEN_PATH])]},
           "summary": summarize(rows), "rows": rows}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{stamp}_{store}_{mode}{'' if use_router else '_norouter'}{('_' + tag) if tag else ''}.json"
    path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("\nsummary:", json.dumps(out["summary"], indent=1))
    print("saved:", path)
    return path


def compare(a: Path, b: Path) -> None:
    A, B = json.loads(Path(a).read_text(encoding="utf-8")), json.loads(Path(b).read_text(encoding="utf-8"))
    print(f"{'metric':24s} {'A':>8s} {'B':>8s} {'delta':>8s}   A={Path(a).name}  B={Path(b).name}")
    for key in sorted(set(A["summary"]) | set(B["summary"])):
        va, vb = A["summary"].get(key), B["summary"].get(key)
        d = (round(vb - va, 3) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else "")
        print(f"{key:24s} {str(va):>8s} {str(vb):>8s} {str(d):>8s}")
    ra = {r["id"]: r for r in A["rows"]}
    print("\nper-question hit rank (A -> B):")
    for r in B["rows"]:
        pa = ra.get(r["id"], {}).get("retrieval", {}).get("hit_rank")
        print(f"  {r['id']:32s} {pa} -> {r['retrieval']['hit_rank']}")


def main(argv=None):
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="eng_rag.evals")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--store", default="qdrant", choices=["qdrant", "databricks"])
    r.add_argument("--mode", default="retrieval", choices=["retrieval", "full"])
    r.add_argument("--no-router", action="store_true", help="fixed plan: both indexes, 5 text + 3 visual, no filter, no rewrites (rerank still on)")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--only", nargs="*", help="question ids to run")
    r.add_argument("--golden", nargs="*", help="golden json file(s); default eval/questions.json")
    r.add_argument("--tag", default="", help="suffix for the results file name")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_eval(args.store, args.mode, not args.no_router, args.k, args.only,
                 [Path(g) for g in args.golden] if args.golden else None, args.tag)
    else:
        compare(Path(args.a), Path(args.b))


if __name__ == "__main__":
    main()
