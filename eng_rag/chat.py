"""Multi-turn chat over the engineering corpus: working memory + clarification gate + agentic retrieval.

    python -m eng_rag.chat --store databricks          # terminal chat; type /reset, /state, /quit

Flow per user turn:
    1. update_state()  one Gemini call: reads the recent turns + current working memory + the user message,
                       returns the updated memory (goal, confirmed constraints, unresolved variables), a
                       standalone question that carries the conversation context, and whether a clarifying
                       question is needed before searching.
    2. gate            if clarification is needed (and we have not already asked once for this goal), return
                       the clarifying question without searching.
    3. retrieve        agentic_retrieve(standalone_question) -> hits + trace (router, fusion, rerank).
    4. answer          Gemini answer with citations, given the hits and the last turns for context.

The memory is a small fixed schema, not the raw transcript, so the prompt does not grow with the conversation.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field

from eng_rag.parse_docling import load_meta
from eng_rag.retrieval import answer, answer_stream, cited_hits
from eng_rag import config
from eng_rag.router import ROUTER_GUIDANCE, ROUTER_SCHEMA, agentic_retrieve, docs_catalog, plan_from_json
from eng_rag.settings import get_settings

CONSTRAINT_FIELDS = ("document", "section_or_figure", "item", "units", "revision_or_date")
MAX_HISTORY_TURNS = 6          # turns shown to the state-update call (the memory carries the rest)
MAX_CLARIFICATIONS_PER_GOAL = 1  # after one clarifying question, answer with the best available reading


@dataclass
class ChatState:
    active_goal: str = ""
    confirmed_constraints: dict = field(default_factory=lambda: {k: None for k in CONSTRAINT_FIELDS})
    unresolved_variables: list[str] = field(default_factory=list)
    clarifications_asked: int = 0
    history: list[dict] = field(default_factory=list)   # {"role": "user"|"assistant", "content": str, ...}

    def recent(self, n: int = MAX_HISTORY_TURNS) -> list[dict]:
        return self.history[-n:]

    def memory_view(self) -> dict:
        return {"active_goal": self.active_goal, "confirmed_constraints": self.confirmed_constraints,
                "unresolved_variables": self.unresolved_variables}


STATE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "active_goal": {"type": "STRING"},
        "confirmed_constraints": {
            "type": "OBJECT",
            "properties": {k: {"type": "STRING", "nullable": True} for k in CONSTRAINT_FIELDS},
        },
        "unresolved_variables": {"type": "ARRAY", "items": {"type": "STRING"}},
        "standalone_question": {"type": "STRING"},
        "needs_clarification": {"type": "BOOLEAN"},
        "clarifying_question": {"type": "STRING"},
        "reason": {"type": "STRING"},
        "plan": ROUTER_SCHEMA,
    },
    "required": ["active_goal", "confirmed_constraints", "unresolved_variables", "standalone_question",
                 "needs_clarification", "clarifying_question", "reason", "plan"],
}

STATE_PROMPT = """You maintain the working memory of a chat assistant that answers questions over a corpus of
engineering documents (drawing standards, specifications, test reports, handbooks). You do NOT answer the
question. You update the memory and decide whether a clarifying question is needed before searching.

Documents in the corpus (key: file name):
{docs}

Current working memory (from earlier turns):
{memory}

Recent conversation (oldest first):
{history}

Document the user is currently viewing in the UI (may be none): {viewing}

New user message:
{message}

Tasks:
1. active_goal: one line describing what the user is trying to find out now. Keep the previous goal if the
   message is a follow-up; replace it if the user changes topic.
2. confirmed_constraints: carry forward earlier values; add or overwrite from the new message only when the
   user states them (document or agency named, a section/figure/table named, the item or part, the unit
   system, a revision or date). Use null when unknown. Never invent a value.
3. standalone_question: rewrite the new message as a complete question that makes sense with no chat history.
   Resolve pronouns and references ("it", "that table", "the other standard", "and for USACE?") from the
   memory and history. If the message answers a clarifying question, merge it into the original question.
   Keep the user's exact numbers, identifiers and wording where possible.
4. needs_clarification: true ONLY when the message cannot be searched at all because it refers to something
   that neither the message, the memory nor the history identifies (e.g. "what does that symbol mean" as the
   first message, "the other value" with nothing to compare). Whether several documents could answer is NOT a
   reason: the system searches first and checks the results for that. If the user is currently viewing a
   document, "the drawing" / "this table" refer to it. Most messages should NOT need clarification.
   When true, clarifying_question is one short question. When false, it is "".
5. unresolved_variables: names of the missing parameters that drove needs_clarification (empty when false).
6. reason: one sentence on why you did or did not ask.
7. plan: how to search for the standalone_question (apply the routing rules below to the standalone question,
   and use confirmed_constraints.document for doc_key when it is set).

Routing rules:
{guidance}
"""


def _history_text(turns: list[dict]) -> str:
    if not turns:
        return "(none)"
    return "\n".join(f"{t['role']}: {(t.get('content') or '')[:600]}" for t in turns)


def update_state(state: ChatState, message: str, viewing: str = "") -> dict:
    """One Gemini call: updated memory + standalone question + clarification decision. Falls back safely."""
    from google import genai
    from google.genai import types

    s = get_settings()
    cat = docs_catalog()
    docs_txt = "\n".join(f"- {k}: {load_meta(v)['file_name']}" for k, v in cat.items())
    fallback = {"active_goal": state.active_goal or message, "confirmed_constraints": state.confirmed_constraints,
                "unresolved_variables": [], "standalone_question": message, "needs_clarification": False,
                "clarifying_question": "", "reason": "state update failed; message used as-is", "source": "fallback",
                "plan_obj": None}
    try:
        client = genai.Client(api_key=s.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
        resp = client.models.generate_content(
            model=config.ROUTER_MODEL or s.gemini_model,
            contents=STATE_PROMPT.format(docs=docs_txt, memory=json.dumps(state.memory_view(), indent=1),
                                         history=_history_text(state.recent()), message=message,
                                         viewing=viewing or "none",
                                         guidance=ROUTER_GUIDANCE.format(docs="(listed above)", max_rewrites=config.ROUTER_MAX_REWRITES)),
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_schema=STATE_SCHEMA, temperature=0.0),
        )
        r = json.loads(resp.text)
        r["confirmed_constraints"] = {k: (r.get("confirmed_constraints") or {}).get(k) or None for k in CONSTRAINT_FIELDS}
        r["standalone_question"] = (r.get("standalone_question") or "").strip() or message
        r["source"] = "gemini"
        try:   # the plan from the same call saves the separate router round-trip
            r["plan_obj"] = plan_from_json(r["standalone_question"], r.get("plan") or {}, cat)
            r["plan_obj"].source = "chat-memory"
        except Exception:
            r["plan_obj"] = None
        return r
    except Exception as e:
        fallback["reason"] += f" ({type(e).__name__}: {str(e)[:80]})"
        return fallback


def results_ambiguous(hits: list[dict], doc_named: bool, top_n: int = 5, min_docs: int = 2,
                      score_gap: float = 0.15) -> list[str]:
    """After searching: the hits are ambiguous when the user named no document and the top results are
    spread over several documents whose rerank scores are close. Returns the competing file names (empty = fine)."""
    if doc_named or len(hits) < 2:
        return []
    top = hits[:top_n]
    best = top[0].get("score") or 0.0
    close = [h for h in top if (h.get("score") or 0.0) >= best - score_gap]
    files = []
    for h in close:
        if h["file_name"] not in files:
            files.append(h["file_name"])
    return files if len(files) >= min_docs else []


def chat_turn(state: ChatState, message: str, store_name: str = "databricks", final_k: int = 8,
              allow_clarification: bool = True, viewing: str = "", stream: bool = False) -> dict:
    """Process one user message. Mutates `state` and returns a dict with
    type = "clarify" | "answer" | "no_results", plus the fields the UI shows."""
    message = message.strip()
    state.history.append({"role": "user", "content": message})

    upd = update_state(state, message, viewing=viewing)
    new_goal = (upd["active_goal"] or "").strip()
    if new_goal and new_goal != state.active_goal:
        state.clarifications_asked = 0          # new goal, clarification budget resets
    state.active_goal = new_goal or state.active_goal
    state.confirmed_constraints = upd["confirmed_constraints"]
    state.unresolved_variables = list(upd.get("unresolved_variables") or [])
    standalone = upd["standalone_question"]

    if (allow_clarification and upd.get("needs_clarification") and upd.get("clarifying_question")
            and state.clarifications_asked < MAX_CLARIFICATIONS_PER_GOAL):
        state.clarifications_asked += 1
        q = upd["clarifying_question"].strip()
        state.history.append({"role": "assistant", "content": q, "kind": "clarify"})
        return {"type": "clarify", "question": q, "standalone_question": standalone,
                "memory": state.memory_view(), "reason": upd.get("reason", ""), "state_source": upd["source"]}

    hits, trace = agentic_retrieve(standalone, store_name, plan=upd.get("plan_obj"), final_k=final_k)
    if not hits:
        text = "I could not find anything in the documents for that question."
        state.history.append({"role": "assistant", "content": text, "kind": "no_results"})
        return {"type": "no_results", "answer": text, "standalone_question": standalone, "hits": [], "trace": trace,
                "memory": state.memory_view(), "reason": upd.get("reason", ""), "state_source": upd["source"]}

    # search-first clarification: ask only when the results really are split across documents
    doc_named = bool(state.confirmed_constraints.get("document")) or (trace.get("plan", {}).get("doc_key") not in (None, "any"))
    competing = results_ambiguous(hits, doc_named)
    if allow_clarification and competing and state.clarifications_asked < MAX_CLARIFICATIONS_PER_GOAL:
        state.clarifications_asked += 1
        names = "; ".join(f"{i}. {f}" for i, f in enumerate(competing, 1))
        q = f"I found matching content in several documents. Which one do you mean? {names}"
        state.unresolved_variables = ["document"]
        state.history.append({"role": "assistant", "content": q, "kind": "clarify"})
        return {"type": "clarify", "question": q, "standalone_question": standalone, "hits": hits, "trace": trace,
                "memory": state.memory_view(), "reason": f"top results split across {len(competing)} documents",
                "state_source": upd["source"]}

    conversation = _history_text(state.recent()[:-1])   # everything before this message
    base = {"standalone_question": standalone, "hits": hits, "trace": trace, "memory": state.memory_view(),
            "reason": upd.get("reason", ""), "state_source": upd["source"]}

    def finalize(text: str) -> dict:
        figs = [h for h in cited_hits(text, hits) if h.get("chunk_type") in ("picture", "drawing")]
        state.history.append({"role": "assistant", "content": text, "kind": "answer",
                              "sources": [{"file": h["file_name"], "page": h["page_start"], "type": h["chunk_type"]}
                                          for h in cited_hits(text, hits)]})
        return {**base, "type": "answer", "answer": text, "cited_figures": figs}

    if stream:
        # caller consumes `stream` (e.g. st.write_stream) and then calls finalize(full_text)
        return {**base, "type": "answer_stream", "stream": answer_stream(standalone, hits, conversation=conversation),
                "finalize": finalize}
    return finalize(answer(standalone, hits, conversation=conversation))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="eng_rag.chat")
    ap.add_argument("--store", default="databricks", choices=["qdrant", "databricks"])
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args(argv)
    state = ChatState()
    print("chat over the engineering corpus. /reset clears memory, /state shows it, /quit exits.")
    while True:
        try:
            msg = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/reset":
            state = ChatState(); print("memory cleared"); continue
        if msg == "/state":
            print(json.dumps(state.memory_view(), indent=1)); continue
        r = chat_turn(state, msg, a.store, final_k=a.k)
        if r["type"] == "clarify":
            print(f"\nassistant (clarifying)> {r['question']}")
        else:
            print(f"\n[searched as: {r['standalone_question']}]")
            print(f"\nassistant> {r['answer']}")
            if r.get("cited_figures"):
                print("figures: " + ", ".join(f"{h['file_name'][:30]} p{h['page_start']}" for h in r["cited_figures"]))


if __name__ == "__main__":
    main()
