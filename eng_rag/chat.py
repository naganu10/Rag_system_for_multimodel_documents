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
from eng_rag.retrieval import answer, cited_hits
from eng_rag.router import agentic_retrieve, docs_catalog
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
    },
    "required": ["active_goal", "confirmed_constraints", "unresolved_variables", "standalone_question",
                 "needs_clarification", "clarifying_question", "reason"],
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
4. needs_clarification: true ONLY if the question cannot be searched meaningfully as written, for example:
   - a reference with no antecedent in the history ("what does that symbol mean" with no symbol discussed),
   - an answer that depends on a parameter the corpus distinguishes and the user did not give AND the history
     does not resolve it (e.g. sheet size when asking for a border width that differs per sheet size),
   - two documents in the corpus answer differently and the user asked for "the" value without naming one,
     and the history does not say which document they are working with.
   Do NOT ask when the question is specific enough to search, when a reasonable default exists, or when the
   user explicitly says to answer with whatever is available. Most questions should NOT need clarification.
   When true, clarifying_question is one short question offering the concrete options when you know them.
   When false, clarifying_question is "".
5. unresolved_variables: names of the missing parameters that drove needs_clarification (empty when false).
6. reason: one sentence on why you did or did not ask.
"""


def _history_text(turns: list[dict]) -> str:
    if not turns:
        return "(none)"
    return "\n".join(f"{t['role']}: {(t.get('content') or '')[:600]}" for t in turns)


def update_state(state: ChatState, message: str) -> dict:
    """One Gemini call: updated memory + standalone question + clarification decision. Falls back safely."""
    from google import genai
    from google.genai import types

    s = get_settings()
    cat = docs_catalog()
    docs_txt = "\n".join(f"- {k}: {load_meta(v)['file_name']}" for k, v in cat.items())
    fallback = {"active_goal": state.active_goal or message, "confirmed_constraints": state.confirmed_constraints,
                "unresolved_variables": [], "standalone_question": message, "needs_clarification": False,
                "clarifying_question": "", "reason": "state update failed; message used as-is", "source": "fallback"}
    try:
        client = genai.Client(api_key=s.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
        resp = client.models.generate_content(
            model=s.gemini_model,
            contents=STATE_PROMPT.format(docs=docs_txt, memory=json.dumps(state.memory_view(), indent=1),
                                         history=_history_text(state.recent()), message=message),
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_schema=STATE_SCHEMA, temperature=0.0),
        )
        r = json.loads(resp.text)
        r["confirmed_constraints"] = {k: (r.get("confirmed_constraints") or {}).get(k) or None for k in CONSTRAINT_FIELDS}
        r["standalone_question"] = (r.get("standalone_question") or "").strip() or message
        r["source"] = "gemini"
        return r
    except Exception as e:
        fallback["reason"] += f" ({type(e).__name__}: {str(e)[:80]})"
        return fallback


def chat_turn(state: ChatState, message: str, store_name: str = "databricks", final_k: int = 8,
              allow_clarification: bool = True) -> dict:
    """Process one user message. Mutates `state` and returns a dict with
    type = "clarify" | "answer" | "no_results", plus the fields the UI shows."""
    message = message.strip()
    state.history.append({"role": "user", "content": message})

    upd = update_state(state, message)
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

    hits, trace = agentic_retrieve(standalone, store_name, final_k=final_k)
    if not hits:
        text = "I could not find anything in the documents for that question."
        state.history.append({"role": "assistant", "content": text, "kind": "no_results"})
        return {"type": "no_results", "answer": text, "standalone_question": standalone, "hits": [], "trace": trace,
                "memory": state.memory_view(), "reason": upd.get("reason", ""), "state_source": upd["source"]}

    conversation = _history_text(state.recent()[:-1])   # everything before this message
    text = answer(standalone, hits, conversation=conversation)
    figs = [h for h in cited_hits(text, hits) if h.get("chunk_type") in ("picture", "drawing")]
    state.history.append({"role": "assistant", "content": text, "kind": "answer",
                          "sources": [{"file": h["file_name"], "page": h["page_start"], "type": h["chunk_type"]}
                                      for h in cited_hits(text, hits)]})
    return {"type": "answer", "answer": text, "standalone_question": standalone, "hits": hits, "trace": trace,
            "cited_figures": figs, "memory": state.memory_view(), "reason": upd.get("reason", ""),
            "state_source": upd["source"]}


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
