"""Tools the agent can call.

search_documents  - semantic search (FAISS) over article chunks, with optional source filter
keyword_search    - exact-term search over full articles (great for names / entities)
get_document      - read an article in full
record_finding    - write a verified fact (with doc ids) into the investigation notebook
review_findings   - read the notebook back before answering

Every tool returns doc ids like [D0042]. The final answer must cite those ids.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool

from . import config
from .ingest import get_embeddings


# ----------------------------------------------------------------------------
# Lazy-loaded resources
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _vectorstore() -> FAISS:
    if not config.INDEX_DIR.exists():
        raise RuntimeError("FAISS index not found. Run:  python -m investigator.ingest")
    return FAISS.load_local(
        str(config.INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
    )


@lru_cache(maxsize=1)
def docs_store() -> dict[str, dict]:
    if not config.DOCS_PATH.exists():
        raise RuntimeError("Document store not found. Run:  python -m investigator.ingest")
    return json.loads(config.DOCS_PATH.read_text(encoding="utf-8"))


def _header(doc_id: str, d: dict) -> str:
    return f'[{doc_id}] "{d["title"]}" - {d["source"]}, {d["published_at"]} ({d["category"]})'


# ----------------------------------------------------------------------------
# Investigation notebook (reset for every question)
# ----------------------------------------------------------------------------
NOTEBOOK: list[dict] = []
SEEN_IDS: set[str] = set()   # ids the agent has actually seen in tool output this investigation


def reset_notebook() -> None:
    NOTEBOOK.clear()
    SEEN_IDS.clear()


def _mark_seen(*doc_ids: str) -> None:
    SEEN_IDS.update(doc_ids)


# ----------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------
@tool
def search_documents(query: str, k: int = 5, source: str = "") -> str:
    """Semantic search over the document collection.

    Args:
        query: a focused natural-language search query (one entity or one fact per query works best).
        k: number of passages to return (1-10).
        source: optional - only return articles whose publisher name contains this text
                (e.g. "TechCrunch", "BBC"). Leave empty for no filter.
    Returns passages with their document ids, title, publisher and date.
    """
    k = max(1, min(int(k), 10))
    store = _vectorstore()
    kwargs = {}
    if source:
        s = source.lower()
        kwargs = {"filter": lambda m: s in str(m.get("source", "")).lower(), "fetch_k": 400}
    hits = store.similarity_search_with_score(query, k=k, **kwargs)
    if not hits:
        return "No passages found for this query."
    out = []
    for doc, score in hits:
        m = doc.metadata
        _mark_seen(m["doc_id"])
        text = doc.page_content.split("\n", 1)[-1].strip()
        out.append(
            f'{_header(m["doc_id"], m)} (chunk {m["chunk"]}, score {score:.2f})\n{text[:700]}'
        )
    return "\n\n---\n\n".join(out)


@tool
def keyword_search(term: str, max_results: int = 8) -> str:
    """Exact (case-insensitive) keyword search over the FULL text of all articles.

    Use it to find every article that mentions a specific person, company, product or phrase,
    which semantic search can miss. Returns doc ids ranked by number of mentions, with a snippet.
    """
    term_l = term.lower().strip()
    if not term_l:
        return "Provide a non-empty term."
    rows = []
    for doc_id, d in docs_store().items():
        body = d["body"]
        hay = (d["title"] + "\n" + body).lower()
        n = hay.count(term_l)
        if n:
            pos = max(hay.find(term_l) - 150, 0)
            snippet = (d["title"] + "\n" + body)[pos : pos + 400].replace("\n", " ")
            rows.append((n, doc_id, d, snippet))
    if not rows:
        return f'No article contains the exact term "{term}".'
    rows.sort(key=lambda r: -r[0])
    total = len(rows)
    lines = [f'{total} article(s) mention "{term}". Top {min(total, max_results)}:']
    for n, doc_id, d, snip in rows[:max_results]:
        _mark_seen(doc_id)
        lines.append(f"{_header(doc_id, d)} - {n} mention(s)\n...{snip}...")
    return "\n\n".join(lines)


@tool
def get_document(doc_id: str, max_chars: int = 6000) -> str:
    """Read the full text of one article by its document id (e.g. 'D0042').

    Use this when a search snippet looks relevant but you need more context to verify a fact.
    """
    doc_id = doc_id.strip().strip("[]").upper()
    d = docs_store().get(doc_id)
    if not d:
        return f"Unknown document id '{doc_id}'. Use ids returned by the search tools."
    _mark_seen(doc_id)
    body = d["body"]
    suffix = "" if len(body) <= max_chars else f"\n\n[truncated, {len(body)} chars total]"
    return f'{_header(doc_id, d)}\nAuthor: {d["author"]}\nURL: {d["url"]}\n\n{body[:max_chars]}{suffix}'


@tool
def record_finding(claim: str, evidence_doc_ids: list[str], confidence: str = "high") -> str:
    """Save a verified fact to your investigation notebook.

    Args:
        claim: one factual statement, written in your own words, that the documents support.
        evidence_doc_ids: ids (e.g. ["D0042", "D0107"]) of the documents that support it.
        confidence: "high" (stated explicitly), "medium" (needs light inference) or "low".
    Document ids are validated, so you cannot cite a document that does not exist.
    """
    ids = [i.strip().strip("[]").upper() for i in evidence_doc_ids]
    unknown = [i for i in ids if i not in docs_store()]
    if unknown:
        return f"Rejected: unknown document ids {unknown}. Only cite ids returned by the tools."
    if not ids:
        return "Rejected: a finding needs at least one supporting document id."
    unseen = [i for i in ids if i not in SEEN_IDS]
    if unseen:
        return (f"Rejected: you have not retrieved {unseen} in this investigation. "
                "Search for or open them first (get_document), then record the finding.")
    NOTEBOOK.append({"claim": claim, "evidence": ids, "confidence": confidence})
    return f"Finding #{len(NOTEBOOK)} saved."


@tool
def review_findings() -> str:
    """Show every finding recorded so far. Call this before writing the final answer."""
    if not NOTEBOOK:
        return "The notebook is empty."
    return "\n".join(
        f'{i}. ({f["confidence"]}) {f["claim"]}  [{", ".join(f["evidence"])}]'
        for i, f in enumerate(NOTEBOOK, 1)
    )


TOOLS = [search_documents, keyword_search, get_document, record_finding, review_findings]


def references_for(text: str) -> tuple[list[dict], list[str]]:
    """Resolve [Dxxxx] citations in an answer to (known references, unknown ids)."""
    ids = list(dict.fromkeys(re.findall(r"D\d{4}", text)))
    store = docs_store()
    known = [{"id": i, **{k: store[i][k] for k in ("title", "source", "published_at", "url")}}
             for i in ids if i in store]
    unknown = [i for i in ids if i not in store]
    return known, unknown
