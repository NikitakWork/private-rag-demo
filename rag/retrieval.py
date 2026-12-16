"""Retrieval: BM25 (SQLite FTS5) and optional embeddings, fused with Reciprocal Rank Fusion, plus an abstention gate."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .store import Store, query_terms

COVERAGE_MIN = 0.34  # keyword-only mode: abstain if the best chunk contains fewer than a third of the question's terms
RRF_K = 60


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def matched_terms(terms: list[str], text: str) -> list[str]:
    toks = {_stem(t) for t in re.findall(r"\w+", text.lower())}
    return [t for t in terms if _stem(t) in toks]


@dataclass
class Hit:
    n: int  # 1-based source number shown to the user and to the LLM
    chunk_id: int
    doc_name: str
    section: str
    page: int | None
    text: str
    matched: list[str] = field(default_factory=list)


@dataclass
class Retrieval:
    hits: list[Hit]
    abstain: bool
    reason: str = ""
    mode: str = "bm25"


def retrieve(store: Store, embedder, question: str, top_k: int = 5) -> Retrieval:
    terms = query_terms(question)
    lex_ids = store.search_fts(terms, limit=20)

    rankings = [lex_ids]
    mode = "bm25"
    if embedder is not None:
        ids, matrix = store.all_vectors()
        if len(ids):
            q = np.asarray(embedder.embed([question])[0], dtype=np.float32)
            sims = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)
            rankings.append([ids[i] for i in np.argsort(-sims)[:20]])
            mode = "hybrid"

    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    ordered = [cid for cid, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:top_k]
    rows = store.chunks_by_ids(ordered)
    hits = [
        Hit(n, cid, rows[cid].doc_name, rows[cid].section, rows[cid].page, rows[cid].text,
            matched_terms(terms, rows[cid].section + " " + rows[cid].text))
        for n, cid in enumerate((c for c in ordered if c in rows), start=1)
    ]
    if not hits:
        return Retrieval([], True, "No passage in the indexed documents matches the question.", mode)
    if mode == "bm25" and terms:
        best = max(len(h.matched) for h in hits) / len(terms)
        if best < COVERAGE_MIN:
            return Retrieval(hits, True, "The closest passages share too few terms with the question.", mode)
    return Retrieval(hits, False, "", mode)
