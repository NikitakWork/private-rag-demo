"""Retrieval: BM25 (SQLite FTS5) and optional embeddings, fused with Reciprocal Rank Fusion, plus an abstention gate."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .store import Store, query_terms

COVERAGE_MIN = 0.34  # abstain if no passage contains at least this share of the question's terms (unless embeddings vouch)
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
    coverage: float = 0.0  # best share of question terms found in one returned passage (0..1)
    similarity: float | None = None  # best cosine similarity among returned passages (hybrid mode only)


class EmbeddingMismatch(Exception):
    """The stored vectors and the query embedding have different sizes (the embedding model was changed)."""


def retrieve(store: Store, embedder, question: str, top_k: int = 5, *,
             coverage_min: float = COVERAGE_MIN, min_similarity: float = 0.0) -> Retrieval:
    """Search and decide whether to answer at all.

    Abstention gate: the passages are used only if at least one signal vouches for them.
      * lexical: some returned passage contains >= `coverage_min` of the question's terms;
      * semantic (hybrid mode, only if `min_similarity` > 0): some returned passage has cosine similarity
        >= `min_similarity` to the question.
    In keyword mode only the lexical signal exists. In hybrid mode with `min_similarity` = 0 there is no gate.
    """
    terms = query_terms(question)
    lex_ids = store.search_fts(terms, limit=20)

    rankings = [lex_ids]
    mode = "bm25"
    sim_by_id: dict[int, float] = {}
    if embedder is not None:
        ids, matrix = store.all_vectors()
        if len(ids):
            q = np.asarray(embedder.embed([question])[0], dtype=np.float32)
            if matrix.shape[1] != q.shape[0]:
                raise EmbeddingMismatch(
                    f"The index holds {matrix.shape[1]}-dimensional vectors but the embedding model returned "
                    f"{q.shape[0]}. The embedding model was changed: delete the database file and restart to re-index.")
            sims = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)
            sim_by_id = {ids[i]: float(sims[i]) for i in range(len(ids))}
            rankings.append([ids[i] for i in np.argsort(-sims)[:20]])
            mode = "hybrid"

    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    ordered = [cid for cid, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:top_k]
    rows = store.chunks_by_ids(ordered)
    kept = [c for c in ordered if c in rows]
    hits = [
        Hit(n, cid, rows[cid].doc_name, rows[cid].section, rows[cid].page, rows[cid].text,
            matched_terms(terms, rows[cid].section + " " + rows[cid].text))
        for n, cid in enumerate(kept, start=1)
    ]
    if not hits:
        return Retrieval([], True, "No passage in the indexed documents matches the question.", mode)
    coverage = max(len(h.matched) for h in hits) / len(terms) if terms else 0.0
    sims_kept = [sim_by_id[c] for c in kept if c in sim_by_id]
    similarity = max(sims_kept) if sims_kept else None

    def result(abstain: bool, reason: str = "") -> Retrieval:
        return Retrieval(hits, abstain, reason, mode, coverage, similarity)

    lexical_ok = coverage >= coverage_min
    if mode == "bm25":
        if not lexical_ok:
            return result(True, "The closest passages share too few terms with the question.")
    elif min_similarity > 0:
        semantic_ok = similarity is not None and similarity >= min_similarity
        if not (lexical_ok or semantic_ok):
            return result(True, "The closest passages are neither similar enough nor share enough terms with the question.")
    return result(False)
