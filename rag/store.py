"""SQLite storage: documents, chunks, FTS5 keyword index and optional float32 embeddings."""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from get got had has have how i if in into is it its "
    "many me much my of on or our should so than that the their them then there these they this to us was we were what "
    "when where which who whom why will with would you your about any also not no yes per".split()
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL, added_at REAL NOT NULL, n_chunks INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord INTEGER NOT NULL, section TEXT NOT NULL, page INTEGER, text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, section, tokenize = 'porter unicode61');
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE, vec BLOB NOT NULL
);
"""


def query_terms(question: str) -> list[str]:
    seen: list[str] = []
    for w in re.findall(r"\w+", question.lower()):
        if len(w) >= 2 and w not in STOPWORDS and w not in seen:
            seen.append(w)
    return seen


@dataclass(frozen=True)
class ChunkRow:
    id: int
    doc_id: int
    doc_name: str
    section: str
    page: int | None
    text: str


class Store:
    def __init__(self, path: str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---- writing
    def add_document(self, name: str, sha256: str, kind: str, chunks: list[Chunk],
                     vectors: np.ndarray | None = None) -> int | None:
        """Returns the document id, or None if a document with identical content is already indexed."""
        with self._lock, self._db:
            if self._db.execute("SELECT 1 FROM documents WHERE sha256 = ?", (sha256,)).fetchone():
                return None
            doc_id = self._db.execute(
                "INSERT INTO documents (name, sha256, kind, added_at, n_chunks) VALUES (?,?,?,?,?)",
                (name, sha256, kind, time.time(), len(chunks)),
            ).lastrowid
            for i, c in enumerate(chunks):
                cid = self._db.execute(
                    "INSERT INTO chunks (doc_id, ord, section, page, text) VALUES (?,?,?,?,?)",
                    (doc_id, i, c.section, c.page, c.text),
                ).lastrowid
                self._db.execute("INSERT INTO chunks_fts (rowid, text, section) VALUES (?,?,?)", (cid, c.text, c.section))
                if vectors is not None:
                    self._db.execute("INSERT INTO vectors (chunk_id, vec) VALUES (?,?)",
                                     (cid, vectors[i].astype(np.float32).tobytes()))
            return doc_id

    def delete_document(self, doc_id: int) -> bool:
        with self._lock, self._db:
            ids = [r[0] for r in self._db.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))]
            self._db.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
            return self._db.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0

    # ---- reading
    def documents(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT id, name, kind, n_chunks FROM documents ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            d = self._db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            c = self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            v = self._db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        return {"documents": d, "chunks": c, "vectors": v}

    def search_fts(self, terms: list[str], limit: int = 20) -> list[int]:
        """Chunk ids ordered by BM25 (section matches weigh double)."""
        if not terms:
            return []
        match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        with self._lock:
            rows = self._db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts, 1.0, 2.0) LIMIT ?",
                (match, limit),
            ).fetchall()
        return [r[0] for r in rows]

    def chunks_by_ids(self, ids: list[int]) -> dict[int, ChunkRow]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT c.id, c.doc_id, d.name AS doc_name, c.section, c.page, c.text "
                f"FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({marks})", ids,
            ).fetchall()
        return {r["id"]: ChunkRow(**dict(r)) for r in rows}

    def all_vectors(self) -> tuple[list[int], np.ndarray]:
        with self._lock:
            rows = self._db.execute("SELECT chunk_id, vec FROM vectors ORDER BY chunk_id").fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        return [r[0] for r in rows], np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
