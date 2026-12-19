"""Ingestion + question answering, independent of the web layer (used by the API and the CLI)."""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .chunking import IngestError, chunk_file, safe_name
from .config import Settings
from .llm import REFUSAL, LLMError, Ollama, analyze_answer, build_prompt
from .retrieval import EmbeddingMismatch, retrieve
from .store import Store

log = logging.getLogger("rag")
MAX_UPLOAD = 10 * 1024 * 1024


class Service:
    def __init__(self, settings: Settings, store: Store | None = None, llm: Ollama | None = None):
        self.settings = settings
        self.store = store or Store(settings.db_path)
        self.llm = llm or Ollama(settings.ollama_host, settings.chat_model, settings.embed_model)

    @property
    def embedder(self):
        return self.llm if self.settings.embed_model else None

    def ingest_bytes(self, name: str, data: bytes) -> dict:
        name = safe_name(name)
        if not name:
            raise IngestError("file name is empty")
        if len(data) > MAX_UPLOAD:
            raise IngestError("file is larger than 10 MB")
        kind, chunks = chunk_file(name, data)
        vectors = None
        if self.embedder is not None:
            try:
                parts = []
                for i in range(0, len(chunks), 32):
                    parts += self.llm.embed([f"{c.section}\n{c.text}" for c in chunks[i:i + 32]])
                vectors = np.asarray(parts, dtype=np.float32)
            except LLMError as e:
                log.warning("indexing %s without embeddings: %s", name, e)
        doc_id = self.store.add_document(name, hashlib.sha256(data).hexdigest(), kind, chunks, vectors)
        return {"name": name, "id": doc_id, "chunks": len(chunks), "duplicate": doc_id is None,
                "embedded": vectors is not None}

    def ingest_folder(self, folder: str) -> list[dict]:
        out = []
        for p in sorted(Path(folder).glob("*")):
            if p.is_symlink():
                log.warning("skipped %s: symbolic links are not followed", p.name)
            elif p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}:
                try:
                    out.append(self.ingest_bytes(p.name, p.read_bytes()))
                except IngestError as e:
                    log.warning("skipped %s: %s", p.name, e)
        return out

    def ask(self, question: str) -> Iterator[tuple[str, dict]]:
        """Yields ('sources', {...}), then ('token', {...})*, then ('done', {...}) or ('error', {...})."""
        try:
            r = retrieve(self.store, self.embedder, question, self.settings.top_k,
                         coverage_min=self.settings.coverage_min, min_similarity=self.settings.min_similarity)
        except (LLMError, EmbeddingMismatch) as e:  # embedding of the question failed / index built with another model
            yield "error", {"message": str(e)}
            return
        yield "sources", {
            "mode": r.mode,
            "sources": [{"n": h.n, "doc": h.doc_name, "section": h.section, "page": h.page,
                         "text": h.text, "matched": h.matched} for h in r.hits],
        }
        if r.abstain:
            yield "token", {"text": REFUSAL}
            yield "done", {"abstained": True, "reason": r.reason, "coverage": round(r.coverage, 3),
                           "similarity": None if r.similarity is None else round(r.similarity, 3), "cited": [], "invalid_citations": [],
                           "refused": True, "uncited": False}
            return
        answer = ""
        try:
            for piece in self.llm.chat_stream(build_prompt(question, r.hits)):
                answer += piece
                yield "token", {"text": piece}
        except LLMError as e:
            yield "error", {"message": str(e)}
            return
        yield "done", {"abstained": False, "reason": "", **analyze_answer(answer, len(r.hits))}
