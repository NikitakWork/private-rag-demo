from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_host: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen2.5:7b"
    embed_model: str = ""  # empty = BM25 only
    db_path: str = "rag.db"
    docs_dir: str = "demo_docs"
    top_k: int = 5
    # Abstention thresholds (see README, "Abstention gate").
    coverage_min: float = 0.34  # BM25 signal: share of question terms found in the best passage
    min_similarity: float = 0.0  # embedding signal: cosine similarity of the best passage (hybrid mode); 0 = off
    # Host names the server answers to (anti DNS-rebinding). Add yours when serving beyond localhost.
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")


# Calibrated on the bundled corpus with nomic-embed-text only (see README, "Evaluation"). Other embedding models have
# different similarity scales, so for them the threshold stays off until MIN_SIMILARITY is set explicitly.
CALIBRATED_MIN_SIMILARITY = {"nomic-embed-text": 0.60}


def default_min_similarity(embed_model: str) -> float:
    return CALIBRATED_MIN_SIMILARITY.get(embed_model.split(":")[0], 0.0)


def load_settings() -> Settings:
    load_dotenv()
    e = os.getenv
    embed_model = e("EMBED_MODEL", "").strip()
    return Settings(
        ollama_host=e("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"),
        chat_model=e("CHAT_MODEL", "qwen2.5:7b"),
        embed_model=embed_model,
        db_path=e("DB_PATH", "rag.db"),
        docs_dir=e("DOCS_DIR", "demo_docs"),
        top_k=int(e("TOP_K", "5")),
        coverage_min=float(e("COVERAGE_MIN", "0.34")),
        min_similarity=float(e("MIN_SIMILARITY") or default_min_similarity(embed_model)),
        allowed_hosts=tuple(h.strip().lower() for h in e("ALLOWED_HOSTS", "127.0.0.1,localhost,::1").split(",") if h.strip()),
    )
