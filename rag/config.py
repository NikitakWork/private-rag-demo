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


def load_settings() -> Settings:
    load_dotenv()
    e = os.getenv
    return Settings(
        ollama_host=e("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"),
        chat_model=e("CHAT_MODEL", "qwen2.5:7b"),
        embed_model=e("EMBED_MODEL", "").strip(),
        db_path=e("DB_PATH", "rag.db"),
        docs_dir=e("DOCS_DIR", "demo_docs"),
        top_k=int(e("TOP_K", "5")),
    )
