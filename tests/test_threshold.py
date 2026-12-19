"""Abstention gate in hybrid mode (similarity threshold), index/model mismatch, and the eval script. Toy embedder only."""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import Settings
from rag.retrieval import retrieve
from rag.service import Service

from .conftest import DOCS, fake_ollama

ROOT = Path(__file__).resolve().parent.parent


def toy(texts):
    """Three orthogonal directions: 'cats', 'off-topic', and everything else."""
    out = []
    for t in texts:
        t = t.lower()
        if "tiger" in t or "striped" in t:
            out.append([1.0, 0.0, 0.0])
        elif "capital of france" in t or "stock option" in t:
            out.append([0.0, 0.0, 1.0])
        else:
            out.append([0.0, 1.0, 0.0])
    return out


@pytest.fixture
def hybrid(tmp_path):
    llm = fake_ollama()
    llm.embed = toy
    s = Service(Settings(db_path=str(tmp_path / "h.db"), embed_model="toy"), llm=llm)
    s.ingest_folder(DOCS)
    s.ingest_bytes("zoo.md", b"# Zoo\n\n## Felines\n\nThe tiger sleeps in the cave.")
    yield s
    s.store.close()


def test_hybrid_without_threshold_never_abstains_when_there_are_hits(hybrid):
    r = retrieve(hybrid.store, hybrid.embedder, "What is the capital of France?", min_similarity=0.0)
    assert r.mode == "hybrid" and r.hits and not r.abstain          # documents the old behaviour


def test_hybrid_threshold_abstains_on_unrelated_question(hybrid):
    r = retrieve(hybrid.store, hybrid.embedder, "What is the capital of France?", min_similarity=0.5)
    assert r.abstain and r.similarity is not None and r.similarity < 0.5 and r.coverage < 0.34


def test_hybrid_threshold_lets_a_paraphrase_through_on_similarity_alone(hybrid):
    r = retrieve(hybrid.store, hybrid.embedder, "where does the big striped cat rest?", min_similarity=0.5)
    assert r.coverage == 0.0 and r.similarity == pytest.approx(1.0) and not r.abstain
    assert r.hits[0].doc_name == "zoo.md"


def test_hybrid_threshold_lets_a_lexical_match_through_without_similarity(hybrid):
    r = retrieve(hybrid.store, hybrid.embedder, "How many days of annual leave do I get?", min_similarity=0.99)
    assert r.coverage >= 0.34 and not r.abstain                      # toy similarity is 0 here; the words vouch for it


def test_threshold_is_applied_by_the_service_and_the_model_is_not_called(hybrid):
    hybrid.settings = replace(hybrid.settings, min_similarity=0.5)
    events = list(hybrid.ask("What is the capital of France?"))
    done = events[-1][1]
    assert done["abstained"] and done["similarity"] is not None and hybrid.llm.seen_prompts == []


def test_embedding_model_change_gives_a_clear_error_not_a_crash(hybrid):
    hybrid.llm.embed = lambda texts: [[0.1] * 5 for _ in texts]      # index holds 3-dim vectors
    events = list(hybrid.ask("How many days of annual leave do I get?"))
    assert events[-1][0] == "error" and "delete the database" in events[-1][1]["message"]


def test_eval_script_reports_10_of_10_and_4_of_4_in_keyword_mode(svc):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import eval_retrieval as ev
    finally:
        sys.path.pop(0)
    rows = ev.run(svc, ev.load_questions(), "bm25")
    assert ev.summarize(rows) == {"answerable_in_top3": 10, "answerable_total": 10,
                                  "abstained_correctly": 4, "unanswerable_total": 4}


def test_default_threshold_only_for_the_calibrated_embedding_model(monkeypatch):
    from rag.config import load_settings
    monkeypatch.setattr("rag.config.load_dotenv", lambda: None)
    monkeypatch.delenv("MIN_SIMILARITY", raising=False)
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    assert load_settings().min_similarity == 0.60
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text:latest")
    assert load_settings().min_similarity == 0.60
    monkeypatch.setenv("EMBED_MODEL", "mxbai-embed-large")
    assert load_settings().min_similarity == 0.0
    monkeypatch.setenv("MIN_SIMILARITY", "0.45")
    assert load_settings().min_similarity == 0.45
    monkeypatch.setenv("EMBED_MODEL", "")
    monkeypatch.setenv("MIN_SIMILARITY", "")
    assert load_settings().min_similarity == 0.0
