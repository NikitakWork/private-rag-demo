import pytest

from rag.chunking import IngestError, chunk_file
from rag.llm import analyze_answer
from rag.retrieval import retrieve

from .conftest import fake_ollama

# (question, expected source file, expected substring of the section). Hand-written for the bundled demo corpus.
ANSWERABLE = [
    ("How many days of annual leave do I get?", "leave-and-holidays.md", "Annual leave"),
    ("Can I work from another country?", "remote-work-policy.md", "another country"),
    ("Who approves a 500 EUR expense?", "expense-policy.md", "Approval limits"),
    ("What do I do if my laptop is stolen?", "it-equipment.md", "stolen"),
    ("How long do I have to report a phishing incident?", "security-policy.pdf", "Incident"),
    ("How much parental leave do non birth parents get?", "leave-and-holidays.md", "Parental"),
    ("What is the nightly hotel limit in London?", "expense-policy.md", "hotels"),
    ("When are salaries paid?", "onboarding-faq.md", "paid"),
    ("What is the home office allowance?", "remote-work-policy.md", "Home office"),
    ("How long must I keep a password?", "security-policy.pdf", ""),
]
UNANSWERABLE = ["What is the stock option vesting schedule?", "What is the capital of France?",
                "Do we have a dog-friendly office?", "Which cloud provider hosts our servers?"]


def test_corpus_indexed(svc):
    st = svc.store.stats()
    assert st["documents"] == 6 and st["chunks"] > 20


def test_reingest_is_deduplicated(svc):
    before = svc.store.stats()
    res = svc.ingest_folder(svc.settings.docs_dir)
    assert all(r["duplicate"] for r in res) and svc.store.stats() == before


@pytest.mark.parametrize("q,doc,section", ANSWERABLE)
def test_answerable_questions_hit_the_right_source_in_top3(svc, q, doc, section):
    r = retrieve(svc.store, None, q, top_k=5)
    assert not r.abstain, q
    assert any(h.doc_name == doc and section.lower() in h.section.lower() for h in r.hits[:3]), (q, [(h.doc_name, h.section) for h in r.hits[:3]])


@pytest.mark.parametrize("q", UNANSWERABLE)
def test_unanswerable_questions_abstain(svc, q):
    assert retrieve(svc.store, None, q).abstain


def test_pdf_chunks_carry_page_numbers(svc):
    r = retrieve(svc.store, None, "report security incident within 1 hour")
    pdf_hits = [h for h in r.hits if h.doc_name.endswith(".pdf")]
    assert pdf_hits and all(h.page in (1, 2) for h in pdf_hits)


def test_ask_streams_sources_tokens_done(svc):
    events = list(svc.ask("How many days of annual leave do I get?"))
    names = [e for e, _ in events]
    assert names[0] == "sources" and names[-1] == "done" and "token" in names
    done = events[-1][1]
    assert done["cited"] == [1] and not done["abstained"] and not done["uncited"]
    # the prompt given to the model contains numbered sources and the question
    prompt = svc.llm.seen_prompts[0]
    assert prompt.startswith("Sources:") and "[1] (" in prompt and "Question: How many days" in prompt


def test_ask_abstains_without_calling_the_model(svc):
    events = list(svc.ask("What is the stock option vesting schedule?"))
    assert events[-1][1]["abstained"] and svc.llm.seen_prompts == []


def test_ollama_down_gives_clear_error(svc):
    svc.llm = fake_ollama(up=False)
    events = list(svc.ask("How many days of annual leave do I get?"))
    assert events[-1][0] == "error" and "ollama" in events[-1][1]["message"].lower()


def test_analyze_answer_flags_bad_citations():
    assert analyze_answer("Yes [1][3].", 2) == {"cited": [1], "invalid_citations": [3], "refused": False, "uncited": False}
    assert analyze_answer("Sure, 25 days.", 2)["uncited"]
    assert analyze_answer("I can't find this in the provided documents.", 2)["refused"]


def test_bad_uploads_are_rejected():
    with pytest.raises(IngestError):
        chunk_file("x.exe", b"abc")
    with pytest.raises(IngestError):
        chunk_file("x.pdf", b"not a pdf")
    with pytest.raises(IngestError):
        chunk_file("x.txt", b"\xff\xfe\x00")


def test_hybrid_mode_code_path(tmp_path):
    """Embedding path with a toy bag-of-words embedder (no Ollama). Checks wiring, not embedding quality."""
    import hashlib
    import re

    import numpy as np

    from rag.config import Settings
    from rag.service import Service

    def toy_embed(texts):
        out = []
        for t in texts:
            v = np.zeros(64)
            for w in re.findall(r"\w+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
            out.append(v.tolist())
        return out

    llm = fake_ollama()
    llm.embed = toy_embed
    from .conftest import DOCS
    s = Service(Settings(db_path=str(tmp_path / "h.db"), embed_model="toy"), llm=llm)
    res = s.ingest_folder(DOCS)
    assert all(r["embedded"] for r in res) and s.store.stats()["vectors"] == s.store.stats()["chunks"]
    r = retrieve(s.store, s.embedder, "How many days of annual leave do I get?")
    assert r.mode == "hybrid" and r.hits[0].doc_name == "leave-and-holidays.md"
