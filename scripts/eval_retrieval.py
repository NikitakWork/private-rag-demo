"""Retrieval + abstention check on the bundled corpus. No chat model is called.

Answerable questions: the expected passage must be in the top 3 and the gate must not abstain.
Unanswerable questions: the gate must abstain.

  python scripts/eval_retrieval.py                   # keyword mode (BM25)
  python scripts/eval_retrieval.py --hybrid          # also hybrid mode; needs Ollama and EMBED_MODEL (e.g. nomic-embed-text)
  python scripts/eval_retrieval.py --json out.json   # machine-readable result
Settings come from the environment / .env (EMBED_MODEL, OLLAMA_HOST, COVERAGE_MIN, MIN_SIMILARITY); flags override.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import load_settings  # noqa: E402
from rag.retrieval import retrieve  # noqa: E402
from rag.service import Service  # noqa: E402

QUESTIONS = ROOT / "eval" / "retrieval_questions.json"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def judge(q: dict, r) -> tuple[bool, int | None]:
    """Returns (passed, rank of the expected passage or None)."""
    if not q["answerable"]:
        return r.abstain, None
    rank = next((h.n for h in r.hits if h.doc_name == q["doc"] and q["section_contains"].lower() in h.section.lower()), None)
    return (not r.abstain) and rank is not None and rank <= 3, rank


def run(svc: Service, questions: list[dict], mode: str) -> list[dict]:
    embedder = svc.embedder if mode == "hybrid" else None
    rows = []
    for q in questions:
        r = retrieve(svc.store, embedder, q["question"], svc.settings.top_k,
                     coverage_min=svc.settings.coverage_min, min_similarity=svc.settings.min_similarity)
        ok, rank = judge(q, r)
        rows.append({"question": q["question"], "answerable": q["answerable"], "pass": ok, "abstained": r.abstain,
                     "rank": rank, "coverage": round(r.coverage, 3),
                     "similarity": None if r.similarity is None else round(r.similarity, 3), "mode": r.mode})
    return rows


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    return {"answerable_in_top3": sum(r["pass"] for r in ans), "answerable_total": len(ans),
            "abstained_correctly": sum(r["pass"] for r in una), "unanswerable_total": len(una)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hybrid", action="store_true", help="also run hybrid mode (BM25 + embeddings)")
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--coverage-min", type=float)
    ap.add_argument("--min-similarity", type=float)
    ap.add_argument("--json", type=Path, help="write the result to this file")
    args = ap.parse_args()

    st = load_settings()
    st = replace(st, docs_dir=str(ROOT / "demo_docs"),
                 coverage_min=args.coverage_min if args.coverage_min is not None else st.coverage_min,
                 min_similarity=args.min_similarity if args.min_similarity is not None else st.min_similarity)
    modes = ["bm25"] + (["hybrid"] if args.hybrid else [])
    if args.hybrid and not st.embed_model:
        sys.exit("--hybrid needs EMBED_MODEL (for example EMBED_MODEL=nomic-embed-text) and a running Ollama")
    questions = load_questions(args.questions)
    result: dict = {"coverage_min": st.coverage_min, "min_similarity": st.min_similarity,
                    "embed_model": st.embed_model or None, "modes": {}}
    failed = False
    for mode in modes:
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(replace(st, db_path=str(Path(tmp) / "eval.db"), embed_model=st.embed_model if mode == "hybrid" else ""))
            try:
                res = svc.ingest_folder(st.docs_dir)
                if mode == "hybrid" and not all(r["embedded"] for r in res if not r["duplicate"]):
                    sys.exit("hybrid: some documents were not embedded (is Ollama running and the embedding model pulled?)")
                rows = run(svc, questions, mode)
            finally:
                svc.store.close()
        s = summarize(rows)
        result["modes"][mode] = {"summary": s, "rows": rows}
        print(f"\n== {mode}  (COVERAGE_MIN={st.coverage_min}, MIN_SIMILARITY={st.min_similarity}) ==")
        for r in rows:
            sim = "-" if r["similarity"] is None else f"{r['similarity']:.3f}"
            kind = "answerable  " if r["answerable"] else "unanswerable"
            print(f"{'PASS' if r['pass'] else 'FAIL'}  {kind}  rank={r['rank'] or '-'}  abstain={str(r['abstained']):5}  "
                  f"coverage={r['coverage']:.2f}  sim={sim:>6}  {r['question']}")
        print(f"answerable with the expected passage in top 3: {s['answerable_in_top3']}/{s['answerable_total']}; "
              f"abstained on unanswerable: {s['abstained_correctly']}/{s['unanswerable_total']}")
        failed |= s["answerable_in_top3"] != s["answerable_total"] or s["abstained_correctly"] != s["unanswerable_total"]
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
