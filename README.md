# private-rag-demo

Ask questions about your own documents and get answers that **cite the exact passage**. Runs entirely on your machine with a local LLM ([Ollama](https://ollama.com)): no cloud API, no API keys, and your files never leave the computer. **Demo project**, small on purpose.

![Demo: three questions, the last one is not covered by the documents](docs/demo.gif)

![Answer to a question with the cited passage highlighted next to it](docs/screenshot.png)

## What it does

- **Answers with citations.** Every statement in the answer links to a numbered source card (file, section, PDF page, highlighted matching terms).
- **Abstains instead of guessing.** If the documents do not contain the answer, the app says so. In keyword mode the model is not even called when the retrieved passages share too few terms with the question.
- **Checks the model's citations.** Citations to non-existent sources and answers without any citation are flagged in the UI.
- **Bring your own files.** Drag `.md`, `.txt` or text-layer `.pdf` files into the page; identical files are deduplicated by hash. A fictional company handbook is bundled so it works on first run.
- **Web UI and CLI.** One page, no external fonts or scripts, so it also works without internet once the model is pulled. The answer sits next to the passages it cites; clicking a `[n]` marker highlights that passage, and a refusal is shown as a stamp.

## How it works

```
question → BM25 (SQLite FTS5, porter stemming) ──┐
                                                 ├─ RRF fusion → top-k passages → abstention gate → Ollama → answer with [n] citations
question → embeddings (optional, Ollama) ────────┘
```

- Chunking: Markdown is split by headings, then packed into chunks of up to ~900 characters; PDFs are split per page, so citations carry page numbers.
- Search: SQLite FTS5 with BM25 (section titles weigh double). Optional hybrid mode adds embeddings from an Ollama embedding model and fuses both rankings with Reciprocal Rank Fusion.
- Generation: the prompt contains only the numbered passages and instructs the model to cite them or reply with a fixed refusal.
- Storage: one SQLite file (`rag.db`). Vectors, if enabled, are stored as float32 blobs and compared with NumPy.

## Run it

Needs Python 3.10+ and Ollama.

```bash
ollama pull qwen2.5:7b            # about 4.7 GB; runs on a 16 GB laptop
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # optional, defaults work
python -m rag serve               # open http://127.0.0.1:8000
```

If port 8000 is busy, use `python -m rag serve --port 8010`. The first start indexes `demo_docs/`. Try: “How many days of annual leave do I get?”, “Can I work from another country?”, and the one that is not in the documents: “What is the stock option vesting schedule?”.

Terminal only:
```bash
python -m rag ask "Who has to approve a 700 EUR expense?"
python -m rag ingest ~/Documents/my-folder
```

Optional hybrid search: `ollama pull nomic-embed-text`, set `EMBED_MODEL=nomic-embed-text` in `.env`, delete `rag.db` and restart.

Any other Ollama chat model works via `CHAT_MODEL` (for example `qwen2.5:3b` for weaker machines).

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q
```

24 tests, no Ollama needed (the Ollama HTTP API is replaced by a test double). They cover chunking, PDF page numbers, deduplication, the API, streaming events, citation checks, error handling and the hybrid code path with a toy embedder.

Retrieval check on the bundled corpus (keyword mode): 14 hand-written questions. For all 10 answerable ones the correct passage is in the top 3, and all 4 unanswerable ones trigger abstention. That is a small sanity check on a tiny corpus, **not a benchmark**.

## Checked with a real model

Run by hand on a MacBook Pro (M1 Pro, 16 GB), Ollama 0.40.21, `qwen2.5:7b`, keyword mode, 2026-12-17. Answers were compared with the text of the bundled documents.

| Question | Result |
|---|---|
| How many days of annual leave do I get? | 25 days, cited `[1]` → the "Annual leave" card. Correct. |
| Can I work from another country, and for how long? | Up to 20 working days per year, written approval, 14 days in advance, cited `[1]` → "Working from another country". Correct. |
| Who has to approve a 700 EUR expense? | Head of department, cited `[1]` → "Approval limits". Correct. |
| How fast must I report a phishing incident? | Within 1 hour, cited `[1]` → `security-policy.pdf`, page 2. Correct, but the answer drops the document's qualifier "phishing that was clicked". |
| What is the stock option vesting schedule? (not in the docs) | Refused by the abstention gate; the model was not called. |

In the browser, clicking a `[n]` button opens and highlights source card *n*. Extra probes (a 5,000 EUR expense, part-time leave, a laptop question) also matched the documents.

**Prompt change.** The first version of the prompt made the model refuse a two-part question completely. Rule 2 in `rag/llm.py` now separates "nothing in the sources" (exact refusal) from "only part covered" (answer that part, say what is missing), and includes one short worked example. Effect on the 7B model, same documents:
- "How many days of annual leave do I get, and what is the stock option vesting schedule?": before, refused (3 of 3 runs); after, answers 25 days with `[1]` and says the vesting schedule is not covered (3 of 3 runs).
- "Maximum days abroad … and who is the Legal team contact?": answers 20 days with `[1]` and says no contact is given.
- Still refused entirely (3 of 3 runs): "How much is the annual leave carried over, and what is the stock option leave policy?", although the carry-over rule is in the retrieved passage. Part-time leave, the stock option question and an unrelated question are refused, as they should be.
- The five questions above still give the same correct, cited answers.

**Hybrid mode and upload, checked on the same machine.** With `nomic-embed-text` the status line shows "hybrid (BM25 + embeddings)" and 37 vectors. A `.txt` file uploaded through `/api/docs` was indexed and embedded; "Can I bring my dog to the office?" was answered from it with `[1]` → the uploaded file. In hybrid mode "What is the stock option vesting schedule?" is refused by the model itself, because there is no term-overlap gate in that mode.

**Not checked:** other models, response times, drag-and-drop of files in the page (the upload endpoint was called directly).

## Limitations (it is a demo)

- Answer quality depends on the local model. A 7B model can still miss part of a multi-part question or drop a qualifier from a passage; that is why the sources are always shown next to the answer.
- The abstention gate is a simple term-overlap rule in keyword mode. In hybrid mode there is no threshold; abstention then relies on the model following the instruction.
- No OCR: scanned PDFs are rejected. No tables or images from PDFs.
- English corpus in the bundled demo. Other languages are not tested.
- No users, no access control, no authentication: the server is meant for `127.0.0.1`.
- Re-indexing after changing the embedding model is manual (delete `rag.db`).

## Layout

```
rag/chunking.py   file → chunks (Markdown sections, PDF pages)
rag/store.py      SQLite: documents, chunks, FTS5, vectors
rag/retrieval.py  BM25 + optional embeddings, RRF, abstention gate
rag/llm.py        Ollama client, prompt, citation checks
rag/service.py    ingestion and question answering
rag/app.py        FastAPI: /api/ask (SSE), /api/docs, /api/status
rag/static/       the web UI (one HTML file)
demo_docs/        fictional company handbook (5 Markdown + 1 PDF)
```

## License

MIT
