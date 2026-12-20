from __future__ import annotations

import argparse
import logging
import sys

from .chunking import IngestError
from .config import load_settings
from .service import Service


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request is noise in a terminal
    ap = argparse.ArgumentParser(prog="python -m rag", description="Private RAG demo (local Ollama)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    i = sub.add_parser("ingest", help="index files or folders")
    i.add_argument("paths", nargs="+")
    a = sub.add_parser("ask", help="ask one question from the terminal")
    a.add_argument("question")
    args = ap.parse_args()

    settings = load_settings()
    if args.cmd == "serve":
        import uvicorn

        from .app import create_app

        uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")
        return

    svc = Service(settings)
    if args.cmd == "ingest":
        from pathlib import Path

        for p in map(Path, args.paths):
            if p.is_dir():
                res = svc.ingest_folder(str(p))
            else:
                try:
                    res = [svc.ingest_bytes(p.name, p.read_bytes())]
                except (IngestError, OSError) as e:
                    sys.exit(f"{p}: {e}")
            for r in res:
                print(f"{r['name']}: {'already indexed' if r['duplicate'] else str(r['chunks']) + ' chunks'}")
        return

    if __import__("pathlib").Path(settings.docs_dir).is_dir():
        svc.ingest_folder(settings.docs_dir)
    sources: list[dict] = []
    for event, p in svc.ask(args.question):
        if event == "sources":
            sources = p["sources"]
        elif event == "token":
            print(p["text"], end="", flush=True)
        elif event == "error":
            sys.exit(f"\nerror: {p['message']}")
        elif event == "done":
            print()
            used = p["cited"] or [s["n"] for s in sources]
            for s in sources:
                if s["n"] in used:
                    page = f", p.{s['page']}" if s["page"] else ""
                    print(f"  [{s['n']}] {s['doc']} › {s['section']}{page}")
