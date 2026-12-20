from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .chunking import IngestError
from .config import Settings, load_settings
from .service import MAX_UPLOAD, Service

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("rag")


class AskBody(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


def create_app(settings: Settings | None = None, service: Service | None = None) -> FastAPI:
    settings = settings or load_settings()
    svc = service or Service(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if Path(settings.docs_dir).is_dir():
            res = svc.ingest_folder(settings.docs_dir)
            log.info("indexed %d new documents from %s", sum(not r["duplicate"] for r in res), settings.docs_dir)
        yield

    app = FastAPI(title="private-rag-demo", lifespan=lifespan)
    app.state.service = svc
    allowed = {h.lower() for h in settings.allowed_hosts}

    def hostname(value: str) -> str:
        return (urlsplit("//" + value).hostname or "").lower()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # The server has no authentication and is meant for localhost. Two cheap checks keep other web pages
        # in the user's browser from using it: the Host header must be a known name (blocks DNS rebinding), and a
        # browser-supplied Origin on a state-changing request must match the Host (blocks cross-site uploads).
        if hostname(request.headers.get("host", "")) not in allowed:
            return JSONResponse({"detail": "unknown Host header; add it to ALLOWED_HOSTS"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower():
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError:
                length = 0
            if length > MAX_UPLOAD + 1024 * 1024:  # multipart overhead allowance
                return JSONResponse({"detail": "request body is too large"}, status_code=413)
        return await call_next(request)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status():
        return {"ollama": svc.llm.status(), "chat_model": settings.chat_model,
                "embed_model": settings.embed_model or None,
                "search": "hybrid (BM25 + embeddings)" if settings.embed_model else "BM25 keyword", **svc.store.stats()}

    @app.get("/api/docs")
    def docs():
        return svc.store.documents()

    @app.post("/api/docs")
    def upload(file: UploadFile = File(...)):
        data = file.file.read(MAX_UPLOAD + 1)
        try:
            return svc.ingest_bytes(file.filename or "upload", data)
        except IngestError as e:
            raise HTTPException(400, str(e)) from e

    @app.delete("/api/docs/{doc_id}")
    def delete(doc_id: int):
        if not svc.store.delete_document(doc_id):
            raise HTTPException(404, "document not found")
        return {"ok": True}

    @app.post("/api/ask")
    def ask(body: AskBody):
        def stream():
            try:
                for event, payload in svc.ask(body.question.strip()):
                    yield f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            except Exception:  # keep the stream well-formed so the page can show a message
                log.exception("ask failed")
                yield f"event: error\ndata: {json.dumps({'message': 'Internal error while answering. See the server log.'})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app
