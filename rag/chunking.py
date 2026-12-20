"""Turns files into small, citable chunks. Each chunk remembers its section (and page for PDFs)."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

MAX_CHARS = 900
MAX_PDF_PAGES = 300
MAX_NAME = 120


@dataclass(frozen=True)
class Chunk:
    text: str
    section: str
    page: int | None = None


class IngestError(Exception):
    pass


def safe_name(raw: str) -> str:
    """Display name for an uploaded file. The name is never used as a path; this only keeps the library tidy:
    drops directory parts (both / and \\), control characters and over-long names."""
    name = re.split(r"[\\/]", raw or "")[-1]
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if len(name) > MAX_NAME:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: MAX_NAME - len(ext) - 1] + dot + ext) if dot and len(ext) < 10 else name[:MAX_NAME]
    return name


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _pack(pieces: list[str], limit: int = MAX_CHARS) -> list[str]:
    """Greedily join pieces into blocks of at most `limit` characters; oversized pieces are split by sentence."""
    flat: list[str] = []
    for p in pieces:
        flat.extend(_sentences(p) if len(p) > limit else [p])
    out, cur = [], ""
    for p in flat:
        if cur and len(cur) + len(p) + 1 > limit:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def chunk_markdown(text: str) -> list[Chunk]:
    title, section = "", ""
    paragraphs: dict[str, list[str]] = {}
    order: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        block = block.strip()
        if not block:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", block)
        if m:
            level, heading = len(m[1]), m[2].strip()
            if level == 1:
                title = section = heading
            else:
                section = heading
            rest = block[m.end():].strip()
            if not rest:
                continue
            block = rest
        key = section or title or "Document"
        if key not in paragraphs:
            paragraphs[key] = []
            order.append(key)
        paragraphs[key].append(block)
    chunks: list[Chunk] = []
    for key in order:
        label = key if key == title or not title else f"{title} › {key}"
        chunks += [Chunk(t, label) for t in _pack(paragraphs[key])]
    return chunks


def chunk_pdf(data: bytes) -> list[Chunk]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PDF_PAGES:
            raise IngestError(f"PDF has {len(reader.pages)} pages; the limit is {MAX_PDF_PAGES}")
        pages = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    except (PyPdfError, ValueError, OSError) as e:
        raise IngestError(f"cannot read PDF: {e}") from e
    chunks: list[Chunk] = []
    for no, raw in pages:
        text = re.sub(r"\s+", " ", raw).strip()
        if not text:
            continue
        first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), f"Page {no}")
        chunks += [Chunk(t, first_line[:80], no) for t in _pack([text])]
    if not chunks:
        raise IngestError("no extractable text in this PDF (scanned PDFs need OCR, which this demo does not include)")
    return chunks


def chunk_file(name: str, data: bytes) -> tuple[str, list[Chunk]]:
    stem, dot, ext = name.rpartition(".")
    ext = ext.lower() if dot and stem else ""
    if ext == "pdf":
        return "pdf", chunk_pdf(data)
    if ext in {"md", "markdown", "txt"}:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise IngestError("file is not valid UTF-8 text") from e
        if "\x00" in text:
            raise IngestError("file contains NUL bytes; it does not look like a text file")
        chunks = chunk_markdown(text)
        if not chunks:
            raise IngestError("file is empty")
        return ext, chunks
    raise IngestError(f"unsupported file type “.{ext}”. Use .md, .txt or .pdf")
