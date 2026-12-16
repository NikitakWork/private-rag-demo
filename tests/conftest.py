import json
import os
import sys

import httpx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag.config import Settings  # noqa: E402
from rag.llm import Ollama  # noqa: E402
from rag.service import Service  # noqa: E402

DOCS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "demo_docs")


def fake_ollama(answer: str = "Employees get 25 days of paid annual leave [1].", up: bool = True):
    """Stands in for the Ollama HTTP API. Test double only: it never runs a real model."""
    seen_prompts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if not up:
            raise httpx.ConnectError("down")
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        if req.url.path == "/api/chat":
            body = json.loads(req.content)
            seen_prompts.append(body["messages"][-1]["content"])
            lines = [json.dumps({"message": {"content": w + " "}, "done": False}) for w in answer.split()]
            lines.append(json.dumps({"message": {"content": ""}, "done": True}))
            return httpx.Response(200, content="\n".join(lines).encode())
        return httpx.Response(404)

    llm = Ollama("http://x", "qwen2.5:7b", client=httpx.Client(transport=httpx.MockTransport(handler)))
    llm.seen_prompts = seen_prompts
    return llm


@pytest.fixture
def svc(tmp_path):
    s = Service(Settings(db_path=str(tmp_path / "t.db"), docs_dir=DOCS), llm=fake_ollama())
    s.ingest_folder(DOCS)
    yield s
    s.store.close()
