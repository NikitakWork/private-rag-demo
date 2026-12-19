import json

from fastapi.testclient import TestClient

from rag.app import create_app


def events(resp_text: str):
    out = []
    for block in resp_text.strip().split("\n\n"):
        ev = block.split("\n")[0].removeprefix("event: ")
        out.append((ev, json.loads(block.split("\n")[1].removeprefix("data: "))))
    return out


def test_api_flow(svc):
    with TestClient(create_app(svc.settings, svc), base_url="http://localhost") as c:
        assert c.get("/").status_code == 200
        st = c.get("/api/status").json()
        assert st["ollama"]["chat_model_ready"] and st["documents"] == 6 and st["search"].startswith("BM25")
        r = c.post("/api/ask", json={"question": "How many days of annual leave do I get?"})
        ev = events(r.text)
        assert ev[0][0] == "sources" and ev[-1][0] == "done"
        assert ev[0][1]["sources"][0]["doc"] == "leave-and-holidays.md"

        up = c.post("/api/docs", files={"file": ("pets.md", b"# Pets\n\n## Dogs\n\nDogs are allowed on Fridays.", "text/markdown")})
        assert up.status_code == 200 and up.json()["chunks"] == 1
        ev = events(c.post("/api/ask", json={"question": "Are dogs allowed?"}).text)
        assert ev[0][1]["sources"][0]["doc"] == "pets.md"
        doc_id = up.json()["id"]
        assert c.delete(f"/api/docs/{doc_id}").status_code == 200
        ev = events(c.post("/api/ask", json={"question": "Are dogs allowed?"}).text)
        assert all(s["doc"] != "pets.md" for s in ev[0][1]["sources"])

        assert c.post("/api/docs", files={"file": ("a.exe", b"x")}).status_code == 400
        assert c.post("/api/ask", json={"question": "x"}).status_code == 422
