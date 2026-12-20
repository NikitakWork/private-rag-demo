import sys

import pytest

from rag import cli


def run(monkeypatch, tmp_path, *argv):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "cli.db"))
    monkeypatch.setattr("rag.config.load_dotenv", lambda: None)
    monkeypatch.setattr(sys, "argv", ["rag", *argv])
    cli.main()


def test_ingest_reports_chunks_then_duplicate(monkeypatch, tmp_path, capsys):
    f = tmp_path / "pets.md"
    f.write_text("# Pets\n\n## Dogs\n\nDogs are allowed on Fridays.\n")
    run(monkeypatch, tmp_path, "ingest", str(f))
    run(monkeypatch, tmp_path, "ingest", str(f))
    out = capsys.readouterr().out
    assert "pets.md: 1 chunks" in out and "pets.md: already indexed" in out


@pytest.mark.parametrize("name", ["missing.md", "bad.exe"])
def test_ingest_of_a_missing_or_unsupported_file_exits_with_a_message_not_a_traceback(monkeypatch, tmp_path, name):
    target = tmp_path / name
    if name == "bad.exe":
        target.write_bytes(b"MZ")
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, tmp_path, "ingest", str(target))
    assert str(target) in str(e.value)
