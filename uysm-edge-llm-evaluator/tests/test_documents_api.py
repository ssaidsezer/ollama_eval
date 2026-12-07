from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag import bm25, pg_store, s3_store
from web_backend import main
from web_backend.compat import ensure_tmp_dir

DOC = "00000000-0000-0000-0000-000000000001"


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


@pytest.fixture
def fake_store(monkeypatch):
    document = {"id": DOC, "source": "şartname ğ.pdf", "s3_key": f"{DOC}/x.pdf"}
    monkeypatch.setattr(pg_store, "get_document", lambda i: document if i == DOC else None)
    monkeypatch.setattr(pg_store, "hide_collection", lambda name: 1)
    monkeypatch.setattr(pg_store, "list_collections", lambda: ["docs"])
    monkeypatch.setattr(pg_store, "list_documents", lambda: [{"id": DOC, "source": "a.pdf"}])
    monkeypatch.setattr(s3_store, "open_pdf", lambda key: iter([b"%PDF"]))


def test_collections_and_documents_are_listed(client, fake_store):
    assert client.get("/api/collections").json() == {"collections": ["docs"], "error": ""}
    assert client.get("/api/documents").json() == {"documents": [{"id": DOC, "source": "a.pdf"}], "error": ""}


def test_hide_clears_bm25_cache(client, fake_store):
    bm25._BM25_CACHE["docs"] = object()
    assert client.post("/api/collections/docs/hide").json()["success"]
    assert not bm25._BM25_CACHE


def test_there_is_no_collection_delete_route(client, fake_store):
    assert client.delete("/api/collections/docs").status_code in (404, 405)
    assert client.delete("/api/qdrant/collections/docs").status_code in (404, 405)


def test_file_with_turkish_name(client, fake_store):
    response = client.get(f"/api/documents/{DOC}/file")
    assert response.status_code == 200 and response.content == b"%PDF"
    assert response.headers["content-type"] == "application/pdf"
    assert "filename*=UTF-8''%C5%9Fartname%20%C4%9F.pdf" in response.headers["content-disposition"]


def test_unknown_document_is_404(client, fake_store):
    assert client.get("/api/documents/not-a-uuid/file").status_code == 404


def test_connection_status_reports_database_and_storage(client, monkeypatch):
    def down():
        raise RuntimeError("down")

    monkeypatch.setattr(pg_store, "ping", lambda: None)
    monkeypatch.setattr(s3_store, "ping", down)
    monkeypatch.setattr(main, "get_ollama_base_url", lambda: "")
    monkeypatch.setattr(main, "get_monitor_stats", lambda: (None, "yok"))

    body = client.get("/api/connection-status").json()

    assert (body["db_ok"], body["s3_ok"]) == (True, False)


def _upload(client, *names):
    return client.post(
        "/api/jobs/index",
        data={"embed_model": "m"},
        files=[("files", (name, b"%PDF " + name.encode(), "application/pdf")) for name in names],
    )


@pytest.fixture
def uploaded(monkeypatch):
    """Run index jobs inline and record (path, content) of what they received."""
    seen: list = []
    monkeypatch.setattr(main.job_store, "run_async", lambda jid, fn: fn(lambda *args: None))
    monkeypatch.setattr(
        main,
        "_run_index_job",
        lambda paths, **kwargs: seen.extend((Path(p), Path(p).read_bytes()) for p in paths) or {},
    )
    return seen


def test_upload_strips_directories_from_filename(client, uploaded):
    assert _upload(client, "../../evil.pdf").status_code == 200
    [(path, _content)] = uploaded
    assert path.name == "evil.pdf"
    assert path.parent.parent == ensure_tmp_dir()


def test_each_upload_gets_its_own_temp_folder_that_is_removed(client, uploaded):
    _upload(client, "a.pdf")
    _upload(client, "a.pdf")
    first, second = (path for path, _content in uploaded)
    assert first != second
    assert not first.parent.exists() and not second.parent.exists()


def test_two_files_with_one_name_are_rejected(client, uploaded):
    response = _upload(client, "x/rapor.pdf", "y/rapor.pdf")
    assert response.status_code == 400
    assert "rapor.pdf" in response.json()["detail"]
    assert uploaded == []
