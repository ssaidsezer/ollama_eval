from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from file_page import app as page
from rag import pg_store, s3_store

POST = {"X-Uysm": "1"}
PDF_KEY = "11111111-1111-1111-1111-111111111111/şartname ğ.pdf"


@pytest.fixture
def client() -> TestClient:
    return TestClient(page.app, base_url="http://localhost")


@pytest.fixture
def stores(monkeypatch):
    uploads: dict = {}
    objects = [
        {"key": PDF_KEY, "size": 10, "modified": "2026-12-07T00:00:00+00:00"},
        {"key": "x/not.docx", "size": 20, "modified": "2026-12-06T00:00:00+00:00"},
    ]
    base = {"collection": "c", "chunks": 3, "created_at": "2026-12-07T00:00:00+00:00", "embed_model": "m"}
    documents = [
        {**base, "id": "d1", "source": "şartname ğ.pdf", "s3_key": PDF_KEY, "mode": "classic", "hidden": False},
        {**base, "id": "d2", "source": "eski.pdf", "s3_key": "gone/eski.pdf", "mode": "smart", "hidden": True},
    ]
    monkeypatch.setattr(s3_store, "list_objects", lambda: objects)
    monkeypatch.setattr(pg_store, "list_all_documents", lambda: documents)
    monkeypatch.setattr(
        s3_store, "put_stream", lambda key, stream, content_type: uploads.__setitem__(key, stream.read())
    )
    monkeypatch.setattr(s3_store, "download_to", lambda key, path: Path(path).write_bytes(b"%PDF"))
    return uploads


def _wait(client, job_id) -> dict:
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_state_marks_support_index_and_missing_files(client, stores):
    state = client.get("/api/state").json()

    assert state["error"] == ""
    assert [(f["name"], f["supported"], f["modes"]) for f in state["files"]] == [
        ("şartname ğ.pdf", True, ["classic"]),
        ("not.docx", False, []),
    ]
    assert [(d["name"], d["hidden"], d["missing_file"]) for d in state["documents"]] == [
        ("şartname ğ.pdf", False, False),
        ("eski.pdf", True, True),
    ]


def test_state_reports_an_unreachable_server_instead_of_failing(client, monkeypatch):
    def down():
        raise RuntimeError("MinIO kapalı")

    monkeypatch.setattr(s3_store, "list_objects", down)
    state = client.get("/api/state").json()
    assert state["files"] == [] and "MinIO kapalı" in state["error"]


def test_upload_stores_each_file_under_a_new_key_without_directories(client, stores):
    files = [("files", ("../../a.pdf", b"one")), ("files", ("a.pdf", b"two"))]

    assert client.post("/api/files", files=files, headers=POST).json() == {"uploaded": 2}

    assert sorted(stores.values()) == [b"one", b"two"]
    assert len(stores) == 2
    assert all(key.count("/") == 1 and key.endswith("/a.pdf") for key in stores)


@pytest.mark.parametrize("path", ["/api/files", "/api/index", "/api/documents/d1/hide"])
def test_posts_without_the_page_header_are_refused(client, stores, path):
    assert client.post(path).status_code == 403
    assert not stores


def test_other_host_names_are_refused(stores):
    assert TestClient(page.app, base_url="http://evil.example").get("/api/state").status_code == 400


def test_download_is_always_an_attachment(client, monkeypatch):
    monkeypatch.setattr(s3_store, "open_pdf", lambda key: iter([b"<script>"]))
    response = client.get("/api/download", params={"key": "u/ş.html"})
    assert response.content == b"<script>"
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["content-disposition"] == "attachment; filename*=UTF-8''%C5%9F.html"


def test_download_of_a_missing_object_is_404(client, monkeypatch):
    def missing(key):
        raise RuntimeError("NoSuchKey")

    monkeypatch.setattr(s3_store, "open_pdf", missing)
    assert client.get("/api/download", params={"key": "nope"}).status_code == 404


def test_only_pdf_files_can_be_indexed(client, stores):
    response = client.post("/api/index", json={"key": "x/not.docx", "mode": "classic"}, headers=POST)
    assert response.status_code == 400


@pytest.mark.parametrize(
    ("mode", "function", "result", "collection_argument", "collection"),
    [
        ("classic", "index_pdfs", {"total_chunks": 2}, "collection_name", "docs_emb_latest_1000c_200ov"),
        ("smart", "index_pdfs_smart", {"total_children": 2}, "base_collection", "docs_emb_latest_1024p_256c_32ov"),
    ],
)
def test_index_runs_the_pipeline_on_the_stored_object(
    client, stores, monkeypatch, mode, function, result, collection_argument, collection
):
    calls = {}

    def fake(paths, **kwargs):
        calls.update(kwargs, paths=paths, content=Path(paths[0]).read_bytes())
        return result

    monkeypatch.setattr(page, function, fake)
    monkeypatch.setattr(page, "OLLAMA_EMBED_MODEL", "emb:latest")
    monkeypatch.setattr(page, "DEFAULT_COLLECTION_NAME", "docs")
    monkeypatch.setattr(page, "SMART_PARENT_BLOCK_SIZE", 1024)
    monkeypatch.setattr(page, "SMART_CHILD_SIZE", 256)
    monkeypatch.setattr(page, "SMART_CHILD_OVERLAP", 32)

    started = client.post("/api/index", json={"key": PDF_KEY, "mode": mode}, headers=POST).json()

    assert _wait(client, started["job_id"])["status"] == "completed"
    [path] = calls["paths"]
    assert Path(path).name == "şartname ğ.pdf"
    assert calls["content"] == b"%PDF"
    assert calls["s3_keys"] == {path: PDF_KEY}
    assert calls[collection_argument] == collection
    assert not Path(path).exists()


def test_index_of_a_pdf_without_text_fails_with_a_clear_message(client, stores, monkeypatch):
    monkeypatch.setattr(page, "index_pdfs", lambda paths, **kwargs: {"total_chunks": 0})
    monkeypatch.setattr(page, "OLLAMA_EMBED_MODEL", "emb")
    started = client.post("/api/index", json={"key": PDF_KEY, "mode": "classic"}, headers=POST).json()
    job = _wait(client, started["job_id"])
    assert job["status"] == "failed" and "okunabilir metin yok" in job["error"]


def test_hide_and_restore(client, monkeypatch):
    calls = []
    monkeypatch.setattr(pg_store, "set_hidden", lambda i, hidden: calls.append((i, hidden)) or "")
    assert client.post("/api/documents/d1/hide", headers=POST).status_code == 200
    assert client.post("/api/documents/d1/restore", headers=POST).status_code == 200
    assert calls == [("d1", True), ("d1", False)]

    monkeypatch.setattr(pg_store, "set_hidden", lambda i, hidden: "olmaz")
    response = client.post("/api/documents/d1/restore", headers=POST)
    assert response.status_code == 409 and response.json()["detail"] == "olmaz"


def test_page_is_served_and_has_no_delete_button(client):
    html = client.get("/").text
    assert "Yükle" in html and "İndeksle" in html
    assert ">Sil<" not in html and "DELETE" not in html
