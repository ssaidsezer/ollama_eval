"""File page API: MinIO upload/download, indexing a stored PDF, hiding and restoring index entries.

Nothing here deletes anything. There is no login: serve it on 127.0.0.1 only and use an SSH tunnel.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any, List, Literal
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from rag import pg_store, s3_store
from rag.config import (
    DEFAULT_COLLECTION_NAME,
    OLLAMA_EMBED_MODEL,
    SMART_CHILD_OVERLAP,
    SMART_CHILD_SIZE,
    SMART_PARENT_BLOCK_SIZE,
)
from rag.indexing import index_pdfs
from rag.smart_indexing import index_pdfs_smart
from web_backend.compat import collection_name_full, smart_collection_name_full
from web_backend.jobs import job_store

CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200  # the main app's defaults, so both write to the same collection

app = FastAPI(title="Dosya sayfası")


@app.middleware("http")
async def require_page_header(request: Request, call_next):
    # A foreign web page cannot add this header without a CORS preflight, which we never allow.
    if request.method not in ("GET", "HEAD") and request.headers.get("x-uysm") != "1":
        return JSONResponse({"detail": "İstek reddedildi."}, status_code=403)
    return await call_next(request)


# Stops a foreign domain that resolves to 127.0.0.1 from reading the page.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def _file_name(key: str) -> str:
    name = Path(key).name
    if name in ("", ".", ".."):
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
    return name


@app.get("/")
def home() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/state")
def state() -> dict:
    try:
        objects = s3_store.list_objects()
        documents = pg_store.list_all_documents()
    except Exception as exc:
        return {"files": [], "documents": [], "error": f"Sunucuya ulaşılamadı: {exc}"}

    keys = {item["key"] for item in objects}
    files = [
        {
            **item,
            "name": Path(item["key"]).name,
            "supported": item["key"].lower().endswith(".pdf"),
            "modes": sorted({d["mode"] for d in documents if d["s3_key"] == item["key"] and not d["hidden"]}),
        }
        for item in sorted(objects, key=lambda item: item["modified"], reverse=True)
    ]
    entries = [{**d, "name": d["source"], "missing_file": d["s3_key"] not in keys} for d in documents]
    return {"files": files, "documents": entries, "error": ""}


@app.post("/api/files")
def upload(files: List[UploadFile] = File(...)) -> dict:
    named = [(up, _file_name(up.filename or "")) for up in files]  # check every name before storing any
    for up, name in named:
        s3_store.put_stream(f"{uuid.uuid4()}/{name}", up.file, up.content_type or "application/octet-stream")
    return {"uploaded": len(named)}


@app.get("/api/download")
def download(key: str) -> StreamingResponse:
    name = _file_name(key)
    try:
        stream = s3_store.open_pdf(key)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Dosya okunamadı: {exc}") from exc
    # Always a download, never rendered: the bucket may hold HTML or scripts.
    return StreamingResponse(
        stream,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"},
    )


class IndexRequest(BaseModel):
    key: str
    mode: Literal["classic", "smart"]


def _index(key: str, mode: str, progress: Any) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / _file_name(key))
        s3_store.download_to(key, path)
        if mode == "smart":
            result = index_pdfs_smart(
                [path],
                base_collection=smart_collection_name_full(
                    DEFAULT_COLLECTION_NAME,
                    OLLAMA_EMBED_MODEL,
                    SMART_PARENT_BLOCK_SIZE,
                    SMART_CHILD_SIZE,
                    SMART_CHILD_OVERLAP,
                ),
                embed_model=OLLAMA_EMBED_MODEL,
                progress_callback=progress,
                s3_keys={path: key},
            )
        else:
            result = index_pdfs(
                [path],
                collection_name=collection_name_full(
                    DEFAULT_COLLECTION_NAME, OLLAMA_EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
                ),
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                embed_model=OLLAMA_EMBED_MODEL,
                progress_callback=progress,
                s3_keys={path: key},
            )
    if not result.get("total_chunks") and not result.get("total_children"):
        raise RuntimeError("PDF'te okunabilir metin yok (taranmış görüntü olabilir). İndekslenmedi.")
    return result


@app.post("/api/index")
def start_index(request: IndexRequest) -> dict:
    if not _file_name(request.key).lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Yalnızca PDF indekslenebilir.")
    if not OLLAMA_EMBED_MODEL:
        raise HTTPException(status_code=500, detail="OLLAMA_EMBED_MODEL tanımlı değil.")
    job_id = job_store.create()
    job_store.run_async(job_id, lambda progress: _index(request.key, request.mode, progress))
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    found = job_store.get(job_id)
    if found is None:
        raise HTTPException(status_code=404, detail="İş bulunamadı.")
    return found


def _set_hidden(document_id: str, hidden: bool) -> dict:
    problem = pg_store.set_hidden(document_id, hidden)
    if problem:
        raise HTTPException(status_code=409, detail=problem)
    return {"ok": True}


@app.post("/api/documents/{document_id}/hide")
def hide(document_id: str) -> dict:
    return _set_hidden(document_id, True)


@app.post("/api/documents/{document_id}/restore")
def restore(document_id: str) -> dict:
    return _set_hidden(document_id, False)
