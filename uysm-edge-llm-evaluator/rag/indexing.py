from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import List, Sequence

from . import pg_store, s3_store
from .chunking import _extract_pdf_chunks
from .config import (
    DEFAULT_COLLECTION_NAME,
    EMBED_BATCH_SIZE,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
)
from .embeddings import get_embeddings
from .bm25 import invalidate_bm25_cache


def index_pdfs(
    pdf_paths: Sequence[str],
    collection_name: str = DEFAULT_COLLECTION_NAME or "",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embed_model: str = OLLAMA_EMBED_MODEL,
    ollama_base_url: str | None = None,
    progress_callback=None,
    s3_keys: dict | None = None,
) -> dict:
    """
    PDF'leri embed edip pgvector'e indeksler, dosyaları MinIO'da saklar.

    progress_callback(phase, current, total, elapsed_sec):
        phase: "pdf_extract" | "ollama_embed" | "db_write"
        current, total: ilerleme sayaçları
        elapsed_sec: o adımın süresi
    """
    timings: dict = {
        "total_chunks": 0,
        "pdf_extract_sec": 0.0,
        "ollama_embed_sec": 0.0,
        "db_write_sec": 0.0,
        "total_sec": 0.0,
    }
    total_t0 = time.time()
    pdf_paths = list(dict.fromkeys(pdf_paths))

    t0 = time.time()
    all_chunks: List[dict] = []
    for i, path in enumerate(pdf_paths):
        all_chunks.extend(
            _extract_pdf_chunks(
                path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
        elapsed = time.time() - t0
        if progress_callback:
            progress_callback("pdf_extract", i + 1, len(pdf_paths), elapsed)

    timings["pdf_extract_sec"] = round(time.time() - t0, 2)

    if not all_chunks:
        timings["total_sec"] = round(time.time() - total_t0, 2)
        return timings

    texts = [c["text"] for c in all_chunks]
    total_texts = len(texts)
    timings["total_chunks"] = total_texts

    t0 = time.time()
    all_embeddings: List[List[float]] = []
    for start in range(0, total_texts, EMBED_BATCH_SIZE):
        batch_texts = texts[start: start + EMBED_BATCH_SIZE]
        batch_embeddings = get_embeddings(
            batch_texts,
            model=embed_model,
            base_url=ollama_base_url or OLLAMA_BASE_URL,
        )
        all_embeddings.extend(batch_embeddings)
        elapsed = time.time() - t0
        done = min(start + EMBED_BATCH_SIZE, total_texts)
        if progress_callback:
            progress_callback("ollama_embed", done, total_texts, elapsed)

    timings["ollama_embed_sec"] = round(time.time() - t0, 2)

    rows_by_path: dict = {}
    for chunk, embedding in zip(all_chunks, all_embeddings):
        path = chunk["metadata"]["source"]
        rows_by_path.setdefault(path, []).append(
            {
                "collection": collection_name,
                "id": chunk["id"],
                "text": chunk["text"],
                "parent_id": None,
                "embedding": embedding,
                "metadata": {**chunk["metadata"], "source": Path(path).name},
            }
        )

    t0 = time.time()
    done = 0
    for path, rows in rows_by_path.items():
        name = Path(path).name
        document_id = str(uuid.uuid4())
        s3_key = (s3_keys or {}).get(path)  # set when the file is already in MinIO
        if s3_key is None:
            s3_key = f"{document_id}/{name}"
            s3_store.put_pdf(s3_key, path)  # file first: a failure leaves no half document
        pg_store.save_document(
            document_id=document_id,
            collection=collection_name,
            source=name,
            s3_key=s3_key,
            embed_model=embed_model,
            rows=rows,
        )
        invalidate_bm25_cache(collection_name)
        done += len(rows)
        if progress_callback:
            progress_callback("db_write", done, total_texts, time.time() - t0)

    timings["db_write_sec"] = round(time.time() - t0, 2)
    timings["total_sec"] = round(time.time() - total_t0, 2)

    return timings
