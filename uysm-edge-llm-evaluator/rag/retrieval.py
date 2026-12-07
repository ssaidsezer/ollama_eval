from __future__ import annotations

from typing import List

from . import pg_store
from .chunking import _normalize_text_for_dedup
from .config import DEFAULT_COLLECTION_NAME, OLLAMA_EMBED_MODEL
from .embeddings import get_embeddings
from .pg_store import _retrieve_parent_docs, _select_unique_parent_hits


def _with_payload_metadata(base: dict, payload: dict, fields: tuple[str, ...]) -> dict:
    for field in fields:
        value = payload.get(field)
        if value is not None:
            base[field] = value
    return base


def retrieve_context(
    question: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    k: int = 5,
    score_threshold: float = 0.55,
    embedding_timeout: int = 300,
) -> str:
    """
    Soruyu Ollama ile embed edip veritabanından en yakın k chunk'ı döndürür.
    """
    question_embedding = get_embeddings([question], timeout=embedding_timeout)[0]

    results = pg_store.search(collection_name, question_embedding, k, score_threshold)

    docs: List[str] = []
    seen: set[str] = set()
    for hit in results:
        payload = hit["payload"]
        text = payload.get("text", "")
        if isinstance(text, str) and text.strip():
            key = _normalize_text_for_dedup(text)
            if key and key not in seen:
                seen.add(key)
                docs.append(text)

    if not docs:
        return ""

    return "\n\n".join(docs)


def retrieve_chunks(
    question: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    k: int = 5,
    score_threshold: float = 0.55,
    embed_model: str | None = None,
    embedding_timeout: int = 300,
) -> List[dict]:
    """
    Soruyu Ollama ile embed edip veritabanından en yakın k chunk'ı döndürür.
    Her eleman {"text": str, "score": float, ...metadata} dict'idir.
    """
    question_embedding = get_embeddings(
        [question], model=embed_model or OLLAMA_EMBED_MODEL, timeout=embedding_timeout
    )[0]

    results = pg_store.search(collection_name, question_embedding, k, score_threshold)

    docs: List[dict] = []
    seen: set[str] = set()
    for hit in results:
        payload, score = hit["payload"], hit["score"]
        text = payload.get("text", "")
        if isinstance(text, str) and text.strip():
            key = _normalize_text_for_dedup(text)
            if key and key not in seen:
                seen.add(key)
                docs.append(
                    _with_payload_metadata(
                        {"text": text, "score": score},
                        payload,
                        ("source", "page", "chunk"),
                    )
                )

    return docs


def retrieve_chunks_smart(
    question: str,
    base_collection: str = DEFAULT_COLLECTION_NAME,
    k: int = 5,
    score_threshold: float = 0.55,
    embed_model: str | None = None,
    embedding_timeout: int = 300,
) -> List[dict]:
    """
    Smart retrieval: children koleksiyonunda vektör araması yapar,
    her eşleşen child chunk için parent_id ile tam parent bloğu veritabanından çeker.
    """
    if k <= 0:
        return []

    children_col = f"{base_collection}_children"
    parents_col = f"{base_collection}_parents"

    question_embedding = get_embeddings(
        [question], model=embed_model or OLLAMA_EMBED_MODEL, timeout=embedding_timeout
    )[0]

    batch_size = max(k * 4, 16)
    offset = 0
    candidates: list[tuple[dict, float]] = []
    parent_ids_ordered: List[str] = []
    child_info: dict = {}

    while len(parent_ids_ordered) < k:
        results = pg_store.search(children_col, question_embedding, batch_size, score_threshold, offset=offset)
        if not results:
            break

        candidates.extend((hit["payload"], hit["score"]) for hit in results)
        parent_ids_ordered, child_info = _select_unique_parent_hits(candidates, k)
        if len(parent_ids_ordered) >= k or len(results) < batch_size:
            break
        offset += len(results)

    if not parent_ids_ordered:
        return []

    return _retrieve_parent_docs(parents_col, parent_ids_ordered, child_info)
