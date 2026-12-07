"""Chunk and document storage in PostgreSQL + pgvector. Nothing here deletes rows."""

from __future__ import annotations

import uuid
from typing import List, Optional, Sequence

import psycopg
from psycopg.types.json import Jsonb

from .chunking import _normalize_text_for_dedup
from .config import PG_DSN


class DimensionMismatch(ValueError):
    pass


# Every read goes through this join so hidden documents never show up.
_VISIBLE = "FROM chunks c JOIN documents d ON d.id = c.document_id AND d.hidden_at IS NULL"


def _connect() -> psycopg.Connection:
    # One connection per call: `with` commits on success and rolls back on error.
    if not PG_DSN:
        raise RuntimeError("PG_DSN tanımlı değil.")
    return psycopg.connect(PG_DSN, connect_timeout=5)


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def _payload(text: str, parent_id, metadata: dict) -> dict:
    return {**metadata, "text": text, "parent_id": str(parent_id) if parent_id else None}


def save_document(
    *,
    document_id: str,
    collection: str,
    source: str,
    s3_key: str,
    embed_model: str,
    rows: List[dict],
) -> None:
    """Insert one document and its chunks, hiding the previous upload of the same file."""
    with _connect() as conn:
        # Serialize uploads to one collection so the checks below cannot race.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (collection,))

        sizes = {row["collection"]: len(row["embedding"]) for row in rows if row["embedding"] is not None}
        for name, size in sizes.items():
            found = conn.execute(
                f"SELECT vector_dims(c.embedding) {_VISIBLE} "
                "WHERE c.collection = %s AND c.embedding IS NOT NULL LIMIT 1",
                (name,),
            ).fetchone()
            if found and found[0] != size:
                raise DimensionMismatch(
                    f"'{name}' koleksiyonu {found[0]} boyutlu, yeni embedding {size} boyutlu."
                )

        conn.execute(
            "UPDATE documents SET hidden_at = now() "
            "WHERE collection = %s AND source = %s AND hidden_at IS NULL",
            (collection, source),
        )
        conn.execute(
            "INSERT INTO documents (id, collection, source, s3_key, embed_model) VALUES (%s, %s, %s, %s, %s)",
            (document_id, collection, source, s3_key, embed_model),
        )
        conn.cursor().executemany(
            "INSERT INTO chunks (document_id, collection, id, parent_id, text, embedding, metadata) "
            "VALUES (%s, %s, %s, %s, %s, %s::vector, %s)",
            [
                (
                    document_id,
                    row["collection"],
                    row["id"],
                    row["parent_id"],
                    row["text"].replace("\x00", ""),
                    None if row["embedding"] is None else _vector_literal(row["embedding"]),
                    Jsonb(row["metadata"]),
                )
                for row in rows
            ],
        )


def search(
    collection: str,
    vector: Sequence[float],
    limit: int,
    score_threshold: float,
    offset: int = 0,
) -> List[dict]:
    """Exact cosine search; score is 1 - cosine distance."""
    if not any(vector):
        return []
    query = _vector_literal(vector)
    # CASE keeps rows of another dimension away from <=>, which would raise on them,
    # and zero vectors out, whose NaN score would pass any threshold.
    sql = f"""
        SELECT id, text, parent_id, metadata, score FROM (
            SELECT c.id, c.text, c.parent_id, c.metadata,
                   CASE WHEN vector_dims(c.embedding) = %s AND vector_norm(c.embedding) > 0 THEN 1 - (c.embedding <=> %s::vector) END AS score
            {_VISIBLE}
            WHERE c.collection = %s AND c.embedding IS NOT NULL
        ) ranked
        WHERE score >= %s
        ORDER BY score DESC, id
        LIMIT %s OFFSET %s
    """
    with _connect() as conn:
        found = conn.execute(sql, (len(vector), query, collection, score_threshold, limit, offset)).fetchall()
    return [
        {"id": str(row_id), "score": float(score), "payload": _payload(text, parent_id, metadata)}
        for row_id, text, parent_id, metadata, score in found
    ]


def get_records(
    collection: str,
    ids: Optional[Sequence[str]] = None,
    source: Optional[str] = None,
) -> List[tuple[str, dict]]:
    sql = f"SELECT c.id, c.text, c.parent_id, c.metadata {_VISIBLE} WHERE c.collection = %s"
    params: list = [collection]
    if ids is not None:
        sql += " AND c.id = ANY(%s::uuid[])"
        params.append(list(ids))
    if source is not None:
        sql += " AND d.source = %s"
        params.append(source)
    sql += " ORDER BY d.created_at, c.id"
    with _connect() as conn:
        found = conn.execute(sql, params).fetchall()
    return [(str(row_id), _payload(text, parent_id, metadata)) for row_id, text, parent_id, metadata in found]


def list_collections() -> List[str]:
    with _connect() as conn:
        found = conn.execute(f"SELECT DISTINCT c.collection {_VISIBLE} ORDER BY 1").fetchall()
    return [name for (name,) in found]


def hide_collection(name: str) -> int:
    """Hide every document that has rows in this collection. Returns the number hidden."""
    with _connect() as conn:
        return conn.execute(
            "UPDATE documents SET hidden_at = now() WHERE hidden_at IS NULL "
            "AND id IN (SELECT document_id FROM chunks WHERE collection = %s)",
            (name,),
        ).rowcount


def _document(row) -> dict:
    document_id, collection, source, embed_model, created_at, s3_key = row
    return {
        "id": str(document_id),
        "collection": collection,
        "source": source,
        "embed_model": embed_model,
        "created_at": created_at.isoformat(),
        "s3_key": s3_key,
    }


_DOCUMENT_SQL = (
    "SELECT id, collection, source, embed_model, created_at, s3_key FROM documents WHERE hidden_at IS NULL"
)


def list_documents() -> List[dict]:
    with _connect() as conn:
        found = conn.execute(f"{_DOCUMENT_SQL} ORDER BY created_at DESC").fetchall()
    return [{k: v for k, v in _document(row).items() if k != "s3_key"} for row in found]


def get_document(document_id: str) -> Optional[dict]:
    try:
        uuid.UUID(document_id)
    except ValueError:
        return None
    with _connect() as conn:
        row = conn.execute(f"{_DOCUMENT_SQL} AND id = %s", (document_id,)).fetchone()
    return _document(row) if row else None


def list_all_documents() -> List[dict]:
    """Every document, hidden ones too, for the file page."""
    sql = """
        SELECT d.id, d.collection, d.source, d.embed_model, d.created_at, d.s3_key,
               d.hidden_at IS NOT NULL, bool_or(c.collection <> d.collection), count(c.embedding)
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id ORDER BY d.created_at DESC
    """
    with _connect() as conn:
        found = conn.execute(sql).fetchall()
    return [
        {**_document(row[:6]), "hidden": row[6], "mode": "smart" if row[7] else "classic", "chunks": row[8]}
        for row in found
    ]


def set_hidden(document_id: str, hidden: bool) -> str:
    """Hide or restore one document. Returns "" or why nothing changed."""
    missing = "Belge bulunamadı."
    try:
        uuid.UUID(document_id)
    except ValueError:
        return missing
    with _connect() as conn:
        row = conn.execute("SELECT collection, source FROM documents WHERE id = %s", (document_id,)).fetchone()
        if not row:
            return missing
        if hidden:
            conn.execute(
                "UPDATE documents SET hidden_at = now() WHERE id = %s AND hidden_at IS NULL", (document_id,)
            )
            return ""
        # Same lock as save_document, so a restore cannot race an upload of the same file.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (row[0],))
        if conn.execute(
            "SELECT 1 FROM documents WHERE collection = %s AND source = %s AND hidden_at IS NULL AND id <> %s",
            (row[0], row[1], document_id),
        ).fetchone():
            return "Bu koleksiyonda aynı adda görünür bir belge var; önce onu gizle."
        conn.execute("UPDATE documents SET hidden_at = NULL WHERE id = %s", (document_id,))
    return ""


def visible_stamp() -> str:
    """Changes whenever the set of visible documents does, whichever process changed it."""
    with _connect() as conn:
        return conn.execute(
            "SELECT md5(coalesce(string_agg(id::text, ',' ORDER BY id), '')) FROM documents WHERE hidden_at IS NULL"
        ).fetchone()[0]


def ping() -> None:
    with _connect() as conn:
        conn.execute("SELECT 1 FROM documents LIMIT 1")


def _select_unique_parent_hits(candidates, k: int) -> tuple[List[str], dict]:
    """Select the highest-ranked child hit for up to ``k`` unique parents."""
    if k <= 0:
        return [], {}

    parent_ids: List[str] = []
    child_info: dict = {}
    for payload, score in candidates:
        parent_id = str(payload.get("parent_id") or "")
        if not parent_id or parent_id in child_info:
            continue

        info = {
            "child_text": payload.get("text", ""),
            "score": float(score),
        }
        for field in (
            "source",
            "block_idx",
            "child_idx",
            "bm25_score",
            "bm25_zero_match",
        ):
            value = payload.get(field)
            if value is not None:
                info[field] = value

        parent_ids.append(parent_id)
        child_info[parent_id] = info
        if len(parent_ids) == k:
            break

    return parent_ids, child_info


def _retrieve_parent_docs(
    parent_collection: str,
    parent_ids_ordered: List[str],
    child_info: dict,
) -> List[dict]:
    parent_payload_map = dict(get_records(parent_collection, ids=parent_ids_ordered))

    docs: List[dict] = []
    seen_text: set = set()

    for parent_id in parent_ids_ordered:
        parent_payload = parent_payload_map.get(parent_id, {})
        parent_text = parent_payload.get("text", "")
        info = child_info[parent_id]
        if parent_text.strip():
            key = _normalize_text_for_dedup(parent_text)
            if key not in seen_text:
                seen_text.add(key)
                doc = {
                    "text": parent_text,
                    "child_text": info["child_text"],
                    "score": info["score"],
                    "parent_id": parent_id,
                }
                for field in ("source", "block_idx"):
                    value = parent_payload.get(field)
                    if value is not None:
                        doc[field] = value
                for field in ("child_idx", "bm25_score", "bm25_zero_match"):
                    value = info.get(field)
                    if value is not None:
                        doc[field] = value
                docs.append(doc)

    return docs


def parent_child_report(parent_records, child_records) -> dict:
    """Report broken references between (id, payload) lists of parents and children."""
    parent_ids = {point_id for point_id, _payload in parent_records if point_id}
    referenced_parent_ids = {
        str(payload.get("parent_id") or "")
        for _point_id, payload in child_records
        if payload.get("parent_id")
    }
    orphan_child_ids = sorted(
        point_id
        for point_id, payload in child_records
        if str(payload.get("parent_id") or "") not in parent_ids
    )
    parent_ids_without_children = sorted(parent_ids - referenced_parent_ids)
    parent_sources = {payload.get("source") for _pid, payload in parent_records}
    child_sources = {payload.get("source") for _pid, payload in child_records}
    source_sets_equal = parent_sources == child_sources

    return {
        "parents": len(parent_records),
        "children": len(child_records),
        "orphan_child_ids": orphan_child_ids,
        "parent_ids_without_children": parent_ids_without_children,
        "source_sets_equal": source_sets_equal,
        "ok": not orphan_child_ids and not parent_ids_without_children and source_sets_equal,
    }


def inspect_parent_child_integrity(base_collection: str, source: Optional[str] = None) -> dict:
    return parent_child_report(
        get_records(f"{base_collection}_parents", source=source),
        get_records(f"{base_collection}_children", source=source),
    )
