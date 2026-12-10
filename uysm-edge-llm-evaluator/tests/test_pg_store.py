"""pg_store tests. They need a throwaway pgvector database with OdineAPA's documents/chunks tables
(OdineAPA: `uv run alembic upgrade head`)."""

from __future__ import annotations

import os
import uuid

import pytest

DSN = os.getenv("PG_TEST_DSN", "")
if not DSN:
    pytest.skip("PG_TEST_DSN is not set", allow_module_level=True)

import psycopg  # noqa: E402

from rag import pg_store  # noqa: E402


@pytest.fixture(autouse=True)
def test_database(monkeypatch):
    monkeypatch.setattr(pg_store, "PG_DSN", DSN)


@pytest.fixture
def col() -> str:
    return f"t_{uuid.uuid4().hex}"


def _row(collection, text, vec=None, parent_id=None, row_id=None, **metadata):
    return {
        "collection": collection,
        "id": row_id or str(uuid.uuid4()),
        "text": text,
        "parent_id": parent_id,
        "embedding": vec,
        "metadata": metadata,
    }


def _save(collection, source, rows) -> str:
    document_id = str(uuid.uuid4())
    pg_store.save_document(
        document_id=document_id,
        collection=collection,
        source=source,
        s3_key=f"{document_id}/{source}",
        embed_model="test",
        rows=rows,
    )
    return document_id


def save(col, source, text, vec) -> str:
    return _save(col, source, [_row(col, text, vec, source=source)])


def save_smart(col, source) -> str:
    parent_id = str(uuid.uuid4())
    return _save(
        col,
        source,
        [
            _row(f"{col}_parents", "parent", row_id=parent_id, source=source, block_idx=0),
            _row(f"{col}_children", "child", [1, 0], parent_id=parent_id, source=source),
        ],
    )


def test_search_returns_payload_and_score(col):
    save(col, "a.pdf", text="x", vec=[1, 0])
    [hit] = pg_store.search(col, [1, 0], 5, 0.5)
    assert hit["score"] == pytest.approx(1.0)
    assert hit["payload"] == {"source": "a.pdf", "text": "x", "parent_id": None}


def test_reupload_hides_previous_version(col):
    save(col, "a.pdf", text="eski", vec=[1, 0])
    save(col, "a.pdf", text="yeni", vec=[1, 0])
    assert [h["payload"]["text"] for h in pg_store.search(col, [1, 0], 5, 0.5)] == ["yeni"]


def test_dimension_mismatch_is_rejected_and_old_data_stays(col):
    save(col, "a.pdf", text="eski", vec=[1, 0])
    with pytest.raises(pg_store.DimensionMismatch):
        save(col, "a.pdf", text="yeni", vec=[1, 0, 0])
    assert [payload["text"] for _id, payload in pg_store.get_records(col)] == ["eski"]


def test_search_applies_threshold(col):
    save(col, "a.pdf", text="x", vec=[0, 1])
    assert pg_store.search(col, [1, 0], 5, 0.5) == []


def test_zero_vectors_never_match(col):
    # pgvector gives NaN for a zero vector, and PostgreSQL ranks NaN above every number.
    save(col, "zero.pdf", text="bozuk", vec=[0, 0])
    save(col, "a.pdf", text="iyi", vec=[1, 0])
    assert [h["payload"]["text"] for h in pg_store.search(col, [1, 0], 5, 0.5)] == ["iyi"]
    assert pg_store.search(col, [0, 0], 5, 0.5) == []


def test_get_records_filters_by_id_and_source(col):
    save(col, "a.pdf", text="a", vec=[1, 0])
    save(col, "b.pdf", text="b", vec=[1, 0])
    [(a_id, _payload)] = pg_store.get_records(col, source="a.pdf")
    assert [p["text"] for _id, p in pg_store.get_records(col, ids=[a_id])] == ["a"]


def test_hidden_collection_disappears(col):
    doc = save(col, "a.pdf", text="x", vec=[1, 0])
    assert col in pg_store.list_collections()
    assert pg_store.get_document(doc)["source"] == "a.pdf"
    assert pg_store.hide_collection(col) == 1
    assert col not in pg_store.list_collections()
    assert pg_store.get_document(doc) is None
    assert doc not in {d["id"] for d in pg_store.list_documents()}


def test_hiding_smart_children_hides_parents_too(col):
    save_smart(col, "a.pdf")
    assert pg_store.hide_collection(f"{col}_children") == 1
    assert not {f"{col}_parents", f"{col}_children"} & set(pg_store.list_collections())


def test_smart_integrity_and_parent_lookup(col):
    save_smart(col, "a.pdf")
    assert pg_store.inspect_parent_child_integrity(col)["ok"]
    [hit] = pg_store.search(f"{col}_children", [1, 0], 5, 0.5)
    parent_ids, info = pg_store._select_unique_parent_hits([(hit["payload"], hit["score"])], k=1)
    [doc] = pg_store._retrieve_parent_docs(f"{col}_parents", parent_ids, info)
    assert (doc["text"], doc["child_text"], doc["source"]) == ("parent", "child", "a.pdf")


def test_get_document_rejects_non_uuid():
    assert pg_store.get_document("not-a-uuid") is None


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM chunks",
        "TRUNCATE chunks",
        "DROP TABLE chunks",
        "UPDATE chunks SET text = ''",
        "UPDATE documents SET s3_key = ''",
    ],
)
def test_app_role_cannot_delete(sql):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with psycopg.connect(DSN) as conn:
            conn.execute(sql)


def test_all_documents_includes_hidden_with_mode_and_chunk_count(col):
    classic = save(col, "a.pdf", "x", [1, 0])
    smart = save_smart(f"{col}s", "b.pdf")
    assert pg_store.set_hidden(classic, True) == ""
    mine = {d["id"]: d for d in pg_store.list_all_documents() if d["id"] in (classic, smart)}
    assert (mine[classic]["mode"], mine[classic]["chunks"], mine[classic]["hidden"]) == ("classic", 1, True)
    assert (mine[smart]["mode"], mine[smart]["chunks"], mine[smart]["hidden"]) == ("smart", 1, False)
    assert mine[classic]["s3_key"] == f"{classic}/a.pdf"


def test_restore_brings_a_hidden_document_back_into_search(col):
    document_id = save(col, "a.pdf", "x", [1, 0])
    pg_store.set_hidden(document_id, True)
    assert pg_store.search(col, [1, 0], 5, 0.5) == []
    assert pg_store.set_hidden(document_id, False) == ""
    assert len(pg_store.search(col, [1, 0], 5, 0.5)) == 1


def test_restore_is_refused_while_a_newer_upload_of_the_same_file_is_visible(col):
    old = save(col, "a.pdf", "old", [1, 0])
    save(col, "a.pdf", "new", [1, 0])
    assert "görünür" in pg_store.set_hidden(old, False)
    assert [h["payload"]["text"] for h in pg_store.search(col, [1, 0], 5, 0.5)] == ["new"]


def test_set_hidden_reports_an_unknown_document():
    assert pg_store.set_hidden(str(uuid.uuid4()), True) != ""
    assert pg_store.set_hidden("not-a-uuid", True) != ""


def test_visible_stamp_changes_when_visibility_changes(col):
    before = pg_store.visible_stamp()
    document_id = save(col, "a.pdf", "x", [1, 0])
    added = pg_store.visible_stamp()
    pg_store.set_hidden(document_id, True)
    assert before != added != pg_store.visible_stamp()
