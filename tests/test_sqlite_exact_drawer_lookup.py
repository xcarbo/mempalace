"""Logical drawer lookups must not scan unrelated memories.

Port of upstream 9e3c41e0 (fix(sqlite): index logical drawer lookups on large
palaces) onto the fork's backend. ``mempalace_get_drawer`` resolves a chunked
drawer with ``{"$or": [{"parent_drawer_id": id}, {"parent_entry_id": id}]}``.
The fork already had ``parent_drawer_id`` as an indexed generated column;
``parent_entry_id`` had none, so the OR walked every row of the collection.
It is now an untyped generated column with its own index, built by the
writable open like ``access``, so a read-only open of a palace no writer has
upgraded keeps the JSON path instead of naming a missing column.
"""

import pytest

from mempalace import mcp_server
from mempalace.backends import PalaceRef
from mempalace.backends import sqlite_exact as storage

# The stored columns only: the generated ones differ by design across the migration.
_BASE_ROWS = (
    "SELECT rowid, collection_id, id, document, metadata_json, embedding, dim, "
    "created_at, updated_at FROM documents ORDER BY rowid"
)
PARENT_INDEXES = {"idx_documents_parent_drawer_id", "idx_documents_parent_entry_id"}


def _ref(path):
    return PalaceRef(id=str(path), local_path=str(path))


@pytest.fixture
def backend_and_collection(tmp_path, monkeypatch):
    backend = storage.SQLiteExactBackend()
    col = backend.get_collection(
        palace=_ref(tmp_path), collection_name="mempalace_drawers", create=True
    )
    col.add(
        ids=[f"unrelated-{i}" for i in range(400)],
        documents=["Unrelated verbatim memory " * 40] * 400,
        metadatas=[{"wing": "elsewhere", "room": "archive"}] * 400,
        embeddings=[[1.0, 0.0]] * 400,
    )
    monkeypatch.setattr(mcp_server, "_is_chroma_backend", lambda: False)
    monkeypatch.setattr(mcp_server, "_get_collection", lambda *a, **k: col)
    yield backend, col
    backend.close()


@pytest.fixture
def drawer_collection(backend_and_collection):
    return backend_and_collection[1]


def _count_decodes(monkeypatch):
    decoded = []
    original = storage._json_loads

    def counted(text):
        decoded.append(1)
        return original(text)

    monkeypatch.setattr(storage, "_json_loads", counted)
    return decoded


def test_missing_drawer_does_not_decode_unrelated_records(drawer_collection, monkeypatch):
    decoded = _count_decodes(monkeypatch)
    result = mcp_server.tool_get_drawer("missing-drawer")
    assert result == {"error": "Drawer not found: missing-drawer"}
    assert len(decoded) == 0, f"Missing drawer decoded {len(decoded)} unrelated memories"


@pytest.mark.parametrize("parent_key", ["parent_drawer_id", "parent_entry_id", "both"])
def test_logical_drawer_reads_only_its_chunks(drawer_collection, monkeypatch, parent_key):
    col = drawer_collection
    parent = "logical\x00\\memory"
    keys = ["parent_drawer_id", "parent_entry_id"] if parent_key == "both" else [parent_key]
    col.add(
        ids=["chunk-b", "chunk-a"],
        documents=["second\x00part", "first-part"],
        metadatas=[{**dict.fromkeys(keys, parent), "chunk_index": i} for i in [1, 0]],
        embeddings=[[1.0, 0.0]] * 2,
    )
    decoded = _count_decodes(monkeypatch)
    result = mcp_server.tool_get_drawer(parent)
    assert result["content"] == "first-partsecond\x00part"
    assert result["chunk_ids"] == ["chunk-a", "chunk-b"]
    assert len(decoded) == 2


@pytest.mark.parametrize("operation", ["missing", "found", "page", "document_filter"])
def test_parent_lookup_work_is_bounded(drawer_collection, operation):
    col = drawer_collection
    col.add(
        ids=["a", "b", "c"],
        documents=["first", "second", "third"],
        metadatas=[
            {"parent_drawer_id": "group", "parent_entry_id": "group", "chunk_index": 0},
            {"parent_entry_id": "group", "chunk_index": 1},
            {"parent_drawer_id": "other", "chunk_index": 0},
        ],
        embeddings=[[1.0, 0.0]] * 3,
    )
    statements = []
    progress = []
    conn = col._handle.conn
    conn.set_trace_callback(statements.append)
    conn.set_progress_handler(lambda: progress.append(1) or 0, 100)
    try:
        if operation == "missing":
            assert mcp_server.tool_get_drawer("absent") == {"error": "Drawer not found: absent"}
        elif operation == "found":
            result = mcp_server.tool_get_drawer("group")
            assert result["content"] == "firstsecond"
            assert result["chunk_ids"] == ["a", "b"]
        else:
            kwargs = (
                {"limit": 1, "offset": 1}
                if operation == "page"
                else {"where_document": {"$contains": "second"}}
            )
            result = col.get(where=mcp_server._logical_parent_where("group"), **kwargs)
            assert result.ids == ["b"]
        # A scan over the 400 unrelated rows costs thousands of VM steps.
        # This bound catches it without relying on wall-clock timing in CI.
        assert len(progress) < 10, f"Lookup used at least {len(progress) * 100} SQLite steps"
    finally:
        conn.set_trace_callback(None)
        conn.set_progress_handler(None, 0)
    queries = [s for s in statements if "FROM documents" in s and "parent_" in s]
    assert queries
    for sql in queries:
        plan = " ".join(row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + sql))
        for index in PARENT_INDEXES:
            assert index in plan, plan
        assert "SCAN documents" not in plan, plan


@pytest.mark.parametrize(
    "where",
    [
        {"$or": [{"parent_drawer_id": "group"}, {"parent_entry_id": "group"}]},
        {"$or": [{"parent_drawer_id": {"$in": ["group", "other"]}}, {"flag": True}]},
        {"$or": [{"parent_drawer_id": None}, {"parent_entry_id": "group"}]},
        {"$or": [{"parent_drawer_id": {"$eq": None}}, {"flag": 0}]},
        {"$or": [{"parent_drawer_id": {"$in": [None, "group"]}}, {"flag": False}]},
        {"$or": [{"parent_drawer_id": {"$contains": "rou"}}, {"flag": True}]},
        {"$or": [{"$and": [{"flag": 1}, {"parent_entry_id": "group"}]}, {"n": 2.5}]},
        {"$or": [{"$or": [{"flag": 1}, {"flag": 0}]}, {"n": 2.5}]},
        {"$or": []},
        {"$or": [{}, {"parent_entry_id": "group"}]},
        {"$or": [{"flag": 1}] * 101},
        {"$or": [{"wing": 1}, {"parent_entry_id": "absent"}]},
        {"$or": [{"wing": {"$eq": 1}}, {"parent_entry_id": "absent"}]},
        {"$or": [{"wing": {"$in": [1, "other"]}}, {"parent_entry_id": "absent"}]},
        {"$or": [{"wing": {"$ne": 1}}, {"parent_entry_id": "absent"}]},
        {"$or": [{"wing": {"$nin": [1]}}, {"parent_entry_id": "absent"}]},
        {"parent_entry_id": {"$in": ["group", 7]}},
        {"parent_entry_id": {"$ne": "group"}},
        {"parent_entry_id": {"$gt": "a"}},
        {"parent_entry_id": 7},
    ],
    ids=repr,
)
def test_disjunctions_preserve_filter_and_page_semantics(drawer_collection, where):
    col = drawer_collection
    metadatas = [
        {"parent_drawer_id": "group", "parent_entry_id": "group", "flag": True},
        {"parent_entry_id": "group", "flag": False, "wing": "1"},
        {"parent_drawer_id": "other", "n": 2.5, "wing": 1},
        {"parent_entry_id": 7, "wing": "other"},
    ]
    col.add(
        ids=["a", "b", "c", "d"],
        documents=["one", "two", "three", "four"],
        metadatas=metadatas,
        embeddings=[[1.0, 0.0]] * 4,
    )
    all_rows = col.get(include=["metadatas"])
    expected = [
        doc_id
        for doc_id, meta in zip(all_rows.ids, all_rows.metadatas)
        if storage._matches_where(meta, where)
    ]
    assert col.get(where=where).ids == expected
    assert col.get(where=where, offset=1, limit=2).ids == expected[1:3]
    assert col.get(where=where, offset=-2).ids == expected[-2:]
    assert col.get(where=where, limit=-1).ids == expected[:-1]
    assert col.count_where(where) == len(expected)


def test_parent_indexes_track_writes_and_collection_isolation(backend_and_collection, tmp_path):
    backend, col = backend_and_collection
    col.add(
        ids=["child"],
        documents=["verbatim"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"parent_drawer_id": "old", "parent_entry_id": "old"}],
    )
    other = backend.get_collection(palace=_ref(tmp_path), collection_name="other", create=True)
    other.add(
        ids=["foreign"],
        documents=["foreign"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"parent_entry_id": "old"}],
    )
    where = mcp_server._logical_parent_where
    assert col.get(where=where("old")).ids == ["child"]
    col.update(ids=["child"], metadatas=[{"parent_drawer_id": "new", "parent_entry_id": "new"}])
    assert col.get(where=where("old")).ids == []
    assert col.get(where=where("new")).ids == ["child"]
    col.upsert(
        ids=["child"],
        documents=["updated"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"parent_entry_id": "upserted"}],
    )
    assert col.get(where=where("new")).ids == []
    assert col.get(where=where("upserted")).documents == ["updated"]
    col.delete(ids=["child"])
    assert col.get(where=where("upserted")).ids == []
    assert other.get(where=where("old")).ids == ["foreign"]


def test_parent_entry_column_migration_keeps_rows_and_read_only_schema(
    backend_and_collection, tmp_path
):
    """A palace from before the column: read-only opens keep the JSON path and
    never build anything; the first writable open adds column and index."""
    backend, col = backend_and_collection
    col.add(
        ids=["child"],
        documents=["verbatim\x00text"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"parent_entry_id": "legacy"}],
    )
    conn = col._handle.conn
    conn.execute("DROP INDEX idx_documents_parent_entry_id")
    conn.execute("ALTER TABLE documents DROP COLUMN parent_entry_id")
    conn.commit()
    before = [tuple(row) for row in conn.execute(_BASE_ROWS)]
    backend.close()

    backend = storage.SQLiteExactBackend()
    palace = _ref(tmp_path)
    try:
        reader = backend.get_collection(
            palace=palace, collection_name="mempalace_drawers", options={"read_only": True}
        )
        assert "parent_entry_id" not in reader._handle.untyped_columns
        assert reader.get(where=mcp_server._logical_parent_where("legacy")).ids == ["child"]
        assert reader.count_where({"parent_entry_id": "legacy"}) == 1
        assert "idx_documents_parent_entry_id" not in {
            row[1] for row in reader._handle.conn.execute("PRAGMA index_list(documents)")
        }
        backend.close_palace(palace)

        writer = backend.get_collection(palace=palace, collection_name="mempalace_drawers")
        assert "parent_entry_id" in writer._handle.indexed_untyped
        assert PARENT_INDEXES <= {
            row[1] for row in writer._handle.conn.execute("PRAGMA index_list(documents)")
        }
        after = [tuple(row) for row in writer._handle.conn.execute(_BASE_ROWS)]
        assert before == after
        assert writer.get(where=mcp_server._logical_parent_where("legacy")).documents == [
            "verbatim\x00text"
        ]
        backend.close_palace(palace)

        reader = backend.get_collection(
            palace=palace, collection_name="mempalace_drawers", options={"read_only": True}
        )
        assert reader.get(where=mcp_server._logical_parent_where("legacy")).ids == ["child"]
    finally:
        backend.close()


def _compiled_parent_sql(col, where):
    statements = []
    conn = col._handle.conn
    conn.set_trace_callback(statements.append)
    try:
        col.get(where=where)
    finally:
        conn.set_trace_callback(None)
    return [s for s in statements if "FROM documents" in s]


@pytest.mark.parametrize(
    "where",
    [
        {"$or": [{"parent_drawer_id": None}, {"parent_entry_id": "g"}]},
        {"$or": [{"parent_drawer_id": {"$eq": None}}, {"parent_entry_id": "g"}]},
        {"$or": [{"parent_drawer_id": {"$in": ["g"]}}, {"parent_entry_id": "g"}]},
        {"$or": [{"parent_drawer_id": 7}, {"parent_entry_id": "g"}]},
        {"$or": [{"access": {"$gte": 2}}, {"access": None}]},
    ],
    ids=repr,
)
def test_only_an_or_of_index_seeks_becomes_a_union(drawer_collection, where):
    """A NULL, ``$in`` or non-text arm would walk the collection inside the
    union and then probe every rowid; those keep the plain OR."""
    reads = _compiled_parent_sql(drawer_collection, where)
    assert reads
    assert not [sql for sql in reads if "UNION" in sql]


def test_a_column_without_its_index_is_not_sought(backend_and_collection, tmp_path):
    """Between a writer's ALTER and its CREATE INDEX a read-only handle sees
    the column alone; an arm on it would be a full walk, not a seek."""
    backend, col = backend_and_collection
    col.add(
        ids=["child"],
        documents=["text"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"parent_entry_id": "g"}],
    )
    col._handle.conn.execute("DROP INDEX idx_documents_parent_entry_id")
    col._handle.conn.commit()
    backend.close()
    backend = storage.SQLiteExactBackend()
    try:
        reader = backend.get_collection(
            palace=_ref(tmp_path),
            collection_name="mempalace_drawers",
            options={"read_only": True},
        )
        assert "parent_entry_id" in reader._handle.untyped_columns
        assert "parent_entry_id" not in reader._handle.indexed_untyped
        where = mcp_server._logical_parent_where("g")
        assert reader.get(where=where).ids == ["child"]
        reads = _compiled_parent_sql(reader, where)
        assert reads
        assert not [sql for sql in reads if "UNION" in sql]
    finally:
        backend.close()
