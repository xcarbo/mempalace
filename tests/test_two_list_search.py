"""Two-list search: saved notes first, then transcripts, each ranked alone.

Fork delta "two-list search" (2026-11-27). Transcripts are ~89% of a fleet
palace; in one blended list they either crowd curated drawers out (no
demotion) or are buried themselves (demotion). Two lists end the trade.
"""

import json
import sqlite3

import pytest

from mempalace import drawer_kind, searcher
from mempalace.backends import sqlite_exact
from mempalace.palace import get_backend_for_palace, get_collection
from mempalace.searcher import search_memories

QUERY = "deploy rollback policy"


def _close(palace_path):
    try:
        get_backend_for_palace(palace_path).close_palace(palace_path)
    except Exception:
        pass


def _seed(palace_path, rows):
    """rows: (id, text, metadata) triples."""
    col = get_collection(palace_path, create=True)
    col.upsert(
        ids=[r[0] for r in rows],
        documents=[r[1] for r in rows],
        metadatas=[r[2] for r in rows],
    )
    _close(palace_path)


def _meta(wing, mode=None, room="technical", src=None):
    m = {"wing": wing, "room": room, "source_file": src or f"/src/{wing}-{mode}.md"}
    if mode is not None:
        m["ingest_mode"] = mode
    return m


@pytest.fixture(params=["chroma", "sqlite_exact"])
def backend(request, monkeypatch):
    monkeypatch.setenv("MEMPALACE_BACKEND", request.param)
    return request.param


def _crowded_palace(tmp_path, n_transcripts=40):
    """Many strong transcript matches and one weaker curated decision."""
    palace = str(tmp_path / "palace")
    rows = [
        (
            f"T{i}",
            f"deploy rollback policy deploy rollback policy talk, session {i}",
            _meta("ops", "convos", src=f"/t/session-{i}.jsonl"),
        )
        for i in range(n_transcripts)
    ]
    rows.append(("CUR", "Decision: the rollback policy is two-stage.", _meta("ops")))
    _seed(palace, rows)
    return palace


def test_default_layout_is_two_lists_curated_first(tmp_path, backend):
    palace = _crowded_palace(tmp_path)
    result = search_memories(QUERY, palace_path=palace, n_results=3)

    assert result["layout"] == searcher.SEARCH_LAYOUT_TWO
    assert result["lists"] == {"curated": 1, "transcript": 3}
    kinds = [h["kind"] for h in result["results"]]
    assert kinds == ["curated", "transcript", "transcript", "transcript"]
    assert result["results"][0]["drawer_id"] == "CUR"
    # Ranked alone: nothing is demoted, and internal fields stay internal.
    assert not any(h.get("archive_demoted") for h in result["results"])
    assert not any("_ingest_mode" in h for h in result["results"])


def test_curated_drawer_cannot_be_crowded_out(tmp_path, backend, monkeypatch):
    """With demotion off a blended list fills with transcripts; the curated
    list still answers, because it never competes with them for slots."""
    palace = _crowded_palace(tmp_path)
    monkeypatch.setenv("MEMPALACE_SEARCH_LAYOUT", "one")
    monkeypatch.setenv("MEMPALACE_ARCHIVE_RANK_PENALTY", "1.0")
    blended = [h["drawer_id"] for h in search_memories(QUERY, palace, n_results=3)["results"]]
    assert "CUR" not in blended  # the failure two lists exist to prevent

    monkeypatch.delenv("MEMPALACE_SEARCH_LAYOUT")
    hits = search_memories(QUERY, palace, n_results=3)["results"]
    assert [h["drawer_id"] for h in hits if h["kind"] == "curated"] == ["CUR"]


def test_n_results_applies_to_each_list(tmp_path, backend):
    palace = str(tmp_path / "palace")
    rows = [(f"C{i}", f"rollback policy note {i}", _meta("ops")) for i in range(6)]
    rows += [
        (f"T{i}", f"rollback policy chat {i}", _meta("ops", "convos", src=f"/t/{i}.jsonl"))
        for i in range(6)
    ]
    _seed(palace, rows)
    result = search_memories(QUERY, palace_path=palace, n_results=4)
    assert result["lists"] == {"curated": 4, "transcript": 4}
    assert len(result["results"]) == 8


def test_filters_apply_to_both_lists(tmp_path, backend):
    palace = str(tmp_path / "palace")
    _seed(
        palace,
        [
            ("C_OPS", "rollback policy decision", _meta("ops")),
            ("C_WEB", "rollback policy decision", _meta("web")),
            ("T_OPS", "rollback policy chat", _meta("ops", "convos", src="/t/a.jsonl")),
            ("T_WEB", "rollback policy chat", _meta("web", "convos", src="/t/b.jsonl")),
        ],
    )
    result = search_memories(QUERY, palace_path=palace, wing="ops", n_results=5)
    assert {h["drawer_id"] for h in result["results"]} == {"C_OPS", "T_OPS"}
    assert result["lists"] == {"curated": 1, "transcript": 1}


def test_kind_is_provenance_diaries_and_extracts_are_curated(tmp_path, backend):
    palace = str(tmp_path / "palace")
    _seed(
        palace,
        [
            ("DIARY", "rollback policy diary checkpoint", _meta("ops", room="diary")),
            ("EXTRACT", "rollback policy extract", _meta("ops", "extract")),
            ("SWEEP", "rollback policy swept chat", _meta("ops", "sweep", src="/t/s.jsonl")),
            # In the archive wing but not mined from a transcript: curated.
            ("REG", "rollback policy registry", _meta("sessions", "registry")),
        ],
    )
    hits = search_memories(QUERY, palace_path=palace, n_results=5)["results"]
    kinds = {h["drawer_id"]: h["kind"] for h in hits}
    assert kinds == {
        "DIARY": "curated",
        "EXTRACT": "curated",
        "REG": "curated",
        "SWEEP": "transcript",
    }


def test_layout_one_is_the_old_blended_list(tmp_path, backend, monkeypatch):
    palace = _crowded_palace(tmp_path, n_transcripts=4)
    monkeypatch.setenv("MEMPALACE_SEARCH_LAYOUT", "one")
    result = search_memories(QUERY, palace_path=palace, n_results=3)
    assert result["layout"] == searcher.SEARCH_LAYOUT_ONE
    assert "lists" not in result
    assert len(result["results"]) == 3
    assert any(h.get("archive_demoted") for h in result["results"])
    assert all("kind" in h for h in result["results"])


def test_empty_archive_wings_means_one_flat_list(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPALACE_ARCHIVE_WINGS", "")
    assert searcher.search_layout() == searcher.SEARCH_LAYOUT_ONE
    monkeypatch.delenv("MEMPALACE_ARCHIVE_WINGS")
    assert searcher.search_layout() == searcher.SEARCH_LAYOUT_TWO
    monkeypatch.setenv("MEMPALACE_SEARCH_LAYOUT", "bogus")
    assert searcher.search_layout() == searcher.SEARCH_LAYOUT_TWO


def test_cli_prints_a_heading_per_list(tmp_path, backend, capsys):
    palace = _crowded_palace(tmp_path, n_transcripts=2)
    searcher.search(QUERY, palace_path=palace, n_results=3)
    out = capsys.readouterr().out
    assert out.index("## Saved notes (1)") < out.index("## From transcripts (2)")


def test_cli_names_an_empty_list(tmp_path, backend, capsys):
    palace = str(tmp_path / "palace")
    _seed(palace, [("CUR", "rollback policy decision", _meta("ops"))])
    searcher.search(QUERY, palace_path=palace, n_results=3)
    out = capsys.readouterr().out
    assert "## Saved notes (1)" in out and "## From transcripts (0)" in out


# ── drawer_kind: one rule, three readers ────────────────────────────────────


def test_kind_where_and_its_recogniser_round_trip():
    for kind in drawer_kind.KINDS:
        ((key, cond),) = drawer_kind.kind_where(kind).items()
        ((op, operand),) = cond.items()
        assert drawer_kind.kind_from_where_op(key, op, operand) == kind
        assert drawer_kind.kind_from_where_op(key, op, list(reversed(operand))) == kind
    assert drawer_kind.kind_from_where_op("ingest_mode", "$in", ["convos"]) is None
    assert drawer_kind.kind_from_where_op("wing", "$in", ["convos", "sweep"]) is None
    with pytest.raises(ValueError):
        drawer_kind.kind_where("bogus")


def test_transcript_modes_match_the_archive_modes():
    assert set(drawer_kind.TRANSCRIPT_INGEST_MODES) == set(searcher.ARCHIVE_INGEST_MODES)


@pytest.mark.parametrize("mode", [None, "convos", "sweep", "extract", "registry", "", 3])
def test_kind_column_sql_agrees_with_kind_of(mode):
    con = sqlite3.connect(":memory:")
    meta = {} if mode is None else {"ingest_mode": mode}
    (value,) = con.execute(
        f"SELECT {drawer_kind.KIND_COLUMN_SQL} FROM (SELECT ? AS metadata_json)",
        (json.dumps(meta),),
    ).fetchone()
    assert value == (1 if drawer_kind.kind_of(mode) == drawer_kind.TRANSCRIPT else 0)


# ── sqlite_exact: the indexed column ────────────────────────────────────────


def _sqlite_palace(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace = str(tmp_path / "palace")
    col = get_collection(palace, create=True)
    modes = [None, "convos", "sweep", "extract", None, "convos"]
    col.add(
        ids=[f"d{i}" for i in range(len(modes))],
        documents=[f"doc {i}" for i in range(len(modes))],
        metadatas=[_meta("w" if i % 2 else "v", m) for i, m in enumerate(modes)],
        embeddings=[[1.0, float(i)] for i in range(len(modes))],
    )
    return palace, col


def _handle(col):
    inner = col
    while not hasattr(inner, "_handle"):
        inner = getattr(inner, "inner", None) or inner._inner
    return inner._handle


def test_writable_open_builds_the_kind_column_and_index(tmp_path, monkeypatch):
    palace, col = _sqlite_palace(tmp_path, monkeypatch)
    handle = _handle(col)
    assert handle.kind_indexed
    assert drawer_kind.KIND_COLUMN in handle.where_columns
    (sql,) = handle.conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = ?",
        (f"idx_documents_{drawer_kind.KIND_COLUMN}",),
    ).fetchone()
    assert "collection_id, drawer_kind, wing, dim" in sql


def test_kind_filter_reads_the_column_and_returns_the_json_rows(tmp_path, monkeypatch):
    palace, col = _sqlite_palace(tmp_path, monkeypatch)
    handle = _handle(col)
    for kind, want in (
        ("curated", {"d0", "d3", "d4"}),
        ("transcript", {"d1", "d2", "d5"}),
    ):
        where = drawer_kind.kind_where(kind)
        sql, _ = sqlite_exact._compile_where(where, columns=handle.where_columns)
        assert "drawer_kind = ?" in sql and "json_extract" not in sql
        json_sql, _ = sqlite_exact._compile_where(where, columns=frozenset())
        assert "drawer_kind" not in json_sql
        assert set(col.get(where=where)["ids"]) == want
        scoped = {"$and": [{"wing": "w"}, where]}
        sql, _ = sqlite_exact._compile_where(scoped, columns=handle.where_columns)
        assert "drawer_kind = ?" in sql
        assert set(col.get(where=scoped)["ids"]) == {i for i in want if int(i[1]) % 2}


def test_room_or_source_file_filters_keep_the_json_kind_test(tmp_path, monkeypatch):
    """The kind index would beat their own index without stats (~490 ms)."""
    palace, col = _sqlite_palace(tmp_path, monkeypatch)
    cols = _handle(col).where_columns
    for other in ({"room": "technical"}, {"source_file": "/x"}):
        where = {"$and": [other, drawer_kind.kind_where("transcript")]}
        sql, _ = sqlite_exact._compile_where(where, columns=cols)
        assert "drawer_kind" not in sql


def test_only_the_exact_kind_clause_is_rewritten(tmp_path, monkeypatch):
    palace, col = _sqlite_palace(tmp_path, monkeypatch)
    cols = _handle(col).where_columns
    for where in (
        {"ingest_mode": {"$in": ["convos"]}},
        {"ingest_mode": "convos"},
        {"ingest_mode": {"$nin": ["convos", "sweep", "extract"]}},
    ):
        sql, _ = sqlite_exact._compile_where(where, columns=cols)
        assert "drawer_kind" not in sql
    assert set(col.get(where={"ingest_mode": {"$in": ["convos"]}})["ids"]) == {"d1", "d5"}


def test_read_only_handle_before_upgrade_uses_json(tmp_path, monkeypatch):
    """A palace written before the column existed: a read-only open must not
    rewrite onto a column it does not have, and finds the same rows."""
    palace, col = _sqlite_palace(tmp_path, monkeypatch)
    db = f"{palace}/sqlite_exact.sqlite3"
    _close(palace)
    con = sqlite3.connect(db)
    con.execute(f"DROP INDEX idx_documents_{drawer_kind.KIND_COLUMN}")
    con.commit()
    con.close()
    ro = get_collection(palace, create=False, read_only=True)
    handle = _handle(ro)
    assert not handle.kind_indexed
    assert drawer_kind.KIND_COLUMN not in handle.where_columns
    assert set(ro.get(where=drawer_kind.kind_where("curated"))["ids"]) == {"d0", "d3", "d4"}


def test_unhashable_kind_operand_is_an_ordinary_filter():
    assert drawer_kind.kind_from_where_op("ingest_mode", "$in", [["convos"], "sweep"]) is None


def test_filter_fallback_applies_the_kind():
    """Chroma's #1245 fault: the filtered query raises and the unfiltered
    fallback must still keep only the list's kind."""

    class _Col:
        calls = []

        def query(self, **kw):
            self.calls.append(kw)
            if kw.get("where"):
                raise RuntimeError("Error finding id")
            metas = [
                {"wing": "ops", "ingest_mode": "convos"},
                {"wing": "ops"},
                {"wing": "ops", "ingest_mode": "extract"},
            ]
            return {
                "ids": [["t", "c", "e"]],
                "documents": [["x", "y", "z"]],
                "metadatas": [metas],
                "distances": [[0.1, 0.2, 0.3]],
            }

    col = _Col()
    for kind, want in (("curated", ["c", "e"]), ("transcript", ["t"])):
        out = searcher._query_drawers_with_filter_fallback(
            col,
            {"query_texts": ["q"], "n_results": 60, "where": drawer_kind.kind_where(kind)},
            "q",
            60,
            None,
            None,
            kind=kind,
        )
        assert out["ids"] == [want]
    assert col.calls[-1]["n_results"] == 500  # 60 * 15, capped
    # A kind list keeps no more than its floor, so a full fallback pool is
    # not mistaken for a truncated date window.
    out = searcher._query_drawers_with_filter_fallback(
        col,
        {"query_texts": ["q"], "n_results": 1, "where": drawer_kind.kind_where("curated")},
        "q",
        1,
        None,
        None,
        kind="curated",
    )
    assert out["ids"] == [["c"]]


def test_kind_lexical_fast_path_matches_the_join(tmp_path, monkeypatch):
    """One ranked FTS pass split by kind returns what the per-kind join does."""
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace = str(tmp_path / "palace")
    col = get_collection(palace, create=True)
    words = ["rollback", "policy", "deploy", "gate", "stage"]
    n = 60
    col.add(
        ids=[f"d{i}" for i in range(n)],
        documents=[" ".join(words[: 1 + i % 5]) + f" filler {i}" for i in range(n)],
        metadatas=[
            _meta("w" if i % 3 else "v", (None, "convos", "extract", "sweep")[i % 4])
            for i in range(n)
        ],
        embeddings=[[1.0, float(i)] for i in range(n)],
    )
    inner = col
    while not isinstance(inner, sqlite_exact.SQLiteExactCollection):
        inner = getattr(inner, "_inner", None) or inner.inner
    calls = []
    real = inner._lexical_search_fts_by_kind

    def spy(*a, **k):
        out = real(*a, **k)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(inner, "_lexical_search_fts_by_kind", spy)
    for kind in drawer_kind.KINDS:
        for wing in (None, "w"):
            where = drawer_kind.kind_where(kind)
            if wing:
                where = {"$and": [{"wing": wing}, where]}
            fast = col.lexical_search(query="rollback policy gate", n_results=7, where=where)
            with inner._cursor() as cur:
                join = inner._lexical_search_fts_filtered(
                    cur,
                    fts_query="rollback OR policy OR gate",
                    query="rollback policy gate",
                    n_results=7,
                    window=500,
                    where=where,
                    collection_id=inner._collection_id(cur),
                )
            assert [(h.id, round(h.score, 6)) for h in fast.hits] == [
                (h.id, round(h.score, 6)) for h in join
            ]
            assert fast.hits
    assert calls and all(calls), "the fast path did not answer"
    # Any other filter keeps the join.
    assert (
        sqlite_exact._kind_scope({"$and": [{"room": "r"}, drawer_kind.kind_where("curated")]})
        is None
    )
    assert sqlite_exact._kind_scope({"wing": "w"}) is None


def test_unscoped_transcript_vector_filter_is_the_curated_complement(tmp_path, monkeypatch):
    """The transcript list's vector filter is computed as all rows minus the
    curated ones; it must select what the plain JSON filter selects."""
    palace, col = _sqlite_palace(tmp_path, monkeypatch)
    plain = {"$or": [{"ingest_mode": "convos"}, {"ingest_mode": "sweep"}]}  # never rewritten
    q = [[1.0, 2.0]]
    got = col.query(query_embeddings=q, n_results=10, where=drawer_kind.kind_where("transcript"))
    want = col.query(query_embeddings=q, n_results=10, where=plain)
    assert got["ids"][0] == want["ids"][0]
    assert sorted(got["ids"][0]) == ["d1", "d2", "d5"]
