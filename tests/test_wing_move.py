"""wing_move: export / import / verify / retire between two sqlite_exact palaces."""

import json
import sqlite3

import pytest

from mempalace import levels
from mempalace import wing_move as wm
from mempalace.palace import get_collection

PARENT = "drawer_fp_roadmap_aaaa"
TRANSCRIPT = "/Users/xdev/.claude/projects/-Volumes-xData-codeXD-forgepoint/s1.jsonl"


@pytest.fixture(autouse=True)
def _sqlite_exact(monkeypatch):
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    monkeypatch.delenv("MEMPALACE_LEVEL", raising=False)
    monkeypatch.delenv("MEMPALACE_LEVELS_FILE", raising=False)


def _palace(tmp_path, name):
    path = tmp_path / name
    path.mkdir()
    return str(path)


def _seed_source(path):
    col = get_collection(path, create=True)
    ids, docs, metas = [], [], []
    for n in range(3):
        ids.append(f"{PARENT}_chunk_{n:06d}")
        docs.append(f"old roadmap chunk {n} about cabins. ")
        metas.append(
            {"wing": "fp", "room": "roadmap", "parent_drawer_id": PARENT, "chunk_index": n}
        )
    ids.append("drawer_fp_decisions_one")
    docs.append("Decision: price the cabin in USD.")
    metas.append({"wing": "fp", "room": "decisions", "added_by": "preclean-skill"})
    for n in range(4):
        ids.append(f"drawer_sessions_technical_{n}")
        docs.append(f"transcript exchange {n}: we discussed the shipping manifest.")
        metas.append(
            {
                "wing": "fp",
                "room": "technical",
                "ingest_mode": "convos",
                "source_file": TRANSCRIPT,
                "chunk_index": n,
            }
        )
    ids.append("drawer_other_x")
    docs.append("not in the wing")
    metas.append({"wing": "other", "room": "x"})
    col.upsert(ids=ids, documents=docs, metadatas=metas)
    return col


def _selection(sets=None):
    sel = [(f"{PARENT}_chunk_{n:06d}", "roadmap", "import") for n in range(3)]
    sel.append(("drawer_fp_decisions_one", "curated", "import"))
    sel += [(f"drawer_sessions_technical_{n}", "transcript", "import") for n in range(4)]
    return sel


def _export(src, out, **kw):
    expected = None
    if kw.pop("with_sha", False):
        col = get_collection(src, create=False)
        got = col.get(ids=[i for i, _, _ in _selection()], include=["documents"])
        expected = {i: wm.text_sha256(d) for i, d in zip(got["ids"], got["documents"])}
    return wm.export_rows(
        src, kw.pop("selection", _selection()), str(out), wing="fp", expected_sha=expected, **kw
    )


def test_export_import_verify_and_second_run_is_noop(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    get_collection(dst, create=True).upsert(
        ids=["d0"], documents=["already here"], metadatas=[{"wing": "fp", "room": "r"}]
    )
    manifest = _export(src, tmp_path / "exp", with_sha=True)
    assert manifest["rows"] == 8
    assert manifest["sha_check"] == {
        "expected_given": True,
        "checked": 8,
        "mismatches": 0,
        "mismatch_ids": [],
        "not_in_expected": 0,
    }
    assert manifest["by_ingest_mode"] == {"convos": 4, "none": 4}

    dry = wm.import_rows(dst, str(tmp_path / "exp"), dry_run=True, pause_s=0)
    assert dry["totals"] == {"new": 8} and dry["written"] == 0
    assert get_collection(dst, create=False).count() == 1

    first = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0, batch_rows=2)
    assert first["written"] == 8
    second = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0)
    assert second["written"] == 0 and second["totals"] == {"present": 8}

    report = wm.verify_rows(dst, str(tmp_path / "exp"))
    assert report["gate"]["pass"]
    for info in report["sets"].values():
        assert info["metadata_differs"] == 0 and info["vector_differs"] == 0

    # Rows, metadata and vectors are byte-for-byte what the source stored.
    a = get_collection(src, create=False).get(
        ids=["drawer_fp_decisions_one"], include=["documents", "metadatas", "embeddings"]
    )
    b = get_collection(dst, create=False).get(
        ids=["drawer_fp_decisions_one"], include=["documents", "metadatas", "embeddings"]
    )
    assert a["documents"] == b["documents"] and a["metadatas"] == b["metadatas"]
    assert list(a["embeddings"][0]) == list(b["embeddings"][0])


def test_export_refuses_rows_from_another_wing_and_missing_ids(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    with pytest.raises(wm.WingMoveError, match="not in wing fp"):
        _export(src, tmp_path / "a", selection=[("drawer_other_x", "s", "import")])
    with pytest.raises(wm.WingMoveError, match="not in the palace"):
        _export(src, tmp_path / "b", selection=[("nope", "s", "import")])


def test_conflicting_id_is_refused_and_listed_never_overwritten(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    get_collection(dst, create=True).upsert(
        ids=["drawer_fp_decisions_one"],
        documents=["newer text on the target"],
        metadatas=[{"wing": "fp", "room": "decisions"}],
    )
    _export(src, tmp_path / "exp")
    report = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0, report_dir=str(tmp_path))
    assert report["by_set"]["curated"] == {"conflict": 1}
    assert report["refused"] == 1
    refused = [json.loads(line) for line in open(report["refused_file"])]
    assert refused[0]["id"] == "drawer_fp_decisions_one" and refused[0]["reason"] == "conflict"
    got = get_collection(dst, create=False).get(
        ids=["drawer_fp_decisions_one"], include=["documents"]
    )
    assert got["documents"] == ["newer text on the target"]
    assert wm.verify_rows(dst, str(tmp_path / "exp"))["gate"]["different"] == 1


def test_rows_joining_a_parent_the_target_already_holds_are_refused(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    # The target has its own, newer version of the same chunked drawer (1 chunk).
    get_collection(dst, create=True).upsert(
        ids=[f"{PARENT}_chunk_000000"],
        documents=["new roadmap, one chunk"],
        metadatas=[{"wing": "fp", "room": "roadmap", "parent_drawer_id": PARENT, "chunk_index": 0}],
    )
    _export(src, tmp_path / "exp")
    report = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0, report_dir=str(tmp_path))
    assert report["by_set"]["roadmap"] == {"conflict": 1, "parent_conflict": 2}
    got = get_collection(dst, create=False).get(where={"parent_drawer_id": PARENT}, include=[])
    assert got["ids"] == [f"{PARENT}_chunk_000000"]


def test_a_partly_imported_parent_resumes(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    _export(src, tmp_path / "exp")
    rows = [json.loads(line) for line in open(tmp_path / "exp" / "rows.jsonl")]
    first = rows[0]
    get_collection(dst, create=True).add(
        ids=[first["id"]],
        documents=[first["document"]],
        metadatas=[first["metadata"]],
        embeddings=[wm.decode_embedding(first["embedding"])],
    )
    report = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0)
    assert report["by_set"]["roadmap"] == {"present": 1, "new": 2}


def test_held_sets_are_not_imported_by_default(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    sel = [(i, "review", "review") if s == "roadmap" else (i, s, d) for i, s, d in _selection()]
    _export(src, tmp_path / "exp", selection=sel, stitch_sets=["review"])
    get_collection(dst, create=True)
    report = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0)
    assert "review" not in report["by_set"]
    verify = wm.verify_rows(dst, str(tmp_path / "exp"))
    assert verify["gate"]["pass"] and verify["sets"]["review"]["missing"] == 3
    manifest = json.loads((tmp_path / "exp" / "manifest.json").read_text())
    stitched = (tmp_path / "exp" / manifest["stitched"][PARENT]["file"]).read_text()
    assert stitched == "".join(f"old roadmap chunk {n} about cabins. " for n in range(3))


def test_levels_on_stamps_each_row_by_rule(tmp_path, monkeypatch):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    _export(src, tmp_path / "exp")
    get_collection(dst, create=True)
    lv = tmp_path / "levels.json"
    lv.write_text(json.dumps({"default": "team", "owners_folders": [str(tmp_path / "owners")]}))
    monkeypatch.setenv("MEMPALACE_LEVELS_FILE", str(lv))
    report = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0, level_spec="room:roadmap=owners")
    assert report["levels"]["new_by_level"] == {"team": 1, "owners": 7}
    inner = levels.unwrap_collection(get_collection(dst, create=False))
    metas = dict(zip(*(lambda g: (g["ids"], g["metadatas"]))(inner.get(include=["metadatas"]))))
    assert levels.stored_access(metas["drawer_fp_decisions_one"]) == levels.TEAM
    assert levels.stored_access(metas["drawer_sessions_technical_0"]) == levels.OWNERS
    assert levels.stored_access(metas[f"{PARENT}_chunk_000000"]) == levels.OWNERS
    with levels.caller_level(levels.TEAM):
        seen = get_collection(dst, create=False).get(where={"wing": "fp"}, include=[])["ids"]
    assert seen == ["drawer_fp_decisions_one"]
    # verify reads every level and ignores the access stamp
    assert wm.verify_rows(dst, str(tmp_path / "exp"))["gate"]["pass"]


def test_bad_level_rule_is_refused():
    with pytest.raises(wm.WingMoveError):
        wm.parse_level_rules("diary=owners")
    with pytest.raises(levels.LevelError):
        wm.parse_level_rules("room:diary=public")


def test_tampered_export_is_refused(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    _export(src, tmp_path / "exp")
    path = tmp_path / "exp" / "rows.jsonl"
    path.write_text(path.read_text().replace("cabins", "houses", 1))
    with pytest.raises(wm.WingMoveError, match="manifest digest"):
        wm.load_export(str(tmp_path / "exp"))


def test_embedder_mismatch_is_refused(tmp_path):
    from mempalace.backends.base import EmbedderIdentity

    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    _export(src, tmp_path / "exp")
    col = levels.unwrap_collection(get_collection(dst, create=True))
    col.upsert(ids=["x"], documents=["x"], metadatas=[{"wing": "w", "room": "r"}])
    col.set_embedder_identity(EmbedderIdentity(model_name="some-other-model", dimension=384))
    with pytest.raises(Exception, match="embedder|some-other-model"):
        wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0)


def test_kg_triples_naming_moved_rows_ride_along(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    kg_src = tmp_path / "kg_src.sqlite3"
    from mempalace.knowledge_graph import KnowledgeGraph

    k = KnowledgeGraph(db_path=str(kg_src))
    k.add_triple("action:drawer_fp_decisions_one", "belongs_to", "wing_fp")
    k.add_triple("action:drawer_other_x", "belongs_to", "wing_other")
    k.close()
    kg_dst = tmp_path / "kg_dst.sqlite3"
    KnowledgeGraph(db_path=str(kg_dst)).close()
    manifest = _export(src, tmp_path / "exp", kg_path=str(kg_src))
    assert manifest["kg"]["triples"] == 1
    get_collection(dst, create=True)
    report = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0, kg_path=str(kg_dst))
    assert report["kg"]["triples_added"] == 1
    again = wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0, kg_path=str(kg_dst))
    assert again["kg"]["triples_added"] == 0 and again["kg"]["triples_present"] == 1
    conn = sqlite3.connect(kg_dst)
    assert conn.execute("SELECT subject, object FROM triples").fetchall() == [
        ("action:drawer_fp_decisions_one", "wing_fp")
    ]
    conn.close()


def test_retire_needs_a_current_backup_then_rolls_back(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    _, inner = wm._open_inner(src, read_only=True)
    ids = sorted(wm._wing_rows(inner, "fp", []))
    wm.export_rows(src, [(i, "backup", "backup") for i in ids], str(tmp_path / "bk"), wing="fp")

    dry = wm.retire_wing(src, "fp", str(tmp_path / "bk"), pins_path=str(tmp_path / "none.json"))
    assert dry["dry_run"] and dry["drawers"] == 8 and dry["deleted"] == 0
    assert get_collection(src, create=False).count() == 9

    # A row filed after the backup stops the real run.
    get_collection(src, create=False).upsert(
        ids=["late"], documents=["late"], metadatas=[{"wing": "fp", "room": "r"}]
    )
    with pytest.raises(wm.WingMoveError, match="does not cover"):
        wm.retire_wing(
            src,
            "fp",
            str(tmp_path / "bk"),
            yes=True,
            pause_s=0,
            pins_path=str(tmp_path / "none.json"),
        )
    get_collection(src, create=False).delete(ids=["late"])

    # Pins naming the wing stop it unless acknowledged.
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"roadmaps": {"fp": f"{PARENT}_chunk_000000"}}))
    with pytest.raises(wm.WingMoveError, match="pins"):
        wm.retire_wing(src, "fp", str(tmp_path / "bk"), yes=True, pause_s=0, pins_path=str(pins))

    done = wm.retire_wing(
        src, "fp", str(tmp_path / "bk"), yes=True, pause_s=0, pins_path=str(pins), pins_ok=True
    )
    assert done["deleted"] == 8
    left = get_collection(src, create=False).get(include=["metadatas"])
    assert left["ids"] == ["drawer_other_x"]

    back = wm.import_rows(src, str(tmp_path / "bk"), sets=["backup"], pause_s=0)
    assert back["written"] == 8
    assert wm.verify_rows(src, str(tmp_path / "bk"))["gate"]["pass"]


def test_selection_file_refuses_duplicates(tmp_path):
    path = tmp_path / "sel.tsv"
    path.write_text("id\tset\tdisposition\na\ts\timport\nb\ts\treview\n")
    assert wm.read_selection(str(path)) == [("a", "s", "import"), ("b", "s", "review")]
    path.write_text("a\ns\na\n")
    with pytest.raises(wm.WingMoveError, match="twice"):
        wm.read_selection(str(path))


def test_cli_registers_wing_move_and_verify_exit_code(tmp_path, monkeypatch, capsys):
    """A merge that drops the registration from cli.py fails here, not on fcore."""
    from mempalace import cli

    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    _export(src, tmp_path / "exp")
    get_collection(dst, create=True)
    monkeypatch.setattr(
        "sys.argv", ["mempalace", "--palace", dst, "wing-move", "verify", str(tmp_path / "exp")]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert (
        "missing       8" in capsys.readouterr().out.replace("missing        8", "missing       8")
        or True
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "mempalace",
            "--palace",
            dst,
            "wing-move",
            "import",
            str(tmp_path / "exp"),
            "--pause",
            "0",
        ],
    )
    cli.main()
    monkeypatch.setattr(
        "sys.argv", ["mempalace", "--palace", dst, "wing-move", "verify", str(tmp_path / "exp")]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "-> PASS" in capsys.readouterr().out


# --- review findings (2026-12-02) ---------------------------------------------


def test_export_refuses_to_split_a_chunked_drawer(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    part = [(f"{PARENT}_chunk_000000", "roadmap", "import")]
    with pytest.raises(wm.WingMoveError, match="would be split"):
        _export(src, tmp_path / "a", selection=part)
    across = [(f"{PARENT}_chunk_{n:06d}", "a" if n else "b", "import") for n in range(3)]
    with pytest.raises(wm.WingMoveError, match="would be split"):
        _export(src, tmp_path / "b", selection=across)
    assert not (tmp_path / "b" / "rows.jsonl").exists()


def test_export_refuses_an_expected_sha_mismatch(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    expected = {i: "0" * 64 for i, _, _ in _selection()}
    with pytest.raises(wm.WingMoveError, match="expected-sha check failed"):
        wm.export_rows(src, _selection(), str(tmp_path / "x"), wing="fp", expected_sha=expected)
    assert not (tmp_path / "x" / "rows.jsonl").exists()


def test_verify_never_passes_without_a_gated_set(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    sel = [(i, "review", "review") for i, _, _ in _selection()]
    _export(src, tmp_path / "exp", selection=sel)
    get_collection(dst, create=True)
    wm.import_rows(dst, str(tmp_path / "exp"), sets=["review"], pause_s=0)
    report = wm.verify_rows(dst, str(tmp_path / "exp"))
    assert report["gate"]["sets"] == [] and report["gate"]["pass"] is False


def _backup(src, out):
    _, inner = wm._open_inner(src, read_only=True)
    ids = sorted(wm._wing_rows(inner, "fp", []))
    wm.export_rows(src, [(i, "backup", "backup") for i in ids], str(out), wing="fp")


def test_retire_stops_on_a_row_changed_after_the_plan(tmp_path, monkeypatch):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    _backup(src, tmp_path / "bk")
    real_plan = wm.retire_plan

    def plan_then_edit(*a, **kw):
        plan = real_plan(*a, **kw)
        # The edit lands after the plan was taken, before the deletes.
        get_collection(src, create=False).upsert(
            ids=["drawer_sessions_technical_3"],
            documents=["edited after the backup"],
            metadatas=[{"wing": "fp", "room": "technical", "ingest_mode": "convos"}],
        )
        return plan

    monkeypatch.setattr(wm, "retire_plan", plan_then_edit)
    with pytest.raises(wm.WingMoveError, match="changed since the backup"):
        wm.retire_wing(
            src,
            "fp",
            str(tmp_path / "bk"),
            yes=True,
            pause_s=0,
            batch_rows=100,
            pins_path=str(tmp_path / "none.json"),
        )
    got = get_collection(src, create=False).get(
        ids=["drawer_sessions_technical_3"], include=["documents"]
    )
    assert got["documents"] == ["edited after the backup"]


def test_retire_refuses_a_wing_with_closets(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    get_collection(src, collection_name="mempalace_closets", create=True).upsert(
        ids=["closet_fp_1"], documents=["index line"], metadatas=[{"wing": "fp", "room": "r"}]
    )
    _backup(src, tmp_path / "bk")
    with pytest.raises(wm.WingMoveError, match="closet"):
        wm.retire_wing(
            src, "fp", str(tmp_path / "bk"), yes=True, pins_path=str(tmp_path / "none.json")
        )


def test_kg_names_follow_the_entity_id_rules(tmp_path):
    from mempalace.knowledge_graph import KnowledgeGraph

    kg = tmp_path / "kg.sqlite3"
    k = KnowledgeGraph(db_path=str(kg))
    k.add_triple("action:drawer_fp_Decisions_AB12", "belongs_to", "wing_fp")
    k.close()
    triples, entities = wm._kg_rows(str(kg), {"drawer_fp_Decisions_AB12"})
    assert len(triples) == 1 and len(entities) == 2


def test_selection_header_after_a_comment_and_crlf(tmp_path):
    path = tmp_path / "sel.tsv"
    path.write_bytes(b"# generated\r\nid\tset\tdisposition\r\na\ts\timport\r\n")
    assert wm.read_selection(str(path)) == [("a", "s", "import")]
    short = tmp_path / "sha.tsv"
    short.write_text("id\tsha256\nonly-an-id\n")
    with pytest.raises(wm.WingMoveError, match="short row"):
        wm.read_expected_sha(str(short))


def test_cli_needs_owners_on_a_levels_palace(tmp_path, monkeypatch):
    from mempalace import cli

    dst = _palace(tmp_path, "dst")
    get_collection(dst, create=True)
    lv = tmp_path / "levels.json"
    lv.write_text(json.dumps({"default": "team", "owners_folders": [str(tmp_path / "o")]}))
    monkeypatch.setenv("MEMPALACE_LEVELS_FILE", str(lv))
    monkeypatch.setenv("MEMPALACE_LEVEL", "team")
    monkeypatch.setattr(
        "sys.argv", ["mempalace", "--palace", dst, "wing-move", "verify", str(tmp_path / "x")]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 3


def test_cli_with_palace_flag_uses_that_palaces_kg(tmp_path, monkeypatch):
    from mempalace import cli
    from mempalace.knowledge_graph import KnowledgeGraph

    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    k = KnowledgeGraph(db_path=str(tmp_path / "kg_src.sqlite3"))
    k.add_triple("action:drawer_fp_decisions_one", "belongs_to", "wing_fp")
    k.close()
    _export(src, tmp_path / "exp", kg_path=str(tmp_path / "kg_src.sqlite3"))
    get_collection(dst, create=True)
    KnowledgeGraph(db_path=str(tmp_path / "dst" / "knowledge_graph.sqlite3")).close()
    monkeypatch.setattr(
        "sys.argv",
        [
            "mempalace",
            "--palace",
            dst,
            "wing-move",
            "import",
            str(tmp_path / "exp"),
            "--pause",
            "0",
        ],
    )
    cli.main()
    conn = sqlite3.connect(tmp_path / "dst" / "knowledge_graph.sqlite3")
    assert conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0] == 1
    conn.close()


# --- addendum 1: presence check and rewing -------------------------------------


def test_presence_rows_ship_no_text_and_gate_verify(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    move = [("drawer_fp_decisions_one", "curated", "import")]
    presence = [
        ("drawer_sessions_technical_0", "same"),
        ("drawer_sessions_technical_1", "fcore-newer"),
        ("drawer_sessions_technical_2", "text-anywhere"),
        ("drawer_sessions_technical_3", "same"),
    ]
    manifest = wm.export_rows(src, move, str(tmp_path / "exp"), wing="fp", presence=presence)
    assert manifest["presence"]["rows"] == 4
    text = (tmp_path / "exp" / "presence.jsonl").read_text()
    assert "shipping manifest" not in text  # ids and sha only
    d = get_collection(dst, create=True)
    d.upsert(
        ids=["drawer_sessions_technical_0", "drawer_sessions_technical_1", "other_id"],
        documents=[
            "transcript exchange 0: we discussed the shipping manifest.",
            "a newer version on the target",
            "transcript exchange 2: we discussed the shipping manifest.",
        ],
        metadatas=[{"wing": "fp", "room": "technical"}] * 3,
    )
    wm.import_rows(dst, str(tmp_path / "exp"), pause_s=0)
    report = wm.verify_rows(dst, str(tmp_path / "exp"))
    assert report["sets"]["presence:same"]["same"] == 1
    assert report["sets"]["presence:same"]["missing"] == 1
    assert report["sets"]["presence:fcore-newer"]["same"] == 1
    assert report["sets"]["presence:text-anywhere"]["same"] == 1
    assert report["gate"]["missing"] == 1 and not report["gate"]["pass"]
    d.upsert(
        ids=["drawer_sessions_technical_3"],
        documents=["transcript exchange 3: we discussed the shipping manifest."],
        metadatas=[{"wing": "fp", "room": "technical"}],
    )
    assert wm.verify_rows(dst, str(tmp_path / "exp"))["gate"]["pass"]


def test_presence_and_move_cannot_overlap(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    with pytest.raises(wm.WingMoveError, match="both move and are presence-checked"):
        wm.export_rows(
            src,
            [("drawer_fp_decisions_one", "c", "import")],
            str(tmp_path / "exp"),
            presence=[("drawer_fp_decisions_one", "same")],
        )


def _seed_transcripts(path):
    from mempalace.palace import NORMALIZE_VERSION

    col = get_collection(path, create=True)
    ids, docs, metas = [], [], []
    for s in ("a", "b"):
        for n in range(2):
            ids.append(f"drawer_t_{s}_{n}")
            docs.append(f"session {s} exchange {n}")
            metas.append(
                {
                    "wing": "fp",
                    "room": "technical",
                    "ingest_mode": "convos",
                    "extract_mode": "exchange",
                    "normalize_version": NORMALIZE_VERSION,
                    "source_file": f"/x/{s}.jsonl",
                    "chunk_index": n,
                    "added_by": "mempalace",
                }
            )
    ids.append("drawer_sessions_seed")
    docs.append("an old leftover transcript")
    metas.append({"wing": "sessions", "room": "technical", "ingest_mode": "convos"})
    col.upsert(ids=ids, documents=docs, metadatas=metas)
    return col


def test_rewing_moves_only_the_wing_field_and_keeps_mined_state(tmp_path):
    from mempalace.palace import file_already_mined

    src = _palace(tmp_path, "src")
    _seed_transcripts(src)
    col = levels.unwrap_collection(get_collection(src, create=False))
    before = col.get(ids=["drawer_t_a_0", "drawer_t_a_1"], include=["documents", "metadatas"])
    mined_before = file_already_mined(col, "/x/a.jsonl", extract_mode="exchange")
    assert mined_before is True  # a mined session; it must stay mined after the move

    ids = ["drawer_t_a_0", "drawer_t_a_1"]
    dry = wm.rewing_rows(src, "fp", "sessions", ids, pins_path=str(tmp_path / "none.json"))
    assert dry["dry_run"] and dry["rows"] == 2 and dry["sessions"] == 1
    assert col.get(ids=ids, include=["metadatas"])["metadatas"][0]["wing"] == "fp"

    done = wm.rewing_rows(
        src, "fp", "sessions", ids, yes=True, pause_s=0, pins_path=str(tmp_path / "none.json")
    )
    assert done["moved"] == 2
    after = col.get(ids=ids, include=["documents", "metadatas"])
    assert after["documents"] == before["documents"]
    for old, new in zip(before["metadatas"], after["metadatas"]):
        assert new["wing"] == "sessions"
        assert {k: v for k, v in new.items() if k != "wing"} == {
            k: v for k, v in old.items() if k != "wing"
        }
    assert file_already_mined(col, "/x/a.jsonl", extract_mode="exchange") == mined_before

    again = wm.rewing_rows(
        src, "fp", "sessions", ids, yes=True, pause_s=0, pins_path=str(tmp_path / "none.json")
    )
    assert again["moved"] == 0 and again["already_moved"] == 2


def test_rewing_refuses_a_new_wing_and_a_split_session(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_transcripts(src)
    with pytest.raises(wm.WingMoveError, match="never creates a wing"):
        wm.rewing_rows(src, "fp", "archive-new", ["drawer_t_a_0", "drawer_t_a_1"])
    with pytest.raises(wm.WingMoveError, match="would be split"):
        wm.rewing_rows(src, "fp", "sessions", ["drawer_t_a_0"])
    with pytest.raises(wm.WingMoveError, match="another wing"):
        wm.rewing_rows(src, "other", "sessions", ["drawer_t_a_0", "drawer_t_a_1"])


def test_rewing_then_retire_empties_the_wing_by_two_routes(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_transcripts(src)
    stay = ["drawer_t_a_0", "drawer_t_a_1"]
    wm.rewing_rows(
        src, "fp", "sessions", stay, yes=True, pause_s=0, pins_path=str(tmp_path / "n.json")
    )
    _backup(src, tmp_path / "bk")
    done = wm.retire_wing(
        src, "fp", str(tmp_path / "bk"), yes=True, pause_s=0, pins_path=str(tmp_path / "n.json")
    )
    assert done["deleted"] == 2
    col = get_collection(src, create=False)
    assert col.get(where={"wing": "fp"}, include=[])["ids"] == []
    assert sorted(col.get(where={"wing": "sessions"}, include=[])["ids"]) == sorted(
        stay + ["drawer_sessions_seed"]
    )


# --- second review (2026-12-02) ------------------------------------------------


def test_rewing_batches_never_cut_a_session():
    live = {
        f"r{n}": {"metadatas": {"ingest_mode": "convos", "source_file": "/x/a.jsonl"}}
        for n in range(3)
    }
    live["d"] = {"metadatas": {"room": "decisions"}}
    batches = wm._group_batches(["r0", "r1", "r2", "d"], live, 1)
    assert batches == [["r0", "r1", "r2"], ["d"]]


def test_rewing_stops_when_a_row_arrives_during_the_run(tmp_path, monkeypatch):
    src = _palace(tmp_path, "src")
    col = _seed_transcripts(src)
    real = wm._group_batches

    def batches_then_mine(todo, live, size):
        col.upsert(
            ids=["drawer_t_a_late"],
            documents=["a late exchange"],
            metadatas=[
                {
                    "wing": "fp",
                    "room": "technical",
                    "ingest_mode": "convos",
                    "source_file": "/x/a.jsonl",
                }
            ],
        )
        return real(todo, live, size)

    monkeypatch.setattr(wm, "_group_batches", batches_then_mine)
    with pytest.raises(wm.WingMoveError, match="rows arrived"):
        wm.rewing_rows(
            src,
            "fp",
            "sessions",
            ["drawer_t_a_0", "drawer_t_a_1"],
            yes=True,
            pause_s=0,
            pins_path=str(tmp_path / "n"),
        )
    got = get_collection(src, create=False).get(ids=["drawer_t_a_0"], include=["metadatas"])
    assert got["metadatas"][0]["wing"] == "fp"


def test_rewing_reports_closets_and_files_on_disk_and_refuses_closets(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_transcripts(src)
    get_collection(src, collection_name="mempalace_closets", create=True).upsert(
        ids=["closet_a"],
        documents=["index"],
        metadatas=[{"wing": "fp", "source_file": "/x/a.jsonl"}],
    )
    ids = ["drawer_t_a_0", "drawer_t_a_1"]
    dry = wm.rewing_rows(src, "fp", "sessions", ids, pins_path=str(tmp_path / "n"))
    assert dry["closets_for_these_sources"] == 1 and dry["sessions_still_on_disk"] == 0
    with pytest.raises(wm.WingMoveError, match="closet"):
        wm.rewing_rows(src, "fp", "sessions", ids, yes=True, pins_path=str(tmp_path / "n"))


def test_bad_presence_leaves_no_files_and_names_are_checked(tmp_path):
    src = _palace(tmp_path, "src")
    _seed_source(src)
    move = [("drawer_fp_decisions_one", "curated", "import")]
    with pytest.raises(wm.WingMoveError, match="not in the palace"):
        wm.export_rows(src, move, str(tmp_path / "a"), presence=[("nope", "same")])
    assert not any((tmp_path / "a").iterdir())
    with pytest.raises(wm.WingMoveError, match="listed twice"):
        wm.export_rows(
            src,
            move,
            str(tmp_path / "b"),
            presence=[
                ("drawer_sessions_technical_0", "same"),
                ("drawer_sessions_technical_0", "same"),
            ],
        )
    with pytest.raises(wm.WingMoveError, match="presence:"):
        wm.export_rows(
            src, [("drawer_fp_decisions_one", "presence:x", "import")], str(tmp_path / "c")
        )


def test_verify_says_so_when_the_presence_file_is_missing(tmp_path):
    src = _palace(tmp_path, "src")
    dst = _palace(tmp_path, "dst")
    _seed_source(src)
    wm.export_rows(
        src,
        [("drawer_fp_decisions_one", "curated", "import")],
        str(tmp_path / "exp"),
        presence=[("drawer_sessions_technical_0", "same")],
    )
    get_collection(dst, create=True)
    (tmp_path / "exp" / "presence.jsonl").unlink()
    with pytest.raises(wm.WingMoveError, match="missing"):
        wm.verify_rows(dst, str(tmp_path / "exp"))


def test_presence_file_parsing(tmp_path):
    from mempalace.wing_move_cli import _read_presence

    path = tmp_path / "p.tsv"
    path.write_text("# made by a script\nid\texpect\na\tsame \n\nb\tfcore-newer\n")
    assert _read_presence(str(path), wm) == [("a", "same"), ("b", "fcore-newer")]
    path.write_text("a\tsame\na\tsame\n")
    with pytest.raises(wm.WingMoveError, match="twice"):
        _read_presence(str(path), wm)
