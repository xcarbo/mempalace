import json
import os
import tempfile
import shutil
import time
from pathlib import Path

import chromadb
import pytest

from mempalace.convo_miner import (
    _is_ai_tool_path,
    _register_file,
    _resolve_wing,
    mine_convos,
)
from mempalace.palace import (
    NORMALIZE_VERSION,
    MineAlreadyRunning,
    file_already_mined,
    prefetch_mined_set,
)


def test_convo_mining():
    tmpdir = tempfile.mkdtemp()
    with open(os.path.join(tmpdir, "chat.txt"), "w") as f:
        f.write(
            "> What is memory?\nMemory is persistence.\n\n> Why does it matter?\nIt enables continuity.\n\n> How do we build it?\nWith structured storage.\n"
        )

    palace_path = os.path.join(tmpdir, "palace")
    mine_convos(tmpdir, palace_path, wing="test_convos")

    client = chromadb.PersistentClient(path=palace_path)
    col = client.get_collection("mempalace_drawers")
    assert col.count() >= 2

    # Verify search works
    results = col.query(query_texts=["memory persistence"], n_results=1)
    assert len(results["documents"][0]) > 0

    shutil.rmtree(tmpdir, ignore_errors=True)


SHARED_EXCHANGES = (
    "> What is memory?\nMemory is persistence.\n\n"
    "> Why does it matter?\nIt enables continuity.\n\n"
    "> How do we build it?\nWith structured storage.\n"
)


def test_mine_convos_content_dedup_skips_cross_file_duplicates(capsys):
    """Fork/resume copies conversation history into a new file; each copy is
    'never mined before' so file idempotency cannot see it (measured
    2026-08-08: 16,384 surplus duplicate rows). The content-hash gate must
    store each exchange once per wing and record lineage for the skips."""
    tmpdir = tempfile.mkdtemp()
    try:
        # a_parent holds 3 exchanges; b_fork is a fork: same 3 + 1 unique.
        (Path(tmpdir) / "a_parent.txt").write_text(SHARED_EXCHANGES)
        (Path(tmpdir) / "b_fork.txt").write_text(
            SHARED_EXCHANGES + "\n> What changed?\nThe fork added this.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        rows = col.get(include=["documents", "metadatas"])
        drawers = [
            (doc, meta)
            for doc, meta in zip(rows["documents"], rows["metadatas"])
            if (meta or {}).get("ingest_mode") == "convos"
        ]
        # 4 distinct exchanges exist; the 3 shared ones must be stored ONCE.
        assert len(drawers) == 4, f"expected 4 unique drawers, got {len(drawers)}"
        assert len({doc for doc, _ in drawers}) == 4
        # Every stored convo drawer carries its content hash for future gates.
        assert all(meta.get("content_hash") for _, meta in drawers)
        del col, client

        # Lineage: 3 skipped copies, each pointing at the canonical drawer.
        lineage_path = Path(palace_path) / "dedup_lineage.jsonl"
        assert lineage_path.exists()
        import json as _json

        records = [_json.loads(ln) for ln in lineage_path.read_text().splitlines()]
        assert len(records) == 3
        for record in records:
            assert record["duplicate_of_drawer"]
            assert record["duplicate_of_source"] != record["source_file"]

        # Both files skip on the next mine (stored rows or sentinel).
        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 2" in out
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_content_dedup_disabled_stores_all_copies(capsys, monkeypatch):
    """MEMPALACE_CONVO_DEDUP=false restores the old content-blind behaviour."""
    monkeypatch.setenv("MEMPALACE_CONVO_DEDUP", "false")
    tmpdir = tempfile.mkdtemp()
    try:
        (Path(tmpdir) / "a_parent.txt").write_text(SHARED_EXCHANGES)
        (Path(tmpdir) / "b_fork.txt").write_text(SHARED_EXCHANGES)
        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        rows = col.get(include=["metadatas"])
        convo_rows = [m for m in rows["metadatas"] if (m or {}).get("ingest_mode") == "convos"]
        assert len(convo_rows) == 6  # 3 exchanges × 2 files, no gate
        del col, client
        assert not (Path(palace_path) / "dedup_lineage.jsonl").exists()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_all_duplicate_file_registers_sentinel(capsys):
    """A file whose every chunk is a cross-file duplicate stores nothing —
    it must still get a registry sentinel so it isn't re-processed on every
    future mine."""
    tmpdir = tempfile.mkdtemp()
    try:
        (Path(tmpdir) / "a_parent.txt").write_text(SHARED_EXCHANGES)
        (Path(tmpdir) / "b_copy.txt").write_text(SHARED_EXCHANGES)
        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        for name in ("a_parent.txt", "b_copy.txt"):
            resolved = str(Path(tmpdir).resolve() / name)
            assert file_already_mined(col, resolved), f"{name} not registered"
        rows = col.get(include=["metadatas"])
        convo_rows = [m for m in rows["metadatas"] if (m or {}).get("ingest_mode") == "convos"]
        assert len(convo_rows) == 3
        del col, client

        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 2" in out
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_chrome_only_session_files_zero_drawers(capsys):
    """End-to-end pin of the abe96ede trace: a Claude Code session that is
    a bare /clear (one local-command-caveat message + one indented
    command-tag message) must produce ZERO drawers — only the registry
    sentinel — and be skipped on the next run. Before the fix it produced
    2 drawers of pure chrome."""
    import json as _json

    caveat = (
        "<local-command-caveat>Caveat: The messages below were generated by "
        "the user while running local commands. DO NOT respond to these "
        "messages or otherwise consider them in your response unless the "
        "user explicitly asks you to.</local-command-caveat>"
    )
    command = (
        "<command-name>/clear</command-name>\n"
        "            <command-message>clear</command-message>\n"
        "            <command-args></command-args>"
    )
    tmpdir = tempfile.mkdtemp()
    try:
        with open(os.path.join(tmpdir, "session.jsonl"), "w") as f:
            f.write(_json.dumps({"type": "mode", "mode": "normal"}) + "\n")
            f.write(
                _json.dumps({"type": "user", "message": {"role": "user", "content": caveat}}) + "\n"
            )
            f.write(
                _json.dumps({"type": "user", "message": {"role": "user", "content": command}})
                + "\n"
            )

        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        rows = col.get(include=["metadatas"])
        non_sentinel = [m for m in rows["metadatas"] if (m or {}).get("ingest_mode") != "registry"]
        assert non_sentinel == [], f"chrome-only session filed drawers: {non_sentinel}"

        # Sentinel present, so the next mine skips the file entirely.
        resolved = str(Path(tmpdir).resolve() / "session.jsonl")
        assert file_already_mined(col, resolved)
        del col, client

        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 1" in out
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_keeps_claude_reply_text_after_horizontal_rule(capsys):
    """A Claude Code reply with a ``---`` rule mid-reply is filed verbatim.

    The exchange chunker used to end the response at the rule and drop every
    line up to the next user turn, so the second half of the reply never
    reached the palace (upstream #2591).
    """
    reply = (
        "Here is the plan for the release.\n\n"
        "1. Freeze the branch.\n"
        "2. Run the full suite.\n\n"
        "---\n\n"
        "## After the rule\n\n"
        "AFTER_RULE_MARKER: tag the commit, publish the wheel, then post the notes."
    )
    turns = [
        ("user", "How do we cut the release?"),
        ("assistant", reply),
        ("user", "And if it breaks?"),
        ("assistant", "Yank the release and repoint latest to the previous tag."),
        ("user", "Who writes the changelog?"),
        ("assistant", "Whoever merged the last feature curates it by theme."),
    ]
    tmpdir = tempfile.mkdtemp()
    try:
        with open(os.path.join(tmpdir, "session.jsonl"), "w") as f:
            for role, text in turns:
                content = text if role == "user" else [{"type": "text", "text": text}]
                f.write(
                    json.dumps({"type": role, "message": {"role": role, "content": content}}) + "\n"
                )

        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        resolved = str(Path(tmpdir).resolve() / "session.jsonl")
        docs = col.get(where={"source_file": resolved}, include=["documents"])["documents"]
        assert any(reply in d for d in docs), docs
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_does_not_reprocess_short_files(capsys):
    """A file shorter than MIN_CHUNK_SIZE is filed, not dropped, and skipped on re-run."""
    tmpdir = tempfile.mkdtemp()
    try:
        # A file too short to produce any chunks
        with open(os.path.join(tmpdir, "tiny.txt"), "w") as f:
            f.write("hi")

        palace_path = os.path.join(tmpdir, "palace")

        # First run -- file is processed (sentinel written)
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()  # drain output

        # Verify sentinel was written (resolve path -- macOS /var -> /private/var)
        resolved_file = str(Path(tmpdir).resolve() / "tiny.txt")
        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        assert file_already_mined(col, resolved_file)
        stored = col.get(where={"source_file": resolved_file}, include=["documents"])
        assert "hi" in stored["documents"]

        # Second run -- file should be skipped
        mine_convos(tmpdir, palace_path, wing="test")
        out2 = capsys.readouterr().out
        assert "Files skipped (already filed): 1" in out2
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_does_not_reprocess_empty_chunk_files(capsys):
    """Files that normalize but produce 0 exchange chunks get a sentinel."""
    tmpdir = tempfile.mkdtemp()
    try:
        # Content long enough to pass MIN_CHUNK_SIZE but with no exchange markers
        # (no "> " lines), so chunk_exchanges returns []
        with open(os.path.join(tmpdir, "no_exchanges.txt"), "w") as f:
            f.write("This is a plain paragraph without any exchange markers. " * 5)

        palace_path = os.path.join(tmpdir, "palace")

        mine_convos(tmpdir, palace_path, wing="test")
        mine_convos(tmpdir, palace_path, wing="test")
        out2 = capsys.readouterr().out
        assert "Files skipped (already filed): 1" in out2
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_allows_general_after_exchange(capsys):
    """A transcript mined as exchange can later be mined as general memories."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "chat.txt"
        convo_path.write_text(
            "> What did we decide?\n"
            "We decided to use SQLite because it keeps the local setup simple.\n\n"
            "> What broke?\n"
            "The search failed because the old index was stale, and the fix was rebuild.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")

        mine_convos(tmpdir, palace_path, wing="test", extract_mode="exchange")
        capsys.readouterr()
        mine_convos(tmpdir, palace_path, wing="test", extract_mode="general")
        out = capsys.readouterr().out

        assert "Files skipped (already filed): 0" in out

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        resolved = str(Path(tmpdir).resolve() / "chat.txt")
        rows = col.get(where={"source_file": resolved}, include=["metadatas"])
        modes = {meta.get("extract_mode") for meta in rows["metadatas"]}
        assert {"exchange", "general"} <= modes
        assert any(drawer_id.startswith("drawer_test_decision_") for drawer_id in rows["ids"])
        del col, client
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_rebuilds_stale_drawers_after_schema_bump(capsys):
    """When stored drawers have an older normalize_version, the next mine
    silently purges them and refiles — no manual erase required.

    This is what makes the strip_noise upgrade apply to existing corpora:
    users just run `mempalace mine` again and old noise-filled drawers get
    replaced with clean ones."""
    from mempalace.palace import NORMALIZE_VERSION

    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "chat.txt"
        convo_path.write_text(
            "> What is memory?\nMemory is persistence.\n\n"
            "> Why does it matter?\nIt enables continuity.\n\n"
            "> How do we build it?\nWith structured storage.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")

        # First mine — stamps drawers with NORMALIZE_VERSION
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        resolved = str(Path(tmpdir).resolve() / "chat.txt")
        first_pass = col.get(where={"source_file": resolved})
        first_ids = set(first_pass["ids"])
        assert first_ids, "first mine should produce drawers"
        for meta in first_pass["metadatas"]:
            assert meta.get("normalize_version") == NORMALIZE_VERSION

        # Simulate pre-v2 drawers: rewrite metadata to an older version,
        # and replace content with "noise" so we can see it get cleaned up.
        stale_metas = []
        for meta in first_pass["metadatas"]:
            stale = dict(meta)
            stale["normalize_version"] = 1
            stale_metas.append(stale)
        col.update(
            ids=list(first_pass["ids"]),
            documents=["STALE NOISE"] * len(first_pass["ids"]),
            metadatas=stale_metas,
        )
        # Add an extra orphan drawer that should also be purged.
        col.add(
            ids=["orphan_drawer"],
            documents=["OLD ORPHAN"],
            metadatas=[
                {
                    "wing": "test",
                    "room": "default",
                    "source_file": resolved,
                    "chunk_index": 999,
                    "normalize_version": 1,
                    "ingest_mode": "convos",
                    "extract_mode": "exchange",
                }
            ],
        )
        del col, client

        # Second mine — version gate should trigger rebuild
        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 0" in out, (
            "stale drawers should force a rebuild, not a skip"
        )

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        rebuilt = col.get(where={"source_file": resolved})
        # Orphan is gone
        assert "orphan_drawer" not in rebuilt["ids"]
        # No stale content survived
        assert all("STALE NOISE" not in d for d in rebuilt["documents"])
        assert all("OLD ORPHAN" not in d for d in rebuilt["documents"])
        # All rebuilt drawers carry the current version
        for meta in rebuilt["metadatas"]:
            assert meta.get("normalize_version") == NORMALIZE_VERSION
        del col, client
        # The rebuild replaced conversation text, so it journaled every word
        # first (upstream 1c65c691).
        from mempalace.revisions import load_drawer_revisions

        journaled = load_drawer_revisions(palace_path)
        assert {r["drawer_id"] for r in journaled} == first_ids | {"orphan_drawer"}
        assert {r["content"] for r in journaled} == {"STALE NOISE", "OLD ORPHAN"}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _hold_palace_lock_in_child(palace_path, ready_flag, release_flag):
    """Acquire mine_palace_lock in a child process and hold until signalled.

    Cannot use threads because mine_palace_lock is intentionally re-entrant
    within a single thread (so ChromaCollection write methods can compose
    with miner.mine() without self-deadlock). The convos concurrency
    guarantee is across processes / threads, so the test has to mirror that.
    """
    import os as _os
    import time as _time

    from mempalace.palace import mine_palace_lock as _mpl

    with _mpl(palace_path):
        open(ready_flag, "w").close()
        for _ in range(500):
            if _os.path.exists(release_flag):
                return
            _time.sleep(0.01)


def test_mine_convos_refuses_concurrent_run_against_same_palace(tmp_path, monkeypatch):
    """A second `mine_convos` against a palace currently being mined must
    raise MineAlreadyRunning, not stack up as a waiter that drives parallel
    ChromaDB writes. Mirrors the guarantee already given by `miner.mine`
    (see test_palace_locks.py) for the convos code path.
    """
    import multiprocessing
    import time

    monkeypatch.setenv("HOME", str(tmp_path))
    convo_dir = tmp_path / "convos"
    convo_dir.mkdir()
    (convo_dir / "chat.txt").write_text("> q1\nshort answer.\n\n> q2\nanother short answer.\n")
    palace_path = str(tmp_path / "palace")
    ready_flag = str(tmp_path / "ready")
    release_flag = str(tmp_path / "release")

    ctx = multiprocessing.get_context("spawn")
    holder = ctx.Process(
        target=_hold_palace_lock_in_child,
        args=(palace_path, ready_flag, release_flag),
    )
    holder.start()
    try:
        # Wait for the child to actually hold the lock before we attempt
        # to acquire from this process.
        for _ in range(500):
            if os.path.exists(ready_flag):
                break
            time.sleep(0.01)
        assert os.path.exists(ready_flag), "child never acquired palace lock"

        with pytest.raises(MineAlreadyRunning):
            mine_convos(str(convo_dir), palace_path, wing="test")
    finally:
        open(release_flag, "w").close()
        holder.join(timeout=10)
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=5)


def test_mine_convos_dry_run_bypasses_palace_lock(tmp_path, monkeypatch):
    """Dry-run never writes to the palace, so it must coexist with a live
    mine instead of being blocked by the per-palace flock.
    """
    import multiprocessing
    import time

    monkeypatch.setenv("HOME", str(tmp_path))
    convo_dir = tmp_path / "convos"
    convo_dir.mkdir()
    (convo_dir / "chat.txt").write_text("> q1\nshort answer.\n\n> q2\nanother short answer.\n")
    palace_path = str(tmp_path / "palace")
    ready_flag = str(tmp_path / "ready_dry")
    release_flag = str(tmp_path / "release_dry")

    ctx = multiprocessing.get_context("spawn")
    holder = ctx.Process(
        target=_hold_palace_lock_in_child,
        args=(palace_path, ready_flag, release_flag),
    )
    holder.start()
    try:
        for _ in range(500):
            if os.path.exists(ready_flag):
                break
            time.sleep(0.01)
        assert os.path.exists(ready_flag), "child never acquired palace lock"

        # Must not raise — dry-run skips the lock entirely.
        mine_convos(str(convo_dir), palace_path, wing="test", dry_run=True)
    finally:
        open(release_flag, "w").close()
        holder.join(timeout=10)
        if holder.is_alive():
            holder.terminate()
            holder.join(timeout=5)


# ── _is_ai_tool_path / _resolve_wing — wing_api auto-routing ───────────
#
# When a user runs `mempalace mine --mode convos` against a directory
# inside a known AI-tool storage path (Claude Code's
# ~/.claude/projects/, OpenAI Codex's ~/.codex/, Google Gemini CLI's
# ~/.gemini/), the wing auto-defaults to "wing_api" rather than the
# directory basename. This keeps API-sourced conversations grouped
# under a single dedicated wing for visibility and privacy isolation.
#
# Explicit user-passed --wing always wins. Unrelated directories use
# the existing basename fallback unchanged.


def test_is_ai_tool_path_claude_projects_subdir(tmp_path):
    """A subdirectory inside ~/.claude/projects/ is an AI tool path."""
    target = tmp_path / ".claude" / "projects" / "-Users-test-myapp"
    target.mkdir(parents=True)
    assert _is_ai_tool_path(target) is True


def test_is_ai_tool_path_claude_projects_root(tmp_path):
    """The ~/.claude/projects/ directory itself is an AI tool path."""
    target = tmp_path / ".claude" / "projects"
    target.mkdir(parents=True)
    assert _is_ai_tool_path(target) is True


def test_is_ai_tool_path_codex_root(tmp_path):
    target = tmp_path / ".codex"
    target.mkdir()
    assert _is_ai_tool_path(target) is True


def test_is_ai_tool_path_codex_sessions(tmp_path):
    """Codex stores sessions under ~/.codex/sessions/YYYY/MM/DD/."""
    target = tmp_path / ".codex" / "sessions" / "2026" / "04" / "26"
    target.mkdir(parents=True)
    assert _is_ai_tool_path(target) is True


def test_is_ai_tool_path_gemini_root(tmp_path):
    target = tmp_path / ".gemini"
    target.mkdir()
    assert _is_ai_tool_path(target) is True


def test_is_ai_tool_path_gemini_chats(tmp_path):
    """Gemini stores sessions under ~/.gemini/tmp/<hash>/chats/."""
    target = tmp_path / ".gemini" / "tmp" / "abc123" / "chats"
    target.mkdir(parents=True)
    assert _is_ai_tool_path(target) is True


def test_is_ai_tool_path_dotclaude_without_projects_not_matched(tmp_path):
    """`.claude/` alone (without `/projects`) is the settings dir, not a
    conversation source — it MUST NOT auto-route to wing_api."""
    target = tmp_path / ".claude"
    target.mkdir()
    assert _is_ai_tool_path(target) is False


def test_is_ai_tool_path_unrelated_directory(tmp_path):
    target = tmp_path / "Documents" / "myproject"
    target.mkdir(parents=True)
    assert _is_ai_tool_path(target) is False


def test_is_ai_tool_path_substring_no_false_positive(tmp_path):
    """A directory NAMED like `.gemini-backup` or `.codex-archive` is NOT
    a real AI tool path. We use exact-segment match, not substring."""
    a = tmp_path / ".gemini-backup"
    a.mkdir()
    b = tmp_path / ".codex-archive"
    b.mkdir()
    assert _is_ai_tool_path(a) is False
    assert _is_ai_tool_path(b) is False


def test_resolve_wing_explicit_wins_over_auto_detection(tmp_path):
    """User-passed --wing always wins, even on an AI tool path."""
    target = tmp_path / ".claude" / "projects" / "-Users-x"
    target.mkdir(parents=True)
    assert _resolve_wing(target, wing="my_custom_wing") == "my_custom_wing"


def test_resolve_wing_claude_projects_auto_routes_to_wing_api(tmp_path):
    target = tmp_path / ".claude" / "projects" / "-Users-test-myapp"
    target.mkdir(parents=True)
    assert _resolve_wing(target, wing=None) == "wing_api"


def test_resolve_wing_codex_auto_routes_to_wing_api(tmp_path):
    target = tmp_path / ".codex" / "sessions" / "2026"
    target.mkdir(parents=True)
    assert _resolve_wing(target, wing=None) == "wing_api"


def test_resolve_wing_gemini_auto_routes_to_wing_api(tmp_path):
    target = tmp_path / ".gemini" / "tmp" / "abc" / "chats"
    target.mkdir(parents=True)
    assert _resolve_wing(target, wing=None) == "wing_api"


def test_resolve_wing_unrelated_dir_uses_basename_fallback(tmp_path):
    """Existing behavior preserved: arbitrary directories use the
    sanitized basename as the wing."""
    target = tmp_path / "MyProject Folder"
    target.mkdir()
    # Spaces become underscores, hyphens become underscores, lowercased.
    assert _resolve_wing(target, wing=None) == "myproject_folder"


def test_resolve_wing_empty_string_treated_as_no_wing(tmp_path):
    """An empty string for wing should behave like None — fall through to
    auto-detection / basename. Mirrors the original `if not wing:` guard."""
    target = tmp_path / ".gemini" / "tmp"
    target.mkdir(parents=True)
    assert _resolve_wing(target, wing="") == "wing_api"


def test_mine_convos_limit_skips_already_mined(capsys):
    """--limit N counts only new work, not already-mined skips (#1535)."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_text = (
            "> What is topic {i}?\n"
            "Topic {i} is about something important and interesting enough "
            "to produce at least one exchange chunk for the test.\n\n"
            "> Tell me more about topic {i}.\n"
            "Sure, topic {i} has many facets worth exploring in detail.\n"
        )
        for i in range(4):
            with open(os.path.join(tmpdir, f"chat_{i}.txt"), "w") as f:
                f.write(convo_text.format(i=i))

        palace_path = os.path.join(tmpdir, "palace")

        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        for i in range(4, 7):
            with open(os.path.join(tmpdir, f"chat_{i}.txt"), "w") as f:
                f.write(convo_text.format(i=i))

        mine_convos(tmpdir, palace_path, wing="test", limit=2)
        out = capsys.readouterr().out

        assert "Files processed: 2" in out
        assert "Drawers filed:" in out
        for line in out.split("\n"):
            if "Drawers filed:" in line:
                filed = int(line.split(":")[1].strip())
                assert filed > 0, f"limit=2 should mine new files, got {filed}"
                break
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── mtime-aware re-mining ────────────────────────────────────────────
#
# Conversation transcripts are NOT immutable: a Claude Code session keeps
# appending to its own file while active, and /compact or /clear can
# rewrite one in place. These tests cover the fix -- convo mining used to
# treat "we've seen this source_file before" as sufficient to skip it
# forever (transcripts were assumed immutable), silently missing content
# appended after the first mine.


def test_mine_convos_reprocesses_when_file_grows(capsys):
    """A session file that grows after being mined must be picked up on
    the next mine, not skipped forever."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "session.txt"
        convo_path.write_text(
            "> What is the plan?\nStart with the schema, then the API.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")

        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        # Simulate the session being extended: real content added, mtime
        # bumped forward (avoids same-second mtime resolution flakiness).
        convo_path.write_text(
            "> What is the plan?\nStart with the schema, then the API.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n\n"
            "> UNIQUE_GROWN_SESSION_MARKER, did we resolve it?\n"
            "Yes, resolved by locking the migration order explicitly.\n"
        )
        future = time.time() + 60
        os.utime(convo_path, (future, future))

        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 1" not in out

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        docs = col.get(include=["documents"])["documents"]
        assert any("UNIQUE_GROWN_SESSION_MARKER" in d for d in docs), (
            "grown session content was not picked up on re-mine"
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_unchanged_file_still_skipped(capsys):
    """A file whose content and mtime are unchanged must still be skipped
    -- the mtime check must not defeat the existing skip-on-unchanged
    optimization."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "session.txt"
        convo_path.write_text(
            "> What is the plan?\nStart with the schema, then the API.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")

        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 1" in out
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_grown_file_purges_stale_drawers_not_additive(capsys):
    """Re-mining a grown file must not leave duplicate/stale drawers behind
    -- purge-then-insert, not additive accumulation. Checks content
    directly (a drawer count comparison is fragile: ChromaDB collections
    can carry non-drawer bookkeeping rows unrelated to this behavior)."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "session.txt"
        convo_path.write_text(
            "> What is the plan?\nUNIQUE_ORIGINAL_EXCHANGE_MARKER here.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")

        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        convo_path.write_text(
            "> What is the plan?\nUNIQUE_ORIGINAL_EXCHANGE_MARKER here.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n\n"
            "> One more exchange?\nUNIQUE_NEW_EXCHANGE_MARKER here.\n"
        )
        future = time.time() + 60
        os.utime(convo_path, (future, future))
        mine_convos(tmpdir, palace_path, wing="test")
        capsys.readouterr()

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        docs = col.get(include=["documents"])["documents"]

        original_hits = sum(1 for d in docs if "UNIQUE_ORIGINAL_EXCHANGE_MARKER" in d)
        new_hits = sum(1 for d in docs if "UNIQUE_NEW_EXCHANGE_MARKER" in d)
        assert original_hits == 1, (
            f"original exchange duplicated across re-mine: {original_hits} copies"
        )
        assert new_hits == 1, f"new exchange should appear exactly once, got {new_hits}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_skips_same_content_under_new_filename(capsys):
    """Re-exporting the same conversation from Claude/ChatGPT under a new
    filename (fresh export bundle, regenerated slug, etc.) must not create
    a duplicate set of drawers -- only the exact-new content should file."""
    tmpdir = tempfile.mkdtemp()
    try:
        transcript = (
            "> What is the plan?\nStart with the schema, then the API.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        (Path(tmpdir) / "export_2026-01-01.txt").write_text(transcript)
        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        count_after_first = col.count()
        assert count_after_first >= 2

        # Simulate a later export: the same conversation lands under a new
        # filename, alongside one genuinely new conversation.
        (Path(tmpdir) / "export_2026-02-01.txt").write_text(transcript)
        (Path(tmpdir) / "export_2026-02-01_new.txt").write_text(
            "> What's next?\nUNIQUE_SECOND_EXPORT_MARKER covers the new work.\n"
        )
        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "duplicate of export_2026-01-01.txt" in out

        col = client.get_collection("mempalace_drawers")
        docs = col.get(include=["documents"])["documents"]
        dup_hits = sum(1 for d in docs if "Migration ordering is the main one" in d)
        assert dup_hits == 1, f"duplicate transcript re-filed: {dup_hits} copies"
        assert any("UNIQUE_SECOND_EXPORT_MARKER" in d for d in docs)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _privacy_export_bundle(conversations):
    """Build a Claude.ai privacy-export-shaped JSON payload: an array of
    conversation objects, each with its own chat_messages list."""
    return [
        {
            "chat_messages": [
                {"sender": "human", "text": turn}
                if i % 2 == 0
                else {"sender": "assistant", "text": turn}
                for i, turn in enumerate(turns)
            ]
        }
        for turns in conversations
    ]


def test_mine_convos_skips_same_conversation_within_re_exported_bundle(capsys):
    """A Claude.ai privacy export bundles every conversation into one JSON
    file. Re-exporting that bundle under a new filename with one additional
    conversation must not re-file the conversations that didn't change --
    hashing the whole bundle would change the file-level hash the moment
    any conversation is added, hiding the ones that are still duplicates.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        convo_a = ["What is the plan?", "CONVO_A_MARKER: start with the schema."]
        convo_b = ["Any risks?", "CONVO_B_MARKER: migration ordering is the main one."]
        convo_c = ["What's next?", "CONVO_C_MARKER: covers the new work."]

        bundle1 = _privacy_export_bundle([convo_a, convo_b])
        (Path(tmpdir) / "export_2026-01-01.json").write_text(json.dumps(bundle1))

        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        docs_after_first = col.get(include=["documents"])["documents"]
        assert any("CONVO_A_MARKER" in d for d in docs_after_first)
        assert any("CONVO_B_MARKER" in d for d in docs_after_first)

        # Re-export: same two conversations plus one genuinely new one, all
        # under a fresh filename (as a real re-export from Claude would do).
        bundle2 = _privacy_export_bundle([convo_a, convo_b, convo_c])
        (Path(tmpdir) / "export_2026-02-01.json").write_text(json.dumps(bundle2))

        mine_convos(tmpdir, palace_path, wing="test")

        col = client.get_collection("mempalace_drawers")
        docs = col.get(include=["documents"])["documents"]
        a_hits = sum(1 for d in docs if "CONVO_A_MARKER" in d)
        b_hits = sum(1 for d in docs if "CONVO_B_MARKER" in d)
        c_hits = sum(1 for d in docs if "CONVO_C_MARKER" in d)
        assert a_hits == 1, f"conversation A re-filed from the updated bundle: {a_hits} copies"
        assert b_hits == 1, f"conversation B re-filed from the updated bundle: {b_hits} copies"
        assert c_hits >= 1, "new conversation C was not filed at all"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_content_dedup_is_scoped_per_wing():
    """Mining the same transcript content into a second wing must file real
    drawers there, not just the registry sentinel -- the content-hash map
    is a dedup signal within a wing, not a cross-wing "already have this
    content anywhere" gate.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        transcript = (
            "> What is the plan?\nStart with the schema, then the API.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        dir_a = Path(tmpdir) / "wing_a_src"
        dir_b = Path(tmpdir) / "wing_b_src"
        dir_a.mkdir()
        dir_b.mkdir()
        (dir_a / "session.txt").write_text(transcript)
        (dir_b / "session.txt").write_text(transcript)

        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(str(dir_a), palace_path, wing="wing_a")
        mine_convos(str(dir_b), palace_path, wing="wing_b")

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        wing_b_docs = col.get(where={"wing": "wing_b"}, include=["documents", "metadatas"])
        real_drawers = [
            d
            for d, m in zip(wing_b_docs["documents"], wing_b_docs["metadatas"])
            if m.get("room") != "_registry"
        ]
        assert real_drawers, (
            "wing_b holds only the registry sentinel -- content dedup leaked across wings"
        )
        assert any("Migration ordering is the main one" in d for d in real_drawers)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_prefetch_mined_set_returns_stored_mtime():
    """prefetch_mined_set's dict carries each source_file's stored mtime,
    not just membership."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "session.txt"
        convo_path.write_text(
            "> What is the plan?\nStart with the schema, then the API.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        palace_path = os.path.join(tmpdir, "palace")
        mine_convos(tmpdir, palace_path, wing="test")

        resolved_file = str(convo_path.resolve())
        actual_mtime = os.path.getmtime(resolved_file)

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        mined = prefetch_mined_set(col, extract_mode="exchange")

        assert resolved_file in mined
        assert mined[resolved_file] is not None
        assert abs(mined[resolved_file] - actual_mtime) < 0.001
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_prefetch_mined_set_none_for_drawer_without_stored_mtime():
    """A drawer written before source_mtime existed (or with getmtime
    failure at write time) must surface as None, not be silently absent --
    None must be treated as stale by callers, not as 'unknown, assume ok'."""
    tmpdir = tempfile.mkdtemp()
    try:
        palace_path = os.path.join(tmpdir, "palace")
        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_or_create_collection("mempalace_drawers")
        col.upsert(
            ids=["drawer_legacy_1"],
            documents=["legacy content with no source_mtime field"],
            metadatas=[
                {
                    "wing": "test",
                    "room": "general",
                    "source_file": "/fake/legacy/file.txt",
                    "chunk_index": 0,
                    "extract_mode": "exchange",
                    "normalize_version": 999,  # force >= current version
                }
            ],
        )
        mined = prefetch_mined_set(col, extract_mode="exchange")
        assert "/fake/legacy/file.txt" in mined
        assert mined["/fake/legacy/file.txt"] is None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_prefetch_mined_set_omits_incomplete_chunk_total_group():
    """Mid-file partials with chunk_total must not bulk-skip the source (#2183)."""
    tmpdir = tempfile.mkdtemp()
    try:
        palace_path = os.path.join(tmpdir, "palace")
        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_or_create_collection("mempalace_drawers")
        mtime = 1_700_000_000.0
        source = "/fake/session.jsonl"
        # Only 2 of 3 expected chunks landed before a crash.
        col.upsert(
            ids=["d0", "d1"],
            documents=["chunk 0", "chunk 1"],
            metadatas=[
                {
                    "wing": "test",
                    "room": "general",
                    "source_file": source,
                    "chunk_index": 0,
                    "extract_mode": "exchange",
                    "normalize_version": NORMALIZE_VERSION,
                    "source_mtime": mtime,
                    "chunk_total": 3,
                },
                {
                    "wing": "test",
                    "room": "general",
                    "source_file": source,
                    "chunk_index": 1,
                    "extract_mode": "exchange",
                    "normalize_version": NORMALIZE_VERSION,
                    "source_mtime": mtime,
                    "chunk_total": 3,
                },
            ],
        )
        mined = prefetch_mined_set(col, extract_mode="exchange")
        assert source not in mined, (
            "prefetch_mined_set treated 2/3 chunks as fully filed — the bulk "
            "skip path would permanently strand the missing exchange (#2183)"
        )

        col.upsert(
            ids=["d2"],
            documents=["chunk 2"],
            metadatas=[
                {
                    "wing": "test",
                    "room": "general",
                    "source_file": source,
                    "chunk_index": 2,
                    "extract_mode": "exchange",
                    "normalize_version": NORMALIZE_VERSION,
                    "source_mtime": mtime,
                    "chunk_total": 3,
                }
            ],
        )
        mined = prefetch_mined_set(col, extract_mode="exchange")
        assert source in mined
        assert abs(mined[source] - mtime) < 0.001
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_mine_convos_reprocesses_legacy_drawer_without_stored_mtime(capsys):
    """A file mined before source_mtime was tracked (simulated: drawer
    written directly, no source_mtime field) must be re-mined on the next
    run, not skipped forever -- this is the one-time backfill behavior."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo_path = Path(tmpdir) / "session.txt"
        convo_path.write_text(
            "> What is the plan?\nUNIQUE_LEGACY_BACKFILL_MARKER here.\n\n"
            "> Any risks?\nMigration ordering is the main one.\n"
        )
        resolved_file = str(convo_path.resolve())
        palace_path = os.path.join(tmpdir, "palace")

        # Simulate a pre-existing drawer from before source_mtime existed.
        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_or_create_collection("mempalace_drawers")
        from mempalace.palace import NORMALIZE_VERSION

        col.upsert(
            ids=["drawer_legacy_session_1"],
            documents=["stale legacy content, no mtime field"],
            metadatas=[
                {
                    "wing": "test",
                    "room": "general",
                    "source_file": resolved_file,
                    "chunk_index": 0,
                    "extract_mode": "exchange",
                    "normalize_version": NORMALIZE_VERSION,
                }
            ],
        )
        del col, client

        mine_convos(tmpdir, palace_path, wing="test")
        out = capsys.readouterr().out
        assert "Files skipped (already filed): 1" not in out

        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_collection("mempalace_drawers")
        docs = col.get(include=["documents"])["documents"]
        assert any("UNIQUE_LEGACY_BACKFILL_MARKER" in d for d in docs)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_register_file_sentinel_includes_source_mtime():
    """The 0-chunk sentinel must stamp source_mtime too, so a file that
    later grows past the min-chunk-size floor is detected as changed
    instead of being skipped forever by the sentinel."""
    tmpdir = tempfile.mkdtemp()
    try:
        tiny_file = Path(tmpdir) / "tiny.txt"
        tiny_file.write_text("hi")
        palace_path = os.path.join(tmpdir, "palace")
        client = chromadb.PersistentClient(path=palace_path)
        col = client.get_or_create_collection("mempalace_drawers")

        _register_file(col, str(tiny_file), "test", "mempalace", "exchange")

        mined = prefetch_mined_set(col, extract_mode="exchange")
        assert str(tiny_file) in mined
        assert mined[str(tiny_file)] is not None
        assert abs(mined[str(tiny_file)] - os.path.getmtime(tiny_file)) < 0.001
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# file_conversation_exchange — canonical single-exchange write path
# ---------------------------------------------------------------------------


class _RecordingCollection:
    """Captures upsert kwargs without a real ChromaDB behind it."""

    def __init__(self):
        self.upserts = []

    def upsert(self, *, ids, documents, metadatas):
        self.upserts.append({"ids": ids, "documents": documents, "metadatas": metadatas})


def _exchange_kwargs(**overrides):
    kwargs = {
        "wing": "wing_dev",
        "room": "conversations",
        "text": "User: hi\n\nAssistant: hello",
        "source_file": "hermes-session:s1",
        "agent": "hermes",
    }
    kwargs.update(overrides)
    return kwargs


def test_file_conversation_exchange_extra_metadata_cannot_clobber_canonical():
    """The docstring promises extras are append-only — colliding keys lose.

    PR #1915 review: ``metadata.update(extra_metadata)`` let a caller
    silently overwrite ``wing`` / ``filed_at`` / etc.
    """
    from mempalace.convo_miner import file_conversation_exchange

    col = _RecordingCollection()
    file_conversation_exchange(
        col,
        **_exchange_kwargs(),
        extra_metadata={"wing": "wing_evil", "filed_at": "1970-01-01", "source": "hermes"},
    )
    meta = col.upserts[0]["metadatas"][0]
    assert meta["wing"] == "wing_dev"
    assert meta["filed_at"] != "1970-01-01"
    # Non-colliding extras still land.
    assert meta["source"] == "hermes"


def test_file_conversation_exchange_invalid_wing_falls_back_to_wing_general():
    """A bad configured wing must not drop the turn — verbatim first.

    Same validation the MCP write tools apply (sanitize_name), but with a
    wing_general fallback instead of an error: live filing losing turns
    over a config typo would violate the 100%-recall promise.
    """
    from mempalace.convo_miner import file_conversation_exchange

    col = _RecordingCollection()
    file_conversation_exchange(col, **_exchange_kwargs(wing="../escape"))
    meta = col.upserts[0]["metadatas"][0]
    assert meta["wing"] == "wing_general"
    assert col.upserts[0]["documents"] == ["User: hi\n\nAssistant: hello"]


def test_file_conversation_exchange_invalid_room_falls_back_to_conversations():
    from mempalace.convo_miner import file_conversation_exchange

    col = _RecordingCollection()
    file_conversation_exchange(col, **_exchange_kwargs(room="a/b"))
    meta = col.upserts[0]["metadatas"][0]
    assert meta["room"] == "conversations"


def _write_dry_run_transcript(path: Path) -> None:
    path.write_text(
        "> What is the plan?\n"
        "Start with the schema, then the API.\n\n"
        "> Are there any risks?\n"
        "Migration ordering is the main one.\n\n"
        "> What comes next?\n"
        "Run focused tests before the full suite.\n",
        encoding="utf-8",
    )


def test_mine_convos_dry_run_skips_unchanged_mined_file(
    tmp_path,
    capsys,
    monkeypatch,
):
    monkeypatch.setenv("HOME", str(tmp_path))

    convo_dir = tmp_path / "convos"
    convo_dir.mkdir()
    transcript = convo_dir / "session.txt"
    _write_dry_run_transcript(transcript)
    palace_path = str(tmp_path / "palace")

    mine_convos(
        str(convo_dir),
        palace_path,
        wing="original",
    )
    capsys.readouterr()

    mine_convos(
        str(convo_dir),
        palace_path,
        wing="target",
        dry_run=True,
    )
    output = capsys.readouterr().out

    assert "[DRY RUN] session.txt" not in output
    assert "Files processed: 0" in output
    assert "Files skipped (already filed): 1" in output
    assert "Drawers filed: 0" in output


def test_mine_convos_dry_run_keeps_modified_file_as_work(
    tmp_path,
    capsys,
    monkeypatch,
):
    monkeypatch.setenv("HOME", str(tmp_path))

    convo_dir = tmp_path / "convos"
    convo_dir.mkdir()
    transcript = convo_dir / "session.txt"
    _write_dry_run_transcript(transcript)
    palace_path = str(tmp_path / "palace")

    mine_convos(
        str(convo_dir),
        palace_path,
        wing="original",
    )
    capsys.readouterr()

    transcript.write_text(
        transcript.read_text(encoding="utf-8")
        + "\n> Did the plan change?\n"
        + "Yes, add a migration rollback test.\n",
        encoding="utf-8",
    )

    future = time.time() + 60
    os.utime(transcript, (future, future))

    mine_convos(
        str(convo_dir),
        palace_path,
        wing="target",
        dry_run=True,
    )
    output = capsys.readouterr().out

    assert "[DRY RUN] session.txt" in output
    assert "Files processed: 1" in output
    assert "Files skipped (already filed): 0" in output


def test_mine_convos_dry_run_missing_palace_does_not_create_it(
    tmp_path,
    capsys,
    monkeypatch,
):
    monkeypatch.setenv("HOME", str(tmp_path))

    convo_dir = tmp_path / "convos"
    convo_dir.mkdir()
    transcript = convo_dir / "session.txt"
    _write_dry_run_transcript(transcript)
    palace_path = tmp_path / "palace"

    mine_convos(
        str(convo_dir),
        str(palace_path),
        wing="target",
        dry_run=True,
    )
    output = capsys.readouterr().out

    assert "[DRY RUN] session.txt" in output
    assert "Files processed: 1" in output
    assert "Files skipped (already filed): 0" in output
    assert not palace_path.exists()


def test_mine_convos_dry_run_single_file_does_not_scan_siblings(
    tmp_path,
    capsys,
):
    selected = tmp_path / "selected.txt"
    sibling = tmp_path / "sibling.txt"

    selected.write_text(
        "> Which transcript should be mined?\n"
        "SELECTED_ONLY_MARKER belongs to the active transcript.\n\n"
        "> Should sibling files be included?\n"
        "No. Only the selected transcript should be scanned.\n",
        encoding="utf-8",
    )
    sibling.write_text(
        "> Should this sibling be mined?\n"
        "SIBLING_SHOULD_NOT_BE_MINED by the single-file invocation.\n\n"
        "> Is that important?\n"
        "Yes. It keeps hook-triggered mining narrowly scoped.\n",
        encoding="utf-8",
    )

    palace_path = tmp_path / "palace"

    mine_convos(
        str(selected),
        str(palace_path),
        wing="sessions",
        dry_run=True,
    )
    output = capsys.readouterr().out

    assert "Files:   1" in output
    assert "[DRY RUN] selected.txt" in output
    assert "sibling.txt" not in output
    assert not palace_path.exists()


_THREE_TURNS = (
    "> What is memory?\nMemory is persistence of the read.\n\n"
    "> Why does it matter?\nIt enables continuity of the read.\n\n"
    "> How do we build it?\nWith structured storage of the read.\n"
)
_LATE_APPEND = "> What landed late?\nUNIQUE_LATE_TAIL arrived after the read.\n"


def _drawers(palace):
    client = chromadb.PersistentClient(path=str(palace))
    return client.get_collection("mempalace_drawers").get(include=["documents", "metadatas"])


def test_append_after_the_read_is_mined_by_the_next_pass(tmp_path, monkeypatch):
    """#2777: text a live session appends after the read must not be skipped.

    The append lands after the miner read the file but before anything is
    stamped. The drawers then have to carry the mtime of the bytes they hold,
    so the next pass sees the file as changed and picks up the tail.
    """
    from mempalace import convo_miner

    convo = tmp_path / "chat.txt"
    convo.write_text(_THREE_TURNS, encoding="utf-8")
    real_extract = convo_miner._extract_authored_at
    appended = []

    def append_once(filepath):
        if not appended:
            appended.append(True)
            with open(convo, "a", encoding="utf-8") as f:
                f.write(_LATE_APPEND)
            stat = convo.stat()
            os.utime(convo, (stat.st_atime, stat.st_mtime + 5))
        return real_extract(filepath)

    monkeypatch.setattr(convo_miner, "_extract_authored_at", append_once)
    palace = tmp_path / "palace"
    mine_convos(str(convo), str(palace), wing="test")
    assert not any("UNIQUE_LATE_TAIL" in doc for doc in _drawers(palace)["documents"])

    mine_convos(str(convo), str(palace), wing="test")
    assert any("UNIQUE_LATE_TAIL" in doc for doc in _drawers(palace)["documents"])


def test_drawer_source_mtime_is_the_read_not_a_later_stat(tmp_path, monkeypatch):
    """The stored source_mtime comes from the fstat taken with the read."""
    convo = tmp_path / "chat.txt"
    convo.write_text(_THREE_TURNS, encoding="utf-8")
    real_mtime = convo.stat().st_mtime
    monkeypatch.setattr(os.path, "getmtime", lambda _path: real_mtime + 5000)

    palace = tmp_path / "palace"
    mine_convos(str(convo), str(palace), wing="test")

    metas = _drawers(palace)["metadatas"]
    assert metas
    for meta in metas:
        assert abs(float(meta["source_mtime"]) - real_mtime) < 0.001


def test_empty_file_sentinel_uses_the_read_mtime(tmp_path, monkeypatch):
    blank = tmp_path / "blank.txt"
    blank.write_text("   \n", encoding="utf-8")
    real_mtime = blank.stat().st_mtime
    monkeypatch.setattr(os.path, "getmtime", lambda _path: real_mtime + 5000)

    palace = tmp_path / "palace"
    mine_convos(str(blank), str(palace), wing="test")

    metas = _drawers(palace)["metadatas"]
    assert len(metas) == 1
    assert abs(float(metas[0]["source_mtime"]) - real_mtime) < 0.001


def test_duplicate_conversation_sentinel_uses_the_read_mtime(tmp_path, monkeypatch):
    """A file that is a whole-conversation twin registers with the read's mtime."""
    first = tmp_path / "first.txt"
    twin = tmp_path / "twin.txt"
    first.write_text(_THREE_TURNS, encoding="utf-8")
    twin.write_text(_THREE_TURNS, encoding="utf-8")
    real_mtime = twin.stat().st_mtime
    monkeypatch.setattr(os.path, "getmtime", lambda _path: real_mtime + 5000)

    palace = tmp_path / "palace"
    mine_convos(str(tmp_path), str(palace), wing="test", limit=0)

    resolved = str(twin.resolve())
    metas = [m for m in _drawers(palace)["metadatas"] if m["source_file"] == resolved]
    assert metas
    assert all(abs(float(m["source_mtime"]) - real_mtime) < 0.001 for m in metas)


def test_chunk_dedup_sentinel_uses_the_read_mtime(tmp_path, monkeypatch):
    """Every chunk a twin of another file: the sentinel is the only mtime stored.

    This path is ours: _handle_dedup_skips registers the file after the
    content-hash gate skipped all of its chunks.
    """
    from mempalace import convo_miner

    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text(_THREE_TURNS, encoding="utf-8")
    second.write_text(_THREE_TURNS + "\n", encoding="utf-8")
    real_mtime = second.stat().st_mtime
    monkeypatch.setattr(os.path, "getmtime", lambda _path: real_mtime + 5000)
    monkeypatch.setattr(
        convo_miner, "_split_new_and_duplicate_conversations", lambda c, *_a: ([("h", c[0])], [])
    )

    palace = tmp_path / "palace"
    mine_convos(str(tmp_path), str(palace), wing="test")

    resolved = str(second.resolve())
    metas = [m for m in _drawers(palace)["metadatas"] if m["source_file"] == resolved]
    assert [m["room"] for m in metas] == ["_registry"]
    assert abs(float(metas[0]["source_mtime"]) - real_mtime) < 0.001


def test_normalize_conversations_with_mtime_is_the_fstat_of_the_read(tmp_path):
    from mempalace.normalize import normalize_conversations_with_mtime

    convo = tmp_path / "chat.txt"
    convo.write_text(_THREE_TURNS, encoding="utf-8")
    conversations, mtime = normalize_conversations_with_mtime(str(convo))
    assert conversations == [_THREE_TURNS]
    assert mtime == convo.stat().st_mtime

    blank = tmp_path / "blank.txt"
    blank.write_text("  \n", encoding="utf-8")
    assert normalize_conversations_with_mtime(str(blank)) == ([], blank.stat().st_mtime)


def _fail_palace_reads(palace, monkeypatch, when=lambda kwargs: True):
    from mempalace.palace import get_collection

    col_type = type(get_collection(str(palace)))
    real_get = col_type.get

    def failing_get(self, *args, **kwargs):
        if when(kwargs):
            raise RuntimeError("palace read failed")
        return real_get(self, *args, **kwargs)

    monkeypatch.setattr(col_type, "get", failing_get)
    return lambda: monkeypatch.setattr(col_type, "get", real_get)


def test_convo_mine_stops_when_the_prefetch_cannot_read(tmp_path, monkeypatch):
    """#2791: a changed file is not purged and refiled on a guess."""
    from mempalace.palace import MinedSetUnavailable

    convo = tmp_path / "chat.txt"
    convo.write_text(_THREE_TURNS, encoding="utf-8")
    palace = tmp_path / "palace"
    mine_convos(str(convo), str(palace), wing="test")
    before = sorted(_drawers(palace)["ids"])

    with open(convo, "a", encoding="utf-8") as f:
        f.write(_LATE_APPEND)
    restore = _fail_palace_reads(palace, monkeypatch)
    with pytest.raises(MinedSetUnavailable):
        mine_convos(str(convo), str(palace), wing="test")
    restore()

    assert sorted(_drawers(palace)["ids"]) == before


def test_convo_mine_stops_when_the_locked_recheck_cannot_read(tmp_path, monkeypatch):
    """The per-file check under the lock raises before the purge runs."""
    from mempalace import convo_miner
    from mempalace.palace import MinedSetUnavailable

    convo = tmp_path / "chat.txt"
    convo.write_text(_THREE_TURNS, encoding="utf-8")
    palace = tmp_path / "palace"
    mine_convos(str(convo), str(palace), wing="test")
    before = sorted(_drawers(palace)["ids"])
    resolved = str(convo.resolve())

    with open(convo, "a", encoding="utf-8") as f:
        f.write(_LATE_APPEND)
    monkeypatch.setattr(convo_miner, "prefetch_mined_set", lambda *_a, **_k: {})
    restore = _fail_palace_reads(
        palace, monkeypatch, when=lambda kw: kw.get("where") == {"source_file": resolved}
    )
    with pytest.raises(MinedSetUnavailable):
        mine_convos(str(convo), str(palace), wing="test")
    restore()

    assert sorted(_drawers(palace)["ids"]) == before


def test_convo_mine_prefetches_only_its_own_files(tmp_path, monkeypatch):
    """#2567: a one-file hook mine must not page the whole palace for this."""
    from mempalace import convo_miner

    convo = tmp_path / "chat.txt"
    convo.write_text(_THREE_TURNS, encoding="utf-8")
    asked = []
    real = convo_miner.prefetch_mined_set

    def spy(collection, extract_mode=None, source_files=None):
        asked.append(source_files)
        return real(collection, extract_mode=extract_mode, source_files=source_files)

    monkeypatch.setattr(convo_miner, "prefetch_mined_set", spy)
    mine_convos(str(convo), str(tmp_path / "palace"), wing="test")
    assert asked == [[str(convo.resolve())]]


def test_a_failed_purge_skips_the_file_and_the_mine_goes_on(tmp_path, monkeypatch, capsys):
    """A purge that fails must not end the mine for every other file."""
    from mempalace import palace

    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text(_THREE_TURNS, encoding="utf-8")
    second.write_text(_THREE_TURNS.replace("memory", "recall"), encoding="utf-8")
    real = palace._source_file_delete_ids
    calls = []

    def fail_first(collection, source_file, extract_mode):
        calls.append(source_file)
        if len(calls) == 1:
            raise RuntimeError("palace busy")
        return real(collection, source_file, extract_mode)

    monkeypatch.setattr(palace, "_source_file_delete_ids", fail_first)
    mine_convos(str(tmp_path), str(tmp_path / "palace"), wing="test")

    assert "stale-drawer purge failed" in capsys.readouterr().err
    assert len(calls) == 2
    metas = _drawers(tmp_path / "palace")["metadatas"]
    assert {m["source_file"] for m in metas} == {str(first), str(second)}
    col = palace.get_collection(str(tmp_path / "palace"))
    finished = [
        str(f) for f in (first, second) if file_already_mined(col, str(f), check_mtime=True)
    ]
    assert finished == [calls[1]]


def test_a_content_hash_read_error_stops_the_mine(tmp_path, monkeypatch):
    """A partial hash map would file re-exported transcripts a second time."""
    from mempalace.palace import MinedSetUnavailable, prefetch_content_hashes

    class Unreadable:
        def count(self):
            return 5

        def get(self, **_kwargs):
            raise RuntimeError("palace read failed")

    with pytest.raises(MinedSetUnavailable):
        prefetch_content_hashes(Unreadable())


# ---------------------------------------------------------------------------
# Read failures stay eligible for retry (upstream c984df24, 8b2deb04)
# ---------------------------------------------------------------------------


def _palace_rows(palace):
    """Read through mempalace's own opener: a second chromadb client held
    across mines in this process trips the Rust bindings' disk I/O error."""
    from mempalace.palace import get_collection

    return get_collection(str(palace)).get(include=["documents", "metadatas"])


def _row_snapshot(palace):
    rows = _palace_rows(palace)
    return sorted(zip(rows["ids"], rows["documents"]))


@pytest.mark.parametrize("already_mined", [False, True], ids=["new", "existing"])
def test_read_failure_retries_each_pass_and_recovers_without_source_change(
    tmp_path, monkeypatch, capsys, already_mined
):
    """A transcript that cannot be read is not registered as filed.

    The scan opens the file first, so this is a failure after that (an I/O
    error mid-read, a file swapped or grown past the cap in between). Before:
    the OSError branch wrote a registry sentinel stamped with the file's
    current mtime, so the next pass skipped the file as filed and its new
    text was lost until the file changed again. Now each pass retries,
    the stored drawers are left alone, and the first readable pass files
    the text with no edit to the source.
    """
    from mempalace import convo_miner

    convos = tmp_path / "convos"
    convos.mkdir()
    source = convos / "chat.txt"
    source.write_text(_THREE_TURNS, encoding="utf-8")
    palace = tmp_path / "palace"
    if already_mined:
        mine_convos(str(convos), str(palace), wing="test")
        source.write_text(_THREE_TURNS + _LATE_APPEND, encoding="utf-8")
        stat = source.stat()
        os.utime(source, (stat.st_atime, stat.st_mtime + 5))
        before = _row_snapshot(palace)
    attempts = []

    def unreadable(path):
        attempts.append(path)
        raise IOError(f"Could not read {path}: injected permission failure")

    with monkeypatch.context() as blocked:
        blocked.setattr(convo_miner, "normalize_conversations_with_mtime", unreadable)
        for _ in range(2):
            mine_convos(str(convos), str(palace), wing="test")
            assert "source remains eligible for retry" in capsys.readouterr().err
            if already_mined:
                assert _row_snapshot(palace) == before
            else:
                assert _palace_rows(palace)["ids"] == []
    assert len(attempts) == 2, "every pass must retry the unreadable source"

    mine_convos(str(convos), str(palace), wing="test")
    rows = _palace_rows(palace)
    documents = "\n".join(rows["documents"])
    assert "structured storage of the read" in documents
    assert ("UNIQUE_LATE_TAIL" in documents) == already_mined
    assert all(meta["room"] != "_registry" for meta in rows["metadatas"])


def test_parse_failure_still_registers_the_source(tmp_path, monkeypatch):
    """A file that was read but cannot be parsed fails the same way every
    pass, so it is still registered and skipped until it changes."""
    from mempalace import convo_miner

    convos = tmp_path / "convos"
    convos.mkdir()
    source = convos / "chat.txt"
    source.write_text(_THREE_TURNS, encoding="utf-8")
    palace = tmp_path / "palace"
    calls = []

    def unparseable(path):
        calls.append(path)
        raise ValueError("injected parse failure")

    monkeypatch.setattr(convo_miner, "normalize_conversations_with_mtime", unparseable)
    mine_convos(str(convos), str(palace), wing="test")
    mine_convos(str(convos), str(palace), wing="test")
    assert len(calls) == 1
    metas = _palace_rows(palace)["metadatas"]
    assert [meta["room"] for meta in metas] == ["_registry"]
