"""The standing register of permanent fork deltas.

``xdev-patches`` diverges from ``MemPalace/mempalace`` in a handful of places
where the divergence is deliberate and *silent-revert-shaped*: a clean upstream
merge can quietly restore upstream's value, nothing raises, and the suite stays
green. Two of the 3.7.1 merge's most dangerous moments were exactly this shape.

Every entry below is one deliberate divergence plus a test that fails LOUDLY
when a merge reverts it. Adding a delta without a test here is how the last one
got through.

When an upstream merge turns one of these red, the fix is to restore OUR value —
never to re-point the assertion at upstream's.

Register:

1. ``.mcp.json`` must not exist — asserted in ``test_codex_plugin_manifest.py``
   (upstream's own test, inverted, so it stays where upstream will touch it).
2. ``NORMALIZE_VERSION = 3`` (upstream: 2).
3. ``searcher._open_search_collection`` opens ``read_only=True``.
4. ``hooks_cli._main_worktree_root`` exists and is used for wing derivation.
5. ``ids.ID_RECIPE == "v3"`` — identical to upstream today, pinned because a
   change on EITHER side moves every drawer id in a 200k-drawer palace.
6. Backend writes take ``short_writer_palace_lock`` (upstream: bare
   ``mine_palace_lock``, wait=0).
7. ``palace.mine_palace_lock`` removes its lock file on release (upstream leaves
   it, so every next process "reclaims" a dead holder and logs it).
8. An exchange drawer with no ``convo_chunker_version`` still counts as mined
   (upstream 3.11 counts it stale, so its first convo mine re-mines every
   transcript still on disk). #2591 was taken forward-only in 5878576.
9. Hook transcript ingest files under ``hooks_cli._ingest_wing`` (the diary's
   own derivation, so ``.palace-wing`` pins and worktrees resolve), not the
   literal ``sessions`` wing, and not upstream's second derivation.
10. ``wing_split`` takes its targets from ``hooks_cli`` (upstream: suffix match
    else snake_case, which names a project differently from the hook), and
    ``apply_split`` does not drop the source wing's hallway records (upstream
    does; here that would empty ``hallways.json``).
11. ``hooks_cli._wing_from_cwd`` walks up from a subfolder cwd to the nearest
    ``.palace-wing``/``.git`` (stopping at ``~`` and the projects root). Upstream
    names the wing after the cwd leaf, so ``repo/src`` files under ``src``.
18. Hooks wait ``_DIARY_HANDOFF_WAIT_SECONDS`` / ``_SYNC_MINE_HANDOFF_WAIT_SECONDS``
    for their daemon job, then hand it off and advance the Stop marker
    (upstream: 30 s / 60 s, and a timeout re-files on the next Stop).
19. ``QueueStore.prune_terminal`` keeps failed jobs until ``memp daemon ack``
    (capped at ``FAILED_RETENTION_DAYS``); upstream prunes them after the
    retention window, unseen.
21. ``mcp_server.tool_update_drawer`` holds ``_drawer_write_lock`` (palace,
    then one lock per drawer) across its read, check-and-set, revision and
    write. Upstream has no such lock and no check-and-set, so a merge can take
    its version of the function whole.
22. Access levels (``mempalace/levels.py``): ``palace.get_collection`` and
    ``mcp_server._get_collection`` wrap the collection in the level filter
    when levels are on, and the daemon runs each job at its submitter's level.
    Upstream has neither; a merge that takes either function whole drops the
    filter for every caller, and only a palace with a levels file notices.
23. Level filter read speed (``backends/sqlite_exact.py``): the ``access``
    clause reads the indexed generated column, a where on ``access`` alone is
    forced onto ``idx_documents_access``, a paged filtered sweep reuses one
    sorted candidate list while the database is unchanged, and the level
    wrapper's ``count()`` is one ``count_where`` query. Same rows either way,
    so nothing fails: with any one gone, ``memp status`` on a levels palace
    goes back to ~28 s and each transcript ingest to ~90 s, and the daemon
    queue backs up behind them.
24. Stop-hook count rules (``hooks_cli._count_entry``, ``_COUNT_RECIPE``): one
    counter that also counts Grok ``chat_history.jsonl`` prompts, under the
    fork recipe ``human-messages/xdev-1``. Upstream's cursor port (2812973f)
    splits Codex into two counters, counts ``response_item`` and has no Grok
    branch. A merge that takes upstream's ``_count_entry`` and its test oracle
    stays green, and every Grok session stops reaching ``SAVE_INTERVAL``.


24. A conversation re-mine sees every wing (``palace.file_already_mined``,
    ``prefetch_mined_set``, ``_source_file_delete_ids``): one live copy per
    transcript, in the wing it was last mined into. Upstream daef4782 scopes
    both completeness and the prune to the destination wing, which re-mines
    every transcript with a curated move and keeps a second live copy of every
    transcript whose derived wing changed.

25. Archive demotion by provenance (``searcher._is_archive_hit``): a candidate
    is demoted when its wing is an archive wing OR its ``ingest_mode`` is
    ``convos`` or ``sweep``, and both candidate floors apply to wing-scoped
    searches too.
    Upstream has no archive demotion and no floors at all (its searcher is a
    package since 3.11), so a merge that takes the vector-hit builder or the
    count functions whole drops ``_ingest_mode`` or the scoped floor, and
    every transcript ranks at full score again with nothing failing.
"""

from __future__ import annotations

import ast
import os
import inspect
from pathlib import Path

from mempalace import hooks_cli, ids, searcher
from mempalace.palace import NORMALIZE_VERSION


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mcp_json_stays_deleted():
    """Delta 1 — the retired MCP server must not be re-registered.

    Duplicated from ``test_codex_plugin_manifest.py`` on purpose: that file is
    upstream's and a merge could replace it wholesale, taking the guard with it.
    This copy is ours and has no upstream counterpart to be overwritten by.
    """
    assert not (REPO_ROOT / ".mcp.json").exists(), (
        "FORK DELTA REVERTED: .mcp.json is back. It re-arms the MemPalace MCP "
        "server retired 2026-06-16, giving every Claude Code session opened in "
        "this repo the mcp__mempalace__* write surface against the live palace. "
        "Delete it (see 3119884)."
    )


def test_normalize_version_is_three():
    """Delta 2 — upstream is 2; a revert freezes the oversized-drawer backlog.

    The v3 re-mine that heals the 6,066 oversized drawers is keyed on this
    constant. Reverted to 2, the re-mine does nothing and reports success.
    ``palace.py`` is one of upstream's most heavily edited files, so this is a
    live merge risk, not a theoretical one.
    """
    assert NORMALIZE_VERSION == 3, (
        f"FORK DELTA REVERTED: NORMALIZE_VERSION is {NORMALIZE_VERSION}, ours is 3 "
        "(upstream ships 2, commit 3354575 bumped it). At 2 the queued v3 re-mine "
        "silently no-ops and the 6,066-drawer oversized backlog stays frozen."
    )


def test_search_collection_opens_read_only():
    """Delta 3 — reverted once already, by stage 5 of the 3.7.1 merge itself.

    ``_open_search_collection`` is the single funnel every search opens through:
    the memp CLI, the :4109 read API, the session hooks and the cron fleet.
    Since upstream ``c6e8783`` a non-read-only open runs ``_init_schema`` inside
    ``mine_palace_lock``, so without this flag every search started during a
    mine raises ``MineAlreadyRunning`` before reading a byte.

    Asserted on the source rather than by calling it, so the test needs no
    palace and stays hermetic.
    """
    src = inspect.getsource(searcher._open_search_collection)
    tree = ast.parse(src.lstrip())

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "get_collection"
    ]
    assert calls, (
        "FORK DELTA REVERTED: _open_search_collection no longer calls "
        "get_collection — the read_only guard cannot be verified. Re-read the "
        "function before assuming this is safe."
    )

    for call in calls:
        flag = next((kw for kw in call.keywords if kw.arg == "read_only"), None)
        assert flag is not None and flag.value.value is True, (
            "FORK DELTA REVERTED: _open_search_collection must pass "
            "read_only=True. Without it, any search started while a mine holds "
            "mine_palace_lock raises MineAlreadyRunning — for the CLI, :4109, "
            "the hooks and the whole cron fleet at once."
        )


def test_worktree_wing_derivation_is_present():
    """Delta 4 — take-ours resolution in ``hooks_cli``.

    Without it a session running in a ``herdr-spawn --worktree`` checkout files
    into a wing literally named ``worktree``, because the leaf path segment is
    that string. ``.claude/worktrees/<slug>`` checkouts split a project's memory
    into a sibling wing the same way.
    """
    assert hasattr(hooks_cli, "_main_worktree_root"), (
        "FORK DELTA REVERTED: hooks_cli._main_worktree_root is gone. Every agent "
        "running in a linked worktree will file its memory into a wing named "
        "'worktree' instead of the project's."
    )

    src = inspect.getsource(hooks_cli)
    assert src.count("_main_worktree_root(") >= 2, (
        "FORK DELTA REVERTED: _main_worktree_root is defined but no longer "
        "called — wing derivation has been re-pointed at the raw cwd."
    )


def test_id_recipe_is_v3():
    """Delta 5 — pinned, not diverged.

    Identical to upstream today, so there is nothing to defend; it is here
    because a change on EITHER side re-derives every drawer id in a ~206k-drawer
    palace, and that is not something to discover after a merge.
    """
    assert ids.ID_RECIPE == "v3", (
        f"ID_RECIPE is {ids.ID_RECIPE!r}, expected 'v3'. This moves every drawer "
        "id in the live palace. If the change is intended, migrate the palace "
        "first, then update this pin deliberately."
    )


def test_backend_writes_take_the_waiting_palace_lock():
    """Delta 6 — upstream's backends take a bare ``mine_palace_lock(path)``.

    A merge that restores the bare call binds our ``wait_seconds`` default of 0
    and nothing raises: the suite pins the wait to 0 anyway (conftest), so it
    stays green while every session hook that ends in the same second as
    another one loses its diary checkpoint again (hook.log 2026-09-19 11:29:36,
    "Backend open failed", 34 times before the fix).
    """
    backends = Path(inspect.getfile(searcher)).parent / "backends"
    for name, expected in (("sqlite_exact.py", 3), ("chroma.py", 1)):
        tree = ast.parse((backends / name).read_text(encoding="utf-8"))
        calls = [
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        assert "mine_palace_lock" not in calls, (
            f"FORK DELTA REVERTED: backends/{name} calls bare mine_palace_lock(); "
            "ours is short_writer_palace_lock(). Bare means wait=0: library "
            "writers (the session hooks) are refused the instant a transcript "
            "ingest holds the palace."
        )
        assert calls.count("short_writer_palace_lock") == expected, (
            f"backends/{name}: expected {expected} short_writer_palace_lock() "
            f"call sites, found {calls.count('short_writer_palace_lock')}. A new "
            "write path must take the waiting lock too; then update this count."
        )


def test_palace_lock_file_is_removed_on_release(tmp_path, monkeypatch):
    """Delta 7 — upstream's ``mine_palace_lock`` never unlinks its file.

    Every short writer (each ``memp`` invocation opens the backend under this
    lock) then leaves a file naming a PID that is dead a moment later, and the
    NEXT process's residue GC "reclaims" it with an INFO line on stderr — one
    per call, forever, in every agent's tool output and in hook.log (found
    2026-09-27, 22 lines that day in hook.log alone). A merge that drops the
    ``_cleanup_mine_lock_file`` call in the release path restores exactly that
    and nothing raises.
    """
    from mempalace.palace import mine_palace_lock

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    lock_dir = tmp_path / ".mempalace" / "locks"
    with mine_palace_lock(str(tmp_path / "palace")):
        assert list(lock_dir.glob("mine_palace_*.lock")), "lock file must exist while held"
    assert not list(lock_dir.glob("mine_palace_*.lock")), (
        "FORK DELTA REVERTED: mine_palace_lock left its lock file behind on "
        "release. Ours calls _cleanup_mine_lock_file(lock_path) in the outer "
        "finally; without it every memp call logs a lock-residue GC reclaim."
    )


def test_exchange_drawer_without_chunker_stamp_counts_as_mined(tmp_path):
    """Delta 8 — #2591 was taken forward-only (5878576).

    Upstream 3.11 stamps exchange drawers with ``convo_chunker_version`` and
    its ``palace/mined.py::_meta_is_current`` reads a missing stamp as stale.
    Pulled in by any pick that touches the mined-set checks (#2567, #2593),
    that silently turns the next ``mine --mode convos`` into a re-mine of
    every conversation file still on disk. If the re-mine has been decided
    and run, retire this delta deliberately; never just re-point it.
    """
    from mempalace.backends.base import PalaceRef
    from mempalace.backends.sqlite_exact import SQLiteExactBackend
    from mempalace.palace import file_already_mined, prefetch_mined_set

    backend = SQLiteExactBackend()
    palace = PalaceRef(id=str(tmp_path), local_path=str(tmp_path))
    col = backend.get_collection(palace=palace, collection_name="mempalace_drawers", create=True)
    src = str(tmp_path / "session.jsonl")
    col.add(
        ids=["d1"],
        documents=["> question\nanswer"],
        metadatas=[
            {
                "wing": "w",
                "room": "r",
                "source_file": src,
                "source_mtime": 1.0,
                "extract_mode": "exchange",
                "normalize_version": NORMALIZE_VERSION,
                "chunk_total": 1,
            }
        ],
        embeddings=[[1.0, 0.0]],
    )
    assert file_already_mined(col, src, extract_mode="exchange"), (
        "an unstamped exchange drawer reads as stale: the next convo mine "
        "re-mines every transcript on disk"
    )
    assert src in prefetch_mined_set(col, extract_mode="exchange")


def test_transcript_ingest_files_under_the_derived_project_wing():
    """Delta 9: the hook must not hard-code ``sessions`` or grow a second derivation."""
    ingest = inspect.getsource(hooks_cli._ingest_transcript)
    assert "_ingest_wing(" in ingest
    assert '"sessions"' not in ingest
    derive = inspect.getsource(hooks_cli._ingest_wing)
    assert "_wing_from_transcript_path(" in derive


def test_wing_split_shares_the_hooks_derivation_and_keeps_hallways():
    """Delta 10: split targets match what a new transcript of the project gets."""
    from mempalace import wing_split

    resolve = inspect.getsource(wing_split.resolve_target)
    assert "_wing_from_jsonl_cwd" in resolve and "_wing_from_transcript_path" in resolve
    assert "hallway" not in inspect.getsource(wing_split.apply_split).split('"""')[2].lower()


def test_wing_from_cwd_walks_up_to_the_project_root(tmp_path, monkeypatch):
    """Delta 11: a subfolder session belongs to the repo that contains it."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    repo = tmp_path / "code" / "acme"
    (repo / ".git").mkdir(parents=True)
    (repo / "src").mkdir()
    assert hooks_cli._wing_from_cwd(str(repo / "src")) == "acme"


def test_chromadb_is_not_imported_at_module_load():
    """Delta 12: no module-level chromadb import on the memp / hook / server path.

    Upstream imports chromadb eagerly in backends/chroma.py, mcp_server.py and
    repair.py. That is 0.3 to 0.55 s per process on a fleet that is all
    sqlite_exact, and a merge that restores any one of the three imports passes
    every other test. Checked in a fresh interpreter, because this suite has
    long since imported chromadb itself.
    """
    import subprocess
    import sys

    # Answer through the exit code: mcp_server points stdout at stderr on import.
    probe = (
        "import sys; import mempalace.mcp_server, mempalace.repair, mempalace.palace; "
        "sys.exit(3 if 'chromadb' in sys.modules else 0)"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert out.returncode != 3, "a module-level chromadb import came back"
    assert out.returncode == 0, out.stderr[-2000:]


def test_sqlite_exact_offset_page_seeks_instead_of_skipping(tmp_path):
    """Delta 13: a deep get(limit, offset) page never puts OFFSET on the row read.

    SQL OFFSET reads every skipped row in full. prefetch_mined_set and
    prefetch_content_hashes page the whole palace that way, so a one-file
    hook mine on the 328k-drawer Mini palace took 30 minutes holding the
    palace lock (2026-10-24). The fork seeks to the page's first rowid with
    an index-only lookup instead. A merge restoring the plain OFFSET passes
    every behavioural test, since the rows returned are the same.
    """
    from mempalace.backends import PalaceRef
    from mempalace.backends.sqlite_exact import SQLiteExactBackend

    col = SQLiteExactBackend().get_collection(
        palace=PalaceRef(id=str(tmp_path), local_path=str(tmp_path)),
        collection_name="mempalace_drawers",
        create=True,
    )
    col.add(
        ids=[f"d{i}" for i in range(5)],
        documents=[f"doc {i}" for i in range(5)],
        metadatas=[{"n": i} for i in range(5)],
        embeddings=[[float(i), 1.0] for i in range(5)],
    )
    statements = []
    conn = col._handle.conn
    conn.set_trace_callback(statements.append)
    try:
        page = col.get(limit=2, offset=3, include=["metadatas"])
    finally:
        conn.set_trace_callback(None)
    assert page.ids == ["d3", "d4"]
    reads = [
        s
        for s in statements
        if "FROM documents" in s and "metadata_json" in s and "ORDER BY rowid" in s
    ]
    assert reads, statements
    assert all("OFFSET" not in s for s in reads), reads
    # Metadata-only sweeps also leave the document text unread.
    assert all("document," not in s.split("FROM")[0] for s in reads), reads


def test_convo_mine_takes_the_lock_after_its_prefetch(tmp_path, monkeypatch):
    """Delta 14: the palace-wide prefetch runs before the mine takes the lock.

    Upstream wraps the whole convo mine in mine_palace_lock, so the read-only
    prefetch (a full-palace scan) held off every other writer, and hook diary
    saves were dropped after their 10 s wait (134 in the Mini's hook.log by
    2026-10-24). Same rows filed either way, so only the order shows it.
    """
    import contextlib

    from mempalace import convo_miner

    events = []
    real_mined, real_hashes = convo_miner.prefetch_mined_set, convo_miner.prefetch_content_hashes

    @contextlib.contextmanager
    def recording_lock(palace_path, wait_seconds=0.0):
        events.append("lock")
        yield
        events.append("unlock")

    def mined(*a, **k):
        events.append("prefetch_mined")
        return real_mined(*a, **k)

    def hashes(*a, **k):
        events.append("prefetch_hashes")
        return real_hashes(*a, **k)

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(convo_miner, "mine_palace_lock", recording_lock)
    monkeypatch.setattr(convo_miner, "prefetch_mined_set", mined)
    monkeypatch.setattr(convo_miner, "prefetch_content_hashes", hashes)
    convo_dir = tmp_path / "convos"
    convo_dir.mkdir()
    (convo_dir / "chat.txt").write_text(
        "> what is the plan\nWe ship the palace fix first, then the daemon.\n\n"
        "> and after that\nThe batch job, then preclean uses it.\n"
    )
    convo_miner.mine_convos(str(convo_dir), str(tmp_path / "palace"), wing="t")

    assert "lock" in events and events[-1] == "unlock", events
    lock_at = events.index("lock")
    assert all(
        events.index(p) < lock_at for p in ("prefetch_mined", "prefetch_hashes") if p in events
    )
    assert "prefetch_mined" in events, events


def _hold_lock_until_released(palace_path, ready_flag, release_flag):
    """Child process: hold the palace write lock until told to let go."""
    import os as _os
    import time as _time

    from mempalace.palace import mine_palace_lock

    with mine_palace_lock(palace_path):
        open(ready_flag, "w").close()
        for _ in range(3000):
            if _os.path.exists(release_flag):
                return
            _time.sleep(0.01)


def test_reads_work_while_another_process_holds_the_write_lock(tmp_path, monkeypatch, capsys):
    """Delta 15: `memp search` (plain and --json) and `memp status` never wait
    on, or fail at, the palace write lock.

    Delta 3 made _open_search_collection read-only, but plain `memp search`
    opened through another door, the closets open in search_memories was
    writable, and so was `memp status`. While any mine ran, plain search and
    status raised MineAlreadyRunning and --json search waited 10 s
    (2026-10-24). Behavioural, because the fix lives in four call sites.
    """
    import multiprocessing
    import time

    from mempalace import miner, searcher
    from mempalace.palace import MineAlreadyRunning, get_backend_for_palace, get_collection

    monkeypatch.setenv("HOME", str(tmp_path))
    # Every fleet palace is sqlite_exact; the suite's default backend is chroma.
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace = str(tmp_path / "palace")
    col = get_collection(palace, create=True)
    col.add(
        ids=["d1"], documents=["ship the palace fix first"], metadatas=[{"wing": "w", "room": "r"}]
    )
    # Drop the cached writable handle, or the reads below would reuse it and a
    # writable reopen would go unseen.
    get_backend_for_palace(palace).close_palace(palace)

    ready, release = str(tmp_path / "ready"), str(tmp_path / "release")
    holder = multiprocessing.get_context("spawn").Process(
        target=_hold_lock_until_released, args=(palace, ready, release)
    )
    holder.start()
    try:
        for _ in range(1000):
            if os.path.exists(ready):
                break
            time.sleep(0.01)
        assert os.path.exists(ready), "child never took the palace lock"

        started = time.time()
        try:
            searcher.search("palace fix", palace)
            result = searcher.search_memories("palace fix", palace)
            miner.status(palace)
        except MineAlreadyRunning as e:
            raise AssertionError(f"FORK DELTA REVERTED: a read took the write lock: {e}")
        out = capsys.readouterr().out
        assert "Error opening palace" not in out, out
        assert result.get("results"), result
        assert time.time() - started < 8, "a read waited on the write lock"
    finally:
        open(release, "w").close()
        holder.join(timeout=10)
        if holder.is_alive():
            holder.terminate()


def test_mcp_read_tools_work_while_another_process_holds_the_write_lock(
    tmp_path, monkeypatch, config, palace_path
):
    """Delta 17: the MCP read tools (`memp get-drawer`, `memp list-drawers`,
    list-wings, diary-read, ...) open the palace read-only.

    They went through mcp_server._get_collection, which opens writable for any
    caller that is not a stdio MCP server, so every `memp` read run while a mine
    held the lock waited 10 s and failed "palace busy" (2026-10-24, after delta
    15 had fixed search and status).
    """
    import multiprocessing
    import time

    from mempalace import mcp_server
    from mempalace.palace import get_backend_for_palace, get_collection

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    monkeypatch.setattr(mcp_server, "_config", config)
    col = get_collection(palace_path, create=True)
    col.add(
        ids=["d1"],
        documents=["ship the palace fix first"],
        metadatas=[{"wing": "w", "room": "r", "filed_at": "2026-10-24T00:00:00"}],
    )
    get_backend_for_palace(palace_path).close_palace(palace_path)

    ready, release = str(tmp_path / "ready"), str(tmp_path / "release")
    holder = multiprocessing.get_context("spawn").Process(
        target=_hold_lock_until_released, args=(palace_path, ready, release)
    )
    holder.start()
    try:
        for _ in range(1000):
            if os.path.exists(ready):
                break
            time.sleep(0.01)
        assert os.path.exists(ready), "child never took the palace lock"

        started = time.time()
        drawer = mcp_server.tool_get_drawer("d1")
        listed = mcp_server.tool_list_drawers(wing="w")
        wings = mcp_server.tool_list_wings()
        assert drawer.get("content") == "ship the palace fix first", (
            f"FORK DELTA REVERTED: get-drawer took the write lock: {drawer}"
        )
        assert listed.get("count") == 1, f"FORK DELTA REVERTED: list-drawers: {listed}"
        assert "error" not in wings, f"FORK DELTA REVERTED: list-wings: {wings}"
        assert time.time() - started < 8, "a read tool waited on the write lock"
        # A read-only handle in the shared cache would be handed to the next
        # write tool in this process.
        assert mcp_server._collection_cache is None, "a read-only handle was cached"
    finally:
        open(release, "w").close()
        holder.join(timeout=10)
        if holder.is_alive():
            holder.terminate()


def test_daemon_is_a_shared_queue_not_the_palace_owner():
    """Delta 16: run_server takes no lifetime mine_palace_lock.

    Upstream's daemon owns the palace while it runs, so every write outside it
    fails with MineAlreadyRunning: every memp add-drawer, cron job and :4109
    write route on a box with the daemon on. The behaviour is pinned in
    tests/test_daemon.py (test_daemon_does_not_hold_the_writer_lease); this
    catches a merge that brings the lease back before that test is even read.
    """
    from mempalace import daemon

    src = inspect.getsource(daemon.run_server)
    assert "mine_palace_lock(" not in src, "FORK DELTA REVERTED: the daemon holds the palace lock"


def test_hook_hands_its_daemon_jobs_off_after_a_short_wait():
    """Delta 18: hooks wait a few seconds for their daemon job, then hand it off.

    Upstream waits 30 s for a diary job (the whole hook budget) and 60 s for a
    precompact mine, and on a timeout reports nothing filed, so the Stop hook
    keeps its marker and the next Stop files the same messages a second time
    while the daemon still writes the first. Behaviour is pinned in
    tests/test_write_handoff.py.
    """
    assert hooks_cli._DIARY_HANDOFF_WAIT_SECONDS <= 5
    assert hooks_cli._SYNC_MINE_HANDOFF_WAIT_SECONDS <= 5
    diary = inspect.getsource(hooks_cli._save_diary_direct)
    assert "timeout=_DIARY_HANDOFF_WAIT_SECONDS" in diary and "return_on_timeout=True" in diary
    sync = inspect.getsource(hooks_cli._mine_sync)
    assert "timeout=_SYNC_MINE_HANDOFF_WAIT_SECONDS" in sync and "return_on_timeout=True" in sync
    stop = inspect.getsource(hooks_cli.hook_stop)
    assert 'result.get("handed_off")' in stop, "FORK DELTA REVERTED: a hand-off re-files"


def test_failed_daemon_jobs_survive_retention_until_acknowledged(tmp_path, monkeypatch):
    """Delta 19: prune_terminal keeps failed jobs nobody has acknowledged.

    Upstream prunes every terminal job after the retention window. A failed
    batch's payload is the only copy of what it was meant to write (a parked
    roadmap the follow-up could not hold), so pruning it unseen loses it.
    """
    from mempalace import daemon

    monkeypatch.setenv(daemon.STATE_ROOT_ENV, str(tmp_path / "state"))
    store = daemon.QueueStore(daemon.queue_path(str(tmp_path / "palace")))
    job = store.enqueue("batch", {"steps": []})
    store.finish(job.id, state="failed", error={"message": "x"})
    with store._connect() as conn:
        conn.execute("UPDATE jobs SET finished_at = ?", (_days_ago(10),))
    assert store.prune_terminal(older_than_days=7) == 0, "FORK DELTA REVERTED"
    store.acknowledge_failures()
    assert store.prune_terminal(older_than_days=7) == 1


def _days_ago(days):
    from datetime import datetime, timedelta, timezone

    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def test_a_stop_diary_retry_gets_back_the_job_already_stored(tmp_path, monkeypatch):
    """Delta 20: each Stop diary window has a dedupe key the daemon honours,
    even once the first job has succeeded.

    POST /jobs can time out after the daemon stored the diary. The hook keeps
    its marker, and without the key the next Stop files the same checkpoint a
    second time. Upstream dedupes only queued/running jobs and passes no key
    for diaries. Behaviour is pinned in tests/test_write_handoff.py.
    """
    from mempalace import daemon

    stop = inspect.getsource(hooks_cli.hook_stop)
    assert "dedupe_window=True" in stop, "FORK DELTA REVERTED"
    diary = inspect.getsource(hooks_cli._save_diary_direct)
    assert "dedupe_key = _diary_window_key(session_id)" in diary, "FORK DELTA REVERTED"
    assert "reuse_succeeded=dedupe_key is not None" in diary, "FORK DELTA REVERTED"
    assert "stored_job_for_key(" in diary, "FORK DELTA REVERTED: the direct path re-files"

    monkeypatch.setenv(daemon.STATE_ROOT_ENV, str(tmp_path / "state"))
    store = daemon.QueueStore(daemon.queue_path(str(tmp_path / "palace")))
    job = store.enqueue("diary_write", {}, dedupe_key="k", reuse_succeeded=True)
    store.finish(job.id, state="succeeded")
    again = store.enqueue("diary_write", {}, dedupe_key="k", reuse_succeeded=True)
    assert again.id == job.id, "FORK DELTA REVERTED: a retried diary is filed twice"


def test_update_drawer_serialises_its_check_and_write(monkeypatch, config, kg, seeded_collection):
    """Delta 21: two check-and-set writers on one drawer cannot both pass.

    Without the lock both read the same text and both pass ``if_unchanged``
    (across processes the palace lock stops them first, and
    tests/test_revisions.py pins that it is taken).
    The second write then replaces the first writer's text, and the revision it
    saved holds the older text, so the first writer's words are gone with
    nothing to show for it: a silent loss on the roadmap singletons.
    """
    import threading

    from mempalace import mcp_server
    from mempalace.revisions import load_drawer_revisions

    monkeypatch.setattr(mcp_server, "_config", config)
    monkeypatch.setattr(mcp_server, "_get_kg", lambda *a, **kw: kg)
    drawer_id = "drawer_proj_backend_aaa"
    original = mcp_server.tool_get_drawer(drawer_id)
    both_past_the_check = threading.Barrier(2)
    real_wal = mcp_server._wal_log

    def wait_for_the_other_writer(operation, entry):
        if operation == "update_drawer":
            try:
                both_past_the_check.wait(timeout=1)
            except threading.BrokenBarrierError:
                pass
        return real_wal(operation, entry)

    monkeypatch.setattr(mcp_server, "_wal_log", wait_for_the_other_writer)
    results = {}

    def write(text):
        results[text] = mcp_server.tool_update_drawer(
            drawer_id, content=text, if_unchanged=original["content_sha256"]
        )

    # Held here as a threaded MCP server holds its writer lease. The palace lock
    # is re-entrant inside one process, so only the per-drawer lock is left.
    from mempalace.palace import mine_palace_lock

    threads = [threading.Thread(target=write, args=(text,)) for text in ("first", "second")]
    with mine_palace_lock(config.palace_path):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

    assert sorted(bool(r.get("conflict")) for r in results.values()) == [False, True], (
        "FORK DELTA REVERTED: two check-and-set writers both passed"
    )
    saved = load_drawer_revisions(config.palace_path, drawer_id)
    assert [row["content"] for row in saved] == [original["content"]]


def test_vector_reuse_needs_the_model_that_made_the_vector(tmp_path, monkeypatch):
    """Upstream #2813 reuses a stored vector when the text and the dimension
    match. ``set-embedder --force`` leaves the old vectors in place, and minilm
    and bge-small are both 384-d, so that check passes and a re-mine keeps the
    old model's vector: a wrong result in every search, and nothing raises. A
    merge that drops the ``embedder_model`` check brings that back.
    """
    from mempalace import embedding
    from mempalace.backends import embedding_wrapper
    from mempalace.backends.base import EmbedderIdentity
    from mempalace.palace import EMBEDDER_STAMP_KEY, get_collection, write_file_drawers

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    monkeypatch.setattr(embedding, "probe_dimension", lambda *a, **k: 384)
    col = get_collection(str(tmp_path / "palace"))
    drawer = ("drawer_0", "verbatim", {"source_file": "/s.md", "chunk_index": 0})
    write_file_drawers(col, "/s.md", [drawer])

    embedded = []
    real = embedding_wrapper._embed_texts

    def counting(texts, is_query=False):
        embedded.extend(texts)
        return real(texts, is_query=is_query)

    monkeypatch.setattr(embedding_wrapper, "_embed_texts", counting)
    write_file_drawers(col, "/s.md", [drawer])
    assert embedded == [], "the same model should keep its vector"

    monkeypatch.setattr(
        "mempalace.palace._current_embedder_identity",
        lambda collection: EmbedderIdentity(model_name="another-model", dimension=384),
    )
    write_file_drawers(col, "/s.md", [drawer])
    assert embedded == ["verbatim"], (
        "FORK DELTA REVERTED: a vector from another model was reused because the "
        "text and dimension matched. Restore the embedder_model check."
    )
    meta = col.get(ids=["drawer_0"], include=["metadatas"])["metadatas"][0]
    assert meta[EMBEDDER_STAMP_KEY] == "another-model"


def test_old_and_new_rows_under_one_mtime_do_not_add_up_to_a_finished_file(tmp_path):
    """Upstream counts rows per mtime. A re-file marks its rows N+1 until the
    stale rows are gone, so three new rows (marker 4) beside two old rows of a
    five-row file reach five and read as finished: the stale rows stay for good
    and nothing raises. Ours counts per (mtime, chunk_total), in both readers.
    """
    from mempalace.palace import NORMALIZE_VERSION, file_already_mined, prefetch_mined_set

    source = tmp_path / "chat.txt"
    source.write_text("text\n", encoding="utf-8")
    mtime = source.stat().st_mtime
    rows = [
        {
            "source_file": str(source),
            "source_mtime": mtime,
            "chunk_total": total,
            "normalize_version": NORMALIZE_VERSION,
        }
        for total in (4, 4, 4, 5, 5)
    ]

    class Rows:
        def get(self, where=None, limit=None, offset=0, include=None):
            page = rows[offset : offset + (limit or len(rows))]
            return {"ids": [str(i) for i in range(len(page))], "metadatas": page}

    assert not file_already_mined(Rows(), str(source), check_mtime=True), (
        "FORK DELTA REVERTED: file_already_mined added up rows with different chunk_total"
    )
    assert str(source) not in prefetch_mined_set(Rows(), source_files=[str(source)]), (
        "FORK DELTA REVERTED: prefetch_mined_set added up rows with different chunk_total"
    )


def test_a_row_embedded_for_want_of_a_stamp_still_counts_as_unchanged(tmp_path, monkeypatch):
    """Upstream reads "nothing was embedded" as "nothing changed". Every row
    filed before our stamp is embedded once, so with that reading the first
    re-mine of an unchanged file would drop its closets, LLM-generated ones
    included. Ours compares the text.
    """
    from mempalace.palace import get_collection, write_file_drawers

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    col = get_collection(str(tmp_path / "palace"))
    meta = {"source_file": "/s.md", "chunk_index": 0}
    col.upsert(ids=["drawer_0"], documents=["verbatim"], metadatas=[meta])

    filed = write_file_drawers(col, "/s.md", [("drawer_0", "verbatim", meta)])

    assert filed.unchanged is True, (
        "FORK DELTA REVERTED: a re-file with no text change reads as changed, so "
        "the project miner purges that file's closets."
    )


def test_the_dedup_gate_ignores_the_files_own_rows(tmp_path, monkeypatch):
    """Our content-hash gate has no upstream equivalent. Since the write comes
    first, a file's old rows are still stored when the gate runs. If they
    counted as twins, an unchanged chunk would be skipped and then pruned, and
    the only copy of that text would be gone.
    """
    from mempalace import convo_miner
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    source = tmp_path / "chat.txt"
    source.write_text("> one\nreply\n", encoding="utf-8")
    col = get_collection(str(tmp_path / "palace"))
    chunks = [{"content": f"unchanged chunk {i}", "chunk_index": i} for i in range(3)]

    def file_it(mtime):
        return convo_miner._file_chunks_locked(
            col, str(source), chunks, "w", "r", "agent", "exchange", source_mtime=mtime
        )

    file_it(1.0)
    file_it(2.0)

    got = col.get(where={"source_file": str(source)}, include=["documents"])
    assert sorted(got["documents"]) == sorted(c["content"] for c in chunks), (
        "FORK DELTA REVERTED: the dedup gate matched a file's own rows, and the "
        "prune then removed the only copy."
    )


def test_a_moved_drawer_does_not_stop_the_next_mine():
    """Upstream's ``_same_owner`` compares the stored wing. Our ``update_drawer``
    and wing splits change that and keep the id, so with the old row still
    stored at write time the next mine of the file raises ``CollisionError``,
    which ends the mine for every later file, every run. The id already hashes
    the wing, so the source file is the only compare that proves anything.
    """
    from mempalace.collision_scan import assert_no_collisions

    class Stored:
        def get(self, ids=None, include=None):
            return {
                "ids": ids,
                "metadatas": [{"source_file": "/f.md", "chunk_index": 0, "wing": "moved"}],
            }

    proposed = [("drawer_0", {"source_file": "/f.md", "chunk_index": 0, "wing": "original"})]
    assert_no_collisions(proposed, Stored())


def test_a_killed_refile_rebuilds_its_closets_on_the_retry(tmp_path, monkeypatch):
    """A re-file stores the new text before it is done, so the retry finds the
    text equal. Reading that as "nothing changed" keeps the old file's closets
    for good. A stored ``chunk_total`` other than this pass's means unsettled.
    """
    from mempalace.palace import get_collection, write_file_drawers

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    col = get_collection(str(tmp_path / "palace"))
    meta = {"source_file": "/s.md", "chunk_index": 0}
    col.upsert(ids=["d0"], documents=["new text"], metadatas=[{**meta, "chunk_total": 2}])

    filed = write_file_drawers(col, "/s.md", [("d0", "new text", meta)])

    assert filed.unchanged is False, (
        "FORK DELTA REVERTED: the retry of a killed re-file read as unchanged, so "
        "the project miner kept closets that describe the old text."
    )


def test_collection_openers_wrap_in_the_level_filter(tmp_path, monkeypatch):
    """Delta 22: with a levels file present, every collection a caller gets is
    the level-filtered one, from both openers, and a daemon job runs at the
    level it was submitted with."""
    import json as _json

    from mempalace import mcp_server, palace, service

    levels_file = tmp_path / "levels.json"
    levels_file.write_text(_json.dumps({"default": "team", "owners_folders": []}))
    monkeypatch.setenv("MEMPALACE_LEVELS_FILE", str(levels_file))
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    col = palace.get_collection(str(tmp_path / "palace"), create=True)
    assert getattr(col, "_levels_wrapper", False), (
        "FORK DELTA REVERTED: palace.get_collection no longer wraps in the level filter"
    )
    assert "wrap_collection" in inspect.getsource(mcp_server._get_collection), (
        "FORK DELTA REVERTED: mcp_server._get_collection no longer wraps in the level filter"
    )
    assert "stamp=job_level(payload)" in inspect.getsource(service.execute_job), (
        "FORK DELTA REVERTED: daemon jobs no longer run at their submitter's level"
    )


def test_the_level_filter_reads_its_index_and_pages_once(tmp_path, monkeypatch):
    """Delta 23: a levels palace's paged sweep runs its index-only candidate
    scan at most twice (first page, then the kept list), and count() is one
    SQL count, not a JSON parse of every row per page."""
    import json as _json

    from mempalace import palace

    levels_file = tmp_path / "levels.json"
    levels_file.write_text(_json.dumps({"default": "team", "owners_folders": []}))
    monkeypatch.setenv("MEMPALACE_LEVELS_FILE", str(levels_file))
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    monkeypatch.delenv("MEMPALACE_LEVEL", raising=False)
    col = palace.get_collection(str(tmp_path / "palace"), create=True)
    col.add(
        ids=[f"d{i}" for i in range(30)],
        documents=[f"doc {i}" for i in range(30)],
        metadatas=[{"wing": "w"} for _ in range(30)],
        embeddings=[[1.0, float(i)] for i in range(30)],
    )
    inner = col.inner
    while not hasattr(inner, "_handle"):
        inner = inner._inner
    statements: list[str] = []
    inner._handle.conn.set_trace_callback(statements.append)
    try:
        assert col.count() == 30
        got, offset = [], 0
        while True:
            page = col.get(limit=7, offset=offset, include=["metadatas"])
            if not page["ids"]:
                break
            got.extend(page["ids"])
            offset += len(page["ids"])
    finally:
        inner._handle.conn.set_trace_callback(None)
    assert len(got) == 30
    scans = [s for s in statements if s.startswith("SELECT rowid FROM documents")]
    assert len(scans) <= 2, (
        f"FORK DELTA REVERTED: a paged level-filtered sweep ran {len(scans)} candidate "
        "scans for 5 pages; each one parses every row (28 s memp status on a levels palace)"
    )
    assert "INDEXED BY idx_documents_access" in scans[0], (
        "FORK DELTA REVERTED: the level filter no longer reads the access index"
    )
    assert any(s.startswith("SELECT COUNT(*) FROM documents") for s in statements), (
        "FORK DELTA REVERTED: the level wrapper's count() pages instead of counting in SQL"
    )


def test_a_logical_drawer_lookup_seeks_both_parent_indexes(tmp_path):
    """get-drawer's ``parent_drawer_id OR parent_entry_id`` (upstream 9e3c41e0, ported).

    Ours: ``parent_entry_id`` is an untyped generated column with an index, and
    an ``$or`` of indexed equalities compiles to ``rowid IN (... UNION ALL ...)``.
    Upstream joins its arms with UNION; on SQLite 3.53 that sorted merge makes
    every arm walk the (collection_id) index, so taking upstream's hunk whole
    brings back a full-collection walk per get-drawer, with every row still right.
    """
    from mempalace.backends import PalaceRef
    from mempalace.backends import sqlite_exact

    backend = sqlite_exact.SQLiteExactBackend()
    col = backend.get_collection(
        palace=PalaceRef(id=str(tmp_path), local_path=str(tmp_path)),
        collection_name="mempalace_drawers",
        create=True,
    )
    col.add(
        ids=["a", "b"],
        documents=["one", "two"],
        metadatas=[{"parent_drawer_id": "g"}, {"parent_entry_id": "g"}],
        embeddings=[[1.0, 0.0]] * 2,
    )
    conn = col._handle.conn
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        where = {"$or": [{"parent_drawer_id": "g"}, {"parent_entry_id": "g"}]}
        assert col.get(where=where).ids == ["a", "b"]
    finally:
        conn.set_trace_callback(None)
    (sql,) = [s for s in statements if "FROM documents" in s and "parent_" in s]
    plan = " ".join(row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + sql))
    backend.close()
    assert "UNION ALL" in sql, (
        f"FORK DELTA REVERTED: the parent $or arms are not joined by UNION ALL: {sql}"
    )
    for index in ("idx_documents_parent_drawer_id", "idx_documents_parent_entry_id"):
        assert index in plan, f"FORK DELTA REVERTED: get-drawer no longer seeks {index}: {plan}"


def test_the_stop_hook_counts_grok_prompts_under_the_fork_recipe(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(hooks_cli, "STATE_DIR", tmp_path / "hook_state")
    monkeypatch.setattr(hooks_cli, "_palace_root_exists", lambda: True)
    lines = [
        {"type": "user", "prompt_index": 0, "content": [{"type": "text", "text": "a"}]},
        {"type": "user", "synthetic_reason": "reminder", "prompt_index": 1, "content": "r"},
        {"type": "user", "content": "preamble"},
        {"type": "event_msg", "payload": {"type": "user_message", "message": "codex"}},
    ]
    f = tmp_path / "chat_history.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert hooks_cli._count_human_messages(str(f)) == 2, (
        "FORK DELTA REVERTED: the Stop hook no longer counts a Grok prompt (or Codex event)"
    )
    assert hooks_cli._COUNT_RECIPE == "human-messages/xdev-1", (
        "FORK DELTA REVERTED: the count recipe is upstream's; a cursor written under "
        "the other rule set would resume"
    )
    assert hooks_cli._new_count_state() == {"count": 0}


def test_kg_lock_waits_stay_short_enough_for_the_palace_lock():
    """Delta: the KG keeps a 10s busy_timeout and a 5s retry budget.

    Upstream b2ef8fed set 60s and 20s (~80s for one stuck KG write). A daemon
    batch runs kg-add under the palace lock, and short writers wait only 10s
    for that lock, so an 80s KG stall refuses every diary checkpoint behind it.
    Nothing else fails: the suite stays green at upstream's values.
    """
    import mempalace.knowledge_graph as kg_module

    assert kg_module._BUSY_TIMEOUT_S == 10, (
        f"FORK DELTA REVERTED: KG busy_timeout is {kg_module._BUSY_TIMEOUT_S}s, not 10s"
    )
    assert kg_module._RETRY_BUDGET_S == 5.0, (
        f"FORK DELTA REVERTED: KG retry budget is {kg_module._RETRY_BUDGET_S}s, not 5s"
    )
    # A lock error that surfaced only after a full busy wait is never retried.
    assert kg_module._RETRY_BUDGET_S < kg_module._BUSY_TIMEOUT_S


def test_a_transcript_keeps_one_live_copy_across_wings(tmp_path, monkeypatch):
    """Upstream daef4782 scopes a conversation re-mine to the destination wing:
    other wings' rows neither count toward "already mined" nor get pruned.

    Ours sees every wing. A transcript's wing is derived per pass (cwd,
    ``.palace-wing`` pins, the worktree fix in delta 4), and curation moves
    drawers between wings keeping their ids. Re-mining is how a transcript
    follows its current wing, and the old rows are journaled before the prune.
    Upstream's scope would re-mine once every transcript with a moved drawer
    and leave a second live copy of every transcript whose wing changed.
    """
    from mempalace.convo_miner import mine_convos
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    convos = tmp_path / "convos"
    convos.mkdir()
    source = convos / "chat.txt"
    source.write_text(
        "> What is memory?\nMemory is persistence.\n\n> Why?\nIt enables continuity.\n",
        encoding="utf-8",
    )
    palace = str(tmp_path / "palace")

    def wings():
        rows = get_collection(palace).get(include=["metadatas"])
        return sorted({m["wing"] for m in rows["metadatas"]})

    mine_convos(str(convos), palace, wing="first")
    mine_convos(str(convos), palace, wing="second")
    assert wings() == ["first"], (
        "FORK DELTA REVERTED: an unchanged transcript mined in another wing was "
        "filed again; completeness is scoped to the destination wing."
    )

    with open(source, "a", encoding="utf-8") as f:
        f.write("> And then?\nIt grew.\n")
    stat = source.stat()
    os.utime(source, (stat.st_atime, stat.st_mtime + 5))
    mine_convos(str(convos), palace, wing="second")
    assert wings() == ["second"], (
        "FORK DELTA REVERTED: a re-mine into a new wing left the old wing's rows "
        "live; the prune is scoped to the destination wing."
    )


def test_transcripts_are_demoted_by_provenance_and_scoped_search_is_floored(monkeypatch):
    """Delta 25 — archive is provenance, not wing; the scoped pool is floored.

    Since the 2026-10-19 wings split, transcripts live in project wings. Wing-only
    demotion left 365k of 411k drawers at full score and dropped 14 golden cases.
    """
    monkeypatch.delenv("MEMPALACE_ARCHIVE_WINGS", raising=False)
    assert searcher._is_archive_hit({"wing": "proj", "_ingest_mode": "convos"}, {"sessions"}), (
        "FORK DELTA REVERTED: a convos drawer outside the archive wing is not demoted"
    )
    # The vector-lane candidates are built in _rank_one_list since two-list
    # search (2026-11-27) moved them out of search_memories; same check.
    for builder in (searcher._merge_bm25_union_candidates, searcher._rank_one_list):
        assert '"_ingest_mode": meta.get("ingest_mode")' in inspect.getsource(builder), (
            f"FORK DELTA REVERTED: {builder.__name__} no longer carries _ingest_mode, "
            "so no candidate it builds can be demoted as a transcript"
        )
    monkeypatch.setattr(searcher, "rerank_enabled", lambda: False)
    assert searcher._vector_candidate_count(1) == searcher._VECTOR_CANDIDATE_FLOOR
    assert searcher._lexical_candidate_count(1) == searcher._LEXICAL_CANDIDATE_FLOOR
    for fn in (searcher._vector_candidate_count, searcher._lexical_candidate_count):
        assert "wing" not in inspect.signature(fn).parameters, (
            f"FORK DELTA REVERTED: {fn.__name__} takes a wing again; the scoped "
            "pool must be floored (rank stable under k, Chris 2026-08-28)"
        )


def test_search_answers_two_lists_curated_first(tmp_path, monkeypatch):
    """Delta 26 — two-list search: saved notes, then transcripts, each ranked alone.

    Upstream has one blended list. Ours answers a curated list and a transcript
    list, each fetched (per-kind pool floors) and ranked alone, each up to
    n_results long, in one flat ``results`` with ``kind`` per hit. A merge
    that takes upstream's ``search_memories`` stays green on most of the suite
    and puts real-query curated R@10 back to 0.86 and transcripts to 0.46
    (mp-twolist, 2026-11-27). The kind filter must read sqlite_exact's indexed
    ``drawer_kind`` column, or each search parses ~400k rows of JSON (~470 ms).
    """
    from mempalace import drawer_kind, palace
    from mempalace.backends import sqlite_exact

    monkeypatch.delenv("MEMPALACE_SEARCH_LAYOUT", raising=False)
    monkeypatch.delenv("MEMPALACE_ARCHIVE_WINGS", raising=False)
    assert searcher.search_layout() == searcher.SEARCH_LAYOUT_TWO, (
        "FORK DELTA REVERTED: search answers one blended list by default"
    )
    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    path = str(tmp_path / "palace")
    col = palace.get_collection(path, create=True)
    rows = [
        (f"T{i}", "rollback policy rollback policy chat", "convos", f"/t/{i}.jsonl")
        for i in range(12)
    ] + [("CUR", "Decision: rollback is two-stage.", None, "/d.md")]
    col.upsert(
        ids=[r[0] for r in rows],
        documents=[r[1] for r in rows],
        metadatas=[
            {"wing": "ops", "source_file": r[3], **({"ingest_mode": r[2]} if r[2] else {})}
            for r in rows
        ],
    )
    result = searcher.search_memories("rollback policy", palace_path=path, n_results=2)
    assert [(h["drawer_id"], h["kind"]) for h in result["results"]][:1] == [("CUR", "curated")], (
        "FORK DELTA REVERTED: the curated list does not come first"
    )
    assert result["lists"] == {"curated": 1, "transcript": 2}, (
        "FORK DELTA REVERTED: n_results no longer applies to each list on its own"
    )
    handle = col
    while not hasattr(handle, "_handle"):
        handle = getattr(handle, "inner", None) or handle._inner
    handle = handle._handle
    sql, _ = sqlite_exact._compile_where(
        {"$and": [{"wing": "ops"}, drawer_kind.kind_where("curated")]},
        columns=handle.where_columns,
    )
    assert "drawer_kind = ?" in sql, (
        "FORK DELTA REVERTED: the kind filter parses JSON instead of reading drawer_kind"
    )
    (idx,) = handle.conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'idx_documents_drawer_kind'"
    ).fetchone()
    assert "drawer_kind, wing, dim" in idx, (
        "FORK DELTA REVERTED: the kind index lost wing; a wing-scoped transcript "
        "list reads every transcript row (~440 ms)"
    )
    real = col
    while not isinstance(real, sqlite_exact.SQLiteExactCollection):
        real = getattr(real, "_inner", None) or real.inner
    with real._cursor() as cur:
        fast = real._lexical_search_fts_by_kind(
            cur,
            fts_query="rollback OR policy",
            query="rollback policy",
            n_results=5,
            window=500,
            where={"$and": [{"wing": "ops"}, drawer_kind.kind_where("transcript")]},
            collection_id=real._collection_id(cur),
        )
    assert fast, (
        "FORK DELTA REVERTED: the kind-filtered lexical lane no longer takes the "
        "one-pass path; each list joins the whole FTS match set (unscoped search "
        "p50 ~425 ms instead of ~200 ms on the Mini palace)"
    )


def test_wing_routing_routes_hooks_and_refuses_writes_only_when_set(tmp_path, monkeypatch):
    """Fork delta: per-palace ``wing_routing`` (mempalace/wing_routing.py).

    The Mini keeps Mini-side ForgePoint sessions under ``sessions``, never
    ``forgepoint`` (fcore is ForgePoint's one source). A merge that takes
    upstream's ``hooks_cli`` wing derivation drops the routing silently: every
    resumed re-winged session goes back into ``forgepoint`` and the retired
    wing grows again. With the key absent the derivation must be unchanged
    (fcore, xcore and bcore never set it).
    """
    import json

    from mempalace import wing_routing

    home = tmp_path / "home"
    (home / ".mempalace").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    project = tmp_path / "code" / "forgepoint"
    (project / ".git").mkdir(parents=True)
    (project / ".palace-wing").write_text("forgepoint\n", encoding="utf-8")
    transcript = tmp_path / "s.jsonl"
    transcript.write_text(
        json.dumps({"type": "user", "cwd": str(project)}) + "\n", encoding="utf-8"
    )

    wing_routing._cache.clear()
    assert hooks_cli._ingest_wing(str(transcript)) == "forgepoint", (
        "FORK DELTA BROKEN: with no wing_routing key the derivation changed"
    )
    (home / ".mempalace" / "config.json").write_text(
        json.dumps({"wing_routing": {"refused_wings": ["forgepoint"], "refused_to": "sessions"}}),
        encoding="utf-8",
    )
    wing_routing._cache.clear()
    assert hooks_cli._ingest_wing(str(transcript)) == "sessions", (
        "FORK DELTA REVERTED: hooks no longer route a refused wing (wing_routing)"
    )
    assert hooks_cli._wing_from_cwd(str(project)) == "sessions"
    assert wing_routing.refused_write_error("forgepoint"), (
        "FORK DELTA REVERTED: writes into a refused wing are no longer refused"
    )
    src = inspect.getsource(__import__("mempalace.mcp_server", fromlist=["x"]))
    for tool in ("def tool_add_drawer", "def _update_drawer_locked", "def tool_diary_write"):
        body = src.split(tool, 1)[1].split("\ndef ", 1)[0]
        assert "_refused_wing_error(" in body, f"FORK DELTA REVERTED: {tool} lost the refusal"
    for mod, marker in (
        ("mempalace.miner", "refused_write_error(wing)"),
        ("mempalace.convo_miner", "refused_write_error(wing)"),
        ("mempalace.service", "route_hook_wing("),
    ):
        assert marker in inspect.getsource(__import__(mod, fromlist=["x"])), (
            f"FORK DELTA REVERTED: {mod} lost its wing_routing check"
        )
    wing_routing._cache.clear()
