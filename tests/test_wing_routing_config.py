"""Per-palace ``wing_routing`` (mempalace/wing_routing.py): hooks route, writes refuse.

The Mini keeps a record of sessions run for a project that lives in another
palace (ForgePoint on fcore), but never under that project's wing.
"""

import json
from pathlib import Path

import pytest

from mempalace import hooks_cli, wing_routing


def _transcript(tmp_path: Path, cwd: Path, name: str = "session.jsonl", folder=None) -> str:
    folder = folder or tmp_path
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(
        json.dumps({"type": "user", "cwd": str(cwd), "content": "hi"}) + "\n", encoding="utf-8"
    )
    return str(path)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A HOME whose ~/.mempalace/config.json the test writes."""
    h = tmp_path / "home"
    (h / ".mempalace").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    wing_routing._cache.clear()
    yield h
    wing_routing._cache.clear()


def _set_routing(home: Path, routing: dict) -> None:
    (home / ".mempalace" / "config.json").write_text(
        json.dumps({"wing_routing": routing}), encoding="utf-8"
    )
    wing_routing._cache.clear()


def _fp_project(tmp_path: Path) -> Path:
    project = tmp_path / "code" / "forgepoint"
    (project / ".git").mkdir(parents=True)
    (project / ".palace-wing").write_text("forgepoint\n", encoding="utf-8")
    return project


def test_key_absent_changes_nothing(tmp_path, home):
    project = _fp_project(tmp_path)
    assert wing_routing.load() is None
    assert hooks_cli._wing_from_cwd(str(project)) == "forgepoint"
    assert hooks_cli._wing_from_transcript_path(_transcript(tmp_path, project)) == "forgepoint"
    assert wing_routing.refused_write_error("forgepoint") is None


def test_cwd_under_a_path_prefix_routes(tmp_path, home):
    project = tmp_path / "code" / "renders"
    (project / "job-1").mkdir(parents=True)
    _set_routing(home, {"path_prefixes": [{"path_prefix": str(project), "wing": "sessions"}]})
    assert hooks_cli._wing_from_cwd(str(project / "job-1")) == "sessions"
    assert hooks_cli._wing_from_cwd(str(tmp_path / "code" / "renders-other")) == "renders-other"


def test_palace_wing_pin_of_a_refused_wing_routes(tmp_path, home):
    project = _fp_project(tmp_path)
    _set_routing(home, {"refused_wings": ["forgepoint"], "refused_to": "sessions"})
    transcript = _transcript(tmp_path, project / "apps")
    assert hooks_cli._wing_from_transcript_path(transcript) == "sessions"
    assert hooks_cli._ingest_wing(transcript) == "sessions"


def test_transcript_folder_matches_without_a_cwd(tmp_path, home):
    """No cwd in the JSONL: the encoded .claude/projects folder still routes."""
    _set_routing(
        home,
        {
            "path_prefixes": [
                {"path_prefix": "/Volumes/xData/codeXD/forgepoint", "wing": "sessions"}
            ]
        },
    )
    folder = (
        tmp_path / ".claude" / "projects" / "-Volumes-xData-codeXD-forgepoint--claude-worktrees-x"
    )
    folder.mkdir(parents=True)
    path = folder / "s.jsonl"
    path.write_text(json.dumps({"type": "user", "content": "no cwd here"}) + "\n", encoding="utf-8")
    assert hooks_cli._wing_from_transcript_path(str(path)) == "sessions"


def test_worktree_of_a_routed_repo_routes(tmp_path, home):
    main = tmp_path / "code" / "fp-main"
    checkout = tmp_path / "state" / "herdr-spawn" / "x" / "worktree"
    (main / ".git" / "worktrees" / "worktree").mkdir(parents=True)
    checkout.mkdir(parents=True)
    (checkout / ".git").write_text(
        f"gitdir: {main / '.git' / 'worktrees' / 'worktree'}\n", encoding="utf-8"
    )
    assert hooks_cli._wing_from_cwd(str(checkout)) == "fp-main"
    _set_routing(home, {"path_prefixes": [{"path_prefix": str(main), "wing": "sessions"}]})
    assert hooks_cli._wing_from_cwd(str(checkout)) == "sessions"


def test_a_prefix_route_into_a_refused_wing_goes_to_refused_to():
    routing = wing_routing.from_dict(
        {"refused_wings": ["a"], "path_prefixes": [{"path_prefix": "/x/y", "wing": "a"}]}
    )
    assert routing.refused_to == "sessions"
    assert wing_routing.route_hook_wing("b", paths=["/x/y/z"], routing=routing) == "sessions"
    assert wing_routing.route_hook_wing("a", routing=routing) == "sessions"
    assert wing_routing.route_hook_wing("c", routing=routing) == "c"


# --- writes ---------------------------------------------------------------------


@pytest.fixture
def palace(monkeypatch, config, palace_path, kg):
    from mempalace import mcp_server

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    monkeypatch.setattr(mcp_server, "_config", config)
    monkeypatch.setattr(mcp_server, "_get_kg", lambda *a, **kw: kg)
    monkeypatch.setattr(mcp_server, "_collection_cache", None)
    monkeypatch.setattr(mcp_server, "_metadata_cache", None)
    return mcp_server


def _refuse(config, wings, hint="ForgePoint lives on fcore."):
    config._file_config["wing_routing"] = {
        "refused_wings": wings,
        "refused_to": "sessions",
        "refused_hint": hint,
    }


def test_refused_wing_writes_fail_with_one_line(palace, config):
    ok = palace.tool_add_drawer(
        wing="forgepoint", room="decisions", content="filed before the rule"
    )
    assert ok["success"]
    _refuse(config, ["forgepoint"])
    add = palace.tool_add_drawer(wing="forgepoint", room="decisions", content="a new decision")
    assert (
        add["success"] is False
        and "not kept in this palace" in add["error"]
        and "fcore" in add["error"]
    )
    upd = palace.tool_update_drawer(drawer_id=ok["drawer_id"], content="changed")
    assert upd["success"] is False and "not kept" in upd["error"]
    move = palace.tool_add_drawer(wing="sessions", room="r", content="elsewhere")
    assert move["success"]
    into = palace.tool_update_drawer(drawer_id=move["drawer_id"], wing="forgepoint")
    assert into["success"] is False
    diary = palace.tool_diary_write(agent_name="claude", entry="checkpoint", wing="forgepoint")
    assert diary["success"] is False and "not kept" in diary["error"]
    assert palace.tool_add_drawer(wing="sessions", room="r", content="still fine")["success"]


def test_refused_wing_batch_step_fails(palace, config):
    from mempalace import service

    _refuse(config, ["forgepoint"])
    result = service.run_batch(
        {
            "wing": "forgepoint",
            "steps": [
                {
                    "id": "f1",
                    "tool": "add-drawer",
                    "args": {"wing": "forgepoint", "room": "r", "content": "x"},
                }
            ],
        }
    )
    assert result.get("success") is False
    assert "not kept in this palace" in json.dumps(result)


# --- a re-winged session whose file grows ------------------------------------------


def test_remine_of_a_rewinged_changed_session_stays_in_the_route(tmp_path, home, monkeypatch):
    from mempalace.convo_miner import mine_convos
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace_path = str(tmp_path / "palace")
    project = _fp_project(tmp_path)
    sessions_dir = tmp_path / "transcripts"
    lines = []
    for n in range(6):
        lines.append(
            {
                "type": "user",
                "cwd": str(project),
                "message": {
                    "role": "user",
                    "content": f"question {n} about the cabin shipment schedule and its customs paperwork",
                },
            }
        )
        lines.append(
            {
                "type": "assistant",
                "cwd": str(project),
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": f"answer {n}: the shipment leaves on day {n + 50}, paperwork is the commercial invoice and the packing list",
                        }
                    ],
                },
            }
        )
    sessions_dir.mkdir()
    path = sessions_dir / "s1.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    # Before the rule: the hook derivation files it into forgepoint.
    wing = hooks_cli._ingest_wing(str(path))
    assert wing == "forgepoint"
    mine_convos(str(sessions_dir), palace_path, wing=wing)
    col = get_collection(palace_path, create=False)
    first = col.get(where={"wing": "forgepoint"}, include=[])["ids"]
    assert first

    # The rewing moves the session to sessions; the rule is set.
    col.update(ids=first, metadatas=[{"wing": "sessions"}] * len(first))
    _set_routing(home, {"refused_wings": ["forgepoint"], "refused_to": "sessions"})

    # The session is resumed: the file grows, the hook ingests it again.
    more = [
        {
            "type": "user",
            "cwd": str(project),
            "message": {
                "role": "user",
                "content": "one more question about the crane booking for unloading",
            },
        },
        {
            "type": "assistant",
            "cwd": str(project),
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "the crane is booked for the morning of day 58"}
                ],
            },
        },
    ]
    with open(path, "a", encoding="utf-8") as f:
        for x in more:
            f.write(json.dumps(x) + "\n")
    wing = hooks_cli._ingest_wing(str(path))
    assert wing == "sessions"
    mine_convos(str(sessions_dir), palace_path, wing=wing)
    col = get_collection(palace_path, create=False)
    assert col.get(where={"wing": "forgepoint"}, include=[])["ids"] == []
    assert len(col.get(where={"wing": "sessions"}, include=[])["ids"]) >= len(first)
