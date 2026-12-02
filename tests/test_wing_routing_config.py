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
    """Edit the config FILE after the server loaded it: the refusal must follow."""
    data = json.loads(config._config_file.read_text(encoding="utf-8"))
    data["wing_routing"] = {
        "refused_wings": wings,
        "refused_to": "sessions",
        "refused_hint": hint,
    }
    config._config_file.write_text(json.dumps(data), encoding="utf-8")
    wing_routing._cache.clear()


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


def test_refused_wing_batch_step_fails(palace, config, palace_path, monkeypatch):
    from mempalace import service

    # run_batch sets this itself; monkeypatch puts the old value back after.
    monkeypatch.setenv("MEMPALACE_PALACE_PATH", palace_path)
    _refuse(config, ["forgepoint"])
    result = service.run_batch(
        {
            "palace_path": palace_path,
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


# --- review findings (91b6e054) ---------------------------------------------------


def test_a_sibling_project_sharing_the_prefix_name_is_not_routed(tmp_path, home):
    code = tmp_path / "code"
    routed = code / "forgepoint"
    (routed / "sub").mkdir(parents=True)
    other = code / "forgepoint-tools"
    (other / ".git").mkdir(parents=True)
    _set_routing(home, {"path_prefixes": [{"path_prefix": str(routed), "wing": "sessions"}]})
    projects = tmp_path / ".claude" / "projects"

    # With a cwd: the cwd decides, the folder name is never consulted.
    with_cwd = _transcript(
        tmp_path, other, folder=projects / wing_routing.claude_encode(str(other))
    )
    assert hooks_cli._wing_from_transcript_path(with_cwd) == "forgepoint-tools"

    # Without a cwd: the sibling that exists owns its folder.
    def bare(folder_path: Path) -> str:
        folder_path.mkdir(parents=True, exist_ok=True)
        t = folder_path / "s.jsonl"
        t.write_text(json.dumps({"type": "queue-operation"}) + "\n", encoding="utf-8")
        return str(t)

    sibling = bare(projects / wing_routing.claude_encode(str(other)))
    assert hooks_cli._wing_from_transcript_path(sibling) != "sessions"
    inside = bare(projects / wing_routing.claude_encode(str(routed / "sub")))
    assert hooks_cli._wing_from_transcript_path(inside) == "sessions"


def test_the_refusal_follows_config_edits_without_a_restart(palace, config):
    _refuse(config, ["forgepoint"])
    assert palace.tool_add_drawer(wing="forgepoint", room="r", content="x")["success"] is False
    data = json.loads(config._config_file.read_text(encoding="utf-8"))
    data.pop("wing_routing")
    config._config_file.write_text(json.dumps(data), encoding="utf-8")
    assert palace.tool_add_drawer(wing="forgepoint", room="r", content="x")["success"]


def test_mining_into_a_refused_wing_files_nothing(tmp_path, home, monkeypatch):
    from mempalace import miner
    from mempalace.convo_miner import mine_convos
    from mempalace.palace import get_collection

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    palace_path = str(tmp_path / "palace")
    project = _fp_project(tmp_path)
    (project / "notes.md").write_text("ForgePoint cabin design notes. " * 40, encoding="utf-8")
    convos = tmp_path / "convos"
    convos.mkdir()
    (convos / "c.txt").write_text(
        "> what ships on monday?\nThe cabin frames and the panels ship on monday.\n" * 5,
        encoding="utf-8",
    )
    _set_routing(home, {"refused_wings": ["forgepoint"], "refused_to": "sessions"})

    miner.mine(str(project), palace_path)  # wing from the folder name: forgepoint
    miner.mine(str(project), palace_path, wing_override="ForgePoint")
    mine_convos(str(convos), palace_path, wing="forgepoint")
    try:
        col = get_collection(palace_path, create=False)
    except Exception:
        return  # nothing was ever filed, so there is no collection
    assert col.count() == 0


def test_refused_wings_match_case_blind_and_without_the_wing_prefix(home):
    _set_routing(home, {"refused_wings": ["forgepoint"]})
    for variant in ("forgepoint", "ForgePoint", "wing_forgepoint", " FORGEPOINT "):
        assert wing_routing.refused_write_error(variant), variant
        assert wing_routing.route_hook_wing(variant) == "sessions"
    assert wing_routing.refused_write_error("forgepoint-tools") is None


def test_the_route_target_is_never_refused(home, capsys):
    wing_routing._warned.clear()
    _set_routing(home, {"refused_wings": ["forgepoint", "sessions"]})
    assert wing_routing.route_hook_wing("forgepoint") == "sessions"
    assert wing_routing.refused_write_error("sessions") is None
    assert "not refused" in capsys.readouterr().err


def test_the_longest_matching_prefix_wins(tmp_path, home):
    outer = tmp_path / "data"
    inner = outer / "renders"
    (inner / "job").mkdir(parents=True)
    _set_routing(
        home,
        {
            "path_prefixes": [
                {"path_prefix": str(outer), "wing": "sessions"},
                {"path_prefix": str(inner), "wing": "renders-log"},
            ]
        },
    )
    assert wing_routing.route_hook_wing("x", paths=[str(inner / "job")]) == "renders-log"
    assert wing_routing.route_hook_wing("x", paths=[str(outer)]) == "sessions"


def test_a_diary_queued_before_the_rule_is_rerouted_not_failed(
    palace, config, palace_path, monkeypatch
):
    from mempalace import service

    monkeypatch.setattr(wing_routing, "_config_file", lambda: config._config_file)
    monkeypatch.setenv("MEMPALACE_PALACE_PATH", palace_path)  # run_diary_write sets it
    _refuse(config, ["forgepoint"])
    result = service.run_diary_write(
        {
            "palace_path": palace_path,
            "agent_name": "claude",
            "entry": "checkpoint from before",
            "wing": "forgepoint",
        }
    )
    assert result["success"], result
    col = palace._get_collection()
    rows = col.get(where={"room": "diary"}, include=["metadatas"])["metadatas"]
    assert [m["wing"] for m in rows] == ["sessions"]
