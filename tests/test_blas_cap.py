"""BLAS/OpenMP thread caps live in server entry points, not at import (upstream c201f709).

Ported from upstream ``tests/test_light_mcp_and_blas_cap.py``. Dropped: the light MCP
server, ``mcp_proxy``, the Antigravity sidecar bridge and the safe module launcher, which
the fork does not have. Added: the fork's write daemon stays uncapped, and the
``mempalace-mcp`` console script (``mcp_server:main`` here, not a proxy) is capped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

_CAP_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_UNSET = dict.fromkeys(_CAP_VARS)
_CAPPED = dict.fromkeys(_CAP_VARS, "1")

# Loaded through PYTHONPATH as ``sitecustomize`` in each probed interpreter:
# records the thread variables at the moment numpy is first imported (the
# point OpenBLAS reads them) and again at exit.
_PROBE_SITECUSTOMIZE = """
import atexit, json, os, sys
_OUT = os.environ["MEMPALACE_BLAS_PROBE_OUT"]
_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_STATE = {"at_numpy": None}


class _NumpyImportProbe:
    def find_spec(self, name, path=None, target=None):
        if name == "numpy" and _STATE["at_numpy"] is None:
            _STATE["at_numpy"] = {v: os.environ.get(v) for v in _VARS}
        return None


sys.meta_path.insert(0, _NumpyImportProbe())


def _dump():
    with open(_OUT, "w", encoding="utf-8") as fh:
        json.dump(
            {"at_numpy": _STATE["at_numpy"], "at_exit": {v: os.environ.get(v) for v in _VARS}},
            fh,
        )


atexit.register(_dump)
"""


def _probe_thread_env(tmp_path, argv, *, preset=None):
    """Run ``argv`` with the probe loaded; return its recorded thread variables."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir(exist_ok=True)
    (probe_dir / "sitecustomize.py").write_text(_PROBE_SITECUSTOMIZE, encoding="utf-8")
    out = tmp_path / "probe.json"
    env = os.environ.copy()
    for var in _CAP_VARS:
        env.pop(var, None)
    env.update(preset or {})
    env["PYTHONPATH"] = os.pathsep.join([str(probe_dir), str(REPO_ROOT)])
    env["MEMPALACE_BLAS_PROBE_OUT"] = str(out)
    env["HOME"] = str(tmp_path / "home")
    env["USERPROFILE"] = str(tmp_path / "home")
    env["MEMPALACE_PALACE_PATH"] = str(tmp_path / "palace")
    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
    )
    assert out.exists(), f"probe did not run (rc={proc.returncode}): {proc.stderr[-2000:]}"
    return json.loads(out.read_text(encoding="utf-8")), proc


def _entry(code: str) -> list[str]:
    return [sys.executable, "-c", "import sys\n" + code]


def test_importing_mempalace_leaves_blas_and_omp_threads_alone(tmp_path) -> None:
    """A library import (mempalace-api does this) must not cap the host's thread pools."""
    data, proc = _probe_thread_env(
        tmp_path,
        _entry("import mempalace, mempalace.searcher, mempalace.mcp_server, numpy"),
    )
    assert proc.returncode == 0, proc.stderr
    assert data == {"at_numpy": _UNSET, "at_exit": _UNSET}


def test_importing_mempalace_does_not_load_numpy(tmp_path) -> None:
    """Server entry points cap after ``import mempalace``, so the package must stay numpy-free."""
    data, proc = _probe_thread_env(tmp_path, _entry("import mempalace"))
    assert proc.returncode == 0, proc.stderr
    assert data["at_numpy"] is None


def test_cli_compute_command_leaves_blas_and_omp_threads_alone(tmp_path) -> None:
    """``mempalace mine`` keeps every core for embedding and exact scans."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.md").write_text("# Notes\n\nThread caps belong to servers.\n")
    data, proc = _probe_thread_env(
        tmp_path,
        _entry(
            "sys.argv = ['mempalace', '--palace', sys.argv[1], 'mine', sys.argv[2], '--dry-run']\n"
            "from mempalace.cli import main\n"
            "main()"
        )
        + [str(tmp_path / "palace"), str(project)],
    )
    assert proc.returncode == 0, proc.stderr
    assert data["at_exit"] == _UNSET
    assert data["at_numpy"] == _UNSET


def test_write_daemon_is_not_capped(tmp_path) -> None:
    """Fork decision: the daemon runs one compute job at a time and keeps every core."""
    data, proc = _probe_thread_env(
        tmp_path, [sys.executable, "-m", "mempalace.daemon", "serve", "--help"]
    )
    assert proc.returncode == 0, proc.stderr
    assert data["at_exit"] == _UNSET
    assert data["at_numpy"] == _UNSET


_SERVER_ENTRY_POINTS = {
    # mempalace-mcp console script: mcp_server:main, imported first
    "mcp-console": _entry(
        "sys.argv = ['mempalace-mcp', '--help']\nfrom mempalace.mcp_server import main\nmain()"
    ),
    # python -m mempalace.mcp_server, which is how ``mempalace serve`` starts it
    "mcp-module": [sys.executable, "-m", "mempalace.mcp_server", "--help"],
}


@pytest.mark.parametrize("name", sorted(_SERVER_ENTRY_POINTS))
def test_server_entry_points_cap_blas_threads_before_numpy(tmp_path, name) -> None:
    data, proc = _probe_thread_env(tmp_path, _SERVER_ENTRY_POINTS[name])
    assert proc.returncode == 0, proc.stderr
    assert data == {"at_numpy": _CAPPED, "at_exit": _CAPPED}


@pytest.mark.parametrize("name", sorted(_SERVER_ENTRY_POINTS))
def test_server_entry_points_preserve_explicit_thread_env_vars(tmp_path, name) -> None:
    """Operator-configured thread counts win over the server default."""
    preset = {"OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "3"}
    data, proc = _probe_thread_env(tmp_path, _SERVER_ENTRY_POINTS[name], preset=preset)
    assert proc.returncode == 0, proc.stderr
    assert data == {"at_numpy": preset, "at_exit": preset}


def test_serve_passes_blas_cap_to_server_child(tmp_path, monkeypatch) -> None:
    import subprocess as _subprocess

    from mempalace import cli

    captured = {}

    class _Exec(Exception):
        pass

    def _capture(argv, env):
        captured["argv"] = argv
        captured["env"] = env
        raise _Exec

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.setattr(cli.os, "execve", lambda path, argv, env: _capture(argv, env))
    monkeypatch.setattr(_subprocess, "run", lambda argv, env=None, **kw: _capture(argv, env))
    args = argparse.Namespace(
        host="127.0.0.1",
        port=8765,
        backend=None,
        global_backend=None,
        palace=str(tmp_path / "palace"),
        token=None,
        tls_cert=None,
        tls_key=None,
        read_only=False,
        allow_insecure=False,
    )
    with pytest.raises(_Exec):
        cli.cmd_serve(args)
    env = captured["env"]
    assert "mempalace.mcp_server" in captured["argv"]
    assert (env["OPENBLAS_NUM_THREADS"], env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"]) == (
        "1",
        "6",
        "1",
    )
    # The serving CLI process itself is not capped.
    assert "OPENBLAS_NUM_THREADS" not in os.environ


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["/usr/local/bin/mempalace-mcp", "--transport", "http"], True),
        (["mempalace-mcp"], True),
        (["C:\\venv\\Scripts\\mempalace-mcp.exe"], True),
        (["C:\\venv\\Scripts\\mempalace-mcp-script.py"], True),
        (["/usr/local/bin/mempalace", "search", "x"], False),
        (["/usr/local/bin/memp"], False),
        (["-c"], False),
        ([""], False),
        ([], False),
    ],
)
def test_launched_as_console_script_reads_argv0(monkeypatch, argv, expected) -> None:
    from mempalace import _blas_threads

    monkeypatch.setattr(sys, "argv", argv)
    assert _blas_threads.launched_as_console_script("mempalace-mcp") is expected
