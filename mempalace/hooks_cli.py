"""
Hook logic for MemPalace — Python implementation of session-start, stop, session-end, and precompact hooks.

Reads JSON from stdin, outputs JSON to stdout.
Supported hooks: session-start, stop, session-end, precompact
Supported harnesses: claude-code, codex (extensible to cursor, gemini, etc.)
"""

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote, unquote

from mempalace import transcript_cursor
from mempalace._proc import safe_child_env
from mempalace.config import MempalaceConfig
from mempalace.write_routing import (
    ResolvedWriteRoutingPolicy,
    WriteRoutingDecision,
    WriteRoutingError,
    WriteRoutingPolicy,
    choose_write_route,
)

SAVE_INTERVAL = 15
STATE_DIR = Path.home() / ".mempalace" / "hook_state"
PALACE_ROOT = Path.home() / ".mempalace"


def _detached_popen_kwargs() -> dict:
    """Kwargs that give a Popen child a hidden console so the hook can exit.

    Without these, Windows holds the parent open until the child closes the
    inherited stdout/stderr handles — manifesting as "Stop hook hangs" at
    session end (#1268). On POSIX the parent can already exit (orphan
    reparents to init), but ``start_new_session`` makes the boundary
    explicit so signals to the hook don't propagate to the background mine.
    """
    kwargs: dict = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt":
        flags = 0
        for name in ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP", "CREATE_BREAKAWAY_FROM_JOB"):
            flags |= getattr(subprocess, name, 0)
        if flags:
            kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    return kwargs


def _palace_root_exists() -> bool:
    """User-removable kill-switch.

    If ~/.mempalace/ does not exist, the user has explicitly cleared it.
    All hook side effects (logging, state dir creation, mining, ingestion)
    must respect this and short-circuit BEFORE touching disk — including
    before logging the short-circuit itself.

    Uses ``is_dir()`` rather than ``exists()`` so a stray regular file at
    ``~/.mempalace`` (or a broken symlink) is treated as absent — otherwise
    the kill-switch would be bypassed and ``STATE_DIR.mkdir()`` would later
    crash on ``NotADirectoryError``.
    """
    return PALACE_ROOT.is_dir()


def _mempalace_python() -> str:
    """Return the python interpreter that has mempalace installed.

    When hooks are invoked by Claude Code, sys.executable may be the system
    python which lacks chromadb and other deps.  Resolution order:
    1. MEMPALACE_PYTHON env var (explicit override)
    2. Venv python from package install path
    3. Editable install: venv/ sibling to mempalace/
    4. sys.executable fallback
    """
    # Honor explicit override (used by shell hook wrappers)
    env_python = os.environ.get("MEMPALACE_PYTHON", "")
    if env_python and os.path.isfile(env_python) and os.access(env_python, os.X_OK):
        return env_python
    # This file lives at <venv>/lib/pythonX.Y/site-packages/mempalace/hooks_cli.py
    # or <project>/mempalace/hooks_cli.py (editable install).
    #
    # ``parents[3]`` / ``parents[1]`` would raise IndexError when the package
    # lives at a shallow filesystem path — Docker containers mounting at
    # ``/work``, ``/opt/app``, or other minimal-prefix installs don't have 4
    # (or sometimes even 2) parent directories. Use ``len(parents)`` to
    # check the depth before indexing; LBYL is the standard Python idiom
    # for bounded-integer lookups. Per PR #1580 review (gemini-code-assist,
    # medium priority).
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        venv_bin = parents[3] / "bin" / "python"
        if venv_bin.is_file():
            return str(venv_bin)
    # Editable install: assumes project root has a venv/ sibling to mempalace/
    if len(parents) > 1:
        project_venv = parents[1] / "venv" / "bin" / "python"
        if project_venv.is_file():
            return str(project_venv)
    return sys.executable


_RECENT_MSG_COUNT = 30  # how many recent user messages to summarize

# How long a hook waits for its daemon job before handing it off (fork). A
# diary job runs in 0.02-0.36 s on an idle queue, so 3 s covers it with room to
# spare. The daemon has one worker: a job queued behind a running mine waits
# for that mine, and waiting longer only stalls the agent, since the job is
# durable in the queue either way. The harness kills these hooks at 30 s.
_DIARY_HANDOFF_WAIT_SECONDS = 3.0
_SYNC_MINE_HANDOFF_WAIT_SECONDS = 3.0

STOP_BLOCK_REASON = (
    "MemPalace auto-save checkpoint. "
    "Use mempalace_diary_write (session summary) and mempalace_add_drawer "
    "(quotes, decisions, code) to save session content. "
    "Do NOT use native auto-memory files."
)

PRECOMPACT_BLOCK_REASON = (
    "MemPalace emergency save — compaction imminent. "
    "Use mempalace_diary_write (thorough summary) and mempalace_add_drawer "
    "(ALL quotes, decisions, code, context) to save ALL content before context is lost. "
    "Do NOT use native auto-memory files."
)


def _sanitize_session_id(session_id: str) -> str:
    """Only allow alnum, dash, underscore to prevent path traversal."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    return sanitized or "unknown"


def _validate_transcript_path(transcript_path: str) -> Path:
    """Validate and resolve a transcript path, rejecting paths outside expected roots.

    Returns a resolved Path if valid, or None if the path should be rejected.
    Accepted paths must:
    - Have a .jsonl or .json extension
    - Not contain '..' after resolution (path traversal prevention)
    """
    if not transcript_path:
        return None
    path = Path(transcript_path).expanduser().resolve()
    if path.suffix not in (".jsonl", ".json"):
        return None
    # Reject if the original input contained '..' traversal components
    if ".." in Path(transcript_path).parts:
        return None
    return path


def _grok_human_text(entry) -> Optional[str]:
    """Return the text of a human prompt line from Grok's ``chat_history.jsonl``.

    Grok writes ``{"type": "user", "content": [{"type": "text", ...}]}`` for the
    context preamble and every injected system reminder as well as for real
    prompts. Only a typed prompt carries ``prompt_index``; injected lines carry
    ``synthetic_reason`` instead, and the preamble carries neither. Returns
    ``None`` for anything that is not a human prompt.

    The Stop-hook count uses this rule: a change here must bump
    ``_COUNT_RECIPE``, or stored transcript cursors keep the old count.
    """
    if not isinstance(entry, dict) or entry.get("type") != "user":
        return None
    if "prompt_index" not in entry or "synthetic_reason" in entry:
        return None
    content = entry.get("content", "")
    if isinstance(content, list):
        content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    if not isinstance(content, str) or "<command-message>" in content:
        return None
    return content


# Bump when the counting rules below (or _grok_human_text) change, so stored
# cursors are recounted.
# Fork recipe: one counter that sums Claude, pi, Codex event_msg and Grok
# prompts (upstream splits Codex into two counters and counts response_item).
_COUNT_RECIPE = "human-messages/xdev-1"
_CURSOR_SUBDIR = "transcript_cursors"

# A counted line always holds the exact string "user" (a role, or Grok's
# ``"type": "user"``) or "user_message" (a Codex event type). JSON can spell
# those only literally or with \u005f / \u006X / \u007X escapes, so a line with
# none of the three is provably not counted and is never parsed.
_USER_ESCAPE = re.compile(rb"\\u00[5-7]")


def _may_count(line: bytes) -> bool:
    return b'"user"' in line or b'"user_message"' in line or _USER_ESCAPE.search(line) is not None


def _new_count_state() -> dict:
    return {"count": 0}


def _count_entry(state: dict, entry) -> None:
    """Fold one parsed transcript record into the human-message counter."""
    try:
        msg = entry.get("message", {})
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                if "<command-message>" in content:
                    return
            elif isinstance(content, list):
                text = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
                if "<command-message>" in text:
                    return
            state["count"] += 1
        # Also handle Codex CLI transcript format
        # {"type": "event_msg", "payload": {"type": "user_message", "message": "..."}}
        elif entry.get("type") == "event_msg":
            payload = entry.get("payload", {})
            if isinstance(payload, dict) and payload.get("type") == "user_message":
                msg_text = payload.get("message", "")
                if isinstance(msg_text, str) and "<command-message>" not in msg_text:
                    state["count"] += 1
        # Grok chat_history.jsonl format
        elif _grok_human_text(entry) is not None:
            state["count"] += 1
    except (AttributeError, TypeError):
        # Non-dict records, or a list block whose "text" is not a string.
        pass


def _feed_count(state: dict, chunk: bytes) -> None:
    for entry in transcript_cursor.iter_records(chunk, keep=_may_count):
        _count_entry(state, entry)


def _count_total(state: dict) -> int:
    return state["count"]


def _cursor_sidecar(path: Path) -> Path:
    return STATE_DIR / _CURSOR_SUBDIR / transcript_cursor.sidecar_name(path)


def _valid_count_state(state: dict) -> bool:
    keys = _new_count_state().keys()
    return state.keys() == keys and all(type(state[k]) is int and state[k] >= 0 for k in keys)


def _ensure_cursor_dir() -> None:
    for d in (STATE_DIR, STATE_DIR / _CURSOR_SUBDIR):
        d.mkdir(parents=True, exist_ok=True)
        try:
            d.chmod(0o700)
        except (OSError, NotImplementedError):
            pass


def _count_with_cursor(path: Path) -> int:
    """Count via the stored cursor, parsing only what was appended since."""
    sidecar = _cursor_sidecar(path)
    previous = transcript_cursor.load_cursor(sidecar)
    if previous is not None and not _valid_count_state(previous.state):
        previous = None
    scan = transcript_cursor.advance(
        path,
        previous,
        recipe=_COUNT_RECIPE,
        initial_state=_new_count_state,
        feed=_feed_count,
    )
    if scan is None:
        return 0
    if previous is not None and not scan.resumed:
        _log(f"transcript cursor {scan.reason}; recounted {path.name}")
    if scan.cursor != previous and _palace_root_exists():
        try:
            _ensure_cursor_dir()
            transcript_cursor.save_cursor(sidecar, scan.cursor)
        except OSError as exc:
            _log(f"WARNING: could not save transcript cursor: {exc}")
    state = dict(scan.cursor.state)
    if scan.tail:
        # An unterminated last line still counts, but is not committed: the
        # writer may be mid-line.
        _feed_count(state, scan.tail)
    return _count_total(state)


def _count_human_messages(transcript_path: str) -> int:
    """Count human messages in a JSONL transcript, skipping command-messages.

    Keeps a verified append cursor per transcript under ``hook_state/`` so a
    Stop only parses the lines appended since the previous one.
    """
    path = _validate_transcript_path(transcript_path)
    if path is None:
        if transcript_path:
            _log(f"WARNING: transcript_path rejected by validator: {transcript_path!r}")
        return 0
    if not path.is_file():
        return 0
    try:
        return _count_with_cursor(path)
    except OSError:
        return 0
    except Exception as exc:  # never let cursor bookkeeping break the hook
        _log(f"WARNING: transcript cursor failed ({exc!r}); counting without it")
        try:
            _cursor_sidecar(path).unlink()
        except OSError:
            pass
    try:
        scan = transcript_cursor.advance(
            path, None, recipe=_COUNT_RECIPE, initial_state=_new_count_state, feed=_feed_count
        )
    except Exception as exc:
        _log(f"WARNING: could not count transcript messages ({exc!r})")
        return 0
    if scan is None:
        return 0
    state = dict(scan.cursor.state)
    _feed_count(state, scan.tail)
    return _count_total(state)


def _clear_transcript_cursor(transcript_path: str) -> None:
    """Drop the stored count cursor for a transcript whose session ended."""
    try:
        path = _validate_transcript_path(transcript_path) if transcript_path else None
        if path is not None:
            _cursor_sidecar(path).unlink()
    except Exception:  # best-effort cleanup inside a finally; never raise
        pass


_state_dir_initialized = False


def _log(message: str):
    """Append to hook state log file."""
    if not _palace_root_exists():
        return  # User removed the palace; do not recreate by logging
    global _state_dir_initialized
    try:
        if not _state_dir_initialized:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                STATE_DIR.chmod(0o700)
            except (OSError, NotImplementedError):
                pass
            _state_dir_initialized = True
        log_path = STATE_DIR / "hook.log"
        is_new = not log_path.exists()
        timestamp = datetime.now().strftime("%H:%M:%S")
        with open(log_path, "a") as f:
            f.write(f"[{timestamp}] {message}\n")
        if is_new:
            try:
                log_path.chmod(0o600)
            except (OSError, NotImplementedError):
                pass
    except OSError:
        pass


def _output(data: dict):
    """Print JSON to stdout without importing modules that may redirect streams.

    If mempalace.mcp_server is already loaded, reuse its saved real stdout fd.
    Otherwise, write directly to fd 1 so hook responses still go to stdout even
    if sys.stdout has been redirected elsewhere.
    """
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    real_stdout_fd: int | None = None
    mcp_mod = sys.modules.get("mempalace.mcp_server") or sys.modules.get(
        f"{__package__}.mcp_server" if __package__ else "mcp_server"
    )
    if mcp_mod is not None:
        real_stdout_fd = getattr(mcp_mod, "_REAL_STDOUT_FD", None)

    fd = real_stdout_fd if real_stdout_fd is not None else 1
    offset = 0
    try:
        while offset < len(payload):
            try:
                offset += os.write(fd, payload[offset:])
            except InterruptedError:
                continue
        return
    except OSError:
        pass

    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def _get_mine_targets() -> list[tuple[str, str]]:
    """Return the list of ``(dir, mode)`` targets for auto-ingest.

    MEMPAL_DIR (when set and resolvable) contributes a ``"projects"``
    target. Transcript ingestion is handled separately by
    ``_ingest_transcript`` — emitting it here too would double-mine the
    same JSONL into a different wing on every hook fire (#1231 review).

    An empty list means no MEMPAL_DIR ingest should run.
    """
    targets: list[tuple[str, str]] = []
    mempal_dir = os.environ.get("MEMPAL_DIR", "")
    if mempal_dir:
        resolved = Path(mempal_dir).expanduser().resolve()
        if resolved.is_dir():
            targets.append((str(resolved), "projects"))
    return targets


# Per-target PID guard.
#
# Hook fires ingest mines in the background. If a previous fire's child is
# still running for the *same* target (same source dir, mode, wing), the new
# fire should skip rather than pile up — multiple concurrent mines against the
# same source corrupt the HNSW index and exhaust disk via duplicate upserts
# (#1212, #1206). But mines targeting *different* sources / modes must remain
# independent so the user can have e.g. project-mining and transcript-ingest
# running in parallel.
#
# The single ``mine.pid`` global file used previously failed both ways: the
# guard was rebuilt every spawn (so two near-simultaneous fires both passed
# the check before either wrote), and the file was unconditionally overwritten
# (so the second spawn lost the first PID, orphaning it). The replacement is
# a directory of per-target slots, claimed via ``O_CREAT | O_EXCL`` so the
# claim is atomic and per-target.
_MINE_PID_DIR = STATE_DIR / "mine_pids"

# The per-process PID file path is communicated to the mine subprocess via
# this env var so the child's cleanup hook (in miner.py) can remove its
# own slot on exit without scanning the whole directory.
_MINE_PID_FILE_ENV = "MEMPALACE_MINE_PID_FILE"

# Maximum wall-clock hours a mine subprocess is allowed to run before its
# PID slot is treated as stale (even if the process is still alive).  A
# wedged mine — e.g. one that is blocking indefinitely on ChromaDB
# cold-init under concurrent Windows load (#1552) — would otherwise hold
# its slot forever.  Set MEMPALACE_MINE_TIMEOUT_HOURS=0 to disable the
# timeout (slots are reclaimed only when the PID is dead).
_MINE_TIMEOUT_HOURS_ENV = "MEMPALACE_MINE_TIMEOUT_HOURS"
_MINE_TIMEOUT_HOURS_DEFAULT = 2.0


def _mine_slot_timeout_secs() -> float:
    """Return the configured mine-slot timeout in seconds.

    Reads ``MEMPALACE_MINE_TIMEOUT_HOURS`` from the environment (float).
    Returns 0 if the env var is set to 0 or is not parseable.
    """
    raw = os.environ.get(_MINE_TIMEOUT_HOURS_ENV, "")
    if raw:
        try:
            hours = float(raw)
            return max(0.0, hours) * 3600
        except ValueError:
            return 0.0
    return _MINE_TIMEOUT_HOURS_DEFAULT * 3600


def _pid_file_for_cmd(cmd: list[str]) -> Path:
    """Return the per-target PID file path for a mine subcommand.

    The key is derived from the mine arguments (everything after ``mine``)
    so different (dir, mode, wing) combinations get independent slots.
    Two fires with the same arguments collapse to the same slot — which is
    exactly the dedup we want.
    """
    try:
        idx = cmd.index("mine")
        key = " ".join(cmd[idx:])
    except ValueError:
        key = " ".join(cmd)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return _MINE_PID_DIR / f"mine_{digest}.pid"


def _pid_alive(pid: int) -> bool:
    """Cross-platform existence check for a PID.

    On POSIX, ``os.kill(pid, 0)`` is the well-known no-op existence probe.
    On Windows, ``os.kill`` maps to ``TerminateProcess(handle, sig)`` and
    would *terminate* the target process with exit code ``sig`` — using
    it here would kill our own mine child (or worse, the caller itself).
    Use ``OpenProcess`` + ``GetExitCodeProcess`` via ctypes instead.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _mine_already_running(cmd: list[str]) -> bool:
    """Return True if a previous mine for ``cmd``'s target is still alive.

    The PID file format is ``{pid} {unix_timestamp}`` (timestamp added in
    #1552 to detect wedged subprocesses).  Old-format files (bare ``{pid}``)
    use the PID file's mtime as the approximate start time so a still-running
    pre-upgrade mine is not immediately misclassified as stale.

    A process is considered stale (and this function returns False) when:
    - the PID is dead, OR
    - the configured mine timeout is > 0 AND the process has been running
      longer than the timeout.
    """
    pid_file = _pid_file_for_cmd(cmd)
    try:
        recorded = pid_file.read_text().strip()
    except OSError:
        return False
    if not recorded:
        return False
    parts = recorded.split(None, 1)
    if not parts[0].isdigit():
        return False
    pid = int(parts[0])
    if not _pid_alive(pid):
        return False
    timeout_secs = _mine_slot_timeout_secs()
    if timeout_secs > 0:
        if len(parts) > 1 and parts[1]:
            try:
                start_ts = float(parts[1])
            except ValueError:
                return False
        else:
            try:
                start_ts = pid_file.stat().st_mtime
            except OSError:
                return True
        if time.time() - start_ts > timeout_secs:
            return False
    return True


def _create_mine_slot_with_placeholder(pid_file: Path) -> Path:
    """Atomically create a mine PID slot and write this hook PID into it.

    The slot body is ``{pid} {unix_timestamp}`` so that stale-by-age
    detection in ``_mine_already_running`` can determine how long the
    recorded process has been running (#1552).
    """
    fd = os.open(str(pid_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(f"{os.getpid()} {int(time.time())}")
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            pid_file.unlink()
        except OSError:
            pass
        raise
    return pid_file


def _claim_mine_slot(cmd: list[str]) -> Optional[Path]:
    """Atomically reserve the per-target PID slot for ``cmd``.

    Returns the slot path on success, or ``None`` if the target is
    already being mined by a live process. The reservation is done via
    ``O_CREAT | O_EXCL`` so two simultaneous hook fires can never both
    pass the check; one wins, the other returns None.

    A stale slot (file exists but the recorded PID is dead) is reclaimed
    transparently — orphan miners that crashed without cleanup do not
    block future hook fires forever.
    """
    pid_file = _pid_file_for_cmd(cmd)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        return _create_mine_slot_with_placeholder(pid_file)
    except FileExistsError:
        pass

    # Slot exists. If the holder is alive, defer.
    if _mine_already_running(cmd):
        return None

    # Stale entry; reclaim. The unlink+create is racy against another hook
    # firing right now, but the second create's O_EXCL will fail and that
    # caller will see the live PID via the next round.
    try:
        pid_file.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return None

    try:
        return _create_mine_slot_with_placeholder(pid_file)
    except FileExistsError:
        return None


def _spawn_mine(cmd: list) -> bool:
    """Spawn a mine subprocess if no live mine is already targeting it.

    Returns True if it spawned one, False if it skipped, so callers do not
    log "ingest started" for a mine that never ran.

    The PID slot is claimed atomically *before* the spawn, so two near-
    simultaneous hook fires can't both proceed — the second sees the
    claimed slot and silently skips. The spawned process inherits a
    ``MEMPALACE_MINE_PID_FILE`` env var so its cleanup hook can remove
    the slot on exit without scanning the directory.
    """
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = STATE_DIR / "hook.log"
    pid_file = _claim_mine_slot(cmd)
    if pid_file is None:
        _log(f"Skipping mine: target already running ({' '.join(cmd[-3:])})")
        return False
    # Not os.environ.copy(): the child runs ``-m mempalace`` in the session's
    # folder, and without PYTHONSAFEPATH a mempalace checkout there is imported
    # instead of the installed code.
    child_env = safe_child_env()
    child_env[_MINE_PID_FILE_ENV] = str(pid_file)
    with open(log_path, "a") as log_f:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=log_f,
                env=child_env,
                **_detached_popen_kwargs(),
            )
        except OSError:
            # Spawn failed; release the slot we just claimed so the next
            # hook fire can try again rather than skipping forever.
            try:
                pid_file.unlink()
            except OSError:
                pass
            raise
    try:
        pid_file.write_text(f"{proc.pid} {int(time.time())}")
    except OSError:
        pass
    return True


def _hooks_daemon_enabled() -> bool:
    """Legacy compatibility helper for the pre-policy hook setting.

    New hook write paths use ``resolve_write_routing("hooks")``. This
    helper remains for callers/tests that still inspect ``hooks.daemon``.
    """
    try:
        return MempalaceConfig().hook_use_daemon is True
    except Exception:
        return False


def _daemon_mine_dedupe_key(source: str, mode: str) -> str:
    try:
        source_key = str(Path(source).expanduser().resolve())
    except OSError:
        source_key = str(Path(source).expanduser())
    return f"hook:mine:{mode}:{source_key}"


# A window key older than this is not reused: a session killed without a
# SessionEnd and resumed days later must not match its old diary job.
_DIARY_WINDOW_KEY_TTL_SECONDS = 3600.0


def _read_diary_window_key(session_id: str) -> str:
    key_file = STATE_DIR / f"{session_id}_diary_key"
    try:
        if time.time() - key_file.stat().st_mtime > _DIARY_WINDOW_KEY_TTL_SECONDS:
            return ""
        return key_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _diary_window_key(session_id: str) -> str:
    """The dedupe key for this session's current, unconfirmed diary window (fork).

    A Stop diary submit can time out after the daemon stored the job. The hook
    then keeps its marker, and the next Stop retries the same window with the
    same key, so the daemon hands back the stored job instead of filing a
    second diary. The key lives in ``{session_id}_diary_key`` until the marker
    advances; a fresh one per window keeps later windows from matching an old
    job.
    """
    key = _read_diary_window_key(session_id)
    if not key:
        key = f"diary:{session_id}:{uuid.uuid4().hex}"
        try:
            (STATE_DIR / f"{session_id}_diary_key").write_text(key, encoding="utf-8")
        except OSError as exc:
            _log(f"WARNING: diary window key not saved ({exc}); a retried submit may file twice")
    return key


def _close_diary_window(session_id: str) -> None:
    try:
        (STATE_DIR / f"{session_id}_diary_key").unlink()
    except OSError:
        pass


def _daemon_available() -> bool:
    """True iff a daemon is already running for the configured palace.

    This is a fast localhost health check, not a spawn: the hook time budget
    forbids cold-starting a long-lived daemon. ``prefer`` may fall back to the
    direct path when this returns false; ``require`` must block the write.
    """
    from .daemon import HOOK_PROBE_TIMEOUT, get_client_if_running

    try:
        return (
            get_client_if_running(MempalaceConfig().palace_path, health_timeout=HOOK_PROBE_TIMEOUT)
            is not None
        )
    except Exception:
        return False


@dataclass(frozen=True)
class HookWriteRouting:
    """One hook invocation's resolved routing state."""

    decision: Optional[WriteRoutingDecision]
    source: str
    error: Optional[str] = None

    @property
    def use_daemon(self) -> bool:
        return self.decision is not None and self.decision.use_daemon

    @property
    def blocked(self) -> bool:
        return self.error is not None or (self.decision is not None and self.decision.blocked)

    @property
    def notice(self) -> str:
        if self.error is not None:
            return (
                "MemPalace hook writes were skipped because write-routing "
                f"configuration is invalid: {self.error}. No direct ChromaDB "
                "fallback was attempted."
            )
        if self.blocked:
            return (
                "MemPalace hook writes were skipped because routing is set to "
                "'require' but the local daemon is unavailable. Start it with "
                "`mempalace daemon start`; no direct ChromaDB fallback was attempted."
            )
        return ""


_HOOK_WRITE_ROUTING_CONTEXT = ContextVar(
    "mempalace_hook_write_routing",
    default=None,
)


def _resolve_configured_hook_policy() -> ResolvedWriteRoutingPolicy:
    """Resolve the new policy, with legacy-object compatibility."""

    config = MempalaceConfig()
    resolver = getattr(config, "resolve_write_routing", None)
    if callable(resolver):
        resolved = resolver("hooks")
        if isinstance(resolved, ResolvedWriteRoutingPolicy):
            return resolved

    # Compatibility for older/custom config objects and existing tests that
    # expose only the pre-policy ``hook_use_daemon`` property.
    policy = (
        WriteRoutingPolicy.PREFER
        if getattr(config, "hook_use_daemon", False) is True
        else WriteRoutingPolicy.DIRECT
    )
    return ResolvedWriteRoutingPolicy(
        policy=policy,
        source="legacy hook_use_daemon",
    )


def _compute_hook_write_routing() -> HookWriteRouting:
    """Resolve hook policy and probe daemon liveness at most once."""

    try:
        resolved = _resolve_configured_hook_policy()
    except WriteRoutingError as exc:
        routing = HookWriteRouting(
            decision=None,
            source="configuration-error",
            error=str(exc),
        )
        _log(routing.notice)
        return routing
    except Exception as exc:
        # Preserve the historical save-on-config-read-failure behavior. An
        # explicitly invalid routing value raises WriteRoutingError above and
        # fails closed; an unrelated config I/O/runtime failure falls back to
        # direct so a final checkpoint is not silently lost.
        _log(f"WARNING: could not resolve hook write routing: {exc}; defaulting to direct")
        resolved = ResolvedWriteRoutingPolicy(
            policy=WriteRoutingPolicy.DIRECT,
            source="config-unavailable fallback",
        )

    daemon_available = False
    if resolved.policy is not WriteRoutingPolicy.DIRECT:
        daemon_available = _daemon_available()

    decision = choose_write_route(
        resolved.policy,
        daemon_available=daemon_available,
        daemon_can_start=False,
    )
    routing = HookWriteRouting(
        decision=decision,
        source=resolved.source,
    )

    if decision.policy is not WriteRoutingPolicy.DIRECT:
        _log(
            "Hook write routing: "
            f"policy={decision.policy.value} source={resolved.source} "
            f"target={decision.target.value} reason={decision.reason}"
        )

    return routing


def _current_hook_write_routing() -> HookWriteRouting:
    routing = _HOOK_WRITE_ROUTING_CONTEXT.get()
    if routing is not None:
        return routing
    return _compute_hook_write_routing()


@contextmanager
def _hook_write_routing_context():
    """Share one policy resolution and one daemon probe across a hook fire."""

    routing = _compute_hook_write_routing()
    token = _HOOK_WRITE_ROUTING_CONTEXT.set(routing)
    try:
        yield routing
    finally:
        _HOOK_WRITE_ROUTING_CONTEXT.reset(token)


def _log_hook_write_blocked(routing: HookWriteRouting, operation: str) -> None:
    _log(f"{routing.notice} Operation skipped: {operation}.")


def _blocked_hook_output(routing: HookWriteRouting) -> dict:
    return {"systemMessage": routing.notice}


def _submit_daemon_job(
    kind: str,
    payload: dict,
    *,
    dedupe_key: str = None,
    priority: int = 0,
    wait: bool = False,
    timeout: float = 60.0,
    return_on_timeout: bool = False,
    reuse_succeeded: bool = False,
):
    """Submit to an already-running daemon. Never auto-starts (see _daemon_available).

    Raises DaemonError on a real failure (job rejected, timeout, daemon died
    mid-submit). Callers must NOT fall back to the direct path on such errors —
    the daemon may already have accepted the job, and re-running it would
    duplicate verbatim content. Only an absent daemon (handled by the caller's
    _daemon_available() precheck) should fall back.
    """
    from .daemon import submit_job

    palace_path = MempalaceConfig().palace_path
    return submit_job(
        kind,
        payload,
        palace_path=palace_path,
        dedupe_key=dedupe_key,
        priority=priority,
        wait=wait,
        auto_start=False,
        timeout=timeout,
        return_on_timeout=return_on_timeout,
        reuse_succeeded=reuse_succeeded,
        # A job refused the palace lock is deferred, not failed (#2014), so it
        # is never terminal while the holder lives. The waiting callers below
        # wait on purpose, but a parked job cannot reach the state they wait
        # for: they would burn the whole timeout and then report a failure that
        # did not happen. Take the parked job back instead; the daemon still
        # runs it once the lock frees.
        stop_on_lock_deferral=True,
    )


def _job_deferred_by_lock(job: dict) -> bool:
    """True when the daemon parked this job behind the palace write lock.

    Imported lazily like ``submit_job`` above: only callers that actually reach
    the daemon pay for the module, and by this point it is already loaded.
    """
    from .daemon import job_deferred_by_lock

    return job_deferred_by_lock(job)


def _job_pending(job: dict) -> bool:
    """True when the daemon still holds the job (queued or running): handed off."""
    from .daemon import job_pending

    return job_pending(job)


def _lock_deferral_reason(job: dict) -> str:
    """Operator-facing reason a job is parked, for the hook log."""
    reason = (job.get("error") or {}).get("message") or "the palace write lock is held"
    return f"{reason} (job {job.get('id')} stays queued and runs when the holder exits)"


def _maybe_auto_ingest():
    """Background-mine MEMPAL_DIR (project files) if set.

    Transcript convos are ingested separately via ``_ingest_transcript``
    in the hook handlers — this function does not handle them, to avoid
    asymmetric interpreter handling and PID-file overwrite when both
    targets fire from a single hook call (#1231 review).

    Per-target dedup is done by ``_spawn_mine`` itself: each (dir, mode)
    target gets its own PID slot, so distinct targets never block each
    other but a re-fire of the same target while the previous one is
    still running is silently skipped.
    """
    targets = _get_mine_targets()
    if not targets:
        return

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "project auto-ingest")
        return

    for mine_dir, mode in targets:
        try:
            if routing.use_daemon:
                try:
                    _submit_daemon_job(
                        "mine",
                        {"source": mine_dir, "mode": mode, "agent": "mempalace"},
                        dedupe_key=_daemon_mine_dedupe_key(mine_dir, mode),
                        wait=False,
                    )
                except Exception as exc:
                    # Daemon accepted context — don't fall back (would double-mine).
                    _log(f"Daemon mine submission failed: {exc}")
                continue
            _spawn_mine([_mempalace_python(), "-m", "mempalace", "mine", mine_dir, "--mode", mode])
        except OSError:
            pass
        except Exception as exc:
            # Non-daemon spawn path failed. Hooks must never crash the user's
            # shell — log and continue. Do not label this a daemon failure: the
            # daemon block above handles its own errors with its own message.
            _log(f"mine hook failed: {exc}")


def _mine_sync():
    """Synchronously mine MEMPAL_DIR (precompact path).

    Transcript convos are ingested separately via ``_ingest_transcript``
    in ``hook_precompact`` — keeping them out of this function avoids
    timeout stacking against the harness 30s ceiling (#1231 review).
    """
    targets = _get_mine_targets()
    if not targets:
        return

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "synchronous project mine")
        return

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = STATE_DIR / "hook.log"
    for mine_dir, mode in targets:
        try:
            if routing.use_daemon:
                try:
                    job = _submit_daemon_job(
                        "mine",
                        {"source": mine_dir, "mode": mode, "agent": "mempalace"},
                        dedupe_key=_daemon_mine_dedupe_key(mine_dir, mode),
                        wait=True,
                        timeout=_SYNC_MINE_HANDOFF_WAIT_SECONDS,
                        return_on_timeout=True,
                    )
                    result = job.get("result") or {}
                    if _job_deferred_by_lock(job):
                        # Parked behind the palace lock, not failed: the daemon
                        # runs it once the holder exits. Saying "failed" here
                        # would be the false report #2014 is about.
                        _log(f"Daemon sync mine deferred: {_lock_deferral_reason(job)}")
                    elif _job_pending(job):
                        # Still queued or running when the short wait ended: the
                        # daemon holds it and finishes it after this hook exits.
                        _log(f"Daemon sync mine queued: {job.get('id')}")
                    elif job.get("state") != "succeeded" or not result.get("success", True):
                        _log(f"Daemon sync mine failed: {result.get('error', job.get('error'))}")
                except Exception as exc:
                    # Daemon accepted context — don't fall back (would double-mine).
                    _log(f"Daemon sync mine submission failed: {exc}")
                continue
            with open(log_path, "a") as log_f:
                subprocess.run(
                    [
                        _mempalace_python(),
                        "-m",
                        "mempalace",
                        "mine",
                        mine_dir,
                        "--mode",
                        mode,
                    ],
                    stdout=log_f,
                    stderr=log_f,
                    env=safe_child_env(),
                    timeout=60,
                    # Windows: hide the conhost window this sync mine would
                    # otherwise flash on every fire. Mirrors the async paths
                    # (_spawn_mine / _desktop_toast) via _detached_popen_kwargs().
                    # 0 is a no-op off-Windows.
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except (OSError, subprocess.TimeoutExpired):
            pass
        except Exception as exc:
            # Non-daemon sync spawn path failed. Hooks must never crash the
            # user's shell — log and continue (not a daemon failure; the daemon
            # block above handles its own errors).
            _log(f"mine hook failed: {exc}")


def _desktop_toast(body: str, title: str = "MemPalace"):
    """Send a desktop notification via notify-send. Fails silently."""
    try:
        subprocess.Popen(
            ["notify-send", "--app-name=MemPalace", "--icon=brain", title, body],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **_detached_popen_kwargs(),
        )
    except OSError:
        pass


#: Markers of harness-injected text that lands in the transcript with
#: ``role: "user"`` but was never typed by the user. A message opening with
#: any of them is skipped when composing the checkpoint's ``recent:`` line,
#: which otherwise fills with the same boilerplate in every session instead of
#: what the session was about. Literal substrings, deliberately: the wrappers
#: are fixed strings and a regex would cost more for no gain in the hook budget.
_HARNESS_BOILERPLATE_MARKERS = (
    "<command-message>",  # slash-command expansion
    "<command-name>",  # slash-command name, when it leads
    "<command-args>",  # slash-command arguments
    "<system-reminder>",  # injected reminders
    "<local-command-caveat>",  # local command output caveat block
    "<local-command-stdout>",  # local command output body
    "<task-notification>",  # background task completion notices
    "[SYSTEM NOTIFICATION",  # unbracketed notification banner
    "[Request interrupted by user",  # interruption record, carries no topic
    "[Image:",  # pasted-image placeholder, no words to summarize
    "Base directory for this skill:",  # skill preamble
)


def _is_harness_boilerplate(text: str) -> bool:
    """True when a ``role: user`` message is harness injection, not user words.

    Anchored at the opening of the message, after leading whitespace. Position
    is the whole discriminator: the harness emits a wrapper *as* the message,
    so an injection always opens one, while a wrapper appearing later is a
    human quoting the tooling. Matching anywhere in the body discarded real
    messages over text further in than the checkpoint ever keeps: someone
    writing "its events arrive as ``<task-notification>`` messages and wake the
    loop" thousands of characters into a design note lost the whole note, even
    though the leading 200 characters :func:`_extract_recent_messages` stores
    were pure prose.

    A bounded leading *window* was tried before the anchor and is not enough. A
    quote inside the first 200 characters is still a quote, and a window turns
    the rule into a tunable with a false-positive rate attached to its size.
    ``startswith`` has no such knob. Measured over 4,778 real ``role: "user"``
    text messages, the two agree on every message, so the anchor gives up no
    recall for the knob it removes.
    """
    return text.lstrip().startswith(_HARNESS_BOILERPLATE_MARKERS)


def _extract_recent_messages(transcript_path: str, count: int = _RECENT_MSG_COUNT) -> list[str]:
    """Extract the last N user messages from a JSONL transcript.

    Harness-injected messages are skipped (see
    :data:`_HARNESS_BOILERPLATE_MARKERS`) so the checkpoint summarizes the
    conversation rather than the tooling around it.
    """
    path = Path(transcript_path).expanduser()
    if not path.is_file():
        return []
    messages = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    # Claude Code format
                    msg = entry.get("message") or entry.get("event_message") or {}
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        content = msg.get("content", "")
                        if isinstance(content, list):
                            content = " ".join(
                                b.get("text", "") for b in content if isinstance(b, dict)
                            )
                        if not isinstance(content, str) or not content.strip():
                            continue
                        if _is_harness_boilerplate(content):
                            continue
                        messages.append(content.strip()[:200])
                    # Codex CLI format
                    elif entry.get("type") == "event_msg":
                        payload = entry.get("payload", {})
                        if isinstance(payload, dict) and payload.get("type") == "user_message":
                            text = payload.get("message", "")
                            if isinstance(text, str) and text.strip():
                                if not _is_harness_boilerplate(text):
                                    messages.append(text.strip()[:200])
                    # Grok chat_history.jsonl format
                    else:
                        text = _grok_human_text(entry)
                        if text and text.strip():
                            messages.append(text.strip()[:200])
                except (json.JSONDecodeError, AttributeError):
                    pass
    except OSError:
        return []
    return messages[-count:]


_THEME_STOPWORDS = frozenset(
    "the a an and or but in on at to for of is it i me my you your we our "
    "this that with from by was were be been are not no yes can do did dont "
    "will would should could have has had lets let just also like so if then "
    "ok okay sure yeah hey hi here there what when where how why which some "
    "all any each every about into out up down over after before between "
    "get got make made need want use used using check look see run try "
    "know think right now still already really very much more most too "
    "file files code one two new first last next thing things way well".split()
)


def _extract_themes(messages: list[str], max_themes: int = 3) -> list[str]:
    """Pull 2-3 distinctive topic words from recent messages.

    Note: stopword list is English-only; non-English corpora will produce noisy themes.
    """
    from collections import Counter

    words: Counter[str] = Counter()
    for msg in messages:
        for word in msg.lower().split():
            # Strip punctuation, keep words 4+ chars
            clean = word.strip(".,;:!?\"'`()[]{}#<>/\\-_=+@$%^&*~")
            if len(clean) >= 4 and clean not in _THEME_STOPWORDS and clean.isalpha():
                words[clean] += 1
    return [w for w, _ in words.most_common(max_themes)]


def _save_diary_direct(
    transcript_path: str,
    session_id: str,
    wing: str = "",
    toast: bool = False,
    *,
    agent_name: str,
    dedupe_window: bool = False,
) -> dict:
    """Write a diary checkpoint by calling the tool function directly (no MCP roundtrip).

    The entry is filed under `agent_name` so the agent that later calls
    `mempalace_diary_read(agent_name=...)` discovers it (#1693). If `wing` is
    set, the entry lands in that wing (typically the project wing derived from
    the transcript path); a `diary_read` with an empty wing spans every wing
    the agent wrote to, so project-derived wings stay discoverable.

    Returns (success):  {"drawers_filed": 1, "messages_folded": N, "themes": [...]}
    Returns (handed off: the daemon job is still queued, running or parked):
        {"drawers_filed": 0, "messages_folded": N, "handed_off": "<job id>"}
    Returns (failure / no messages / routing blocked):
        {"drawers_filed": 0, "messages_folded": 0}
        (+ "routing_blocked" / "routing_message" when blocked).

    drawers_filed is the number of palace drawers (memory entries) filed by this
    call. One checkpoint write files exactly ONE drawer -- never N. That is the
    distinction #2303 is about: the legacy return conflated "memories stored"
    (drawers) with the transcript-message count compressed into that single
    drawer, which is now reported separately as messages_folded. The render path
    must label each unit correctly.

    ``dedupe_window`` (Stop only) keys the job to the session's unconfirmed
    save window, so a retry gets back the job the daemon already stored, even
    one that has since succeeded. Then nothing new is filed and the result is
    ``{"drawers_filed": 0, "messages_folded": 0, "already_filed": "<job id>"}``.
    """
    messages = _extract_recent_messages(transcript_path)
    if not messages:
        _log("No recent messages to save")
        return {"drawers_filed": 0, "messages_folded": 0}

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "diary checkpoint")
        return {
            "drawers_filed": 0,
            "messages_folded": 0,
            "routing_blocked": True,
            "routing_message": routing.notice,
        }

    themes = _extract_themes(messages)

    # Build a compressed diary entry from recent conversation
    now = datetime.now()
    topics = "|".join(m[:80] for m in messages[-10:])
    entry = (
        f"CHECKPOINT:{now.strftime('%Y-%m-%d')}|session:{session_id}"
        f"|msgs:{len(messages)}|recent:{topics}"
    )

    try:
        if routing.use_daemon:
            dedupe_key = _diary_window_key(session_id) if dedupe_window else None
            submitted_at = datetime.now(timezone.utc).isoformat()
            try:
                job = _submit_daemon_job(
                    "diary_write",
                    {
                        "agent_name": agent_name,
                        "entry": entry,
                        "topic": "checkpoint",
                        "wing": wing,
                    },
                    priority=10,
                    wait=True,
                    timeout=_DIARY_HANDOFF_WAIT_SECONDS,
                    return_on_timeout=True,
                    dedupe_key=dedupe_key,
                    reuse_succeeded=dedupe_key is not None,
                )
            except Exception as exc:
                # Daemon accepted context — don't fall back (would double-write).
                _log(f"Daemon diary checkpoint failed: {exc}")
                return {"drawers_filed": 0, "messages_folded": 0}
            result = job.get("result") or {}
            reused = job.get("created_at", submitted_at) < submitted_at
            if dedupe_key and reused and job.get("state") == "succeeded":
                return _already_filed(job)
            if job.get("state") == "succeeded" and result.get("success"):
                _log(f"Diary checkpoint saved: {result.get('entry_id', '?')}")
                try:
                    ack_file = STATE_DIR / "last_checkpoint"
                    ack_file.write_text(
                        json.dumps({"msgs": len(messages), "ts": now.isoformat()}),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                if toast:
                    _desktop_toast(f"Checkpoint saved - {len(messages)} messages archived")
                return {"drawers_filed": 1, "messages_folded": len(messages), "themes": themes}
            if _job_pending(job):
                # Still queued or running when the short wait ended, or parked
                # behind the palace lock: the daemon holds the entry and files it
                # later. Handed off, not failed. Re-filing it here, or letting the
                # next Stop file it again, would duplicate verbatim content.
                if _job_deferred_by_lock(job):
                    _log(f"Daemon diary checkpoint deferred: {_lock_deferral_reason(job)}")
                _log(f"Diary checkpoint queued: {job.get('id')}")
                return {
                    "drawers_filed": 0,
                    "messages_folded": len(messages),
                    "handed_off": job.get("id"),
                }
            _log(f"Daemon diary checkpoint failed: {result.get('error', job.get('error'))}")
            return {"drawers_filed": 0, "messages_folded": 0}

        if dedupe_window:
            # The daemon may hold this window's diary from an earlier try whose
            # submit timed out; it files it once it answers again.
            window_key = _read_diary_window_key(session_id)
            if window_key:
                from .daemon import stored_job_for_key

                try:
                    job = stored_job_for_key(MempalaceConfig().palace_path, window_key)
                except Exception as exc:  # noqa: BLE001 - never block the direct write
                    _log(f"WARNING: could not check the write queue for this window: {exc}")
                    job = None
                if job and job.get("state") == "succeeded":
                    return _already_filed(job)
                if job:
                    _log(f"Diary checkpoint from an earlier try is still queued: {job.get('id')}")
                    return {
                        "drawers_filed": 0,
                        "messages_folded": len(messages),
                        "handed_off": job.get("id"),
                    }

        from .mcp_server import tool_diary_write

        result = tool_diary_write(
            agent_name=agent_name,
            entry=entry,
            topic="checkpoint",
            wing=wing,
        )
        if result.get("success"):
            _log(f"Diary checkpoint saved: {result.get('entry_id', '?')}")
            # Write state for ack tool to read
            try:
                ack_file = STATE_DIR / "last_checkpoint"
                ack_file.write_text(
                    json.dumps({"msgs": len(messages), "ts": now.isoformat()}),
                    encoding="utf-8",
                )
            except OSError:
                pass
            if toast:
                _desktop_toast(f"Checkpoint saved \u2014 {len(messages)} messages archived")
            return {"drawers_filed": 1, "messages_folded": len(messages), "themes": themes}
        else:
            details = result.get("details")
            _log(
                f"Diary checkpoint failed: {result.get('error', 'unknown')}"
                + (f" ({details})" if details else "")
            )
    except Exception as e:
        _log(f"Diary checkpoint error: {e}")
    return {"drawers_filed": 0, "messages_folded": 0}


def _already_filed(job: dict) -> dict:
    """Result for a window whose diary an earlier try already filed (fork)."""
    entry = (job.get("result") or {}).get("entry_id", "?")
    _log(f"Diary checkpoint already filed by an earlier try: {entry} (job {job.get('id')})")
    return {"drawers_filed": 0, "messages_folded": 0, "already_filed": job.get("id")}


def _ingest_transcript(transcript_path: str):
    """Mine a Claude Code session transcript into the palace as a conversation."""
    path = _validate_transcript_path(transcript_path)
    if path is None:
        return
    try:
        if not path.is_file() or path.stat().st_size < 100:
            return
    except OSError:
        return

    try:
        MempalaceConfig()  # validate config loads
    except Exception:
        return

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "transcript ingest")
        return

    wing = _ingest_wing(str(path))
    try:
        if routing.use_daemon:
            try:
                _submit_daemon_job(
                    "mine",
                    {
                        "source": str(path),
                        "mode": "convos",
                        "wing": wing,
                        "agent": "mempalace",
                    },
                    dedupe_key=_daemon_mine_dedupe_key(str(path), "convos"),
                    wait=False,
                )
                _log(f"Transcript ingest submitted to daemon: {path.name}")
            except Exception as exc:
                # Daemon accepted context — don't fall back (would double-mine).
                _log(f"Daemon transcript ingest failed: {exc}")
            return

        # Route through ``_spawn_mine`` so the per-target PID guard kicks
        # in here too — repeated Stop/PreCompact fires for the same
        # transcript should not stack up parallel ingest mines.
        if _spawn_mine(
            [
                _mempalace_python(),
                "-m",
                "mempalace",
                "mine",
                str(path),
                "--mode",
                "convos",
                "--wing",
                wing,
            ]
        ):
            _log(f"Transcript ingest started: {path.name} -> {wing}")
    except OSError:
        pass
    except Exception as exc:
        # Non-daemon ingest spawn path failed. Hooks must never crash the
        # user's shell — log and continue (not a daemon failure; the daemon
        # block above handles its own errors).
        _log(f"transcript ingest hook failed: {exc}")


SUPPORTED_HARNESSES = {"claude-code", "codex", "grok", "pi"}

# Grok keeps two JSONL files side by side in a session directory. Its
# Claude-compat hook payload names the ACP event stream as ``transcript_path``;
# the conversation itself is the sibling.
_GROK_EVENT_STREAM = "updates.jsonl"
_GROK_TRANSCRIPT = "chat_history.jsonl"


def _diary_agent_for_harness(harness: str) -> str:
    """Return the diary ``agent_name`` a session in ``harness`` reads under.

    Stop-hook checkpoints must be filed beside the agent's own entries so
    ``mempalace_diary_read(agent_name=...)`` surfaces them. The old code filed
    them under a fixed ``"session-hook"`` identity that no reader ever queried,
    hiding every checkpoint (#1693). A ``claude-code`` session reads its diary
    as ``"claude"``; every other harness already reads under its own name, so
    returning the harness name keeps a newly supported harness discoverable
    instead of silently invisible again.
    """
    return "claude" if harness == "claude-code" else harness


def _grok_transcript_path(data: dict, session_id: str) -> str:
    """Resolve the conversation transcript for a Grok hook payload.

    Grok's compat payload carries ``transcript_path``, but it points at
    ``updates.jsonl`` (the ACP event stream), which holds no countable user
    turns and mines as raw protocol JSON. Swap it for the sibling
    ``chat_history.jsonl``. With no usable path (a native, camelCase-only
    payload), derive it from the documented layout
    ``~/.grok/sessions/<urlencoded cwd>/<sessionId>/chat_history.jsonl``.
    """
    raw = str(data.get("transcript_path") or data.get("transcriptPath") or "")
    if raw:
        path = Path(raw)
        if path.name == _GROK_EVENT_STREAM:
            return str(path.with_name(_GROK_TRANSCRIPT))
        return raw
    cwd = data.get("cwd")
    if not isinstance(cwd, str) or not cwd or session_id == "unknown":
        return ""
    grok_home = Path(os.environ.get("GROK_HOME") or Path.home() / ".grok")
    return str(grok_home / "sessions" / quote(cwd, safe="") / session_id / _GROK_TRANSCRIPT)


def _parse_harness_input(data: dict, harness: str) -> dict:
    """Parse stdin JSON according to the harness type."""
    if harness not in SUPPORTED_HARNESSES:
        print(f"Unknown harness: {harness}", file=sys.stderr)
        sys.exit(1)
    if harness == "grok":
        session_id = _sanitize_session_id(
            str(data.get("session_id") or data.get("sessionId") or "unknown")
        )
        return {
            "session_id": session_id,
            "stop_hook_active": bool(
                data.get("stop_hook_active", data.get("stopHookActive", False))
            ),
            "transcript_path": _grok_transcript_path(data, session_id),
            # A subagent's stop or teardown is not the session's.
            "skip": bool(data.get("subagentType") or data.get("subagent_type")),
        }
    return {
        "session_id": _sanitize_session_id(str(data.get("session_id", "unknown"))),
        "stop_hook_active": data.get("stop_hook_active", False),
        "transcript_path": str(data.get("transcript_path", "")),
        "skip": False,
    }


# Common parent-dir tokens stripped from the encoded folder when no
# explicit ``-Projects-`` segment is present. Order matters: only the
# first match strips. These cover the bulk of Unix layouts; cwd-from-JSONL
# (the primary path) handles the long tail correctly without heuristics.
_ENCODED_PARENT_PREFIXES = (
    "git-",
    "dev-",
    "projects-",
    "Projects-",
    "src-",
    "code-",
    "work-",
    "Documents-",
)


def _safe_wing_slug(name: str) -> str:
    """Normalize a project directory name into a wing slug ``sanitize_name`` accepts.

    Builds on the historical space/hyphen handling: map characters outside
    ``sanitize_name``'s set to ``_`` while keeping ``.`` and ``'`` so existing wings
    for names like ``my.app`` are preserved (renaming a wing would orphan diary
    entries already filed under it), collapse ``..`` which the validator rejects as
    path traversal, trim edge separators it won't accept, and cap the length so
    ``wing_<slug>`` stays within ``sanitize_name``'s 128-character limit. Without
    this a folder containing e.g. a leading ``+`` produced ``wing_+project``, which
    ``sanitize_name`` rejects — silently breaking diary auto-save. Falls back to
    ``sessions`` when a name reduces to nothing (e.g. ``+``).
    """
    slug = name.lower().replace(" ", "_").replace("-", "_")
    slug = re.sub(r"[^\w.']+", "_", slug)
    slug = re.sub(r"\.{2,}", ".", slug)
    slug = slug[:120].strip("_.'")
    return slug or "sessions"


def _bare_wing_slug(name: str) -> str:
    """Normalize a project name into a BARE wing slug ``sanitize_name`` accepts.

    Fork counterpart of :func:`_safe_wing_slug` (#1852): same guarantee — a
    project dir with special characters (e.g. ``+app``) must never derive a
    wing ``sanitize_name`` rejects, silently breaking diary auto-save — but
    keeps the fork's bare-wing conventions: lowercase, spaces and junk runs
    become hyphens, no ``wing_`` prefix. Strict no-op for every name the
    derivation previously produced AND the validator accepted, so no existing
    wing is ever renamed (pinned by tests/test_hooks_wing_routing.py); legacy
    path-encoded wings keep their leading dash.
    """
    slug = name.lower().replace(" ", "-")
    slug = re.sub(r"^[^\w.'-]+|[^\w.'-]+$", "", slug)
    slug = re.sub(r"[^\w.'-]+", "-", slug)
    slug = re.sub(r"\.{2,}", ".", slug)
    slug = slug[:126].lstrip("_.'").rstrip("_.'-")
    return slug or "sessions"


def _main_worktree_root(cwd: str) -> Optional[str]:
    """Resolve a git worktree checkout back to its main repository root.

    A session running in a linked worktree must file under the PROJECT's wing,
    not the checkout directory's name. Two shapes bite in practice:

    * ``herdr-spawn --worktree`` checks out to
      ``~/.local/state/herdr-spawn/<id>/worktree`` — the leaf segment is the
      literal string ``worktree``, so every agent in every repo derived the
      same junk wing.
    * ``.claude/worktrees/<slug>`` checkouts derive
      ``<project>-.claude-worktrees-<slug>`` — a sibling wing that splits a
      project's memory in two.

    A linked worktree's ``.git`` is a FILE containing ``gitdir: <path>``
    pointing at ``<main>/.git/worktrees/<name>``, so the main root is three
    levels up. Parsed directly rather than shelling out to ``git`` — hooks have
    a sub-500ms budget and must not depend on git being on PATH.

    Returns the main worktree root, or ``None`` when ``cwd`` is not a linked
    worktree (an ordinary checkout has a ``.git`` DIRECTORY and is left alone).
    """
    try:
        gitfile = Path(cwd) / ".git"
        if not gitfile.is_file():
            return None  # ordinary checkout, or not a repo at all
        text = gitfile.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None

    match = re.match(r"gitdir:\s*(.+)$", text, re.MULTILINE)
    if not match:
        return None

    gitdir = Path(match.group(1).strip())
    if not gitdir.is_absolute():
        gitdir = Path(cwd) / gitdir

    # <main>/.git/worktrees/<name> — anything else is not a linked worktree.
    parts = gitdir.parts
    if len(parts) < 4 or parts[-2] != "worktrees" or parts[-3] != ".git":
        return None

    root = Path(*parts[:-3])
    return str(root) if str(root) not in ("", "/") else None


def _walk_up_project_root(cwd_norm: str) -> Optional[str]:
    """Nearest ancestor of ``cwd`` (cwd included) holding ``.palace-wing`` or ``.git``.

    A session started in ``repo/src`` belongs to ``repo``. The walk stops before
    the projects root (``~/code``, ``/Volumes/xData/codeXD``) and ``~``: they
    are containers, not projects, even when something there is a git repo.
    Returns ``None`` when nothing is found, which keeps the cwd-leaf behaviour.
    """
    stops = set()
    home = Path.home()
    for stop in (home, home / "code", Path("/Volumes/xData/codeXD")):
        stops.add(str(stop).replace("\\", "/").rstrip("/"))
        try:
            stops.add(str(stop.resolve()).replace("\\", "/").rstrip("/"))
        except OSError:
            pass
    current = cwd_norm
    for _ in range(40):
        if not current or current in stops:
            return None
        try:
            base = Path(current)
            if (base / ".palace-wing").is_file() or (base / ".git").exists():
                return current
        except OSError:
            return None
        parent = current.rsplit("/", 1)[0]
        if parent == current or not parent:
            return None
        current = parent
    return None


def _wing_from_cwd(cwd: str) -> Optional[str]:
    """Derive the project wing from an absolute working directory.

    A palace's ``wing_routing`` (mempalace/wing_routing.py) can re-route it:
    a cwd, its project root or its main worktree root under a routed path
    prefix, or a derived wing this palace refuses, files elsewhere. Without
    the key this is exactly :func:`_derive_wing_from_cwd`.
    """
    from . import wing_routing

    wing = _derive_wing_from_cwd(cwd)
    routing = wing_routing.load()
    if routing is None:
        return wing
    cwd_norm = cwd.replace("\\", "/").rstrip("/")
    if not cwd_norm:
        return wing
    found = _walk_up_project_root(cwd_norm) or cwd_norm
    project_root = _main_worktree_root(found) or found
    return wing_routing.route_hook_wing(
        wing, paths=(project_root, found, cwd_norm), routing=routing
    )


def _derive_wing_from_cwd(cwd: str) -> Optional[str]:
    """The project wing for an absolute working directory, before any routing."""
    cwd_norm = cwd.replace("\\", "/").rstrip("/")
    if not cwd_norm:
        return None
    # A session in a subfolder belongs to the project that contains it.
    found = _walk_up_project_root(cwd_norm) or cwd_norm
    # A linked git worktree must resolve to the PROJECT it belongs
    # to, not the checkout dir's name (which is often the literal
    # "worktree"). Ordinary checkouts return None and fall through
    # unchanged.
    project_root = _main_worktree_root(found) or found

    # A .palace-wing file in the project root pins the wing
    # explicitly (bare name, no wing_ prefix); it wins over
    # leaf-segment derivation. Check the main repo root first so a
    # pin that is gitignored (and therefore absent from the linked
    # worktree) is still honoured.
    for candidate in (project_root, found, cwd_norm):
        try:
            override = Path(candidate) / ".palace-wing"
            if override.is_file():
                pinned = override.read_text(encoding="utf-8").strip()
                if pinned:
                    return pinned.splitlines()[0].strip()
        except OSError:
            pass
    project = project_root.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if project:
        # Bare hyphenated leaf (e.g. ``cc``, ``hunt-1``) — matches
        # the palace convention used by deliberate writes, so hook
        # checkpoints land in the same wing instead of a
        # ``wing_*`` splinter. No registry gate: hook saves must
        # never fail on an unregistered wing (the write path
        # creates it).
        return _bare_wing_slug(project)
    return None


def _jsonl_cwds(transcript_path: str):
    """Yield each ``cwd`` recorded in the first 200 lines of a JSONL transcript.

    Claude Code stores the absolute working directory on most message
    types (tool_use, tool_result, user/assistant turns), but not all
    (e.g. queue-operation lines lack it). Yields nothing if the file is
    unreadable, empty, or contains no cwd.
    """
    try:
        path = Path(transcript_path).expanduser()
        if not path.is_file():
            return
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= 200:
                    break
                line = line.strip()
                if not line or '"cwd"' not in line:
                    continue
                try:
                    data = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                cwd = data.get("cwd") if isinstance(data, dict) else None
                if cwd and isinstance(cwd, str):
                    yield cwd
    except OSError:
        return


def _wing_from_jsonl_cwd(transcript_path: str) -> Optional[str]:
    """Derive the wing from the first JSONL ``cwd`` that yields one."""
    for cwd in _jsonl_cwds(transcript_path):
        wing = _wing_from_cwd(cwd)
        if wing:
            return wing
    return None


def _wing_from_transcript_path(transcript_path: str) -> str:
    """The wing a transcript's diary and ingest file into.

    :func:`_derive_wing_from_transcript_path`, then this palace's
    ``wing_routing`` (the cwd route is applied inside :func:`_wing_from_cwd`;
    here the encoded ``.claude/projects`` folder and refused wings).
    """
    from . import wing_routing

    wing = _derive_wing_from_transcript_path(transcript_path)
    routing = wing_routing.load()
    if routing is None:
        return wing
    # The encoded folder is only a fallback: with a cwd in the transcript the
    # cwd route above already decided, and the folder name is ambiguous
    # (``forgepoint-tools`` encodes like ``forgepoint/tools``).
    has_cwd = next(iter(_jsonl_cwds(transcript_path)), None) is not None
    return (
        wing_routing.route_hook_wing(
            wing, transcript_path=None if has_cwd else transcript_path, routing=routing
        )
        or wing
    )


def _derive_wing_from_transcript_path(transcript_path: str) -> str:
    """Derive a project wing name from a Claude Code transcript path.

    Strategy (in priority order):

    1. PRIMARY — Read ``cwd`` from the JSONL transcript. Claude Code records
       the absolute working directory on most message types, so the project
       name is whatever the leaf path segment of cwd is. This is the
       canonical answer when present.

    2. FALLBACK — Decode the encoded folder under ``.claude/projects/``.
       Claude Code flattens path separators to dashes (``/Users/me/code/foo``
       → ``-Users-me-code-foo``), so the original directory boundaries are
       lost. We strip the platform user-home prefix (``Users-<user>-`` or
       ``home-<user>-``) and one common parent-dir token (``git-``, ``dev-``,
       ``projects-``, etc.), keeping the remaining dashes. Unlike the
       previous "last token only" heuristic, this never silently truncates a
       hyphenated project folder name like ``claude-code``, ``react-native``,
       or ``customer-portal``.

    3. LEGACY — Match an explicit ``-Projects-<name>`` segment for
       transcripts not under the standard Claude Code projects dir.

    4. DEFAULT — ``sessions``.

    All paths return the bare hyphenated wing name (palace convention;
    no ``wing_`` prefix) — a ``.palace-wing`` pin file still wins.

    Closes #1410.
    """
    # 1. Primary — cwd from JSONL is the canonical source of truth
    cwd_wing = _wing_from_jsonl_cwd(transcript_path)
    if cwd_wing:
        return cwd_wing

    # Normalize path separators for cross-platform (Windows backslashes)
    normalized = transcript_path.replace("\\", "/")

    # Grok names the session's parent directory after the URL-encoded cwd, so
    # the working directory survives intact and takes the same route as (1).
    match = re.search(r"/sessions/(%2F[^/]+)/[^/]+/[^/]+\.jsonl$", normalized)
    if match:
        grok_wing = _wing_from_cwd(unquote(match.group(1)))
        if grok_wing:
            return grok_wing

    # 2. Fallback — encoded project folder under .claude/projects/
    match = re.search(r"/\.claude/projects/-([^/]+)", normalized)
    if match:
        encoded = match.group(1)
        # "<project>/.claude/worktrees/<wt>" flattens to "-<project>--claude-worktrees-<wt>"
        # here; collapse it to <project> like _wing_from_jsonl_cwd already does for cwd,
        # or every worktree spawns its own wing.
        _wt_marker = "-claude-worktrees-"
        if _wt_marker in encoded:
            encoded = encoded.split(_wt_marker, 1)[0]
        # Strip platform user-home prefix so the wing isn't dominated by
        # /Users/<user>/ or /home/<user>/.
        m = re.match(r"(?:Users|home)-[^-]+-(.+)", encoded)
        if m:
            encoded = m.group(1)
        # Strip one common parent-dir token if present, keeping the rest as
        # the project path. Hyphens are preserved (bare-wing convention);
        # path-separator dashes and project-name hyphens are already
        # indistinguishable in the encoded form.
        for prefix in _ENCODED_PARENT_PREFIXES:
            if encoded.startswith(prefix):
                encoded = encoded[len(prefix) :]
                break
        # Worktree checkouts encode as ``<project>-.claude-worktrees-<slug>``.
        # Without cwd in the transcript we cannot resolve the repo, but the
        # marker itself is unambiguous: everything from it on is checkout
        # noise, and the project name sits in front of it.
        wt = re.split(r"-\.claude-worktrees-", encoded, maxsplit=1)
        if len(wt) == 2 and wt[0]:
            encoded = wt[0]
        return _bare_wing_slug(encoded)

    # 3. Legacy — explicit -Projects-<name> segment
    match = re.search(r"-Projects-([^/]+?)(?:/|$)", normalized)
    if match:
        return _bare_wing_slug(match.group(1))

    # 4. Default
    return "sessions"


def _workstation_wing() -> str:
    """Wing for sessions started in the home directory (no project)."""
    if sys.platform == "darwin":
        return "mac_workstation"
    if sys.platform.startswith("win"):
        return "windows_workstation"
    return "linux_workstation"


def _ingest_wing(transcript_path: str) -> str:
    """Wing for a hook-ingested transcript: the project the session ran in.

    Same derivation the diary uses (``_wing_from_transcript_path``: cwd first,
    worktrees collapsed to the main repo, ``.palace-wing`` pin honoured), so a
    project's transcripts land in the same wing as its code drawers. A session
    started in the home directory belongs to no project and goes to the
    machine's workstation wing.
    """
    home = str(Path.home()).replace("\\", "/").rstrip("/").lower()
    for cwd in _jsonl_cwds(transcript_path):
        if cwd.replace("\\", "/").rstrip("/").lower() == home:
            return _workstation_wing()
        break
    return _wing_from_transcript_path(transcript_path)


def _ingest_level(transcript_path: str, payload_cwd: Optional[str] = None) -> Optional[int]:
    """Access level for a hook-ingested transcript, or ``None`` when levels are off.

    Beside :func:`_ingest_wing`: the folder is the transcript's own cwd (a
    worktree resolves to its main repo, a herdr-spawn worktree through its
    ``meta.json``), a Grok session's folder comes from its path, and the
    hook payload's cwd counts too. The most private of those and an
    inherited ``MEMPALACE_LEVEL`` wins (mempalace/levels.py).
    """
    from . import levels

    if not levels.levels_active():
        return None
    folders: list[str] = []
    if transcript_path:
        # Every folder the session worked in, not only where it started.
        folders.extend(sorted(levels.transcript_cwds(transcript_path)))
        match = re.search(
            r"/sessions/(%2F[^/]+)/[^/]+/[^/]+\.jsonl$", transcript_path.replace("\\", "/")
        )
        if match:
            folders.append(unquote(match.group(1)))
    if payload_cwd:
        folders.append(payload_cwd)
    if not folders:
        folders.append(os.getcwd())
    level = min(levels.folder_level(f) for f in folders)
    inherited = levels.env_level()
    if inherited is not None:
        level = min(level, inherited)
    return level


def _pin_hook_level(data: dict, harness: str) -> None:
    """Pin this hook process to its session's level before any read or write.

    Set in ``MEMPALACE_LEVEL`` so the diary, the transcript ingest (direct,
    spawned or handed to the daemon) and every read in this hook run at one
    level. Never raises: a level that cannot be computed leaves the env as is.
    """
    from . import levels

    try:
        if not levels.levels_active():
            return
        transcript = ""
        cwd = data.get("cwd") if isinstance(data, dict) else None
        if harness in SUPPORTED_HARNESSES:
            try:
                transcript = _parse_harness_input(data, harness).get("transcript_path") or ""
            except SystemExit:
                transcript = ""
        level = _ingest_level(transcript, cwd if isinstance(cwd, str) else None)
        if level is not None:
            os.environ[levels.LEVEL_ENV] = str(level)
    except Exception as exc:  # noqa: BLE001 - hooks must never crash the session
        _log(f"level pin failed: {exc}")


def hook_stop(data: dict, harness: str):
    """Stop hook: block every N messages for auto-save."""
    if not _palace_root_exists():
        _output({})
        return
    parsed = _parse_harness_input(data, harness)
    if parsed["skip"]:
        _log(f"HOOK SKIP: subagent payload for session {parsed['session_id']}")
        _output({})
        return
    session_id = parsed["session_id"]
    stop_hook_active = parsed["stop_hook_active"]
    transcript_path = parsed["transcript_path"]

    # Respect auto_save config toggle (clean opt-out)
    if not MempalaceConfig().hooks_auto_save:
        _output({})
        return

    # If already in a block-mode save cycle, let through (infinite-loop prevention).
    # Silent mode saves directly without returning {"decision":"block"}, so there's
    # no loop to prevent — and Claude Code's plugin dispatch sets this flag on every
    # fire after the first, which would otherwise suppress all subsequent auto-saves.
    if str(stop_hook_active).lower() in ("true", "1", "yes"):
        # Safe default: assume silent mode on any config-read failure so saves
        # proceed rather than being silently dropped. Silent mode is the default
        # (v3.3.0+), so if we can't read config, behave as if it's still on.
        silent_guard = True
        try:
            silent_guard = MempalaceConfig().hook_silent_save
        except AttributeError as exc:
            _log(f"WARNING: could not read hook_silent_save: {exc}; defaulting to silent mode")
        if not silent_guard:
            _output({})
            return

    # Count human messages
    exchange_count = _count_human_messages(transcript_path)

    # Track last save point
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    last_save_file = STATE_DIR / f"{session_id}_last_save"
    last_save = 0
    if last_save_file.is_file():
        try:
            last_save = int(last_save_file.read_text().strip())
        except (ValueError, OSError):
            last_save = 0

    since_last = exchange_count - last_save

    _log(f"Session {session_id}: {exchange_count} exchanges, {since_last} since last save")

    if since_last >= SAVE_INTERVAL and exchange_count > 0:
        with _hook_write_routing_context() as routing:
            if routing.blocked:
                _log_hook_write_blocked(routing, "stop-hook checkpoint")
                _output(_blocked_hook_output(routing))
                return

            _log(f"TRIGGERING SAVE at exchange {exchange_count}")

            # Read hook settings from config
            try:
                config = MempalaceConfig()
                silent = config.hook_silent_save
                toast = config.hook_desktop_toast
            except Exception:
                silent = True
                toast = False

            project_wing = _wing_from_transcript_path(transcript_path)

            if silent:
                # Save directly via Python API — systemMessage renders in terminal
                result = {"drawers_filed": 0, "messages_folded": 0}
                if transcript_path:
                    result = _save_diary_direct(
                        transcript_path,
                        session_id,
                        wing=project_wing,
                        toast=toast,
                        agent_name=_diary_agent_for_harness(harness),
                        dedupe_window=True,
                    )
                    _ingest_transcript(transcript_path)
                _maybe_auto_ingest()
                # Only advance the save marker after a genuine drawer was filed
                # (#2303): the legacy "count" was the compressed-message count and
                # was misread as a storage count. Report each unit truthfully.
                drawers_filed = result.get("drawers_filed", 0)
                if result.get("already_filed"):
                    # An earlier try's submit timed out after the daemon stored
                    # the diary; that one stands for this window.
                    try:
                        last_save_file.write_text(str(exchange_count), encoding="utf-8")
                    except OSError:
                        pass
                    _close_diary_window(session_id)
                    _output(
                        {
                            "systemMessage": _with_failures_notice(
                                "\u2726 checkpoint already in the palace \u2014 filed by the previous try"
                            ),
                        }
                    )
                elif result.get("handed_off"):
                    # The daemon holds the checkpoint and files it after this
                    # hook exits. Advance the marker anyway, or the next Stop
                    # files a second diary for the same messages.
                    try:
                        last_save_file.write_text(str(exchange_count), encoding="utf-8")
                    except OSError:
                        pass
                    _close_diary_window(session_id)
                    _output(
                        {
                            "systemMessage": _with_failures_notice(
                                f"\u2726 checkpoint queued \u2014 {result.get('messages_folded', 0)} messages handed to the palace write queue"
                            ),
                        }
                    )
                elif drawers_filed > 0:
                    try:
                        last_save_file.write_text(str(exchange_count), encoding="utf-8")
                    except OSError:
                        pass
                    _close_diary_window(session_id)
                    messages_folded = result.get("messages_folded", 0)
                    themes = result.get("themes", [])
                    if themes:
                        tag = " \u2014 " + ", ".join(themes)
                    else:
                        tag = ""
                    _output(
                        {
                            "systemMessage": _with_failures_notice(
                                f"\u2726 {drawers_filed} checkpoint saved \u2014 {messages_folded} messages woven into the palace{tag}"
                            ),
                        }
                    )
                else:
                    _output({})
            else:
                # Legacy: block and ask Claude to save via MCP tools.
                # Marker advances before confirmed save — best-effort; if Claude
                # fails to save, the checkpoint is lost but won't retry endlessly.
                try:
                    last_save_file.write_text(str(exchange_count), encoding="utf-8")
                except OSError:
                    pass
                if transcript_path:
                    _ingest_transcript(transcript_path)
                _maybe_auto_ingest()
                reason = STOP_BLOCK_REASON + f" Write diary entry to wing={project_wing}."
                _output({"decision": "block", "reason": reason})
    else:
        _output({})


def hook_session_start(data: dict, harness: str):
    """Session start hook: initialize session tracking state."""
    if not _palace_root_exists():
        _output({})
        return
    parsed = _parse_harness_input(data, harness)
    session_id = parsed["session_id"]

    _log(f"SESSION START for session {session_id}")

    # Initialize session state directory
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    # Surface a required-daemon problem at session start instead of waiting
    # until the first save is due. Hooks still never cold-start the daemon.
    with _hook_write_routing_context() as routing:
        if routing.blocked:
            _log_hook_write_blocked(routing, "session-start readiness check")
            _output(_blocked_hook_output(routing))
            return

    # A failed write-queue job has nobody waiting on it (hooks and /preclean
    # hand their writes off), so say so here until someone acknowledges it.
    failed = _unacknowledged_daemon_failures()
    if failed:
        _output({"systemMessage": _daemon_failures_notice(failed)})
        return

    # Pass through — no blocking on session start
    _output({})


def _unacknowledged_daemon_failures() -> int:
    try:
        from .daemon import unacknowledged_failures

        return unacknowledged_failures(MempalaceConfig().palace_path)
    except Exception as exc:
        _log(f"WARNING: could not count failed daemon jobs: {exc}")
        return 0


def _with_failures_notice(message: str) -> str:
    """Append the failed-jobs notice to a checkpoint line while any exist.

    SessionStart on most harnesses runs a separate script, so the Stop hook's
    checkpoint line is the one place every harness shows the user.
    """
    failed = _unacknowledged_daemon_failures()
    if not failed:
        return message
    return f"{message}\n\u26a0 {_daemon_failures_notice(failed)}"


def _daemon_failures_notice(failed: int) -> str:
    jobs = "job" if failed == 1 else "jobs"
    return (
        f"MemPalace: {failed} failed write-queue {jobs} not yet acknowledged. "
        "See `memp daemon jobs --failed`; run `memp daemon ack` once handled."
    )


def _clear_session_last_save(session_id: str) -> None:
    """Drop the per-session save marker once a session has ended.

    ``hook_stop`` writes ``{session_id}_last_save`` but never had a clean-exit
    cleanup path, so the marker lingered. The session is over by the time
    ``hook_session_end`` runs, so removing it here keeps ``hook_state/`` from
    accumulating dead markers. OS errors (including a missing marker, since
    ``FileNotFoundError`` is an ``OSError``) are swallowed — this is best-effort
    cleanup, never a reason to fail the hook.
    """
    try:
        (STATE_DIR / f"{session_id}_last_save").unlink()
    except OSError:
        pass
    _close_diary_window(session_id)


def hook_session_end(data: dict, harness: str):
    """Session end hook: one final flush when a session exits cleanly.

    Closes the gap (#1341) where a session that never crosses ``SAVE_INTERVAL``
    on ``Stop`` and never triggers ``PreCompact`` exits with nothing saved —
    the common case for short, useful sessions.

    Why background instead of mine inline: Claude Code's hooks reference
    documents a default SessionEnd timeout of 1.5 seconds, and "timeouts set on
    plugin-provided hooks do not raise the budget"
    (https://code.claude.com/docs/en/hooks). A cold ``mempalace`` start alone
    exceeds 1.5s, so this handler must never mine in the hook foreground. The
    shell wrapper backgrounds it and returns immediately; the heavy capture is
    spawned *detached* via ``_ingest_transcript`` / ``_maybe_auto_ingest`` (both
    route through ``_spawn_mine`` / ``_detached_popen_kwargs``). On POSIX that
    detached child reliably outlives the session (verified). On Windows only the
    mine grandchild (spawned with detached-process flags) is designed to break
    away from the session; the backgrounded hook process and the in-process
    diary write are best-effort there (no Windows CI coverage yet). This
    honors the "background everything / hooks under 500ms" budget. SessionEnd
    has no decision control, so this only ever saves; it never emits a block
    payload.
    """
    if not _palace_root_exists():
        _output({})
        return

    # Parse inside the try so a malformed payload (e.g. non-dict stdin that
    # makes _parse_harness_input raise) still runs the finally cleanup below.
    session_id = "unknown"
    transcript_path = ""
    try:
        parsed = _parse_harness_input(data, harness)
        session_id = parsed["session_id"]
        if parsed["skip"]:
            _log(f"HOOK SKIP: subagent payload for session {parsed['session_id']}")
            _output({})
            return
        transcript_path = parsed["transcript_path"]

        # Read config defensively (mirror hook_stop): a corrupt or unreadable
        # config must not lose the final save, so default to auto-save on and
        # toasts off rather than crashing the hook.
        try:
            config = MempalaceConfig()
            auto_save = config.hooks_auto_save
            toast = config.hook_desktop_toast
        except Exception:
            auto_save = True
            toast = False

        # Respect auto_save config toggle (clean opt-out)
        if not auto_save:
            _output({})
            return

        _log(f"SESSION END for session {session_id}")

        # Validate the harness-provided transcript path before touching it
        # (extension + ".." traversal check), mirroring the read path that
        # already runs through _validate_transcript_path. A rejected path skips
        # the transcript captures but still lets the independent MEMPAL_DIR mine
        # run.
        valid_transcript = ""
        if transcript_path:
            try:
                validated = _validate_transcript_path(transcript_path)
            except OSError:
                validated = None
            if validated is None:
                _log(f"WARNING: transcript_path rejected by validator: {transcript_path!r}")
            else:
                valid_transcript = str(validated)

        # Flush. The diary checkpoint (in-process ChromaDB write) runs FIRST,
        # before any detached mine is spawned, so it never contends for the
        # palace lock; this handler is already backgrounded by the wrapper, so it
        # is not under the SessionEnd budget and has time to finish. The detached
        # transcript ingest follows; re-mining a transcript ``Stop`` already
        # captured is a near no-op (deterministic convo IDs + ``file_already_mined``
        # short-circuit + upsert). ``reason`` is intentionally not branched on:
        # every clean-exit reason (incl. ``/clear`` / ``resume``) warrants the
        # flush. Order matches ``hook_stop``.
        with _hook_write_routing_context() as routing:
            if routing.blocked:
                _log_hook_write_blocked(routing, "session-end flush")
                _output(_blocked_hook_output(routing))
                return

            if valid_transcript:
                _save_diary_direct(
                    valid_transcript,
                    session_id,
                    wing=_wing_from_transcript_path(valid_transcript),
                    toast=toast,
                    agent_name=_diary_agent_for_harness(harness),
                )
                _ingest_transcript(valid_transcript)
            _maybe_auto_ingest()

        _output({})
    finally:
        _clear_session_last_save(session_id)
        _clear_transcript_cursor(transcript_path)


def hook_precompact(data: dict, harness: str):
    """Precompact hook: mine transcript synchronously, then allow compaction.

    Respects the ``hooks.auto_save`` config toggle — when disabled, returns
    immediately without mining.
    """
    if not _palace_root_exists():
        _output({})
        return
    parsed = _parse_harness_input(data, harness)
    if parsed["skip"]:
        _log(f"HOOK SKIP: subagent payload for session {parsed['session_id']}")
        _output({})
        return
    session_id = parsed["session_id"]
    transcript_path = parsed["transcript_path"]

    # Respect auto_save config toggle (clean opt-out)
    if not MempalaceConfig().hooks_auto_save:
        _output({})
        return

    _log(f"PRE-COMPACT triggered for session {session_id}")

    with _hook_write_routing_context() as routing:
        if routing.blocked:
            _log_hook_write_blocked(routing, "precompact flush")
            _output(_blocked_hook_output(routing))
            return

        # Capture tool output via our normalize path before compaction loses it
        if transcript_path:
            _ingest_transcript(transcript_path)

        # Mine MEMPAL_DIR synchronously so project data lands before
        # compaction proceeds. Transcript convos were already kicked off
        # above via _ingest_transcript.
        _mine_sync()

    _output({})


def run_hook(hook_name: str, harness: str):
    """Main entry point: read stdin JSON, dispatch to hook handler."""
    try:
        data = json.load(sys.stdin)
    except (json.JSONDecodeError, EOFError):
        _log("WARNING: Failed to parse stdin JSON, proceeding with empty data")
        data = {}

    hooks = {
        "session-start": hook_session_start,
        "stop": hook_stop,
        "session-end": hook_session_end,
        "precompact": hook_precompact,
    }

    handler = hooks.get(hook_name)
    if handler is None:
        print(f"Unknown hook: {hook_name}", file=sys.stderr)
        sys.exit(1)

    _pin_hook_level(data, harness)
    handler(data, harness)
