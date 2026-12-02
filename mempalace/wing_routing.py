"""Per-palace wing routing: keep another palace's project out of this one.

A project can live in another palace (ForgePoint lives on fcore since
2026-10). Sessions that still run for it on this machine must keep a record
here (verbatim always) but never under that project's label, or this palace
becomes a second source for it. One key in ``~/.mempalace/config.json``::

    "wing_routing": {
      "path_prefixes": [
        {"path_prefix": "/Volumes/xData/codeXD/forgepoint", "wing": "sessions"},
        {"path_prefix": "/Volumes/xData/forgepoint-renders", "wing": "sessions"}
      ],
      "refused_wings": ["forgepoint", "fpsites"],
      "refused_to": "sessions",
      "refused_hint": "ForgePoint memory lives on fcore: ask cc to file it there."
    }

* **Hooks** (diary checkpoints, transcript ingest, session-end, precompact, and
  the daemon jobs they hand off, which carry the wing computed here): a session
  whose working directory or transcript folder sits under a ``path_prefix``
  files into that entry's wing, and a derived wing named in ``refused_wings``
  (a ``.palace-wing`` pin, a worktree resolved to its main repo, the encoded
  transcript folder) files into ``refused_to``.
* **Writes** that name a refused wing (``add-drawer``, ``update-drawer``,
  ``diary-write``, the same tools as daemon batch steps) are refused with one
  line naming ``refused_hint``.

With the key absent every function here answers "no change", so a palace that
does not set it behaves exactly as before (fork delta, tests/test_fork_deltas.py).
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

CONFIG_KEY = "wing_routing"
DEFAULT_ROUTE = "sessions"

_cache: dict = {}
_warned: set = set()


@dataclass(frozen=True)
class WingRouting:
    # (normalized path prefix, Claude-encoded prefix, wing)
    prefixes: tuple
    refused: frozenset
    refused_to: str
    hint: str


def wing_key(wing: str) -> str:
    """How refused wings compare: case-blind, a leading ``wing_`` ignored."""
    key = str(wing).strip().casefold()
    return key[5:] if key.startswith("wing_") else key


def _warn_once(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        print(f"  ! wing_routing: {message}", file=sys.stderr)


def _norm(path: str) -> str:
    return path.replace("\\", "/").rstrip("/")


def claude_encode(path: str) -> str:
    """How Claude Code names a project folder: every non-alphanumeric char a dash."""
    return re.sub(r"[^A-Za-z0-9]", "-", _norm(path))


def from_dict(raw) -> Optional[WingRouting]:
    """Parse the config value. ``None`` (no routing) for an absent or empty key."""
    if not isinstance(raw, dict) or not raw:
        return None
    refused = {
        wing_key(w) for w in raw.get("refused_wings") or [] if isinstance(w, str) and w.strip()
    }
    refused_to = str(raw.get("refused_to") or DEFAULT_ROUTE).strip() or DEFAULT_ROUTE
    if wing_key(refused_to) in refused:
        _warn_once(f"refused_to {refused_to!r} is itself refused; using {DEFAULT_ROUTE!r}")
        refused_to = DEFAULT_ROUTE
    if wing_key(refused_to) in refused:
        # The palace must keep the wing it routes into, or every routed
        # diary would be refused and lost.
        _warn_once(f"{refused_to!r} is where refused wings go, so it is not refused")
        refused.discard(wing_key(refused_to))
    refused = frozenset(refused)
    prefixes = []
    for entry in raw.get("path_prefixes") or []:
        if not isinstance(entry, dict):
            continue
        prefix = entry.get("path_prefix")
        wing = entry.get("wing") or refused_to
        if not isinstance(prefix, str) or not prefix.strip() or not isinstance(wing, str):
            continue
        if wing_key(wing) in refused:
            wing = refused_to
        forms = {_norm(os.path.expanduser(prefix))}
        try:
            forms.add(_norm(os.path.realpath(os.path.expanduser(prefix))))
        except OSError:
            pass
        for form in sorted(forms):
            if form:
                prefixes.append((form, claude_encode(form), wing))
    if not refused and not prefixes:
        return None
    # Longest prefix first, so a nested prefix beats the broader one around it.
    prefixes.sort(key=lambda entry: len(entry[0]), reverse=True)
    hint = str(raw.get("refused_hint") or "").strip()
    return WingRouting(tuple(prefixes), refused, refused_to, hint)


def _config_file() -> Path:
    return Path(os.path.expanduser("~/.mempalace")) / "config.json"


def load(config_file=None) -> Optional[WingRouting]:
    """This palace's routing, or ``None``. Cached per config file and mtime.

    ``config_file`` (default ``~/.mempalace/config.json``) is re-read whenever
    it changes, so a long-lived process (the daemon, the API) follows an edit
    without a restart.
    """
    path = Path(config_file) if config_file else _config_file()
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key in _cache:
        return _cache[key]
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = {}
    routing = from_dict(data.get(CONFIG_KEY)) if isinstance(data, dict) else None
    _cache.clear()
    _cache[key] = routing
    return routing


def _prefix_wing(routing: WingRouting, paths: Iterable[Optional[str]]) -> Optional[str]:
    for path in paths:
        if not path:
            continue
        candidates = {_norm(path)}
        try:
            candidates.add(_norm(os.path.realpath(path)))
        except OSError:
            pass
        for cand in candidates:
            for prefix, _, wing in routing.prefixes:
                if cand == prefix or cand.startswith(prefix + "/"):
                    return wing
    return None


def _encoded_wing(routing: WingRouting, transcript_path: Optional[str]) -> Optional[str]:
    """Match the ``.claude/projects/<encoded cwd>`` folder of a transcript."""
    if not transcript_path:
        return None
    match = re.search(r"/\.claude/projects/(-[^/]+)", _norm(transcript_path))
    if not match:
        return None
    folder = match.group(1)
    for prefix, encoded, wing in routing.prefixes:
        if folder == encoded:
            return wing
        if folder.startswith(encoded + "-") and not _sibling_owns(prefix, folder):
            return wing
    return None


def _sibling_owns(prefix: str, folder: str) -> bool:
    """True when ``folder`` is the encoding of a sibling of ``prefix``.

    Claude Code encodes ``/``, ``-``, ``_`` and ``.`` alike, so the folder of
    ``.../forgepoint-tools`` also starts with ``.../forgepoint`` + ``-``. A
    sibling that exists and whose own encoding the folder starts with owns it.
    """
    parent, _, base = prefix.rpartition("/")
    try:
        names = os.listdir(parent or "/")
    except OSError:
        return False
    for name in names:
        if name == base or not name.startswith(base):
            continue
        sibling = claude_encode(f"{parent}/{name}")
        if folder == sibling or folder.startswith(sibling + "-"):
            return True
    return False


def route_hook_wing(
    wing: Optional[str],
    *,
    paths: Iterable[Optional[str]] = (),
    transcript_path: Optional[str] = None,
    routing: Optional[WingRouting] = None,
) -> Optional[str]:
    """The wing a hook files into: ``wing`` unless a rule here says otherwise."""
    routing = routing if routing is not None else load()
    if routing is None:
        return wing
    by_path = _prefix_wing(routing, paths) or _encoded_wing(routing, transcript_path)
    if by_path:
        return by_path
    if wing and wing_key(wing) in routing.refused:
        return routing.refused_to
    return wing


def refused_write_error(wing: Optional[str], config_file=None) -> Optional[str]:
    """One line refusing a write into a refused wing, or ``None`` to allow it."""
    if not wing:
        return None
    routing = load(config_file)
    if routing is None or wing_key(wing) not in routing.refused:
        return None
    hint = f" {routing.hint}" if routing.hint else ""
    return f"wing {wing} is not kept in this palace (wing_routing.refused_wings).{hint}"
