"""BLAS/OpenMP thread caps for long-lived MemPalace server processes.

OpenBLAS starts one worker thread per logical core, with its own buffer, the
first time numpy loads, even in a process that never runs a large matrix
product. A long-lived MCP server sits idle most of its life, so it caps the
pools to one thread before numpy or chromadb can load.

The cap is applied by server entry points only (upstream c201f709). Importing
``mempalace`` as a library, and CLI compute paths such as ``mempalace search``,
``mempalace mine`` or a ``sqlite_exact`` scan, keep the interpreter's normal
thread pools: a cap set at package import made every CLI search on an
OpenBLAS host run its exact scan on one thread, and leaked into host
applications that import mempalace (mempalace-api).

Fork note: the write daemon (``python -m mempalace.daemon serve``) is NOT
capped. It runs one job at a time, and those jobs (mines, syncs, duplicate
checks) are the compute that wants every core.

Every variable is set with ``setdefault``, so a value the operator exported
always wins.
"""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping

SERVER_THREAD_CAP_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def cap_server_blas_threads(env: MutableMapping[str, str] | None = None) -> None:
    """Default the BLAS/OpenMP pools of a long-lived server process to one thread.

    Call it before anything imports numpy or chromadb: the libraries read these
    variables once, when they load. ``env`` defaults to ``os.environ``; pass a
    child environment to cap a process about to be spawned.
    """
    target = os.environ if env is None else env
    for var in SERVER_THREAD_CAP_VARS:
        target.setdefault(var, "1")


def launched_as_console_script(name: str) -> bool:
    """True when this interpreter was started through the console script ``name``.

    A console script imports its target module before calling ``main()``, so a
    module that loads numpy at import time has to look at ``sys.argv[0]`` from
    its top level to cap in time. Matches ``mempalace-mcp`` and, on Windows,
    ``mempalace-mcp.exe`` / ``mempalace-mcp-script.py``.
    """
    argv = getattr(sys, "argv", None) or ()
    if not argv or not argv[0]:
        return False
    base = argv[0].replace("\\", "/").rsplit("/", 1)[-1]
    stem = os.path.splitext(base)[0]
    return stem in (name, f"{name}-script")
