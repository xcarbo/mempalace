"""Importing mempalace caps the BLAS/OpenMP thread pools (upstream a0a9c976, #3020).

Only the ``mempalace/__init__.py`` half of that commit is ported: the fork has no
``mcp_light_server`` (the MCP server is retired here).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_importing_mempalace_caps_blas_and_omp_threads_by_default() -> None:
    """Importing mempalace sets OPENBLAS/OMP/MKL_NUM_THREADS=1 before numpy loads."""
    env = os.environ.copy()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.pop(var, None)

    probe = (
        "import json, os, sys; "
        "import mempalace; "
        "print(json.dumps({"
        "'openblas': os.environ.get('OPENBLAS_NUM_THREADS'), "
        "'omp': os.environ.get('OMP_NUM_THREADS'), "
        "'mkl': os.environ.get('MKL_NUM_THREADS'), "
        "'numpy_loaded': 'numpy' in sys.modules"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=15,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip())
    assert data == {"openblas": "1", "omp": "1", "mkl": "1", "numpy_loaded": False}


def test_importing_mempalace_preserves_explicit_thread_env_vars() -> None:
    """User-configured OPENBLAS/OMP/MKL thread counts are preserved via setdefault."""
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "3"

    probe = (
        "import json, os, mempalace; "
        "print(json.dumps({"
        "'openblas': os.environ.get('OPENBLAS_NUM_THREADS'), "
        "'omp': os.environ.get('OMP_NUM_THREADS'), "
        "'mkl': os.environ.get('MKL_NUM_THREADS')"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=15,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip())
    assert data == {"openblas": "4", "omp": "2", "mkl": "3"}
