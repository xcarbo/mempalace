"""
palace.py — Shared palace operations.

Consolidates collection access patterns used by both miners and the MCP server.
"""

import contextlib
import hashlib
import logging
import os
import random
import re
import threading
import time
from typing import Optional

from .backends import (
    BackendClosedError,
    BackendError,
    BackendMismatchError,
    CollectionNotInitializedError,
    PalaceNotFoundError,
    PalaceRef,
    detect_backend_for_path,
    detect_backends_for_path,
    get_backend,
    get_backend_class,
    resolve_backend_for_palace,
)
from .backends.embedding_wrapper import EmbeddingCollection
from .levels import levels_active, wrap_collection
from .collision_scan import CollisionError, assert_no_collisions, assert_no_duplicate_ids
from .entity_detector import (
    _apply_known_systems_prepass,
    _collapse_long_ascii_runs,
    _get_coca_filter,
    is_junk_entity_token,
)
from .locks import (
    ORPHAN_GUIDANCE,
    describe_holder,
    held_duration_seconds,
    maybe_gc_stale_locks,
    read_holder_record,
    write_holder_record,
)
from .write_log import ERR_LOCK_CONTENTION, log_write

logger = logging.getLogger("mempalace_mcp")

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".next",
    "coverage",
    ".mempalace",
    ".ruff_cache",
    ".mypy_cache",
    ".pytest_cache",
    ".cache",
    ".tox",
    ".nox",
    ".idea",
    ".vscode",
    ".ipynb_checkpoints",
    ".eggs",
    "htmlcov",
    "target",
    # Local patch (2026-04-28): CC project subdirectories that contain
    # tool-output snapshots (URLs, search results, command output). They
    # have no conversation structure and produce raw 800-char chunks.
    # See drawer wing=mempalace room=patches.
    "tool-results",
}

_DEFAULT_BACKEND = get_backend("chroma")
_EXPLICIT_BACKEND_ENV = "MEMPALACE_BACKEND_EXPLICIT"

# Schema version for drawer normalization. Bump when the normalization
# pipeline changes in a way that existing drawers should be rebuilt to pick up
# (e.g., new noise-stripping rules). `file_already_mined` treats drawers with
# a missing or stale `normalize_version` as "not mined", so the next mine pass
# silently rebuilds them — users don't need to manually erase + re-mine.
#
# v2 (2026-04): introduced strip_noise() for Claude Code JSONL; previous
#               drawers stored system tags / hook chrome verbatim.
# v3 (2026-08): retroactive stamp for the _emit_bounded 800-char cap fix,
#               which shipped WITHOUT a bump and left 6,066 oversized drawers
#               frozen (the version+mtime skip meant already-stamped files
#               were never rebuilt). Also covers: <local-command-caveat> in
#               _NOISE_TAGS, indent-tolerant noise anchors, the zero-content
#               mine gate, overlap on forced convo splits, and mine-time
#               spellcheck defaulting off. One re-mine heals all of it.
NORMALIZE_VERSION = 3


# (palace_id, collection_name, model_name) tuples already validated this
# process, so the identity check (one metadata read) runs at most once per
# collection per run — keeps the hot get_collection path cheap.
_VALIDATED_IDENTITY: set = set()


def clear_validated_embedder_identity(palace_path: Optional[str] = None) -> None:
    """Drop cached embedder-identity verdicts so the next open re-checks.

    Read-only opens of an empty collection can mark a key as validated without
    recording identity on disk (``create=False``). When MCP later promotes that
    reader to a writable owner, the writable open must re-run enforcement so
    the first drawers still get labelled with the active model.
    """
    if palace_path is None:
        _VALIDATED_IDENTITY.clear()
        return
    palace_key = str(palace_path)
    stale = [key for key in _VALIDATED_IDENTITY if key and key[0] == palace_key]
    for key in stale:
        _VALIDATED_IDENTITY.discard(key)


def _current_embedder_identity(collection):
    """The identity a write through ``collection`` embeds with, or ``None``.

    A server_embedder backend embeds with its own model and ignores the
    injected/core embedder, so its effective identity — not the configured
    model — is the one that counts. Falls back to the configured model name
    (dimension 0, unknown) for the normal core-embedder case.
    """
    from .backends.base import EmbedderIdentity
    from .embedding import current_model_name

    try:
        effective = collection.effective_embedder_identity()
    except Exception:
        effective = None
    if effective is not None and getattr(effective, "model_name", ""):
        return effective
    try:
        model_name = current_model_name()
    except Exception:
        return None
    if not model_name:
        return None  # nameless embedder — cannot enforce identity
    return EmbedderIdentity(model_name=model_name, dimension=0)


def _enforce_embedder_identity(collection, palace_path, collection_name, *, create) -> None:
    """Check (and, for a brand-new collection, record) embedder identity (RFC 001).

    Check at open so a model swap fails fast — before any query silently
    returns degraded results. Record only when the collection is brand-new and
    empty: recording the *current* model on a legacy palace that already holds
    vectors from an unknown model would mislabel it, so populated-but-unrecorded
    collections warn instead and are resolved with
    ``mempalace palace set-embedder``.

    Bookkeeping must never break memory operations: only the deliberate
    identity/dimension mismatch propagates; every other error is swallowed.
    """
    import warnings

    from .backends.base import (
        DimensionMismatchError,
        EmbedderIdentityMismatchError,
        EmbedderIdentityUnknownWarning,
        check_embedder_identity,
    )

    current = _current_embedder_identity(collection)
    if current is None:
        return

    model_name = current.model_name
    key = (str(palace_path), str(collection_name), model_name)
    if key in _VALIDATED_IDENTITY:
        return

    try:
        stored = collection.get_stored_embedder_identity()
    except Exception:
        logger.debug("embedder-identity read failed for %s", collection_name, exc_info=True)
        return
    try:
        state = check_embedder_identity(stored, current)
    except (EmbedderIdentityMismatchError, DimensionMismatchError):
        raise  # deliberate, user-facing — the whole point of the contract
    except Exception:
        return

    if state == "unknown" and stored is None:
        # Preflight HNSW divergence before touching count(): this is the
        # universal chokepoint every tool passes through via
        # get_collection(), and count() on a diverged segment can raise
        # chromadb's rust-level pyo3_runtime.PanicException or hard-segfault
        # (#1222) -- neither of which the except Exception below can catch,
        # since a native crash takes the whole process down regardless of
        # any Python try/except. A diverged palace must never reach count()
        # here; this bookkeeping-only identity check simply skips itself
        # (count treated as unknown, matching the except-Exception fallback
        # already below) rather than risk the read.
        try:
            from .backends.chroma import hnsw_capacity_status

            diverged = hnsw_capacity_status(str(palace_path), str(collection_name)).get("diverged")
        except Exception:
            diverged = False
        if diverged:
            count = None
        else:
            try:
                count = collection.count()
            except Exception:
                count = None
        if count == 0:
            if create:
                try:
                    collection.set_embedder_identity(current)
                except Exception:
                    logger.debug("embedder-identity record failed", exc_info=True)
        elif count:
            warnings.warn(
                f"palace collection {collection_name!r} has no recorded embedder "
                f"identity; assuming the current model {model_name!r}. Run "
                "`mempalace palace set-embedder --model <name>` to record it.",
                EmbedderIdentityUnknownWarning,
                stacklevel=2,
            )

    _VALIDATED_IDENTITY.add(key)


# SQLite versions known to survive chromadb's Rust core and Python's sqlite3
# both touching a palace database in one process. See warn_if_sqlite_untested().
_SQLITE_KNOWN_GOOD = ("3.51.0", "3.53.3", "3.53.4")
_SQLITE_KNOWN_BAD = ("3.50.4",)
_sqlite_version_warned = False


def warn_if_sqlite_untested() -> Optional[str]:
    """Warn once when the interpreter's SQLite is not a version we have tested.

    chromadb's Rust core and Python's ``sqlite3`` both operate on the palace
    database. Issuing a statement from Python against a database the Rust side
    has already released can land on a mapping it left behind, and on some
    SQLite builds that access is a **SIGBUS** — no exception, no traceback, the
    interpreter dies mid-write.

    The root cause was ours and is fixed: ``ChromaBackend.close()`` used to
    checkpoint the WAL *after* releasing its clients. It now checkpoints first,
    while the client is still attached (see ``backends/chroma.py``). That
    removed the crash on every build measured, including the ones that used to
    die:

        python 3.12.11 + sqlite 3.50.4  -> SIGBUS before the fix
        python 3.13.14 + sqlite 3.51.0  -> clean (3,605 tests)
        python 3.13.14 + sqlite 3.53.3  -> SIGBUS before, clean after (3,608)
        python 3.14.6  + sqlite 3.53.3  -> SIGBUS before, clean after (3,607)

    This guard stays because the failure mode is uniquely bad — a signal, not
    an error — and because the ordering rule is easy to reverse in a future
    refactor without anything going red on the developer's own SQLite build.
    It is a tripwire for an untested combination, not a claim of breakage.

    Note 3.51.0 and 3.53.x differ in how a checkpoint folds the WAL: 3.51.0
    truncates the ``-wal`` to 0 bytes, 3.53.x removes the file. Both are
    "folded"; code that asserts one shape breaks on the other.

    Returns the warning text (also logged) or None when the version is known
    good. Never raises and never blocks the open — an untested version is not
    proof of breakage, and refusing to start would be worse than the risk.
    """
    global _sqlite_version_warned
    import sqlite3

    version = sqlite3.sqlite_version
    if version in _SQLITE_KNOWN_GOOD or _sqlite_version_warned:
        return None

    _sqlite_version_warned = True
    if version in _SQLITE_KNOWN_BAD:
        msg = (
            f"SQLite {version} is KNOWN to crash this palace with SIGBUS "
            f"(chromadb's Rust core vs Python's sqlite3 on a closed database, "
            f"second palace onward in a process). Known-good: "
            f"{', '.join(_SQLITE_KNOWN_GOOD)}. Rebuild your interpreter against "
            f"the system SQLite — do NOT pass Homebrew's sqlite to a pyenv build."
        )
    else:
        msg = (
            f"SQLite {version} is untested with this palace. Known-good: "
            f"{', '.join(_SQLITE_KNOWN_GOOD)}; known-bad: "
            f"{', '.join(_SQLITE_KNOWN_BAD)}. If saves die without a traceback, "
            f"suspect this first."
        )
    logger.warning(msg)
    return msg


def get_collection(
    palace_path: str,
    collection_name: Optional[str] = None,
    create: bool = True,
    backend: Optional[str] = None,
    read_only: bool = False,
    _skip_identity_check: bool = False,
):
    """Get the palace collection through the backend layer.

    ``read_only=True`` asks local backends to open storage without schema
    initialization, migrations, or metadata writes. Backends that support a
    genuine read-only mode receive it through the backend ``options`` mapping.

    ``_skip_identity_check`` bypasses the embedder-identity enforcement so the
    ``set-embedder`` override path can open a palace whose recorded model
    differs from the current one (the very state it exists to repair).
    """
    warn_if_sqlite_untested()
    if collection_name is None:
        from .config import get_configured_collection_name

        collection_name = get_configured_collection_name()
    # Expand ~ and $VARS before anything touches the filesystem. Without this
    # a caller passing "~/.mempalace/palace" silently gets a brand-new EMPTY
    # palace in a literal "~" directory under the CWD (create=True), which
    # looks exactly like total memory loss and leaves a stray dir behind.
    if isinstance(palace_path, str):
        palace_path = os.path.expanduser(os.path.expandvars(palace_path))
    backend_obj = get_backend_for_palace(palace_path, explicit=backend)
    palace_ref = PalaceRef(id=palace_path, local_path=palace_path)
    backend_options = {"read_only": True} if read_only else None
    preferred_kwargs = {
        "palace": palace_ref,
        "collection_name": collection_name,
        "create": create,
    }
    if backend_options is not None:
        preferred_kwargs["options"] = backend_options
    try:
        collection = backend_obj.get_collection(**preferred_kwargs)
    except TypeError as exc:
        msg = str(exc)
        # Plugin backends may still use the pre-options signature. Drop
        # ``options`` first so read_only degrades gracefully instead of
        # hard-failing TypeError on third-party entry points.
        if backend_options is not None and "options" in msg:
            preferred_kwargs.pop("options", None)
            try:
                collection = backend_obj.get_collection(**preferred_kwargs)
            except TypeError as nested:
                if "unexpected keyword argument 'palace'" not in str(nested):
                    raise
                collection = backend_obj.get_collection(
                    palace_path,
                    collection_name=collection_name,
                    create=create,
                )
        elif "unexpected keyword argument 'palace'" not in msg:
            raise
        else:
            legacy_kwargs = {
                "collection_name": collection_name,
                "create": create,
            }
            if backend_options is not None:
                legacy_kwargs["options"] = backend_options
            try:
                collection = backend_obj.get_collection(palace_path, **legacy_kwargs)
            except TypeError as nested:
                if backend_options is None or "options" not in str(nested):
                    raise
                collection = backend_obj.get_collection(
                    palace_path,
                    collection_name=collection_name,
                    create=create,
                )
    if "requires_explicit_embeddings" in getattr(backend_obj, "capabilities", frozenset()):
        collection = EmbeddingCollection(collection)
    if not _skip_identity_check:
        _enforce_embedder_identity(collection, palace_path, collection_name, create=create)
    # Access levels: every read through this collection hides what the
    # caller's level may not see, and every write stamps that level. A pass-
    # through when no levels are configured (see mempalace/levels.py).
    if levels_active():
        return wrap_collection(collection)
    return collection


def set_palace_embedder_identity(
    palace_path: str,
    model: Optional[str] = None,
    *,
    force: bool = False,
    backend: Optional[str] = None,
    collection_name: Optional[str] = None,
):
    """Record (or force-override) a palace collection's embedder identity (RFC 001).

    Backs ``mempalace palace set-embedder``. Returns ``(old, new)`` identities.
    Without ``force``, refuses to overwrite an existing identity that names a
    different model (the user must confirm they know the vectors are
    compatible). Opens with the identity check skipped so a mismatched palace —
    the exact state being repaired — can be opened at all.
    """
    from .backends.base import EmbedderIdentity, EmbedderIdentityMismatchError
    from .config import MempalaceConfig
    from .embedding import get_embedder_identity

    configured = MempalaceConfig().embedding_model
    target = (model or configured or "").strip().lower()
    if not target:
        # No model given and none configured — there is nothing to record, and
        # recording a nameless identity is a silent no-op in every backend.
        raise ValueError(
            "no embedder model to record: pass --model NAME or configure MEMPALACE_EMBEDDING_MODEL"
        )
    if target == (configured or "").strip().lower():
        # Recording the in-use model — probe its dimension (already loaded).
        new = get_embedder_identity()
    else:
        # Explicit override of a non-configured model: record the name only,
        # never load a foreign model (which can be a large download) just to
        # probe a dimension. The model-name check is the actual protection.
        new = EmbedderIdentity(model_name=target, dimension=0)
    collection = get_collection(
        palace_path,
        collection_name=collection_name,
        create=True,
        backend=backend,
        _skip_identity_check=True,
    )
    try:
        old = collection.get_stored_embedder_identity()
    except Exception:
        old = None
    if old is not None and old.model_name != new.model_name and not force:
        raise EmbedderIdentityMismatchError(
            f"palace already records embedder {old.model_name!r}; pass --force to "
            f"overwrite it with {new.model_name!r} (only if the vectors are compatible)"
        )
    collection.set_embedder_identity(new)
    # Reset the per-process validation cache so a re-open re-checks against the
    # newly recorded identity rather than a stale verdict.
    _VALIDATED_IDENTITY.clear()
    return old, new


def get_collection_read_only(palace_path: str, **kwargs):
    """``get_collection`` for read paths (search, status): never takes the
    palace write lock, so it works while a mine holds it. A read-only open
    cannot create, so ``create`` is always False."""
    kwargs.pop("create", None)
    return get_collection(palace_path, create=False, read_only=True, **kwargs)


def get_closets_collection(
    palace_path: str,
    create: bool = True,
    backend: Optional[str] = None,
    read_only: bool = False,
):
    """Get the closets collection — the searchable index layer.

    Searches pass ``read_only=True``: a writable open initialises the schema
    under the palace write lock, so a search during a mine waited 10 s on the
    closets alone (2026-10-24).
    """
    return get_collection(
        palace_path,
        collection_name="mempalace_closets",
        create=create and not read_only,
        backend=backend,
        read_only=read_only,
    )


def _config_backend_value(palace_path: str) -> Optional[str]:
    try:
        from .config import MempalaceConfig

        cfg = MempalaceConfig()
        cfg_palace = os.path.abspath(os.path.expanduser(cfg.palace_path))
        target_palace = os.path.abspath(os.path.expanduser(palace_path))
        if cfg_palace != target_palace:
            return None
        value = cfg._file_config.get("backend")
        return str(value).strip().lower() if value else None
    except Exception:
        return None


def _env_backend_value() -> Optional[str]:
    value = os.environ.get("MEMPALACE_BACKEND")
    return value.strip().lower() if value else None


def resolve_backend_name(palace_path: str, explicit: Optional[str] = None) -> str:
    """Resolve and validate the selected backend for ``palace_path``.

    Public resolution order:

    1. Explicit CLI/MCP flag or direct ``get_collection(..., backend=...)``.
    2. ``backend`` in ``~/.mempalace/config.json``.
    3. ``MEMPALACE_BACKEND``.
    4. Detected existing palace artifacts.
    5. ``chroma``.

    If artifacts for a different backend are already present, raise
    ``BackendMismatchError`` so normal write paths cannot silently mix storage
    formats in one palace directory.
    """
    explicit = explicit or os.environ.get(_EXPLICIT_BACKEND_ENV)
    selected = resolve_backend_for_palace(
        explicit=explicit.strip().lower() if explicit else None,
        config_value=_config_backend_value(palace_path),
        env_value=_env_backend_value(),
        palace_path=palace_path,
        default="chroma",
    )
    get_backend_class(selected)
    detected_backends = detect_backends_for_path(palace_path)
    if len(detected_backends) > 1:
        raise BackendMismatchError(
            f"palace at {palace_path!r} contains multiple backend artifacts: "
            f"{', '.join(detected_backends)}"
        )
    detected = detected_backends[0] if detected_backends else None
    if detected and detected != selected:
        raise BackendMismatchError(
            f"palace at {palace_path!r} contains {detected!r} backend artifacts, "
            f"but {selected!r} was selected"
        )
    return selected


_MULTI_PROCESS_WRITER_BACKENDS = frozenset({"pgvector", "qdrant"})


def backend_requires_single_writer(backend_name: str) -> bool:
    """Return whether a backend needs one process-lifetime writer owner.

    Local file-backed backends cannot safely coordinate independent long-lived
    clients by serializing only individual calls: each process may retain
    SQLite/WAL, FTS, or vector-index state across operations. Unknown and
    plugin backends are treated conservatively. Only backends whose storage
    service is explicitly responsible for cross-process concurrency opt out.
    """
    normalized = backend_name.strip().lower()
    if normalized == "milvus":
        # Only embedded Milvus Lite is local single-writer storage. A remote
        # Milvus server or Zilliz Cloud coordinates concurrent clients itself.
        from .backends.milvus import milvus_uri_is_server
        from .config import MempalaceConfig

        return not milvus_uri_is_server(MempalaceConfig().milvus_uri)
    return normalized not in _MULTI_PROCESS_WRITER_BACKENDS


def get_backend_for_palace(palace_path: str, explicit: Optional[str] = None):
    """Return the resolved backend instance for ``palace_path``."""
    return get_backend(resolve_backend_name(palace_path, explicit=explicit))


def _backend_artifact_label(backend_name: Optional[str]) -> str:
    if backend_name == "chroma":
        return "chroma.sqlite3"
    if backend_name == "qdrant":
        return "qdrant_backend.json"
    if backend_name == "pgvector":
        return "pgvector_backend.json"
    if backend_name == "sqlite_exact":
        return "sqlite_exact.sqlite3"
    return "backend database"


def _open_collection_or_explain(
    palace_path: str,
    *,
    collection_name: Optional[str] = None,
    out=None,
    opener=None,
):
    """Open the palace collection or print a state-specific message and return ``None``.

    For CLI and repair commands that want consistent, actionable user-facing
    messages distinguishing four "not-healthy" states from one another. MCP
    and library callers should catch
    :class:`mempalace.backends.PalaceNotFoundError` /
    :class:`mempalace.backends.CollectionNotInitializedError` directly.

    The MCP server (``mcp_server.tool_status``) deliberately does NOT use
    this helper: it uses ``_get_collection(create=db_exists)`` so a valid
    palace whose collection was never bootstrapped lazily gets one on the
    first status call, and a corruption-detection sqlite-only probe fires
    first when the vector path is disabled (see PR #831 / issue #830).

    State A: palace dir is absent.
    State B: dir is present but no backend database artifact is present.
        The helper short-circuits to a message before reaching the backend,
        because some backends lazily create their DB file on first open —
        calling the backend on this state would silently mutate the filesystem
        for what should be a read-only inspection.
    State C: DB is present but the ``mempalace_drawers`` collection has
        never been bootstrapped (``init`` ran, ``mine`` has not).
    State D: healthy — returns the opened collection.
    State E: an unexpected error opens the backend — message points the
        user at ``repair-status`` for further diagnosis.

    ``out`` is the message sink; defaults to the builtin ``print``. Pass a
    callable (e.g. a repair progress emitter) to route messages through it.
    """
    emit = out if out is not None else print
    open_collection = opener or get_collection

    if not os.path.isdir(palace_path):
        emit(f"\n  No palace found at {palace_path}")
        emit("  Run: mempalace init <dir> then mempalace mine <dir>")
        return None
    try:
        backend_name = resolve_backend_name(palace_path)
    except BackendMismatchError as e:
        emit(f"\n  Backend mismatch at {palace_path}: {e}")
        emit("  Select the matching backend or use a fresh palace directory.")
        return None
    except KeyError as e:
        # Unknown backend name (e.g. a typo in MEMPALACE_BACKEND/--backend):
        # resolve_backend_name -> get_backend_class raises KeyError carrying the
        # available-backend list. Surface it as a CLI state message rather than
        # letting it escape as a stack trace.
        emit(f"\n  Unknown backend selected for {palace_path}: {e.args[0] if e.args else e}")
        emit("  Set --backend or MEMPALACE_BACKEND to a registered backend.")
        return None
    detected = detect_backend_for_path(palace_path)
    if detected is None:
        emit(
            f"\n  Palace dir at {palace_path} exists but has no "
            f"{_backend_artifact_label(backend_name)} yet."
        )
        emit("  Run: mempalace mine <dir>")
        return None
    try:
        return open_collection(
            palace_path,
            collection_name=collection_name,
            create=False,
            backend=backend_name,
        )
    except CollectionNotInitializedError:
        emit(f"\n  Palace at {palace_path} is initialized but empty (no drawers yet).")
        emit("  Run: mempalace mine <dir>")
        return None
    except PalaceNotFoundError:
        emit(f"\n  No palace found at {palace_path}")
        emit("  Run: mempalace init <dir> then mempalace mine <dir>")
        return None
    except BackendMismatchError as e:
        emit(f"\n  Backend mismatch at {palace_path}: {e}")
        emit("  Select the matching backend or use a fresh palace directory.")
        return None
    except BackendClosedError:
        # Surface this as a programmer error, not a palace-state UX message:
        # a closed backend means the caller violated the backend lifecycle,
        # not that the palace on disk is in a recoverable state.
        raise
    except Exception as e:  # noqa: BLE001 — backend exceptions vary (chromadb, OSError, lock errors)
        emit(f"\n  Error opening palace at {palace_path}: {e!r}")
        emit("  Try: mempalace repair-status --palace <path>")
        return None


CLOSET_CHAR_LIMIT = 1500  # fill closet until ~1500 chars, then start a new one
CLOSET_EXTRACT_WINDOW = 5000  # how many chars of source content to scan for entities/topics

# Common capitalized words that look like proper nouns but are usually
# sentence-starters or filler. Filtered out of entity extraction.
_ENTITY_STOPLIST = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "When",
        "Where",
        "What",
        "Why",
        "Who",
        "Which",
        "How",
        "After",
        "Before",
        "Then",
        "Now",
        "Here",
        "There",
        "And",
        "But",
        "Or",
        "Yet",
        "So",
        "If",
        "Else",
        "Yes",
        "No",
        "Maybe",
        "Okay",
        "User",
        "Assistant",
        "System",
        "Tool",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    }
)


_CANDIDATE_RX_CACHE = None


def _candidate_entity_words(text: str) -> list:
    """Find entity candidate words using i18n-aware patterns.

    Uses the same candidate_patterns as entity_detector (loaded from locale
    JSON files via get_entity_patterns), so non-Latin names (Cyrillic,
    accented Latin, etc.) are detected alongside ASCII names.
    """
    global _CANDIDATE_RX_CACHE
    if _CANDIDATE_RX_CACHE is None:
        from .config import MempalaceConfig
        from .i18n import get_entity_patterns

        patterns = get_entity_patterns(MempalaceConfig().entity_languages)
        rxs = []
        for pat in patterns["candidate_patterns"]:
            try:
                rxs.append(re.compile(pat))
            except re.error:
                continue
        _CANDIDATE_RX_CACHE = rxs
    # Defuse ReDoS on long ASCII blobs before matching (#2063); see
    # entity_detector._collapse_long_ascii_runs.
    stripped = _collapse_long_ascii_runs(text)
    words = []
    for rx in _CANDIDATE_RX_CACHE:
        words.extend(rx.findall(stripped))
    return words


def build_closet_lines(source_file, drawer_ids, content, wing, room, drawer_metas=None):
    """Build compact closet pointer lines from drawer content.

    Returns a LIST of lines (not joined). Each line is one complete topic
    pointer — never split across closets.

    Legacy format (3 segments): ``topic|entities|→drawer_ids``
    Tier 6a format (4 segments): ``topic|entities|YYYY-MM-DD:Lstart-Lend|→drawer_ids``

    When ``drawer_metas`` is provided and the first meta carries both
    ``line_start``/``line_end`` plus a parseable ``filed_at``, the 4-segment
    form is emitted so retrieval can jump to the right span. Otherwise the
    legacy 3-segment form is used — backward compat for drawers filed before
    Tier 6a and for direct callers that don't have metadata handy.
    """
    import re
    from pathlib import Path

    drawer_ref = ",".join(drawer_ids[:3])
    window = content[:CLOSET_EXTRACT_WINDOW]

    # Tier 6a — date+line locator segment. Built once per call; ``None``
    # signals "fall back to legacy 3-segment format" for every emitted line.
    date_line_seg = _build_date_line_segment(drawer_metas)

    # Extract proper nouns (2+ occurrences). Uses i18n-aware patterns so
    # non-Latin names (Cyrillic, accented Latin, etc.) are also detected.
    # Tier 3 linguistics cleanup — known-systems compound pre-pass. Detects
    # multi-word product names ("Claude Code", "GitHub Copilot", …) atomically
    # and masks them out of the working window so the single-word extraction
    # below doesn't decompose them.
    working_window, compound_counts = _apply_known_systems_prepass(window)

    coca_filter = _get_coca_filter()
    words = _candidate_entity_words(working_window)
    word_freq: dict = dict(compound_counts)
    for w in words:
        if w in _ENTITY_STOPLIST:
            continue
        # Tier 2 linguistics cleanup — drop common English content words
        # ("Code", "Line", "Note", "Phase", …) so they don't appear in
        # closet pointers as fake entities.
        if w.lower() in coca_filter:
            continue
        # 2026-08 audit — metadata keys, tool names, path/code-shaped
        # tokens are never proper nouns; keep them out of closet pointers.
        if is_junk_entity_token(w):
            continue
        word_freq[w] = word_freq.get(w, 0) + 1
    entities = sorted(
        [w for w, c in word_freq.items() if c >= 2],
        key=lambda w: -word_freq[w],
    )[:5]
    entity_str = ";".join(entities) if entities else ""

    # Extract key phrases — action verbs + context
    topics = []
    for pattern in [
        r"(?:built|fixed|wrote|added|pushed|tested|created|decided|migrated|reviewed|deployed|configured|removed|updated)\s+[\w\s]{3,40}",
    ]:
        topics.extend(re.findall(pattern, window, re.IGNORECASE))
    # Also grab section headers if present
    for header in re.findall(r"^#{1,3}\s+(.{5,60})$", window, re.MULTILINE):
        topics.append(header.strip())
    # Dedupe preserving order
    topics = list(dict.fromkeys(t.strip().lower() for t in topics))[:12]

    # Extract quotes
    quotes = re.findall(r'"([^"]{15,150})"', window)

    # Build pointer lines — each one is atomic, never split. When the
    # Tier 6a date+line segment is available, splice it in as the 3rd
    # pipe-separated field; otherwise emit the legacy 3-segment form.
    def _pointer(prefix: str) -> str:
        if date_line_seg is not None:
            return f"{prefix}|{entity_str}|{date_line_seg}|→{drawer_ref}"
        return f"{prefix}|{entity_str}|→{drawer_ref}"

    lines = []
    for topic in topics:
        lines.append(_pointer(topic))
    for quote in quotes[:3]:
        lines.append(_pointer(f'"{quote}"'))

    # Always have at least one line
    if not lines:
        name = Path(source_file).stem[:40]
        lines.append(_pointer(f"{wing}/{room}/{name}"))

    return lines


def _build_date_line_segment(drawer_metas):
    """Tier 6a — produce ``YYYY-MM-DD:Lstart-Lend`` from a drawer-meta list.

    Reads the first meta's ``filed_at`` (date prefix only — never the raw
    ISO timestamp; closet pointers stay compact and grep-friendly) plus its
    ``line_start`` / ``line_end``. Returns ``None`` when any of the three
    fields is missing or unparseable — caller then falls back to the legacy
    3-segment closet pointer format. The choice to read only the first meta
    matches ``drawer_ids[:3]`` truncation in ``build_closet_lines``: pointers
    are approximate locators, not exhaustive indexes.
    """
    if not drawer_metas:
        return None
    meta = drawer_metas[0]
    if not isinstance(meta, dict):
        return None
    line_start = meta.get("line_start")
    line_end = meta.get("line_end")
    if line_start is None or line_end is None:
        return None

    # Tier 6a date hierarchy: prefer ``content_date`` (extracted from file
    # content, frontmatter, filename, or mtime — see
    # mempalace.miner._extract_content_date) when present. Fall back to
    # ``filed_at`` (ingestion timestamp) only when no content-aware date
    # was extractable. ``content_date`` is already an ISO ``YYYY-MM-DD``;
    # ``filed_at`` may be a full ISO timestamp like
    # ``2026-05-21T22:30:00.123456+00:00`` and gets truncated at ``T``.
    content_date = meta.get("content_date")
    if content_date:
        date_part = str(content_date)
    else:
        filed_at = meta.get("filed_at")
        if not filed_at:
            return None
        date_part = str(filed_at).split("T", 1)[0]
    if not date_part:
        return None
    return f"{date_part}:L{line_start}-L{line_end}"


def purge_file_closets(closets_col, source_file: str) -> None:
    """Delete every closet associated with ``source_file``.

    Call this before ``upsert_closet_lines`` on a re-mine so stale topics
    from a prior schema/version don't survive in the closet collection.
    Mirrors the drawer-purge step in process_file().
    """
    try:
        closets_col.delete(where={"source_file": source_file})
    except Exception:
        logger.debug("Closet purge failed for %s", source_file, exc_info=True)


def file_has_closets(closets_col, source_file: str) -> bool:
    """True when ``source_file`` has a closet. A failed read answers False."""
    try:
        got = closets_col.get(where={"source_file": source_file}, limit=1, include=[])
    except Exception:
        logger.debug("Closet read failed for %s", source_file, exc_info=True)
        return False
    return bool(got.get("ids"))


def upsert_closet_lines(closets_col, closet_id_base, lines, metadata):
    """Write topic lines to closets, packed greedily without splitting a line.

    Closets are deterministically numbered (``..._01``, ``..._02``, …) and
    each ``upsert`` fully overwrites the prior content at that ID. Callers
    are expected to ``purge_file_closets`` first when re-mining a source
    file so stale-numbered closets from larger prior runs don't leak.

    Returns the number of closets written.
    """
    closet_num = 1
    current_lines: list = []
    current_chars = 0
    closets_written = 0

    def _flush():
        nonlocal closets_written
        if not current_lines:
            return
        closet_id = f"{closet_id_base}_{closet_num:02d}"
        text = "\n".join(current_lines)
        closets_col.upsert(documents=[text], ids=[closet_id], metadatas=[metadata])
        closets_written += 1

    for line in lines:
        line_len = len(line)
        # Would this line fit whole in the current closet?
        if current_chars > 0 and current_chars + line_len + 1 > CLOSET_CHAR_LIMIT:
            _flush()
            closet_num += 1
            current_lines = []
            current_chars = 0

        current_lines.append(line)
        current_chars += line_len + 1  # +1 for newline

    _flush()
    return closets_written


@contextlib.contextmanager
def mine_lock(source_file: str):
    """Cross-platform file lock for mine operations.

    Prevents multiple agents from mining the same file simultaneously,
    which causes duplicate drawers when the delete+insert cycle interleaves.
    """
    # Two different GCs over two different lock classes — both are needed.
    # maybe_gc_stale_locks (ours, locks.py) unlinks provably-dead lock-file
    # residue, once per process, only while holding a successful non-blocking
    # flock and after an inode-currency recheck; it covers every *.lock
    # including mine_palace_*. _maybe_reap_stale_mine_locks (theirs, 27212e5)
    # reaps orphaned per-source-file mine locks by mtime age on a .last_reap
    # throttle and explicitly skips mine_palace_*. Keeping only one loses a
    # real fix.
    maybe_gc_stale_locks()
    _maybe_reap_stale_mine_locks()
    lock_path = _mine_lock_path(source_file)
    lf = _acquire_mine_lock_file(lock_path)
    # Record identity so a contender (or the residue GC after a crash) can
    # tell who held this file lock — leftover files are otherwise 0-byte.
    write_holder_record(lf)
    try:
        yield
    finally:
        try:
            _unlock_mine_lock_file(lf)
        except Exception:
            logger.debug("Mine-lock release failed", exc_info=True)
        try:
            lf.close()
        except Exception:
            logger.debug("Mine-lock close failed", exc_info=True)
        _cleanup_mine_lock_file(lock_path)


def _mine_lock_path(source_file: str) -> str:
    lock_dir = os.path.join(os.path.expanduser("~"), ".mempalace", "locks")
    os.makedirs(lock_dir, exist_ok=True)
    return os.path.join(lock_dir, hashlib.sha256(source_file.encode()).hexdigest()[:16] + ".lock")


def _open_mine_lock_file(lock_path: str, *, create: bool):
    flags = os.O_RDWR
    if create:
        flags |= os.O_CREAT
    fd = os.open(lock_path, flags, 0o600)
    return os.fdopen(fd, "r+b")


def _lock_mine_lock_file(lock_file, *, blocking: bool) -> bool:
    lock_file.seek(0)
    if os.name == "nt":
        import msvcrt

        mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
        try:
            msvcrt.locking(lock_file.fileno(), mode, 1)
        except OSError:
            if not blocking:
                return False
            raise
        return True

    import fcntl

    flags = fcntl.LOCK_EX
    if not blocking:
        flags |= fcntl.LOCK_NB
    try:
        fcntl.flock(lock_file, flags)
    except BlockingIOError:
        if not blocking:
            return False
        raise
    return True


def _unlock_mine_lock_file(lock_file) -> None:
    lock_file.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(lock_file, fcntl.LOCK_UN)


def _mine_lock_file_is_current(lock_file, lock_path: str) -> bool:
    """Return whether ``lock_file`` is still the inode reached by ``lock_path``.

    POSIX advisory locks attach to the opened inode, not the pathname. If a
    lock file is unlinked while a contender is waiting, that contender can later
    acquire a lock on an inode no new process will use. We reject that stale
    handle and retry on the current pathname.
    """
    if os.name == "nt":
        return True
    try:
        path_stat = os.stat(lock_path)
        file_stat = os.fstat(lock_file.fileno())
    except OSError:
        return False
    return (path_stat.st_dev, path_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino)


def _acquire_open_mine_lock_file(lock_file, lock_path: str) -> bool:
    """Acquire ``lock_file`` and return False if cleanup made it stale."""
    _lock_mine_lock_file(lock_file, blocking=True)
    if _mine_lock_file_is_current(lock_file, lock_path):
        return True
    try:
        _unlock_mine_lock_file(lock_file)
    except Exception:
        logger.debug("Mine-lock stale-handle release failed", exc_info=True)
    return False


def _acquire_mine_lock_file(lock_path: str):
    while True:
        lf = _open_mine_lock_file(lock_path, create=True)
        try:
            if _acquire_open_mine_lock_file(lf, lock_path):
                return lf
        except Exception:
            lf.close()
            raise
        lf.close()


def _cleanup_mine_lock_file(lock_path: str) -> None:
    """Best-effort removal that preserves flock rendezvous semantics.

    A plain ``os.remove(lock_path)`` after closing the critical-section lock is
    unsafe on POSIX: a waiter may already be blocked on the old inode while a
    later process creates and locks a new inode at the same pathname. Instead,
    cleanup briefly re-acquires the current file nonblocking. If it wins, it can
    unlink that inode as cleanup-only work; waiters on the old inode will detect
    the stale handle after waking and retry on the current path.
    """
    try:
        lf = _open_mine_lock_file(lock_path, create=False)
    except FileNotFoundError:
        return
    except OSError:
        logger.debug("Mine-lock cleanup open failed for %s", lock_path, exc_info=True)
        return

    acquired = False
    closed = False
    try:
        try:
            acquired = _lock_mine_lock_file(lf, blocking=False)
        except OSError:
            logger.debug("Mine-lock cleanup acquire failed for %s", lock_path, exc_info=True)
            return
        if not acquired:
            return
        if not _mine_lock_file_is_current(lf, lock_path):
            return

        if os.name == "nt":
            # Windows generally cannot unlink an open locked file. Release and
            # close first; if another process opens the file in the gap,
            # os.remove should fail and we leave the rendezvous file in place.
            try:
                _unlock_mine_lock_file(lf)
            except Exception:
                logger.debug("Mine-lock cleanup release failed", exc_info=True)
                acquired = False
                return
            acquired = False
            lf.close()
            closed = True
            try:
                os.remove(lock_path)
            except OSError:
                pass
            return

        try:
            os.remove(lock_path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.debug("Mine-lock cleanup remove failed for %s", lock_path, exc_info=True)
    finally:
        if not closed:
            if acquired:
                try:
                    _unlock_mine_lock_file(lf)
                except Exception:
                    logger.debug("Mine-lock cleanup release failed", exc_info=True)
            lf.close()


def reap_stale_mine_locks(*, min_age_seconds: int = 3600) -> tuple[int, int]:
    """Best-effort garbage collection for orphaned per-source-file mine locks.

    ``_cleanup_mine_lock_file`` reclaims a lock file correctly on the happy
    path (see its docstring) — but only for the *specific* lock a
    :func:`mine_lock` context manager just released. A process that dies
    before reaching its own ``finally`` block (killed, crashed, force-quit,
    host reboot) never runs that cleanup, and nothing else in this codebase
    later revisits that lock file. Locks in ``~/.mempalace/locks/`` can
    accumulate unboundedly over time as a result — one long-lived
    installation was found with 5,636 stale entries, the oldest several
    months old, none held by any live process (confirmed via ``lsof``).

    This reuses :func:`_cleanup_mine_lock_file` itself for the actual
    removal — same nonblocking-flock-reacquire safety mechanism, same
    Windows/POSIX handling, no duplicated locking logic. A lock is only
    ever removed after *this* process re-acquires it, so anything
    genuinely held by a live process is left untouched regardless of
    ``min_age_seconds``. ``min_age_seconds`` is a courtesy throttle only —
    it avoids racing a lock that was *just* released and may still be
    mid-rendezvous with a waiter on the same pathname; it is not a
    substitute for the flock check, which is what actually makes removal
    safe.

    Skips ``mine_palace_*.lock`` files — those belong to the newer
    palace-level :func:`mine_palace_lock` and have their own
    lifecycle/holder tracking; this targets only the per-source-file locks
    :func:`mine_lock` creates via :func:`_mine_lock_path`.

    Returns ``(reaped, skipped)`` counts, for logging/testing — callers
    don't need to act on them.
    """
    lock_dir = os.path.join(os.path.expanduser("~"), ".mempalace", "locks")
    try:
        entries = os.listdir(lock_dir)
    except OSError:
        return 0, 0

    now = time.time()
    reaped = 0
    skipped = 0
    for name in entries:
        if not name.endswith(".lock") or name.startswith("mine_palace_"):
            continue
        lock_path = os.path.join(lock_dir, name)
        try:
            if now - os.path.getmtime(lock_path) < min_age_seconds:
                continue
        except OSError:
            continue
        _cleanup_mine_lock_file(lock_path)
        if os.path.exists(lock_path):
            skipped += 1
        else:
            reaped += 1
    return reaped, skipped


_LOCK_REAP_INTERVAL_SECONDS = 900  # 15 minutes between opportunistic sweeps


def _maybe_reap_stale_mine_locks() -> None:
    """Throttled, opportunistic call site for :func:`reap_stale_mine_locks`.

    Runs at most once per ``_LOCK_REAP_INTERVAL_SECONDS``, piggybacking on
    the natural cadence of mine operations rather than requiring a
    background thread, a scheduled task, or any new CLI surface. Failures
    are swallowed — lock maintenance must never be allowed to break an
    actual mine.
    """
    lock_dir = os.path.join(os.path.expanduser("~"), ".mempalace", "locks")
    marker = os.path.join(lock_dir, ".last_reap")
    try:
        if (
            os.path.exists(marker)
            and time.time() - os.path.getmtime(marker) < _LOCK_REAP_INTERVAL_SECONDS
        ):
            return
        os.makedirs(lock_dir, exist_ok=True)
        open(marker, "a").close()
        os.utime(marker, None)
        reap_stale_mine_locks()
    except Exception:
        logger.debug("Opportunistic mine-lock reap failed", exc_info=True)


class MineAlreadyRunning(RuntimeError):
    """Raised when another `mempalace mine` already holds the per-palace lock."""


class MinedSetUnavailable(RuntimeError):
    """The palace could not be read to learn what is already mined.

    Stops the mine. Answering "not mined" instead would re-file and prune
    every source the failed read did not see.
    """


class MineValidationError(RuntimeError):
    """Raised at end of mine when PRAGMA quick_check on the palace reports errors."""

    def __init__(self, palace_path: str, errors: list[str]) -> None:
        if not errors:
            raise ValueError("MineValidationError requires at least one error string")
        if not palace_path:
            raise ValueError("MineValidationError requires a non-empty palace_path")
        super().__init__(f"FTS5/SQLite quick_check failed: {len(errors)} issue(s)")
        self.palace_path = palace_path
        # Freeze the forensic snapshot so handlers cannot mutate it.
        self.errors: tuple[str, ...] = tuple(errors)


def _validate_palace_fts5_after_mine(palace_path: str) -> None:
    """Raise MineValidationError if PRAGMA quick_check reports any error after a mine.

    Reuses the same primitive that `cmd_repair` already runs as preflight so the
    operator sees the same recovery banner regardless of which command surfaces
    the bug.

    An isolated FTS5 inverted-index corruption (the common case after a
    killed-mid-write mine, #1596) is auto-healed in place first via the same
    `maybe_autoheal_fts5_index` rebuild `cmd_repair` already runs as its own
    preflight step — so a normal `mine` self-heals the recoverable case
    instead of forcing the operator to run `mempalace repair` by hand for a
    derived index. Nothing re-files afterwards on this path, so the heal is the
    last word here: it checks the content table against `embedding_metadata`
    before rebuilding from it, and declines when it cannot.
    """
    if resolve_backend_name(palace_path) != "chroma":
        return

    # Defer-import: keeps the repair module graph out of mine's hot import path.
    from .repair import _close_chroma_handles, maybe_autoheal_fts5_index, sqlite_integrity_errors

    # Pass the live singleton so the writer's cached PersistentClient actually
    # gets closed and WAL flushes before the read-only sqlite3 re-open.
    # A transient ChromaBackend (the default) would only clear its own empty
    # `_clients` dict and leave _DEFAULT_BACKEND's live handle in place,
    # which on Windows keeps the sqlite file mmap'd.
    _close_chroma_handles(palace_path, backend=_DEFAULT_BACKEND)

    errors = sqlite_integrity_errors(palace_path)
    if errors:
        # progress=logger.info, not the default print: this runs inside the
        # MCP server process too (mcp_server.tool_mine -> miner.mine), where
        # stdout is the JSON-RPC transport -- a stray print() here would
        # corrupt the protocol stream and crash the connection.
        errors = maybe_autoheal_fts5_index(palace_path, errors, progress=logger.info)
    if errors:
        raise MineValidationError(palace_path, errors)


# Process-wide record of palaces this PROCESS already holds the lock for. Used
# by `mine_palace_lock` to short-circuit re-entrant acquisition from the same
# process (e.g. miner.mine() acquires the outer lock then calls
# ChromaCollection.upsert which now also tries to acquire). Without this guard
# the inner call would block on its own outer flock (Linux fcntl locks are per
# open file description, so a second open of the lock file from the same process
# is a distinct lock and self-conflicts / EWOULDBLOCKs).
#
# This MUST be process-wide, not thread-local: the MCP HTTP transport
# (ThreadingHTTPServer) acquires the long-lived writer-lease on one thread
# (`mcp_server._acquire_mcp_writer_lock`) but dispatches each write request on a
# different worker thread. A thread-local guard makes those handlers fail to see
# the process-held lease, re-acquire the flock, and self-conflict
# ("palace ... is held by PID <self>"). flock is per-process and HTTP writes are
# serialized by `_HTTP_REQUEST_LOCK`, so the process is the correct re-entrancy
# boundary.
#
# The holder set is tagged with ``pid`` so that a forked child does NOT inherit
# re-entrant credit from its parent: the OS-level flock IS NOT inherited as a
# "we hold it" semantically — the child must reacquire. The pid check clears
# stale state so a forked child correctly hits the fcntl path. Access is guarded
# by ``_palace_lock_guard`` because the set is now shared across threads.
#
# Fork safety: ``_palace_lock_guard`` is a real ``threading.Lock``, so a child
# forked while another thread held it would inherit it locked (the holder thread
# does not exist in the child) and deadlock on the next acquire. An at-fork
# handler (registered below) replaces the guard with a fresh unlocked lock and
# clears state in the child, which must reacquire the flock anyway.
_palace_lock_guard = threading.Lock()
_palace_lock_pid = None
_palace_lock_keys = set()


def _reset_palace_lock_state_after_fork() -> None:
    """Reset lock state in a forked child to avoid an inherited-locked deadlock."""
    global _palace_lock_guard, _palace_lock_pid, _palace_lock_keys
    _palace_lock_guard = threading.Lock()
    _palace_lock_keys = set()
    _palace_lock_pid = os.getpid()


# Availability: Unix (no-op elsewhere — Windows has no fork()).
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_palace_lock_state_after_fork)


def _holder_keys_locked():
    """Return the process-wide held-key set, refreshing after fork.

    Caller MUST hold ``_palace_lock_guard``.
    """
    global _palace_lock_pid, _palace_lock_keys
    current_pid = os.getpid()
    if _palace_lock_pid != current_pid:
        _palace_lock_keys = set()
        _palace_lock_pid = current_pid
    return _palace_lock_keys


def _held_by_this_process(lock_key: str) -> bool:
    """Return True if this process already holds ``mine_palace_lock`` for ``lock_key``."""
    with _palace_lock_guard:
        return lock_key in _holder_keys_locked()


def _mark_held(lock_key: str) -> None:
    with _palace_lock_guard:
        _holder_keys_locked().add(lock_key)


def _mark_released(lock_key: str) -> None:
    with _palace_lock_guard:
        _holder_keys_locked().discard(lock_key)


def _write_lock_holder(lock_file) -> None:
    """Record this process's identity in the lock-file body. Best-effort.

    Delegates to :func:`mempalace.locks.write_holder_record`: a JSON record
    with pid/ppid/argv and an ISO acquire timestamp, written from byte 1
    onward — byte 0 is the lock sentinel and must not be touched after
    acquire (truncating it on Windows can interact badly with the active
    byte-range lock). Kept as a named wrapper because external callers and
    tests import it from this module.
    """
    write_holder_record(lock_file)


# Poll interval for ``mine_palace_lock(wait_seconds=...)``. Short enough that a
# waiter starts within a second of the holder releasing, long enough that a
# 90-second wait is ~180 cheap flock probes rather than a spin.
_PALACE_LOCK_POLL_SECONDS = 0.5

# First probe interval of a bounded wait. The poll backs off from here to
# ``_PALACE_LOCK_POLL_SECONDS`` so a holder that releases within a few
# milliseconds (the common case: another session's single diary row) costs the
# waiter milliseconds, not a flat half second.
_PALACE_LOCK_POLL_FIRST_SECONDS = 0.05

# How long a SHORT writer inside a storage backend waits for the palace lock.
#
# The MCP/CLI tool layer already waits (``_MCP_WRITER_LOCK_WAIT_DEFAULT``), but
# only callers that enter through ``_acquire_mcp_writer_lock``. Library callers
# do not: the session hooks call ``tool_diary_write`` directly, so their write
# reached the backend's bare ``mine_palace_lock(path)`` and was refused the
# instant another session's transcript ingest held the palace. hook.log,
# 2026-09-19 11:29:36: two sessions ended in the same second and the second
# one's diary checkpoint was lost. Putting the wait in the backend covers every
# writer, whichever door it came in through.
#
# 10 s by default because the callers that matter are hooks with a 30 s budget;
# the hard ceiling keeps an env typo from turning a hook into a hang. Long
# writers (mine, sync, repair) take the lock themselves with no wait and reach
# the backend re-entrantly, so this never queues one mine behind another.
_SHORT_WRITER_LOCK_WAIT_ENV = "MEMPALACE_BACKEND_LOCK_WAIT_SECONDS"
_SHORT_WRITER_LOCK_WAIT_DEFAULT = 10.0
_SHORT_WRITER_LOCK_WAIT_MAX = 20.0


def short_writer_lock_wait_seconds() -> float:
    """Seconds a backend-level short write waits for the palace lock.

    Unparseable or negative values fall back to the default rather than
    disabling the wait, the same rule as ``_writer_lock_wait_seconds``: a typo
    must not silently reinstate the lost-checkpoint failure. Exactly 0 opts out.
    """
    raw = os.environ.get(_SHORT_WRITER_LOCK_WAIT_ENV, "").strip()
    if not raw:
        return _SHORT_WRITER_LOCK_WAIT_DEFAULT
    try:
        seconds = float(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %.0fs",
            _SHORT_WRITER_LOCK_WAIT_ENV,
            raw,
            _SHORT_WRITER_LOCK_WAIT_DEFAULT,
        )
        return _SHORT_WRITER_LOCK_WAIT_DEFAULT
    if seconds < 0 or seconds != seconds:
        return _SHORT_WRITER_LOCK_WAIT_DEFAULT
    return min(seconds, _SHORT_WRITER_LOCK_WAIT_MAX)


def short_writer_palace_lock(palace_path: str):
    """``mine_palace_lock`` with the bounded short-writer wait.

    The one door every backend write takes. Re-entrant like the lock itself, so
    a miner that already owns the palace passes straight through.
    """
    return mine_palace_lock(palace_path, wait_seconds=short_writer_lock_wait_seconds())


def _palace_contention_error(resolved: str, lock_path: str, lock_file) -> "MineAlreadyRunning":
    """Build the rich MineAlreadyRunning for a failed palace-lock acquire.

    Also emits the structured `lock_acquire` failure event. This is the single
    place a contended palace lock is turned into an error, so instrumenting it
    here catches every caller — CLI, MCP, hooks, HTTP — without touching any of
    them.

    The prose message stays exactly as it was (it is what a human sees at the
    moment of failure); the event carries the same facts as *fields*, so the
    daily health agent can answer "did writes recover?" without regex-scraping
    English.
    """
    record = read_holder_record(lock_file)
    holder = describe_holder(lock_path, record)

    # Best-effort structured holder facts. A detached background miner is
    # reparented to PID 1 by design (a hook spawns it, the hook exits), so
    # holder_ppid is recorded as data — it is NOT on its own evidence of an
    # orphan. Only an mcp_server with ppid 1 is the reaper's business.
    holder_pid = holder_ppid = holder_argv = None
    if isinstance(record, dict):
        holder_pid = record.get("pid")
        holder_ppid = record.get("ppid")
        argv = record.get("argv")
        if isinstance(argv, (list, tuple)):
            argv = " ".join(str(a) for a in argv)
        holder_argv = str(argv)[:300] if argv else None

    log_write(
        "lock_acquire",
        ok=False,
        error_class=ERR_LOCK_CONTENTION,
        palace=resolved,
        holder_pid=holder_pid,
        holder_ppid=holder_ppid,
        holder_argv=holder_argv,
        held_seconds=held_duration_seconds(lock_path, record),
    )

    return MineAlreadyRunning(
        f"palace {resolved} is held by {holder}; "
        "wait for it to finish or stop the holder before retrying; " + ORPHAN_GUIDANCE
    )


@contextlib.contextmanager
def mine_palace_lock(palace_path: str, wait_seconds: float = 0.0):
    """Per-palace non-blocking lock around the full `mine` pipeline.

    The per-file `mine_lock` only protects delete+insert interleave for a
    single source; it does not prevent N copies of `mempalace mine <dir>`
    from being spawned concurrently by hooks. When that happens, each copy
    drives ChromaDB HNSW inserts in parallel against the same palace,
    which (combined with chromadb's multi-threaded ParallelFor) can
    corrupt the HNSW graph and produce sparse link_lists.bin blowups.

    The lock file is keyed by sha256(palace_path) so mines against
    *different* palaces can still run in parallel — we only serialize
    writes into the same palace, which is the correctness boundary.

    The key is derived from a fully normalized form of the path:
    `realpath` resolves symlinks and `..` segments, and `normcase` folds
    case on Windows (which has a case-insensitive filesystem). Without
    normcase, `C:\\Palace` and `c:\\palace` would hash to different keys
    on Windows and let two concurrent mines touch the same on-disk palace.

    Non-blocking by default: if another `mine` is already writing to this
    palace, raise MineAlreadyRunning so the caller can exit cleanly instead
    of piling up as a waiting worker.

    ``wait_seconds`` > 0 turns that into a bounded wait: the non-blocking
    acquire is retried until the deadline before the contention error is
    raised. This is for SHORT writers (a single add/update through the tool
    layer), which have nothing to gain from failing while a legitimate,
    live, minutes-long `mine` finishes — a mine pass measured at 60-90s here
    was refusing every one of them (2026-08-02). Mines themselves must keep
    the default of 0: queueing mine passes behind each other is exactly what
    this lock exists to prevent. A poll loop rather than a blocking flock so
    the deadline is honoured on every platform and the inode-currency
    protocol above still runs on each attempt.

    Re-entrant: if the current process already holds the lock for the same
    palace, the context manager passes through without re-acquiring. This
    lets ChromaCollection write methods (which acquire the lock themselves
    to protect MCP/direct callers) compose with miner.mine() (which holds
    the outer lock for the entire mine pipeline) without self-deadlock, and
    lets the threaded MCP HTTP transport write from a worker thread while the
    long-lived writer-lease is held on another thread of the same process.
    """
    lock_dir = os.path.join(os.path.expanduser("~"), ".mempalace", "locks")
    os.makedirs(lock_dir, exist_ok=True)
    resolved = os.path.realpath(os.path.expanduser(palace_path))
    lock_key_source = os.path.normcase(resolved)
    palace_key = hashlib.sha256(lock_key_source.encode()).hexdigest()[:16]
    lock_path = os.path.join(lock_dir, f"mine_palace_{palace_key}.lock")

    if _held_by_this_process(palace_key):
        # This process already holds the lock for this palace — pass through.
        yield
        return

    # Sweep provable lock residues (unheld AND 0-byte-or-dead-holder) before
    # acquiring; the 2026-07-10 outage left ~2,200 such files behind. Runs at
    # most once per process, so per-write acquires don't rescan the dir.
    maybe_gc_stale_locks(lock_dir)

    # Ensure the file exists, then open r+ so we can both read the prior
    # holder's identity (for failure diagnostics) and write our own. "w"
    # truncates and erases the prior holder. "a+" puts the position at EOF,
    # which on Windows breaks ``msvcrt.locking`` (it locks 1 byte at the
    # *current* position, so two contenders end up locking different bytes
    # and silently both acquire — observed as Windows-CI lock test
    # failures during #1264 development).
    #
    # The acquire loops because the residue GC can unlink the inode we opened
    # between our open() and lock — the same currency protocol as
    # ``_acquire_mine_lock_file``: after any lock outcome, verify the fd still
    # matches the pathname and retry on the fresh file when it doesn't.
    deadline = time.monotonic() + max(0.0, wait_seconds or 0.0)
    waited = False
    poll = _PALACE_LOCK_POLL_FIRST_SECONDS
    while True:
        if not os.path.exists(lock_path):
            # Touch atomically: O_CREAT|O_EXCL would fail if a concurrent
            # contender just created it, which is fine — we proceed to open.
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)
                os.close(fd)
            except FileExistsError:
                pass
        lf = open(lock_path, "r+b")
        acquired = False
        try:
            # Locks byte 0 explicitly (msvcrt is byte-position dependent;
            # fcntl.flock is whole-file and the seek is harmless there).
            acquired = _lock_mine_lock_file(lf, blocking=False)
            if not acquired:
                if not _mine_lock_file_is_current(lf, lock_path):
                    # Contended on an already-unlinked inode (GC mid-sweep) —
                    # retry on the current pathname instead of reporting a
                    # phantom holder.
                    lf.close()
                    continue
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    if not waited:
                        waited = True
                        logger.info(
                            "palace %s is busy; waiting up to %.0fs for the write lock (%s)",
                            resolved,
                            max(0.0, wait_seconds or 0.0),
                            describe_holder(lock_path, read_holder_record(lf)),
                        )
                    lf.close()
                    # Backoff with jitter: waiters that arrived together (two
                    # sessions ending in the same second) must not keep probing
                    # in lockstep.
                    time.sleep(min(poll * random.uniform(0.75, 1.25), remaining))
                    poll = min(poll * 2, _PALACE_LOCK_POLL_SECONDS)
                    continue
                raise _palace_contention_error(resolved, lock_path, lf)
            if not _mine_lock_file_is_current(lf, lock_path):
                _unlock_mine_lock_file(lf)
                acquired = False
                lf.close()
                continue
            break
        except BaseException:
            if acquired:
                try:
                    _unlock_mine_lock_file(lf)
                except Exception:
                    logger.debug("Palace-lock release failed", exc_info=True)
            lf.close()
            raise

    try:
        # Record our own identity for any later contender's diagnostic message.
        _write_lock_holder(lf)
        if waited:
            # A wait that ended in a write is a success, but it is also the
            # signal that holds are getting long. Record it as a fact so the
            # write-health agent can see queueing without it looking like a
            # failure.
            log_write(
                "lock_acquire",
                ok=True,
                palace=resolved,
                waited_seconds=round(
                    max(0.0, (wait_seconds or 0.0) - max(0.0, deadline - time.monotonic())), 1
                ),
            )
        # Mark the hold from inside the try so it always pairs with
        # _mark_released. If it sat before the try, an async exception
        # (a SIGINT/KeyboardInterrupt) landing in the gap would orphan
        # palace_key in the holder set while the outer finally frees the
        # flock, so the in-memory hold would outlive the OS lock and a later
        # re-entrant acquire would pass through and write without the flock.
        try:
            _mark_held(palace_key)
            yield
        finally:
            _mark_released(palace_key)
    finally:
        try:
            _unlock_mine_lock_file(lf)
        except Exception:
            logger.debug("Palace-lock release failed", exc_info=True)
        lf.close()
        # Remove the rendezvous file once released, the same race-safe way the
        # per-source mine lock does. Without this every short writer left a
        # file naming a PID that was dead a millisecond later, and the *next*
        # process's residue GC "reclaimed" it — one INFO line on stderr per
        # memp invocation, forever, in every agent's tool output and in
        # hook.log (2026-09-27). Safe: the acquire loop above already retries
        # on an inode that vanished between open() and lock.
        _cleanup_mine_lock_file(lock_path)


# Backward-compatible alias (previous patch iteration used a single global
# lock). Kept so third-party callers that imported it continue to work; new
# code should use `mine_palace_lock(palace_path)` for per-palace scoping.
mine_global_lock = mine_palace_lock


def _metadata_matches_extract_mode(meta: dict, extract_mode: Optional[str]) -> bool:
    """Scope a drawer to a convo-miner extraction mode.

    A missing ``extract_mode`` is treated as a legacy exchange-mode row
    ONLY when the drawer is otherwise convo_miner's own (no ``ingest_mode``
    at all -- pre-``ingest_mode``-schema convo drawers -- or the convo
    miner's own ``"convos"`` tag). A drawer from a different producer that
    never set ``extract_mode`` because it was never meant to carry one --
    e.g. the sweeper's ``ingest_mode="sweep"`` rows -- must not match: the
    legacy-compat rule otherwise scoops every sweeper drawer for a shared
    transcript into convo_miner's default "exchange" purge/idempotency
    scope and silently deletes them on the very next re-mine (#104).
    """
    if extract_mode is None:
        return True
    stored_mode = meta.get("extract_mode")
    if stored_mode == extract_mode:
        return True
    if stored_mode is not None:
        return False
    return extract_mode == "exchange" and meta.get("ingest_mode") in (None, "convos")


def file_already_mined(
    collection,
    source_file: str,
    check_mtime: bool = False,
    extract_mode: Optional[str] = None,
    owner: Optional[str] = None,
) -> bool:
    """Check if a file has already been filed in the palace.

    ``owner`` (see :mod:`mempalace.retention`, upstream 1c65c691) counts only
    the drawers that miner filed: a conversation or format drawer stored under
    the same path is not proof the project miner indexed the file.

    Returns False (so the file gets re-mined) when:
      - no drawers exist for this source_file
      - the stored `normalize_version` is missing or older than the current
        schema (triggers silent rebuild after a normalization upgrade)
      - `check_mtime=True` and the file's mtime differs from the stored one

    When check_mtime=True (used by the project miner, and by the convo
    miner's in-lock recheck), also re-mines on content change. Conversation
    transcripts are NOT assumed immutable: a Claude Code session keeps
    appending to its own file while active, and /compact or /clear can
    rewrite one in place. The convo miner's bulk skip-check uses
    prefetch_mined_set()'s stored mtimes instead of calling this function
    per file (same mtime-aware decision, without the O(n) per-file query
    cost); this function's check_mtime=True path remains its per-file,
    lock-held race-condition recheck.

    When extract_mode is set (used by convo miner), idempotency is scoped to
    that extraction mode so exchange-mode and general-mode drawers can coexist
    for the same source transcript. Legacy drawers without extract_mode are
    treated as exchange-mode drawers.

    A drawer whose metadata carries ``chunk_total`` (see #21) is only
    counted toward a match once its stored_mtime group has accumulated at
    least that many drawers -- guarding against a mid-file crash between
    upsert batches, where the surviving drawers share the current mtime
    (the file itself was never touched) but are short of the full set. A
    drawer with no ``chunk_total`` (legacy rows, or a single-shot
    ``add_drawer()`` call with no partial-batch risk) is trusted on its own,
    exactly as before.

    Rows count only toward others with the same ``chunk_total``. A re-file
    marks its drawers one above their count until the stale ones are gone (see
    :func:`write_file_drawers`), so old and new rows can share an mtime with
    different totals; adding them up would call that set finished.

    Raises :class:`MinedSetUnavailable` when the palace cannot be read: a read
    error that answered False would re-file the source as unmined. A row whose
    values cannot be compared still answers False, because it is this one
    file's problem and stays in the palace: stopping on it would stop every
    later mine too.
    """
    # Under the additive-mining model, a single ``source_file`` can have
    # multiple ``parent_drawer_id`` groups in the palace — one per
    # mining pass — each with its own stored ``source_mtime`` and
    # ``normalize_version``. The function must return True if ANY stored
    # group is current (matching version + matching mtime when checked),
    # because ChromaDB's ``get(..., limit=1)`` has undefined ordering
    # across multiple matching rows: a ``limit=1`` shortcut picks
    # whichever row ChromaDB orders first and only checks that one,
    # causing spurious re-mines whenever the stale group is returned.
    # Iterating via the same paginated pattern used in the
    # extract_mode-is-set branch lets the function short-circuit on the
    # first matching group regardless of ordering.
    current_mtime = None
    if check_mtime:
        try:
            current_mtime = os.path.getmtime(source_file)
        except (OSError, ValueError):
            return False
    offset = 0
    # Tracks, per matching (stored_mtime, chunk_total) group, how many
    # drawers have been seen so far toward that chunk_total (#21).
    group_counts: dict = {}
    if owner is not None:
        from .retention import owns
    while True:
        try:
            results = collection.get(
                where={"source_file": source_file},
                limit=1000,
                offset=offset,
                include=["metadatas"],
            )
            ids = results.get("ids") or []
            metadatas = results.get("metadatas") or []
        except UnicodeError:
            # A name the backend cannot encode (non-UTF-8 on Linux) is this
            # file's problem, not an unreadable palace.
            return False
        except Exception as exc:
            raise MinedSetUnavailable(
                f"could not read whether {source_file} is already mined; stopping "
                f"rather than filing it again ({exc!r})"
            ) from exc
        try:
            for meta in metadatas:
                meta = meta or {}
                # extract_mode scoping (was the existing ``else`` branch):
                if extract_mode is not None and not _metadata_matches_extract_mode(
                    meta, extract_mode
                ):
                    continue
                if owner is not None and not owns(owner, meta):
                    continue
                # Pre-v2 drawers have no version field — treat them as stale.
                stored_version = meta.get("normalize_version", 1)
                if stored_version < NORMALIZE_VERSION:
                    continue
                if not check_mtime:
                    return True
                stored_mtime = meta.get("source_mtime")
                if stored_mtime is None:
                    continue
                if abs(float(stored_mtime) - current_mtime) >= 0.001:
                    continue
                chunk_total = meta.get("chunk_total")
                if chunk_total is None:
                    # No completion marker on this drawer — can't verify
                    # completeness for its group, trust the match as before.
                    return True
                seen = group_counts.get((stored_mtime, chunk_total), 0) + 1
                group_counts[(stored_mtime, chunk_total)] = seen
                if seen >= chunk_total:
                    return True
        except (TypeError, ValueError):
            return False
        if not ids:
            break
        offset += len(ids)
    return False


# Above this many candidate files, one filtered get costs more round trips
# than a full paginated scan, so the scoped path below stops paying off.
_PREFETCH_SCOPE_THRESHOLD = 50


def prefetch_mined_set(
    collection, extract_mode: Optional[str] = None, source_files: Optional[list] = None
) -> dict[str, Optional[float]]:
    """Pre-fetch source_file -> stored source_mtime for files already mined
    at the current NORMALIZE_VERSION, in one bulk pass instead of one
    ChromaDB query per file.

    Return type is a dict rather than a bare set so callers get mtime
    awareness "for free": conversation transcripts are not immutable once
    mined (a Claude Code session keeps appending to the same file while
    active, and /compact or /clear can rewrite one in place), so "we've
    seen this source_file before" is not suffient to skip it -- the caller
    must also confirm its current on-disk mtime still matches what was
    stored. `if src in mined_set` still means the same thing as the old
    set-based return (dict `in` checks keys); a caller that wants staleness
    detection reads `mined_set[src]` and compares against
    os.path.getmtime(src) itself. `None` means either no mtime was ever
    stored (drawers written before this field existed) or getmtime failed
    when the drawer was written -- both should be treated as stale.

    When extract_mode is set, mirrors file_already_mined(..., extract_mode=...)
    so conversation mines skip per extraction mode rather than per source file.

    Completeness mirrors :func:`file_already_mined`'s ``chunk_total`` rule
    (#2183): a source that only has a mid-file partial (surviving drawers
    share the current mtime but are short of ``chunk_total``) is **omitted**
    from the result so the bulk skip path re-mines instead of permanently
    stranding the missing exchanges. Drawers with no ``chunk_total``
    (legacy rows, registry sentinels) are trusted on their own, as before.

    The convo miner walks thousands of transcript files; per-file
    `collection.get(where={"source_file": X})` costs ~2s on a 150k-drawer
    palace, making a 2000-file sweep take >1h of pure skip-checking. This
    helper drops that to a single paginated scan plus O(1) lookups.

    When `source_files` is given and holds at most `_PREFETCH_SCOPE_THRESHOLD`
    paths, a paged `where={"source_file": {"$in": ...}}` get() replaces the
    full scan, which is what a one-file hook mine needs. Above the threshold,
    or when source_files is omitted, the full scan runs as before. A scoped
    read that fails falls back to the scan.

    Raises :class:`MinedSetUnavailable` when the scan cannot finish: a partial
    set would read every source it missed as new. A row whose values cannot be
    compared leaves out only its own source, which the per-file check then
    answers.
    """
    # Per source_file: per (stored_mtime, chunk_total) group → row count.
    # A source is only "mined" once some group is complete.
    groups: dict[str, dict] = {}
    unprovable: set = set()

    def _absorb(meta):
        meta = meta or {}
        src = meta.get("source_file")
        if not src:
            return
        if not _metadata_matches_extract_mode(meta, extract_mode):
            return
        try:
            # Same default as file_already_mined: missing version == 1
            version = meta.get("normalize_version", 1)
            if version < NORMALIZE_VERSION:
                return
            stored_mtime = meta.get("source_mtime")
            mtime_key = float(stored_mtime) if stored_mtime is not None else None
        except (TypeError, ValueError):
            unprovable.add(src)
            return
        chunk_total = meta.get("chunk_total")
        if chunk_total is not None:
            try:
                chunk_total = int(chunk_total)
            except (TypeError, ValueError):
                chunk_total = None
        by_group = groups.setdefault(src, {})
        by_group[(mtime_key, chunk_total)] = by_group.get((mtime_key, chunk_total), 0) + 1

    def _scan_all():
        total = collection.count()
        offset = 0
        while offset < total:
            batch = collection.get(limit=1000, offset=offset, include=["metadatas"])
            for meta in batch["metadatas"]:
                _absorb(meta)
            if not batch["ids"]:
                break
            offset += len(batch["ids"])

    try:
        if source_files is not None and len(source_files) <= _PREFETCH_SCOPE_THRESHOLD:
            if source_files:
                try:
                    offset = 0
                    while True:
                        scoped = collection.get(
                            where={"source_file": {"$in": list(source_files)}},
                            include=["metadatas"],
                            limit=1000,
                            offset=offset,
                        )
                        ids = scoped.get("ids") or []
                        for meta in scoped.get("metadatas") or []:
                            _absorb(meta)
                        if len(ids) < 1000:
                            break
                        offset += len(ids)
                except Exception:
                    logger.warning("prefetch_mined_set: scoped fetch failed; scanning")
                    groups.clear()
                    unprovable.clear()
                    _scan_all()
        else:
            _scan_all()
    except Exception as exc:
        raise MinedSetUnavailable(
            f"could not read which files are already mined ({len(groups)} sources "
            f"loaded); stopping rather than filing the rest again ({exc!r})"
        ) from exc

    mined: dict[str, Optional[float]] = {}
    for src, by_group in groups.items():
        if src in unprovable:
            continue
        for (mtime_key, chunk_total), count in by_group.items():
            # Legacy / registry: no completion marker — trust membership.
            if chunk_total is None or count >= chunk_total:
                mined[src] = mtime_key
                break
    return mined


def prefetch_content_hashes(
    collection, extract_mode: Optional[str] = None
) -> dict[tuple[str, str], str]:
    """Pre-fetch (wing, content_hash) -> source_file for drawers already
    filed at the current NORMALIZE_VERSION, in one bulk pass.

    Repeated exports from Claude/ChatGPT land under a new filename each run
    (timestamped bundle, regenerated slug, etc.) even when the conversation
    itself hasn't changed. `prefetch_mined_set` only recognizes a file as
    already-mined by its exact path, so the same conversation re-exported
    under a new path always looked "new" and got re-mined as a duplicate
    drawer. This does the same bulk scan but keyed on the SHA-256 of the
    normalized transcript text, so the convo miner can recognize "this exact
    conversation is already filed under a different path" and skip it.

    Keyed by (wing, content_hash) rather than content_hash alone — mining
    the same transcript into a second wing is a deliberate re-file, not a
    duplicate, and should produce real drawers in that wing rather than
    just the registry sentinel.

    A drawer's ``content_hash`` metadata may hold several comma-joined
    SHA-256 hashes: a privacy-export bundle normalizes to one conversation
    per drawer set, but the hash is computed per conversation so that a
    re-export with one new conversation added doesn't change the hash of
    the ones that didn't. Only the first source_file seen for a given
    (wing, hash) pair is kept — good enough to detect and skip a repeat,
    the point is not to track every alias.
    """
    hashes: dict[tuple[str, str], str] = {}
    try:
        total = collection.count()
        offset = 0
        while offset < total:
            batch = collection.get(limit=1000, offset=offset, include=["metadatas"])
            for meta in batch["metadatas"]:
                meta = meta or {}
                # Fork delta: read ``conversation_content_hash``, not
                # ``content_hash``. Both this conversation-level dedup (theirs,
                # 283dae4/54397a5) and our chunk-level dedup (6826f01) shipped
                # independently and both claimed ``content_hash``, but they hold
                # different values — a whole-transcript digest here versus a
                # per-chunk digest there. Our key stayed put because ~201k live
                # drawers already carry it; this one moved. Sharing the field
                # would pour every chunk hash in the palace into this
                # conversation map (200k+ entries scanned on every mine) and mix
                # two hash namespaces in one field.
                content_hash_field = meta.get("conversation_content_hash")
                src = meta.get("source_file")
                wing = meta.get("wing")
                if not content_hash_field or not src or not wing:
                    continue
                if not _metadata_matches_extract_mode(meta, extract_mode):
                    continue
                version = meta.get("normalize_version", 1)
                if version < NORMALIZE_VERSION:
                    continue
                for content_hash in content_hash_field.split(","):
                    key = (wing, content_hash)
                    if content_hash and key not in hashes:
                        hashes[key] = src
            if not batch["ids"]:
                break
            offset += len(batch["ids"])
    except Exception as exc:
        raise MinedSetUnavailable(
            f"could not read which conversations are already filed ({len(hashes)} "
            f"hashes loaded); stopping rather than filing them again ({exc!r})"
        ) from exc
    return hashes


# =============================================================================
# FILING ONE SOURCE FILE
# =============================================================================


# Drawers per upsert: most of the embedding batch speedup without one huge
# Chroma/SQLite request for a large file.
DRAWER_UPSERT_BATCH_SIZE = 1000

# Metadata key naming the model that made a drawer's stored vector.
EMBEDDER_STAMP_KEY = "embedder_model"

# Errors that end the whole mine. Anything else fails the one file.
MINE_ABORTS = (BackendError, CollisionError, MineAlreadyRunning, MinedSetUnavailable)


class StaleDrawerPurgeFailed(RuntimeError):
    """A file's new drawers are written but its stale ones could not be removed.

    The new drawers still carry their unfinished marker, so the file reads as
    not mined and the next mine finishes the job.
    """


class PriorTextArchiveFailed(StaleDrawerPurgeFailed):
    """Conversation or diary text could not be journaled, so it was not replaced.

    ``write_file_drawers`` records the text a preserving re-file is about to
    overwrite or remove before it writes; when that append fails, nothing it
    would have destroyed is touched. Callers count it like a failed purge: the
    file stays unfinished and the next mine retries (upstream 1c65c691).
    """


def _source_file_delete_ids(collection, source_file: str, extract_mode: Optional[str]) -> list:
    """Collect drawer IDs for one source file in one extraction mode's scope.

    ``extract_mode=None`` is every drawer for the path. Legacy conversation
    drawers did not carry extract_mode; treat those as exchange-mode rows so
    schema rebuilds can still clean them up without deleting newer
    general-mode drawers for the same transcript.
    """
    ids: list = []
    offset = 0
    while True:
        batch = collection.get(
            where={"source_file": source_file},
            limit=1000,
            offset=offset,
            include=["metadatas"],
        )
        batch_ids = batch.get("ids") or []
        metadatas = batch.get("metadatas") or []
        for drawer_id, meta in zip(batch_ids, metadatas):
            if _metadata_matches_extract_mode(meta or {}, extract_mode):
                ids.append(drawer_id)
        if not batch_ids:
            break
        offset += len(batch_ids)
    return ids


class FiledDrawers(int):
    """How many drawers :func:`write_file_drawers` wrote.

    ``unchanged`` is true for a pruning re-file that stored every drawer
    under its old id with its old text and removed nothing, so the file's
    closets still describe it.
    """

    unchanged = False


def _reusable_vector(vector, dimension: int) -> bool:
    return vector is not None and dimension > 0 and len(vector) == dimension


def _stored_vectors(collection, ids: list) -> dict:
    if not ids:
        return {}
    try:
        got = collection.get(ids=ids, include=["embeddings"])
    except Exception:
        logger.warning(
            "Could not read stored vectors; re-embedding %d drawers", len(ids), exc_info=True
        )
        return {}
    vectors = got.get("embeddings")
    if vectors is None:
        return {}
    return dict(zip(got.get("ids") or [], vectors))


def _split_unchanged(
    collection, batch: list, identity, total: Optional[int], prior: Optional[dict] = None
) -> tuple:
    """Split ``batch`` into rows to embed and rows whose stored vector still fits.

    Upstream #2813 with a stricter test. A drawer keeps its vector only when
    it is stored under the same id with the same text, its row names the
    model in use, and the vector has that model's dimension. The name is the
    part upstream does not check: ``set-embedder --force`` leaves the old
    vectors in place, and minilm and bge-small are both 384-d, so a dimension
    check alone would keep the old model's vector for good. A row with no
    name is embedded again and gets one: the rows that predate the stamp, and
    MCP drawers, whose vector is of a breadcrumb plus the text
    (``embedding_input.py``) and not of the text alone.

    Chroma keeps the metadata keys an upsert omits, so there a key the
    re-filed drawer no longer has is sent as ``None``, which removes it;
    without that a drawer re-mined over its old id would keep, say, entities
    its new text dropped. Backends that replace the metadata need nothing.

    Vectors are read only for drawers that pass the text and name checks, so
    a first mine never reads one, and reuse is only a saving: a failed read
    embeds those drawers instead of failing the mine.

    Returns ``(to_embed, reuse, reuse_vectors, changed)``. ``changed`` lists
    the ids that are not settled on this text, which is not the same as
    ``to_embed``: a row embedded only for want of a stamp did not change. The
    text differs, or the row carries another ``chunk_total`` than this pass's
    ``total``: a killed re-file already stored the new text, so its retry
    finds the text equal while the closets still describe the old file.

    ``prior``, when given, receives ``{drawer_id: (document, metadata)}`` for
    every drawer of the batch already stored, as read before any write.
    """
    embedder = identity.model_name if identity else ""
    existing = collection.get(
        ids=[drawer_id for drawer_id, _, _ in batch],
        include=["documents", "metadatas"],
    )
    ids = existing.get("ids") or []
    documents = existing.get("documents") or [None] * len(ids)
    metadatas = existing.get("metadatas") or [None] * len(ids)
    stored = {
        drawer_id: (doc, meta or {}) for drawer_id, doc, meta in zip(ids, documents, metadatas)
    }
    if prior is not None:
        prior.update(stored)
    merges = getattr(collection, "upsert_merges_metadata", False) is True
    rows, candidates, changed = [], [], []
    for drawer_id, doc, meta in batch:
        old_doc, old_meta = stored.get(drawer_id, (None, {}))
        if merges:
            meta = {**dict.fromkeys(set(old_meta) - set(meta)), **meta}
        old_total = old_meta.get("chunk_total")
        if old_doc != doc or (total is not None and old_total not in (None, total)):
            changed.append(drawer_id)
        fits = old_doc == doc and bool(embedder) and old_meta.get(EMBEDDER_STAMP_KEY) == embedder
        rows.append((drawer_id, doc, meta, fits))
        if fits:
            candidates.append(drawer_id)
    vectors = _stored_vectors(collection, candidates)
    dimension = 0
    if vectors:
        from .embedding import probe_dimension

        dimension = identity.dimension or probe_dimension()
    to_embed, reuse, reuse_vectors = [], [], []
    for drawer_id, doc, meta, fits in rows:
        vector = vectors.get(drawer_id)
        if fits and _reusable_vector(vector, dimension):
            reuse.append((drawer_id, doc, meta))
            reuse_vectors.append(vector)
        else:
            to_embed.append((drawer_id, doc, meta))
    return to_embed, reuse, reuse_vectors, changed


def _upsert(collection, rows: list, embeddings=None) -> None:
    if not rows:
        return
    kwargs = {} if embeddings is None else {"embeddings": embeddings}
    collection.upsert(
        ids=[drawer_id for drawer_id, _, _ in rows],
        documents=[doc for _, doc, _ in rows],
        metadatas=[meta for _, _, meta in rows],
        **kwargs,
    )


def _journal_rows(rows: list) -> list:
    """The ``(drawer_id, document, metadata)`` rows that hold text worth journaling."""
    from .retention import is_bookkeeping

    return [
        (drawer_id, doc, meta)
        for drawer_id, doc, meta in rows
        if isinstance(doc, str) and not is_bookkeeping(meta, drawer_id)
    ]


def _archive_prior_text(palace_path, source_file: str, rows: list, reason: str) -> None:
    """Journal the text a preserving re-file is about to overwrite or remove.

    Raises :class:`PriorTextArchiveFailed` when the journal cannot take it, so
    the caller writes nothing that would destroy that text.
    """
    rows = _journal_rows(rows)
    if not rows:
        return
    from . import revisions

    try:
        revisions.append_drawer_revisions(
            os.path.expanduser(palace_path) if palace_path else palace_path,
            [
                (drawer_id, doc, {**meta, "revision_reason": reason})
                for drawer_id, doc, meta in rows
            ],
        )
    except OSError as exc:
        raise PriorTextArchiveFailed(
            f"could not journal the prior text of {len(rows)} drawers of {source_file!r} "
            f"({exc!r}); nothing was replaced and the next mine retries"
        ) from exc


def _owned_rows(collection, ids: list, owner: str) -> tuple:
    """Split ``ids`` into the rows ``owner`` may remove and a count of the rest.

    Returns ``(owned, kept)``: ``owned`` is ``(drawer_id, document, metadata)``
    for each row :func:`mempalace.retention.owns` gives ``owner``; ``kept``
    counts the rows another producer filed under the same path. Only a
    preserving owner journals, so only it reads the documents; for the
    others ``document`` is ``None`` and the read stays metadata-only.
    """
    from .retention import PRESERVING_OWNERS, owns

    include = ["documents", "metadatas"] if owner in PRESERVING_OWNERS else ["metadatas"]
    owned, kept = [], 0
    for start in range(0, len(ids), DRAWER_UPSERT_BATCH_SIZE):
        got = collection.get(
            ids=ids[start : start + DRAWER_UPSERT_BATCH_SIZE],
            include=include,
        )
        got_ids = got.get("ids") or []
        documents = got.get("documents") or [None] * len(got_ids)
        metadatas = got.get("metadatas") or [None] * len(got_ids)
        for drawer_id, doc, meta in zip(got_ids, documents, metadatas):
            if owns(owner, meta or {}):
                owned.append((drawer_id, doc, meta or {}))
            else:
                kept += 1
    return owned, kept


def write_file_drawers(
    collection,
    source_file: str,
    drawers: list,
    *,
    extract_mode: Optional[str] = None,
    prune: bool = True,
    owner: Optional[str] = None,
    palace_path: Optional[str] = None,
) -> int:
    """File one source file's drawers: write the new ones, then drop the stale.

    The one path every miner re-files through (upstream #2798). ``drawers`` is
    a list of ``(drawer_id, document, metadata)``. The caller holds
    ``mine_lock(source_file)`` and has already decided the file needs filing.

    With ``prune``, every new drawer is written with ``chunk_total`` one
    higher than the count, so ``file_already_mined`` reads the set as
    unfinished. The file's other drawers in the ``extract_mode`` scope (see
    :func:`_source_file_delete_ids`) are then deleted, and only after that is
    ``chunk_total`` set to the real count, as a metadata-only update. A crash
    anywhere leaves the old drawers or the new ones readable and the file
    marked unfinished, so the next mine redoes it. After a crash before the
    delete, search can return both the old drawers and the new ones until
    that next mine.

    Without ``prune`` the drawers are written as given and nothing is removed.

    ``owner`` names the miner filing (``project``, ``format``, ``convo`` or
    ``diary``; see :mod:`mempalace.retention`, upstream 1c65c691). A path is
    not an ownership scope: the prune removes only the rows that miner filed,
    and keeps a conversation, diary, manual or other producer's drawer stored
    under the same ``source_file``. A ``convo`` or ``diary`` re-file preserves
    memory: before it overwrites a drawer's text or removes a drawer, the
    prior text and metadata are journaled to the palace's
    ``drawer_revisions.jsonl`` (``palace_path``) in one fsynced append per
    batch, and if that append fails nothing is overwritten or removed. An
    unchanged re-file journals nothing and pays nothing. Without ``owner``
    the prune takes every row in the scope and nothing is journaled.

    Returns a :class:`FiledDrawers` count of the drawers written. Raises
    :class:`StaleDrawerPurgeFailed` when the stale drawers could not be
    removed and :class:`PriorTextArchiveFailed` when prior text could not be
    journaled; an error in :data:`MINE_ABORTS` (a dead backend) propagates
    as is.
    """
    from .retention import OWNERS, PRESERVING_OWNERS

    if owner is not None and owner not in OWNERS:
        raise ValueError(f"unknown drawer owner {owner!r}")
    preserving = owner in PRESERVING_OWNERS
    total = len(drawers)
    identity = _current_embedder_identity(collection)
    stamp = {EMBEDDER_STAMP_KEY: identity.model_name} if identity else {}
    marker = {"chunk_total": total + 1} if prune else {}
    drawers = [(i, doc, {**meta, **stamp, **marker}) for i, doc, meta in drawers]
    assert_no_duplicate_ids([(drawer_id, meta) for drawer_id, _, meta in drawers])
    written = []
    changed = []
    for start in range(0, len(drawers), DRAWER_UPSERT_BATCH_SIZE):
        batch = drawers[start : start + DRAWER_UPSERT_BATCH_SIZE]
        assert_no_collisions([(drawer_id, meta) for drawer_id, _, meta in batch], collection)
        prior: dict = {}
        to_embed, reuse, reuse_vectors, batch_changed = _split_unchanged(
            collection, batch, identity, total if prune else None, prior
        )
        if preserving:
            _archive_prior_text(
                palace_path,
                source_file,
                [
                    (drawer_id, *prior[drawer_id])
                    for drawer_id, doc, _ in batch
                    if drawer_id in prior and prior[drawer_id][0] != doc
                ],
                "remine_overwrite",
            )
        _upsert(collection, reuse, embeddings=reuse_vectors)
        _upsert(collection, to_embed)
        written += reuse + to_embed
        changed += batch_changed
    if not prune:
        return FiledDrawers(len(written))

    fresh = {drawer_id for drawer_id, _, _ in drawers}
    kept = 0
    try:
        stale = [
            drawer_id
            for drawer_id in _source_file_delete_ids(collection, source_file, extract_mode)
            if drawer_id not in fresh
        ]
        if stale and owner is not None:
            owned, kept = _owned_rows(collection, stale, owner)
            stale = [drawer_id for drawer_id, _, _ in owned]
            if preserving:
                _archive_prior_text(palace_path, source_file, owned, "remine_prune")
        if stale:
            collection.delete(ids=stale)
    except MINE_ABORTS:
        raise
    except PriorTextArchiveFailed:
        raise
    except Exception as exc:
        raise StaleDrawerPurgeFailed(
            f"stale-drawer purge failed for {source_file!r} ({exc!r}); the new drawers "
            "stay marked unfinished and the next mine retries"
        ) from exc
    if kept:
        logger.info(
            "kept %d drawers another producer filed under %r while re-filing it as %s",
            kept,
            source_file,
            owner,
        )
    for start in range(0, len(written), DRAWER_UPSERT_BATCH_SIZE):
        batch = written[start : start + DRAWER_UPSERT_BATCH_SIZE]
        collection.update(
            ids=[drawer_id for drawer_id, _, _ in batch],
            metadatas=[{**meta, "chunk_total": total} for _, _, meta in batch],
        )
    filed = FiledDrawers(len(written))
    filed.unchanged = bool(written) and not changed and not stale
    return filed
