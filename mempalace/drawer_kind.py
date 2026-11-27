"""Drawer kind: curated memory or transcript, decided by provenance.

The palace stores two different things in one collection. Curated drawers are
written on purpose (decisions, roadmaps, follow-ups, gotchas, diary
checkpoints). Transcripts are whole conversations, mined automatically so
nothing is lost. Search answers them as two lists (``searcher``, fork delta
"two-list search"), and needs to tell them apart cheaply.

A drawer is a transcript when its ``ingest_mode`` is one of
:data:`TRANSCRIPT_INGEST_MODES`; every other drawer, including one with no
``ingest_mode`` at all, is curated. Wing does not decide it: since the
2026-10-19 wings split transcripts live in every project wing.

This module is the one place the rule lives. The searcher builds its kind
filters from it, and the sqlite_exact backend builds its ``drawer_kind``
generated column from :data:`KIND_COLUMN_SQL`, so the two cannot drift.
"""

from __future__ import annotations

# Producers whose drawers are transcripts: the convo miner and the sweeper.
TRANSCRIPT_INGEST_MODES = ("convos", "sweep")

CURATED = "curated"
TRANSCRIPT = "transcript"
KINDS = (CURATED, TRANSCRIPT)

# sqlite_exact's generated column. 1 = transcript, 0 = curated; never NULL, so
# a missing ingest_mode is curated, exactly as ``$nin`` treats a missing key.
KIND_COLUMN = "drawer_kind"
KIND_COLUMN_SQL = (
    "CASE WHEN json_extract(metadata_json, '$.\"ingest_mode\"') IN ("
    + ", ".join(f"'{mode}'" for mode in TRANSCRIPT_INGEST_MODES)
    + ") THEN 1 ELSE 0 END"
)


def kind_of(ingest_mode) -> str:
    """The kind of a drawer with this ``ingest_mode`` value."""
    return TRANSCRIPT if ingest_mode in TRANSCRIPT_INGEST_MODES else CURATED


def kind_where(kind: str) -> dict:
    """A portable metadata filter selecting one kind.

    Plain chroma-style ``$in`` / ``$nin``, so every backend answers it with
    the same meaning: a missing key is "not in" any list. Checked for
    sqlite_exact, Chroma (live), pgvector (``NOT (metadata @> ...)``) and
    Qdrant (``must_not``); NOT checked for Milvus, whose ``field not in [...]``
    may exclude rows without the field, which would empty the curated list
    there (no fleet palace runs Milvus). sqlite_exact recognises exactly this
    shape and reads its indexed ``drawer_kind`` column instead of parsing
    JSON.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    op = "$in" if kind == TRANSCRIPT else "$nin"
    return {"ingest_mode": {op: list(TRANSCRIPT_INGEST_MODES)}}


def kind_from_where_op(key: str, op: str, operand):
    """The kind a single ``key: {op: operand}`` clause selects, or None.

    Only the exact clause :func:`kind_where` builds is recognised (any order
    of the same modes); anything else is an ordinary filter.
    """
    if key != "ingest_mode" or op not in ("$in", "$nin"):
        return None
    if not isinstance(operand, (list, tuple)) or not all(isinstance(v, str) for v in operand):
        return None
    if len(operand) != len(TRANSCRIPT_INGEST_MODES) or set(operand) != set(TRANSCRIPT_INGEST_MODES):
        return None
    return TRANSCRIPT if op == "$in" else CURATED
