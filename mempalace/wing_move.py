"""Move a set of drawers from one palace to another, keeping ids, text and vectors.

Built for retiring the Mini's ``forgepoint`` wing into fcore's palace
(2026-12-02), and general enough for any "this wing now lives on that box"
move. Four steps, each a ``mempalace wing-move`` subcommand:

* **export** (source palace, read-only): every selected row with its text,
  metadata and stored vector exactly as stored, plus a manifest of counts and
  digests. ``sha256(document)`` of every row is checked against an expected
  list when one is given. Knowledge-graph triples that name a selected drawer
  ride along.
* **import** (target palace): writes only rows whose id is absent. An id that
  exists with the same text is counted as present (a second run is a no-op);
  an id that exists with different text is refused and listed, never
  overwritten. A row whose logical parent (``parent_drawer_id`` /
  ``parent_entry_id``) already holds rows the export does not carry is refused
  too, because a stitched ``get-drawer`` concatenates every chunk of a parent:
  one stale chunk would corrupt the target's live drawer. Writes go in short
  batches, each under the palace lock with the short-writer wait, so hooks and
  the daemon get the lock between batches. With access levels on, each row is
  stamped at the level its rule names (never more open than its source folder).
* **verify** (target palace, read-only): for every exported row, same id and
  same sha / missing / different, per set. The gate passes only when every
  row of every ``import`` set is the same.
* **rewing** (source palace): rows that must not move (they hold another
  project's material) leave the wing for an existing one, keeping id, text,
  vector and every other metadata field. Dry-run by default; whole drawers and
  whole transcript sessions only.
* **retire** (source palace): removes the wing, dry-run by default. It refuses
  unless a backup export of the whole wing matches the wing as it is now, id
  for id and sha for sha, so a row filed after the backup stops it; each
  batch re-checks the sha under the lock. Closets (the index layer) are not
  carried, so a wing that has closets is refused.

Every subcommand opens the palace without the level filter, so on a levels
palace the CLI requires an owners-level session.

Nothing here summarises, trims or re-chunks: rows move whole and verbatim.
Vectors are shipped as the stored float32 bytes; the import refuses a target
whose embedder model or dimension differs unless ``--reembed`` is given.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

FORMAT = "mempalace-wing-move/1"
ROWS_FILE = "rows.jsonl"
KG_FILE = "kg.jsonl"
PRESENCE_FILE = "presence.jsonl"
# What a presence row must find on the target (ids + sha only, no text shipped):
#   same          the id with the same text
#   fcore-newer   the id, any text (the target holds a newer version)
#   text-anywhere the id with the same text, or the same text under any id
PRESENCE_EXPECT = ("same", "fcore-newer", "text-anywhere")
MANIFEST_FILE = "manifest.json"
STITCHED_DIR = "stitched"

DISPOSITIONS = ("import", "review", "hand-merge", "backup")
# Sets an import writes by default and the verify gate requires. A backup set
# is gated too, so verifying a rollback means every backed-up row is back.
GATED_DISPOSITIONS = frozenset({"import", "backup"})

PARENT_KEYS = ("parent_drawer_id", "parent_entry_id")
TRANSCRIPT_MODES = frozenset({"convos", "sweep"})

_READ_BATCH = 500
DEFAULT_WRITE_BATCH = 200
DEFAULT_PAUSE_S = 0.25
_LOCK_RETRIES = 6


class WingMoveError(RuntimeError):
    """A refusal that stops the step before anything is written."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def text_sha256(document: str) -> str:
    return hashlib.sha256((document or "").encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def logical_parent(meta: Optional[dict]) -> Optional[str]:
    for key in PARENT_KEYS:
        value = (meta or {}).get(key)
        if value:
            return str(value)
    return None


def _encode_embedding(vector) -> Optional[str]:
    if vector is None:
        return None
    import numpy as np

    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return None
    return base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii")


def decode_embedding(text: Optional[str]) -> Optional[list[float]]:
    if not text:
        return None
    import numpy as np

    return np.frombuffer(base64.b64decode(text), dtype="<f4").astype(float).tolist()


def _chunked(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def read_selection(path: str) -> list[tuple[str, str, str]]:
    """``(id, set, disposition)`` per line of a TSV selection file.

    Columns: ``id`` [``set`` [``disposition``]]; ``#`` lines and a header line
    starting ``id`` are skipped. Set defaults to ``default``, disposition to
    ``import``. An id listed twice is an error: a row belongs to one set.
    """
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    first = True
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t")
            if first and cols[0].strip() == "id":
                first = False
                continue
            first = False
            doc_id = cols[0].strip()
            set_name = (cols[1].strip() if len(cols) > 1 else "") or "default"
            disposition = (cols[2].strip() if len(cols) > 2 else "") or "import"
            if disposition not in DISPOSITIONS:
                raise WingMoveError(f"{path}:{lineno}: unknown disposition {disposition!r}")
            if doc_id in seen:
                raise WingMoveError(f"{path}:{lineno}: id {doc_id} listed twice")
            seen.add(doc_id)
            out.append((doc_id, set_name, disposition))
    return out


def read_expected_sha(path: str) -> dict[str, str]:
    """``id -> sha256`` from a TSV whose header names ``id`` and ``sha256`` columns."""
    out: dict[str, str] = {}
    header: Optional[list[str]] = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip("\r\n").split("\t")
            if header is None:
                header = cols
                if "id" not in header or "sha256" not in header:
                    raise WingMoveError(f"{path}: header needs id and sha256 columns")
                continue
            row = dict(zip(header, cols))
            if "id" not in row or "sha256" not in row:
                raise WingMoveError(f"{path}: short row {cols[:2]}")
            out[row["id"]] = row["sha256"]
    return out


def _open_inner(palace_path: str, *, read_only: bool, collection_name: Optional[str] = None):
    """The backend collection with no level filter: a move must see every row."""
    from . import levels
    from .palace import get_collection

    col = get_collection(
        palace_path,
        collection_name=collection_name,
        create=False,
        read_only=read_only,
    )
    if col is None:
        raise WingMoveError(f"no palace collection at {palace_path}")
    return col, levels.unwrap_collection(col)


def _get_rows(col, ids: list[str], include: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for chunk in _chunked(ids, _READ_BATCH):
        got = col.get(ids=chunk, include=include)
        got_ids = got.get("ids") or []
        fields = {name: got.get(name) for name in include}
        for idx, doc_id in enumerate(got_ids):
            row = {}
            for name in include:
                values = fields[name]
                row[name] = values[idx] if values is not None and idx < len(values) else None
            out[doc_id] = row
    return out


def _wing_rows(col, wing: str, include: list[str]) -> dict[str, dict]:
    """Every row of ``wing`` (paged)."""
    out: dict[str, dict] = {}
    offset = 0
    page = 2000
    while True:
        got = col.get(where={"wing": wing}, include=include, limit=page, offset=offset)
        ids = got.get("ids") or []
        for idx, doc_id in enumerate(ids):
            row = {}
            for name in include:
                values = got.get(name)
                row[name] = values[idx] if values is not None and idx < len(values) else None
            out[doc_id] = row
        if len(ids) < page:
            return out
        offset += len(ids)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _kg_entity_id(name: str) -> str:
    """``KnowledgeGraph._entity_id``: how a name is stored as an entity id."""
    return name.lower().replace(" ", "_").replace("'", "")


def _kg_names(ids: Iterable[str]) -> set[str]:
    """Every form a drawer id takes as a triple subject or object."""
    names: set[str] = set()
    for doc_id in ids:
        for name in (doc_id, f"action:{doc_id}"):
            names.add(name)
            names.add(_kg_entity_id(name))
    return names


def _kg_rows(kg_path: str, ids: set[str]) -> tuple[list[dict], list[dict]]:
    """Triples naming a selected drawer (as ``action:<id>``, bare, or source) + their entities."""
    if not os.path.exists(kg_path):
        return [], []
    conn = sqlite3.connect(f"file:{kg_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(triples)")}
        triples: dict[str, dict] = {}
        for chunk in _chunked(sorted(_kg_names(ids)), 400):
            marks = ",".join("?" for _ in chunk)
            sql = f"SELECT * FROM triples WHERE subject IN ({marks}) OR object IN ({marks})"
            for row in conn.execute(sql, list(chunk) + list(chunk)):
                triples[row["id"]] = dict(row)
        if "source_drawer_id" in cols:
            for chunk in _chunked(sorted(ids), 400):
                marks = ",".join("?" for _ in chunk)
                sql = f"SELECT * FROM triples WHERE source_drawer_id IN ({marks})"
                for row in conn.execute(sql, chunk):
                    triples[row["id"]] = dict(row)
        entity_ids = set()
        for t in triples.values():
            entity_ids.add(t["subject"])
            entity_ids.add(t["object"])
        entities: dict[str, dict] = {}
        for chunk in _chunked(sorted(entity_ids), 400):
            marks = ",".join("?" for _ in chunk)
            for row in conn.execute(f"SELECT * FROM entities WHERE id IN ({marks})", chunk):
                entities[row["id"]] = dict(row)
        return [triples[k] for k in sorted(triples)], [entities[k] for k in sorted(entities)]
    finally:
        conn.close()


def _chunk_index(meta: dict) -> int:
    try:
        return int(meta.get("chunk_index") or 0)
    except (TypeError, ValueError):
        return 0


def _check_whole_parents(inner, selection: list[tuple[str, str, str]], rows: dict) -> None:
    """Refuse a selection that splits a chunked drawer.

    A stitched read joins every chunk of a parent, so moving some chunks (or
    putting them in sets that import differently) leaves a cut-off drawer.
    """
    bad_names = sorted({s for _, s, _ in selection if s.startswith("presence:")})
    if bad_names:
        raise WingMoveError(
            f"set names may not start with 'presence:' (verify uses it): {bad_names}"
        )
    set_of = {doc_id: set_name for doc_id, set_name, _ in selection}
    parents = sorted({p for p in (logical_parent(r["metadatas"]) for r in rows.values()) if p})
    split: list[str] = []
    for parent in parents:
        got = inner.get(where={"$or": [{key: parent} for key in PARENT_KEYS]}, include=[])
        group = set(got.get("ids") or [])
        sets = {set_of.get(i) for i in group}
        if None in sets or len(sets) > 1:
            unselected = sum(1 for i in group if i not in set_of)
            split.append(
                f"{parent} ({len(group)} chunks, {unselected} not selected, sets {sorted(s for s in sets if s)})"
            )
    if split:
        raise WingMoveError(
            f"{len(split)} chunked drawer(s) would be split; select every chunk, in one set: {split[:3]}"
        )


def _presence_records(inner, presence, ids: set[str], wing, expected_sha) -> list[dict]:
    """Validate the presence list and compute each row's sha256 (nothing written)."""
    seen: set[str] = set()
    dupes = [i for i, _ in presence if i in seen or seen.add(i)]
    if dupes:
        raise WingMoveError(f"{len(dupes)} presence id(s) listed twice (first: {dupes[:5]})")
    overlap = {i for i, _ in presence} & ids
    if overlap:
        raise WingMoveError(
            f"{len(overlap)} id(s) both move and are presence-checked: {sorted(overlap)[:5]}"
        )
    bad = [e for _, e in presence if e not in PRESENCE_EXPECT]
    if bad:
        raise WingMoveError(f"unknown presence expectation(s): {sorted(set(bad))}")
    p_rows = _get_rows(inner, [i for i, _ in presence], ["documents", "metadatas"])
    p_missing = [i for i, _ in presence if i not in p_rows]
    if p_missing:
        raise WingMoveError(
            f"{len(p_missing)} presence id(s) not in the palace (first: {p_missing[:5]})"
        )
    p_wrong = [
        i
        for i, _ in presence
        if wing is not None and (p_rows[i]["metadatas"] or {}).get("wing") != wing
    ]
    if p_wrong:
        raise WingMoveError(
            f"{len(p_wrong)} presence id(s) not in wing {wing} (first: {p_wrong[:5]})"
        )
    records = []
    for doc_id, expect in presence:
        sha = text_sha256(p_rows[doc_id]["documents"] or "")
        if expected_sha is not None and expected_sha.get(doc_id) not in (None, sha):
            raise WingMoveError(f"presence row {doc_id} differs from the expected sha")
        records.append({"id": doc_id, "sha256": sha, "expect": expect})
    return records


def _write_presence_file(out: Path, records: list[dict]) -> Counter:
    """Write ``presence.jsonl``: id, text sha256 and expectation, no text."""
    counts: Counter = Counter()
    with open(out / (PRESENCE_FILE + ".tmp"), "w", encoding="utf-8") as f:
        for record in records:
            counts[record["expect"]] += 1
            f.write(json.dumps(record, sort_keys=True) + "\n")
    (out / (PRESENCE_FILE + ".tmp")).rename(out / PRESENCE_FILE)
    return counts


def export_rows(
    palace_path: str,
    selection: list[tuple[str, str, str]],
    out_dir: str,
    *,
    wing: Optional[str] = None,
    expected_sha: Optional[dict[str, str]] = None,
    kg_path: Optional[str] = None,
    stitch_sets: Iterable[str] = (),
    presence: Optional[list[tuple[str, str]]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Write the selected rows verbatim to ``out_dir``. Read-only on ``palace_path``.

    ``presence`` is ``(id, expect)`` for rows that do NOT move because the target
    should already hold them: only their id and text sha256 are written, so verify
    can prove they are there before the source copy is retired.
    """
    from .replica import REPLICA_FILENAME

    out = Path(out_dir)
    if (out / MANIFEST_FILE).exists() or (out / ROWS_FILE).exists():
        raise WingMoveError(f"{out} already holds an export; use a new directory")
    if not selection:
        raise WingMoveError("the selection is empty")
    out.mkdir(parents=True, exist_ok=True)

    _, inner = _open_inner(palace_path, read_only=True)
    identity = inner.get_stored_embedder_identity()
    ids = [doc_id for doc_id, _, _ in selection]
    rows = _get_rows(inner, ids, ["documents", "metadatas", "embeddings"])
    missing = [doc_id for doc_id in ids if doc_id not in rows]
    if missing:
        raise WingMoveError(
            f"{len(missing)} selected id(s) are not in the palace (first: {missing[:5]})"
        )
    _check_whole_parents(inner, selection, rows)
    # Presence is validated before anything is written, so a bad list leaves no files.
    presence_records = (
        _presence_records(inner, presence, set(ids), wing, expected_sha) if presence else []
    )

    sets: dict[str, dict] = {}
    by_set: Counter = Counter()
    by_room: Counter = Counter()
    by_mode: Counter = Counter()
    by_set_room_mode: Counter = Counter()
    wrong_wing: list[str] = []
    sha_checked = 0
    sha_mismatch: list[str] = []
    no_expected: list[str] = []
    no_vector: list[str] = []
    stitch = set(stitch_sets)
    stitch_groups: dict[str, list[tuple[int, str, str]]] = defaultdict(list)

    tmp_rows = out / (ROWS_FILE + ".tmp")
    with open(tmp_rows, "w", encoding="utf-8") as f:
        for doc_id, set_name, disposition in selection:
            got = rows[doc_id]
            document = got["documents"] or ""
            meta = dict(got["metadatas"] or {})
            if wing is not None and meta.get("wing") != wing:
                wrong_wing.append(doc_id)
            sha = text_sha256(document)
            if expected_sha is not None:
                want = expected_sha.get(doc_id)
                if want is None:
                    no_expected.append(doc_id)
                else:
                    sha_checked += 1
                    if want != sha:
                        sha_mismatch.append(doc_id)
            emb = _encode_embedding(got["embeddings"])
            if emb is None:
                no_vector.append(doc_id)
            room = str(meta.get("room") or "")
            mode = str(meta.get("ingest_mode") or "none")
            prior = sets.setdefault(set_name, {"disposition": disposition, "rows": 0})
            if prior["disposition"] != disposition:
                raise WingMoveError(f"set {set_name} has two dispositions")
            prior["rows"] += 1
            by_set[set_name] += 1
            by_room[room] += 1
            by_mode[mode] += 1
            by_set_room_mode[(set_name, room, mode)] += 1
            if set_name in stitch:
                parent = logical_parent(meta) or doc_id
                stitch_groups[parent].append((_chunk_index(meta), doc_id, document))
            record = {
                "id": doc_id,
                "set": set_name,
                "sha256": sha,
                "document": document,
                "metadata": meta,
                "embedding": emb,
            }
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    if wrong_wing:
        tmp_rows.unlink()
        raise WingMoveError(
            f"{len(wrong_wing)} selected row(s) are not in wing {wing} (first: {wrong_wing[:5]})"
        )
    if no_vector:
        tmp_rows.unlink()
        raise WingMoveError(
            f"{len(no_vector)} row(s) have no stored vector (first: {no_vector[:5]})"
        )
    if sha_mismatch or no_expected:
        tmp_rows.unlink()
        raise WingMoveError(
            f"expected-sha check failed: {len(sha_mismatch)} row(s) differ "
            f"(first: {sha_mismatch[:5]}), {len(no_expected)} not in the list "
            f"(first: {no_expected[:5]})"
        )
    tmp_rows.rename(out / ROWS_FILE)

    kg_triples: list[dict] = []
    kg_entities: list[dict] = []
    if kg_path:
        kg_triples, kg_entities = _kg_rows(kg_path, set(ids))
        with open(out / (KG_FILE + ".tmp"), "w", encoding="utf-8") as f:
            for entity in kg_entities:
                f.write(json.dumps({"table": "entities", "row": entity}, sort_keys=True) + "\n")
            for triple in kg_triples:
                f.write(json.dumps({"table": "triples", "row": triple}, sort_keys=True) + "\n")
        (out / (KG_FILE + ".tmp")).rename(out / KG_FILE)

    presence_counts = _write_presence_file(out, presence_records) if presence else Counter()

    stitched: dict[str, dict] = {}
    if stitch_groups:
        sdir = out / STITCHED_DIR
        sdir.mkdir(exist_ok=True)
        for parent, chunks in sorted(stitch_groups.items()):
            chunks.sort(key=lambda c: (c[0], c[1]))
            text = "".join(c[2] for c in chunks)
            name = f"{parent}.txt"
            (sdir / name).write_text(text, encoding="utf-8")
            stitched[parent] = {
                "file": f"{STITCHED_DIR}/{name}",
                "chunks": len(chunks),
                "sha256": text_sha256(text),
            }

    replica_id = None
    replica_file = Path(palace_path) / REPLICA_FILENAME
    if replica_file.exists():
        try:
            replica_id = json.loads(replica_file.read_text(encoding="utf-8")).get("replica_id")
        except ValueError:
            replica_id = None

    manifest = {
        "format": FORMAT,
        "exported_at": _now(),
        "source": {"palace": palace_path, "replica_id": replica_id, "wing": wing},
        "embedder": {
            "model_name": identity.model_name if identity else None,
            "dimension": identity.dimension if identity else None,
        },
        "rows": sum(by_set.values()),
        "rows_file": ROWS_FILE,
        "rows_file_sha256": _file_sha256(out / ROWS_FILE),
        "sets": sets,
        "by_set": dict(sorted(by_set.items())),
        "by_room": dict(sorted(by_room.items())),
        "by_ingest_mode": dict(sorted(by_mode.items())),
        "by_set_room_mode": [
            {"set": s, "room": r, "ingest_mode": m, "rows": n}
            for (s, r, m), n in sorted(by_set_room_mode.items())
        ],
        "sha_check": {
            "expected_given": expected_sha is not None,
            "checked": sha_checked,
            "mismatches": len(sha_mismatch),
            "mismatch_ids": sha_mismatch[:50],
            "not_in_expected": len(no_expected),
        },
        "kg": {
            "file": KG_FILE if kg_path else None,
            "triples": len(kg_triples),
            "entities": len(kg_entities),
        },
        "stitched": stitched,
        "presence": {
            "file": PRESENCE_FILE if presence else None,
            "rows": sum(presence_counts.values()),
            "by_expect": dict(sorted(presence_counts.items())),
        },
    }
    if kg_path:
        manifest["kg_file_sha256"] = _file_sha256(out / KG_FILE)
    if presence:
        manifest["presence_file_sha256"] = _file_sha256(out / PRESENCE_FILE)
    (out / (MANIFEST_FILE + ".tmp")).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / (MANIFEST_FILE + ".tmp")).rename(out / MANIFEST_FILE)
    if progress:
        progress(f"exported {manifest['rows']} rows to {out}")
    return manifest


# ---------------------------------------------------------------------------
# reading an export
# ---------------------------------------------------------------------------


def load_export(export_dir: str) -> tuple[dict, list[dict]]:
    """Manifest + rows, with every digest checked. Raises on any mismatch."""
    root = Path(export_dir)
    manifest_path = root / MANIFEST_FILE
    if not manifest_path.exists():
        raise WingMoveError(f"no {MANIFEST_FILE} in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise WingMoveError(f"{manifest_path}: format {manifest.get('format')!r}, want {FORMAT}")
    rows_path = root / manifest.get("rows_file", ROWS_FILE)
    if _file_sha256(rows_path) != manifest.get("rows_file_sha256"):
        raise WingMoveError(f"{rows_path} does not match the manifest digest")
    rows: list[dict] = []
    bad: list[str] = []
    with open(rows_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if text_sha256(row["document"]) != row["sha256"]:
                bad.append(row["id"])
            rows.append(row)
    if bad:
        raise WingMoveError(f"{len(bad)} row(s) do not match their sha256 (first: {bad[:5]})")
    if len(rows) != manifest.get("rows"):
        raise WingMoveError(
            f"{rows_path} holds {len(rows)} rows, the manifest says {manifest['rows']}"
        )
    return manifest, rows


def _disposition(manifest: dict, set_name: str) -> str:
    return (manifest.get("sets") or {}).get(set_name, {}).get("disposition", "import")


# ---------------------------------------------------------------------------
# levels
# ---------------------------------------------------------------------------


def parse_level_rules(spec: Optional[str]) -> dict[str, str]:
    """``transcript=owners,curated=team,room:diary=owners,set:hand-merge=owners``."""
    from . import levels

    rules = {"transcript": "owners", "curated": "team"}
    if not spec:
        return rules
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise WingMoveError(f"level rule {part!r}: want key=level")
        key, value = (s.strip() for s in part.split("=", 1))
        levels.parse_level(value)  # raises LevelError on a bad name
        if key not in ("transcript", "curated") and not key.startswith(("room:", "set:")):
            raise WingMoveError(
                f"level rule {key!r}: want transcript, curated, room:<r> or set:<s>"
            )
        rules[key] = value
    return rules


def row_level(row: dict, rules: dict[str, str]) -> int:
    """The level a rule names for this row: set beats room beats kind."""
    from . import levels

    meta = row.get("metadata") or {}
    for key in (f"set:{row.get('set')}", f"room:{meta.get('room')}"):
        if key in rules:
            return levels.parse_level(rules[key])
    kind = "transcript" if meta.get("ingest_mode") in TRANSCRIPT_MODES else "curated"
    return levels.parse_level(rules[kind])


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------


def _batches_by_parent(rows: list[dict], size: int) -> list[list[dict]]:
    """Batches of about ``size`` rows that never split one logical parent."""
    groups: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        key = logical_parent(row["metadata"]) or row["id"]
        if key not in groups:
            order.append(key)
        groups[key].append(row)
    batches: list[list[dict]] = []
    current: list[dict] = []
    for key in order:
        group = groups[key]
        if current and len(current) + len(group) > size:
            batches.append(current)
            current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def _classify_batch(
    inner, batch: list[dict], export_sha: dict[str, str]
) -> list[tuple[dict, str, Optional[str]]]:
    """``(row, status, target_sha)``: present / conflict / parent_conflict / new."""
    stored = _get_rows(inner, [r["id"] for r in batch], ["documents"])
    parents = {p for p in (logical_parent(r["metadata"]) for r in batch) if p}
    foreign_parents: set[str] = set()
    for parent in sorted(parents):
        got = inner.get(
            where={"$or": [{key: parent} for key in PARENT_KEYS]},
            include=["documents"],
        )
        for doc_id, doc in zip(got.get("ids") or [], got.get("documents") or []):
            if export_sha.get(doc_id) != text_sha256(doc or ""):
                foreign_parents.add(parent)
                break
    out = []
    for row in batch:
        target = stored.get(row["id"])
        target_sha = text_sha256(target["documents"] or "") if target is not None else None
        if target is not None:
            status = "present" if target_sha == row["sha256"] else "conflict"
        elif logical_parent(row["metadata"]) in foreign_parents:
            status = "parent_conflict"
        else:
            status = "new"
        out.append((row, status, target_sha))
    return out


def _write_new(
    col, inner, rows: list[dict], *, levels_on: bool, rules: dict, reembed: bool
) -> None:
    from . import levels

    def payload(group: list[dict]) -> dict:
        return {
            "ids": [r["id"] for r in group],
            "documents": [r["document"] for r in group],
            "metadatas": [dict(r["metadata"]) for r in group],
            "embeddings": None if reembed else [decode_embedding(r["embedding"]) for r in group],
        }

    if not levels_on:
        inner.add(**payload(rows))
        return
    by_level: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_level[row_level(row, rules)].append(row)
    for level, group in sorted(by_level.items()):
        # Read and stamp at this level: the wrapper stamps min(level, the
        # row's source-folder level), so nothing lands more open than either.
        with levels.caller_level(level):
            col.add(**payload(group))


def import_rows(
    palace_path: str,
    export_dir: str,
    *,
    dry_run: bool = False,
    sets: Optional[Iterable[str]] = None,
    batch_rows: int = DEFAULT_WRITE_BATCH,
    pause_s: float = DEFAULT_PAUSE_S,
    level_spec: Optional[str] = None,
    reembed: bool = False,
    import_kg: bool = True,
    kg_path: Optional[str] = None,
    report_dir: Optional[str] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Add the export's absent rows to ``palace_path``. Never overwrites a row."""
    from . import levels
    from .palace import MineAlreadyRunning, mine_palace_lock, short_writer_lock_wait_seconds

    manifest, rows = load_export(export_dir)
    wanted = set(sets) if sets is not None else None
    if wanted is not None:
        unknown = wanted - set(manifest.get("sets") or {})
        if unknown:
            raise WingMoveError(f"no such set(s) in the export: {sorted(unknown)}")
        chosen = [r for r in rows if r["set"] in wanted]
    else:
        chosen = [r for r in rows if _disposition(manifest, r["set"]) == "import"]
    export_sha = {r["id"]: r["sha256"] for r in rows}
    rules = parse_level_rules(level_spec)
    levels_on = levels.levels_active()

    col, inner = _open_inner(palace_path, read_only=dry_run)
    target_identity = inner.get_stored_embedder_identity()
    want = manifest.get("embedder") or {}
    if (
        not reembed
        and target_identity is not None
        and (
            target_identity.model_name != want.get("model_name")
            or (
                target_identity.dimension
                and want.get("dimension")
                and target_identity.dimension != want.get("dimension")
            )
        )
    ):
        raise WingMoveError(
            f"target embedder is {target_identity.model_name}/{target_identity.dimension}, the export's "
            f"vectors are {want.get('model_name')}/{want.get('dimension')}; pass --reembed to embed here"
        )

    status_counts: dict[str, Counter] = defaultdict(Counter)
    level_counts: Counter = Counter()
    refused: list[dict] = []
    written = 0
    batches = _batches_by_parent(chosen, max(1, batch_rows))
    lock_wait = short_writer_lock_wait_seconds()
    for number, batch in enumerate(batches, 1):
        attempt = 0
        while True:
            try:
                if dry_run:
                    classified = _classify_batch(inner, batch, export_sha)
                    new_rows = [r for r, status, _ in classified if status == "new"]
                else:
                    with mine_palace_lock(palace_path, wait_seconds=lock_wait):
                        classified = _classify_batch(inner, batch, export_sha)
                        new_rows = [r for r, status, _ in classified if status == "new"]
                        if new_rows:
                            _write_new(
                                col,
                                inner,
                                new_rows,
                                levels_on=levels_on,
                                rules=rules,
                                reembed=reembed,
                            )
                break
            except MineAlreadyRunning:
                attempt += 1
                if attempt > _LOCK_RETRIES:
                    raise WingMoveError(
                        f"palace busy for {_LOCK_RETRIES} tries at batch {number}/{len(batches)}; "
                        f"{written} rows written so far. Re-run later: rows already written are skipped."
                    ) from None
                time.sleep(min(30.0, 2.0 * attempt))
        if levels_on and new_rows:
            if dry_run:
                for row in new_rows:
                    level_counts[levels.level_label(row_level(row, rules))] += 1
            else:
                # What was stamped, read back: the wrapper may have made a row
                # more private than its rule (an owners source folder).
                stamped = _get_rows(inner, [r["id"] for r in new_rows], ["metadatas"])
                for got in stamped.values():
                    level_counts[levels.level_label(levels.stored_access(got["metadatas"]))] += 1
        for row, status, target_sha in classified:
            status_counts[row["set"]][status] += 1
            if status in ("conflict", "parent_conflict"):
                refused.append(
                    {
                        "id": row["id"],
                        "set": row["set"],
                        "reason": status,
                        "export_sha256": row["sha256"],
                        "target_sha256": target_sha,
                        "parent": logical_parent(row["metadata"]),
                    }
                )
        if not dry_run:
            written += len(new_rows)
        if progress and (number % 20 == 0 or number == len(batches)):
            progress(f"batch {number}/{len(batches)}: {written} written")
        if not dry_run and pause_s > 0 and number < len(batches):
            time.sleep(pause_s)

    kg_report = {"triples_added": 0, "entities_added": 0, "skipped": "not requested"}
    if import_kg and (manifest.get("kg") or {}).get("file"):
        kg_report = _import_kg(
            export_dir,
            manifest,
            kg_path=kg_path,
            dry_run=dry_run,
            only_ids={r["id"] for r in chosen},
        )

    report = {
        "palace": palace_path,
        "export": str(export_dir),
        "dry_run": dry_run,
        "levels": {
            "active": levels_on,
            "rules": rules if levels_on else None,
            ("planned_by_rule" if dry_run else "new_by_level"): dict(level_counts),
        },
        "batches": len(batches),
        "by_set": {s: dict(c) for s, c in sorted(status_counts.items())},
        "totals": dict(sum(status_counts.values(), Counter())),
        "written": written,
        "refused": len(refused),
        "kg": kg_report,
    }
    if refused:
        target = Path(report_dir or export_dir)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        refused_path = target / f"refused-{'dryrun-' if dry_run else ''}{stamp}.jsonl"
        with open(refused_path, "w", encoding="utf-8") as f:
            for item in refused:
                f.write(json.dumps(item, sort_keys=True) + "\n")
        report["refused_file"] = str(refused_path)
    return report


def _import_kg(
    export_dir: str, manifest: dict, *, kg_path: Optional[str], dry_run: bool, only_ids: set[str]
) -> dict:
    """Insert-if-absent the exported triples that name an imported row (ids kept)."""
    from .knowledge_graph import DEFAULT_KG_PATH

    path = Path(export_dir) / manifest["kg"]["file"]
    if manifest.get("kg_file_sha256") and _file_sha256(path) != manifest["kg_file_sha256"]:
        raise WingMoveError(f"{path} does not match the manifest digest")
    names = _kg_names(only_ids)
    entities: list[dict] = []
    triples: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            (entities if item["table"] == "entities" else triples).append(item["row"])
    triples = [
        t
        for t in triples
        if t.get("subject") in names
        or t.get("object") in names
        or t.get("source_drawer_id") in only_ids
    ]
    needed = {t["subject"] for t in triples} | {t["object"] for t in triples}
    entities = [e for e in entities if e["id"] in needed]
    target = kg_path or DEFAULT_KG_PATH
    if not os.path.exists(target):
        return {
            "triples_added": 0,
            "entities_added": 0,
            "skipped": f"no knowledge graph at {target}",
        }
    uri = f"file:{target}?mode=ro" if dry_run else target
    conn = sqlite3.connect(uri, uri=dry_run, timeout=10.0)
    try:
        t_cols = [r[1] for r in conn.execute("PRAGMA table_info(triples)")]
        e_cols = [r[1] for r in conn.execute("PRAGMA table_info(entities)")]
        have_t = {
            r[0]
            for chunk in _chunked([t["id"] for t in triples], 400)
            for r in conn.execute(
                f"SELECT id FROM triples WHERE id IN ({','.join('?' for _ in chunk)})", chunk
            )
        }
        have_e = {
            r[0]
            for chunk in _chunked([e["id"] for e in entities], 400)
            for r in conn.execute(
                f"SELECT id FROM entities WHERE id IN ({','.join('?' for _ in chunk)})", chunk
            )
        }
        add_e = [e for e in entities if e["id"] not in have_e]
        add_t = [t for t in triples if t["id"] not in have_t]
        if not dry_run and (add_e or add_t):
            with conn:
                for e in add_e:
                    cols = [c for c in e_cols if c in e]
                    conn.execute(
                        f"INSERT OR IGNORE INTO entities ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                        [e[c] for c in cols],
                    )
                for t in add_t:
                    cols = [c for c in t_cols if c in t]
                    conn.execute(
                        f"INSERT OR IGNORE INTO triples ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                        [t[c] for c in cols],
                    )
        return {
            "triples_in_export": len(triples),
            "triples_present": len(have_t),
            "triples_added": 0 if dry_run else len(add_t),
            "triples_to_add": len(add_t),
            "entities_added": 0 if dry_run else len(add_e),
            "entities_to_add": len(add_e),
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def verify_rows(palace_path: str, export_dir: str) -> dict:
    """Read-only: same / missing / different per set, and the retire gate.

    ``different`` means the text differs. For rows whose text is the same, the
    report also counts metadata that differs (``access`` and ``access_src``
    aside: a levels palace stamps those on import) and vectors that differ.
    """
    from . import levels

    manifest, rows = load_export(export_dir)
    _, inner = _open_inner(palace_path, read_only=True)
    stored = _get_rows(inner, [r["id"] for r in rows], ["documents", "metadatas", "embeddings"])
    per_set: dict[str, Counter] = defaultdict(Counter)
    problems: dict[str, list[str]] = defaultdict(list)
    skip = {levels.ACCESS_KEY, levels.ACCESS_SRC_KEY}
    for row in rows:
        target = stored.get(row["id"])
        if target is None:
            status = "missing"
        elif text_sha256(target["documents"] or "") == row["sha256"]:
            status = "same"
            want_meta = {k: v for k, v in (row["metadata"] or {}).items() if k not in skip}
            got_meta = {k: v for k, v in (target["metadatas"] or {}).items() if k not in skip}
            if want_meta != got_meta:
                per_set[row["set"]]["metadata_differs"] += 1
                problems[row["set"]].append(f"metadata_differs\t{row['id']}")
            if row.get("embedding") and _encode_embedding(target["embeddings"]) != row["embedding"]:
                per_set[row["set"]]["vector_differs"] += 1
        else:
            status = "different"
        per_set[row["set"]][status] += 1
        if status != "same":
            problems[row["set"]].append(f"{status}\t{row['id']}")
    _verify_presence(inner, export_dir, manifest, per_set, problems)
    gated = [
        s
        for s in per_set
        if s.startswith("presence:") or _disposition(manifest, s) in GATED_DISPOSITIONS
    ]
    gate_missing = sum(per_set[s]["missing"] for s in gated)
    gate_different = sum(per_set[s]["different"] for s in gated)
    keys = ("same", "missing", "different", "metadata_differs", "vector_differs")
    return {
        "palace": palace_path,
        "export": str(export_dir),
        "sets": {
            s: {
                "disposition": "presence"
                if s.startswith("presence:")
                else _disposition(manifest, s),
                **{k: per_set[s][k] for k in keys},
            }
            for s in sorted(per_set)
        },
        "gate": {
            "sets": sorted(gated),
            "missing": gate_missing,
            "different": gate_different,
            # An export with no gated set proves nothing: it must not pass.
            "pass": bool(gated) and gate_missing == 0 and gate_different == 0,
        },
        "problems": {s: v for s, v in problems.items()},
    }


def _all_text_shas(inner) -> set[str]:
    """sha256 of every document in the target (paged, read-only)."""
    out: set[str] = set()
    offset = 0
    page = 2000
    while True:
        got = inner.get(include=["documents"], limit=page, offset=offset)
        docs = got.get("documents") or []
        out.update(text_sha256(d or "") for d in docs)
        if len(got.get("ids") or []) < page:
            return out
        offset += page


def _verify_presence(inner, export_dir, manifest, per_set, problems) -> None:
    """Check the ids+sha rows an export did not carry: the target must hold them."""
    info = manifest.get("presence") or {}
    if not info.get("file"):
        return
    path = Path(export_dir) / info["file"]
    if not path.exists():
        raise WingMoveError(f"{path} is missing; the manifest names it")
    if _file_sha256(path) != manifest.get("presence_file_sha256"):
        raise WingMoveError(f"{path} does not match the manifest digest")
    items = [json.loads(line) for line in open(path, encoding="utf-8")]
    stored = _get_rows(inner, [i["id"] for i in items], ["documents"])
    everywhere: Optional[set[str]] = None
    for item in items:
        target = stored.get(item["id"])
        got_sha = text_sha256(target["documents"] or "") if target is not None else None
        expect = item["expect"]
        if expect == "fcore-newer":
            status = "same" if target is not None else "missing"
        elif got_sha == item["sha256"]:
            status = "same"
        elif expect == "text-anywhere":
            if everywhere is None:
                everywhere = _all_text_shas(inner)
            if item["sha256"] in everywhere:
                status = "same"
            else:
                status = "missing" if target is None else "different"
        else:
            status = "missing" if target is None else "different"
        name = f"presence:{expect}"
        per_set[name][status] += 1
        if status != "same":
            problems[name].append(f"{status}\t{item['id']}")


# ---------------------------------------------------------------------------
# retire
# ---------------------------------------------------------------------------


def _pins_naming(pins_path: Path, ids: set[str], wing: str) -> list[str]:
    if not pins_path.exists():
        return []
    try:
        data = json.loads(pins_path.read_text(encoding="utf-8"))
    except ValueError:
        return [f"{pins_path}: unreadable"]
    hits: list[str] = []
    parents = {i.split("_chunk_")[0] for i in ids}

    def walk(node, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif isinstance(node, str):
            if node in ids or node.split("_chunk_")[0] in parents:
                hits.append(f"{path} = {node}")
            elif node == wing:
                hits.append(f"{path} = {node} (wing name)")

    walk(data, "")
    return hits


def _count_lines_naming(path: Path, needles: list[str]) -> int:
    if not path.exists() or not needles:
        return 0
    count = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if any(n in line for n in needles):
                count += 1
    return count


def retire_plan(
    palace_path: str,
    wing: str,
    backup_dir: str,
    *,
    kg_path: Optional[str] = None,
    pins_path: Optional[str] = None,
) -> dict:
    """Read-only: what removing ``wing`` would touch, and whether the backup covers it."""
    from .knowledge_graph import DEFAULT_KG_PATH

    _, inner = _open_inner(palace_path, read_only=True)
    live = _wing_rows(inner, wing, ["documents", "metadatas"])
    manifest, backup = load_export(backup_dir)
    backup_sha = {r["id"]: r["sha256"] for r in backup}
    live_ids = set(live)
    not_in_backup = sorted(live_ids - set(backup_sha))
    changed = sorted(
        i
        for i in live_ids & set(backup_sha)
        if text_sha256(live[i]["documents"] or "") != backup_sha[i]
    )
    gone = sorted(set(backup_sha) - live_ids)
    rooms = Counter(str((v["metadatas"] or {}).get("room") or "") for v in live.values())
    modes = Counter(str((v["metadatas"] or {}).get("ingest_mode") or "none") for v in live.values())

    closets = 0
    closet_ids: list[str] = []
    try:
        _, closet_inner = _open_inner(
            palace_path, read_only=True, collection_name="mempalace_closets"
        )
        got = closet_inner.get(where={"wing": wing}, include=[])
        closet_ids = list(got.get("ids") or [])
        closets = len(closet_ids)
    except Exception:  # noqa: BLE001 - a palace with no closets collection
        closets = 0

    kg = kg_path or DEFAULT_KG_PATH
    kg_triples = 0
    kg_wing_triples = 0
    if os.path.exists(kg):
        triples, _ = _kg_rows(kg, live_ids)
        kg_triples = len(triples)
        conn = sqlite3.connect(f"file:{kg}?mode=ro", uri=True)
        try:
            kg_wing_triples = conn.execute(
                "SELECT COUNT(*) FROM triples WHERE subject = ? OR object = ?",
                (f"wing_{wing}", f"wing_{wing}"),
            ).fetchone()[0]
        finally:
            conn.close()

    palace_dir = Path(palace_path)
    config_dir = palace_dir.parent
    pins = _pins_naming(
        Path(pins_path or (config_dir / "hooks" / "pinned-drawers.json")), live_ids, wing
    )
    tunnel_lines = _count_lines_naming(config_dir / "tunnels.json", [f'"{wing}"'])
    return {
        "palace": palace_path,
        "wing": wing,
        "drawers": len(live),
        "by_room": dict(sorted(rooms.items())),
        "by_ingest_mode": dict(sorted(modes.items())),
        "closets_in_wing": closets,
        "kg_triples_naming_rows": kg_triples,
        "kg_triples_naming_wing": kg_wing_triples,
        "pins": pins,
        "tunnels_json_lines_naming_wing": tunnel_lines,
        "backup": {
            "dir": str(backup_dir),
            "rows": manifest.get("rows"),
            "not_in_backup": len(not_in_backup),
            "not_in_backup_ids": not_in_backup[:20],
            "text_changed_since_backup": len(changed),
            "changed_ids": changed[:20],
            "in_backup_not_live": len(gone),
            "covers_wing": not not_in_backup and not changed,
        },
        "_delete_ids": sorted(live_ids),
        "_backup_sha": backup_sha,
    }


def retire_wing(
    palace_path: str,
    wing: str,
    backup_dir: str,
    *,
    yes: bool = False,
    batch_rows: int = 500,
    pause_s: float = DEFAULT_PAUSE_S,
    kg_path: Optional[str] = None,
    pins_path: Optional[str] = None,
    pins_ok: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Remove ``wing``'s drawers (and its closets). Dry-run unless ``yes``."""
    from .palace import MineAlreadyRunning, mine_palace_lock, short_writer_lock_wait_seconds

    plan = retire_plan(palace_path, wing, backup_dir, kg_path=kg_path, pins_path=pins_path)
    delete_ids = plan.pop("_delete_ids")
    backup_sha = plan.pop("_backup_sha")
    plan["dry_run"] = not yes
    plan["deleted"] = 0
    if not yes:
        return plan
    if not plan["backup"]["covers_wing"]:
        raise WingMoveError(
            f"the backup at {backup_dir} does not cover wing {wing} as it is now "
            f"({plan['backup']['not_in_backup']} row(s) not in it, "
            f"{plan['backup']['text_changed_since_backup']} changed); take a fresh backup export"
        )
    if plan["closets_in_wing"]:
        raise WingMoveError(
            f"wing {wing} has {plan['closets_in_wing']} closet(s); wing-move does not carry "
            "closets, so retiring would lose them. Move or rebuild them first."
        )
    if plan["pins"] and not pins_ok:
        raise WingMoveError(
            f"pins name this wing's drawers: {plan['pins'][:5]}. Remove them, or pass "
            "--pins-ok when the pin file is shared and the drawers live on the other palace"
        )
    _, inner = _open_inner(palace_path, read_only=False)
    lock_wait = short_writer_lock_wait_seconds()
    deleted = 0
    batches = list(_chunked(delete_ids, max(1, batch_rows)))
    for number, chunk in enumerate(batches, 1):
        attempt = 0
        while True:
            try:
                with mine_palace_lock(palace_path, wait_seconds=lock_wait):
                    # Re-check under the lock: a row goes only while it is still
                    # in this wing AND still holds the text the backup holds.
                    still = inner.get(ids=chunk, include=["documents", "metadatas"])
                    mine: list[str] = []
                    changed: list[str] = []
                    for i, doc, m in zip(
                        still.get("ids") or [],
                        still.get("documents") or [],
                        still.get("metadatas") or [],
                    ):
                        if (m or {}).get("wing") != wing:
                            continue
                        if text_sha256(doc or "") != backup_sha.get(i):
                            changed.append(i)
                        else:
                            mine.append(i)
                    if changed:
                        raise WingMoveError(
                            f"{len(changed)} row(s) changed since the backup (first: {changed[:5]}); "
                            f"stopped at batch {number}/{len(batches)} with {deleted} deleted, all of "
                            "them in the backup. Take a fresh backup export and re-run."
                        )
                    if mine:
                        inner.delete(ids=mine)
                break
            except MineAlreadyRunning:
                attempt += 1
                if attempt > _LOCK_RETRIES:
                    raise WingMoveError(
                        f"palace busy at batch {number}/{len(batches)}; {deleted} deleted. Re-run to continue."
                    ) from None
                time.sleep(min(30.0, 2.0 * attempt))
        deleted += len(mine)
        if progress and (number % 10 == 0 or number == len(batches)):
            progress(f"batch {number}/{len(batches)}: {deleted} deleted")
        if pause_s > 0 and number < len(batches):
            time.sleep(pause_s)
    plan["deleted"] = deleted
    return plan


# ---------------------------------------------------------------------------
# rewing (rows that stay on the source, moved out of the wing)
# ---------------------------------------------------------------------------


def _meta(live: dict, doc_id: str) -> dict:
    return live[doc_id]["metadatas"] or {}


def _transcript_source(meta: dict) -> Optional[str]:
    if meta.get("ingest_mode") in TRANSCRIPT_MODES and meta.get("source_file"):
        return str(meta["source_file"])
    return None


def _rewing_splits(
    inner, wing: str, live: dict, wanted: set[str], batch_ids: list[str]
) -> list[str]:
    """Drawers and sessions in ``batch_ids`` that still have unlisted rows in ``wing``."""
    out: list[str] = []
    parents = sorted({p for p in (logical_parent(_meta(live, i)) for i in batch_ids) if p})
    for parent in parents:
        got = inner.get(
            where={"$and": [{"wing": wing}, {"$or": [{key: parent} for key in PARENT_KEYS]}]},
            include=[],
        )
        left = [i for i in got.get("ids") or [] if i not in wanted]
        if left:
            out.append(f"drawer {parent}: {len(left)} chunk(s) not listed")
    sources = sorted({s for s in (_transcript_source(_meta(live, i)) for i in batch_ids) if s})
    for src in sources:
        got = inner.get(where={"$and": [{"wing": wing}, {"source_file": src}]}, include=[])
        left = [i for i in got.get("ids") or [] if i not in wanted]
        if left:
            out.append(f"session {os.path.basename(src)}: {len(left)} row(s) not listed")
    return out


def _closets_for_sources(palace_path: str, wing: str, sources: list[str]) -> int:
    """Closets in ``wing`` indexing any of ``sources`` (0 when there is no closets collection)."""
    from .backends.base import CollectionNotInitializedError

    try:
        _, closets = _open_inner(palace_path, read_only=True, collection_name="mempalace_closets")
    except (WingMoveError, CollectionNotInitializedError):
        return 0
    count = 0
    for chunk in _chunked(sources, 200):
        clause = (
            {"$or": [{"source_file": s} for s in chunk]}
            if len(chunk) > 1
            else {"source_file": chunk[0]}
        )
        got = closets.get(where={"$and": [{"wing": wing}, clause]}, include=[])
        count += len(got.get("ids") or [])
    return count


def _group_batches(todo: list[str], live: dict, size: int) -> list[list[str]]:
    """Batches of about ``size`` ids that never cut a drawer or a session."""
    groups: dict[str, list[str]] = defaultdict(list)
    for i in todo:
        meta = _meta(live, i)
        src = _transcript_source(meta)
        key = f"session:{src}" if src else f"drawer:{logical_parent(meta) or i}"
        groups[key].append(i)
    batches: list[list[str]] = []
    current: list[str] = []
    for members in groups.values():
        if current and len(current) + len(members) > max(1, size):
            batches.append(current)
            current = []
        current.extend(members)
    if current:
        batches.append(current)
    return batches


def _rewing_write(
    palace_path, inner, wing, to_wing, live, wanted, batches, pause_s, progress
) -> int:
    from .palace import MineAlreadyRunning, mine_palace_lock, short_writer_lock_wait_seconds

    lock_wait = short_writer_lock_wait_seconds()
    moved = 0
    for number, chunk in enumerate(batches, 1):
        attempt = 0
        while True:
            try:
                with mine_palace_lock(palace_path, wait_seconds=lock_wait):
                    # Re-check under the lock: a row mined into one of these
                    # groups since the plan would be left behind in the old wing.
                    late = _rewing_splits(inner, wing, live, wanted, chunk)
                    if late:
                        raise WingMoveError(
                            f"rows arrived in {len(late)} group(s) since the plan ({late[:3]}); "
                            f"stopped at batch {number}/{len(batches)} with {moved} moved, "
                            "whole groups only. Re-plan the id list and re-run."
                        )
                    got = inner.get(ids=chunk, include=["metadatas"])
                    move_ids, move_metas = [], []
                    for i, m in zip(got.get("ids") or [], got.get("metadatas") or []):
                        if (m or {}).get("wing") == wing:
                            move_ids.append(i)
                            move_metas.append({**(m or {}), "wing": to_wing})
                    if move_ids:
                        inner.update(ids=move_ids, metadatas=move_metas)
                break
            except MineAlreadyRunning:
                attempt += 1
                if attempt > _LOCK_RETRIES:
                    raise WingMoveError(
                        f"palace busy at batch {number}/{len(batches)}; {moved} moved "
                        "(whole groups only). Re-run to continue."
                    ) from None
                time.sleep(min(30.0, 2.0 * attempt))
        moved += len(move_ids)
        if progress and (number % 10 == 0 or number == len(batches)):
            progress(f"batch {number}/{len(batches)}: {moved} moved")
        if pause_s > 0 and number < len(batches):
            time.sleep(pause_s)
    return moved


def rewing_rows(
    palace_path: str,
    wing: str,
    to_wing: str,
    ids: list[str],
    *,
    yes: bool = False,
    batch_rows: int = 500,
    pause_s: float = DEFAULT_PAUSE_S,
    kg_path: Optional[str] = None,
    pins_path: Optional[str] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Move ``ids`` from ``wing`` to the existing wing ``to_wing``. Dry-run unless ``yes``.

    Only the ``wing`` field changes: id, text, vector and every other metadata
    field stay. Refuses a target wing that holds no rows (never creates one), a
    chunked drawer or a transcript session that would be split across wings
    (checked again under the lock for each batch, and batches never cut one),
    closets indexing the moved sources (not carried), and an id in neither wing.
    Rows already in ``to_wing`` count as done, so a stopped run can be re-run.

    It does not change how a source is mined: a moved session whose file still
    exists goes back to the wing its path derives the next time that file
    changes and is re-mined. The report counts those sessions.
    """
    from .knowledge_graph import DEFAULT_KG_PATH

    if wing == to_wing:
        raise WingMoveError("--to is the same wing")
    if len(set(ids)) != len(ids):
        raise WingMoveError("an id is listed twice")
    _, inner = _open_inner(palace_path, read_only=not yes)
    if not (inner.get(where={"wing": to_wing}, include=[], limit=1).get("ids") or []):
        raise WingMoveError(f"wing {to_wing} holds no rows; rewing never creates a wing")
    live = _get_rows(inner, ids, ["metadatas"])
    absent = [i for i in ids if i not in live]
    elsewhere = [i for i in ids if i in live and _meta(live, i).get("wing") not in (wing, to_wing)]
    if absent or elsewhere:
        raise WingMoveError(
            f"{len(absent)} id(s) not in the palace (first: {absent[:5]}), "
            f"{len(elsewhere)} in another wing (first: {elsewhere[:5]})"
        )
    todo = [i for i in ids if _meta(live, i).get("wing") == wing]
    wanted = set(ids)
    split = _rewing_splits(inner, wing, live, wanted, todo)
    if split:
        raise WingMoveError(f"{len(split)} drawer(s)/session(s) would be split: {split[:3]}")
    sources = sorted({s for s in (_transcript_source(_meta(live, i)) for i in todo) if s})
    all_sources = sorted({str(_meta(live, i).get("source_file") or "") for i in todo} - {""})
    closet_count = _closets_for_sources(palace_path, wing, all_sources)
    kg = kg_path or DEFAULT_KG_PATH
    triples = _kg_rows(kg, set(todo))[0] if os.path.exists(kg) else []
    config_dir = Path(palace_path).parent
    report = {
        "palace": palace_path,
        "from": wing,
        "to": to_wing,
        "dry_run": not yes,
        "rows": len(todo),
        "already_moved": len(ids) - len(todo),
        "by_room": dict(
            sorted(Counter(str(_meta(live, i).get("room") or "") for i in todo).items())
        ),
        "by_ingest_mode": dict(
            sorted(Counter(str(_meta(live, i).get("ingest_mode") or "none") for i in todo).items())
        ),
        "sessions": len(sources),
        "sessions_still_on_disk": sum(1 for src in sources if os.path.exists(src)),
        "chunked_drawers": len({p for p in (logical_parent(_meta(live, i)) for i in todo) if p}),
        "closets_for_these_sources": closet_count,
        "kg_triples_naming_rows": len(triples),
        "kg_belongs_to_old_wing": sum(
            1 for t in triples if t.get("object") == _kg_entity_id(f"wing_{wing}")
        ),
        "pins": _pins_naming(
            Path(pins_path or (config_dir / "hooks" / "pinned-drawers.json")), set(todo), "\x00"
        ),
        "moved": 0,
    }
    if not yes:
        return report
    if closet_count:
        raise WingMoveError(
            f"{closet_count} closet(s) index these rows' sources in wing {wing}; "
            "rewing does not carry closets. Rebuild or move them first."
        )
    batches = _group_batches(todo, live, batch_rows)
    report["moved"] = _rewing_write(
        palace_path, inner, wing, to_wing, live, wanted, batches, pause_s, progress
    )
    return report
