#!/usr/bin/env python3
"""
searcher.py — Find anything. Exact words.

Hybrid search: BM25 keyword matching + vector semantic similarity. The
drawer query is the floor — always runs — and closet hits add a rank-based
boost when they agree. Closets are a ranking *signal*, never a gate, so
weak closets (regex extraction on narrative content) can only help, never
hide drawers the direct path would have found.
"""

import functools
import logging
import math
import os
import re
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Optional

from .backends import (
    BackendError,
    BackendMismatchError,
    CollectionNotInitializedError,
    PalaceNotFoundError,
    UnsupportedCapabilityError,
)
from .config import MempalaceConfig, sqlite_read_uri
from .date_window import filed_at_in_window, parse_window
from .drawer_kind import CURATED, KINDS, TRANSCRIPT, kind_of, kind_where
from .i18n import _canonical_lang, get_stopwords
from .rerank import MAX_RERANK_POOL, annotate_rerank_scores, rerank_enabled
from .retrieval_log import log_retrieval
from .palace import (
    _open_collection_or_explain,
    get_closets_collection,
    get_collection,
    resolve_backend_name,
)

# Chunked drawers store their chunks under "<drawer_id>_chunk_NNNNNN"; the
# logical id a caller can feed to get_drawer is the record id minus that
# suffix (or the parent_drawer_id metadata when present).
_CHUNK_ID_SUFFIX_RE = re.compile(r"_chunk_\d+$")


def _drawer_id_from(meta: dict, record_id) -> "str | None":
    """Logical drawer id for a search hit, usable with mempalace_get_drawer.

    Chunked drawers carry ``parent_drawer_id`` metadata; legacy single-chunk
    drawers (the vast majority of an old palace) don't, so fall back to the
    backend record id with any ``_chunk_NNNNNN`` suffix stripped. Returns
    ``None`` only when neither identity survives (e.g. the sqlite BM25
    fallback on rows missing both).
    """
    parent = (meta or {}).get("parent_drawer_id")
    if parent:
        return str(parent)
    if record_id is None:
        return None
    return _CHUNK_ID_SUFFIX_RE.sub("", str(record_id)) or None


def _dedupe_by_drawer_id(hits: list) -> list:
    """Collapse chunk-level hits to one entry per logical drawer.

    Chunked drawers embed each chunk separately, so one drawer can occupy
    several ranks in a single result set (observed: the same drawer at 3
    of the top 5), crowding distinct drawers out of top-N. Keep the
    best-ranked chunk per drawer_id — callers pass hits already in score
    order, and hydration re-expands the winning chunk with its neighbors.
    Hits without a drawer identity are always kept (legacy rows must not
    collapse into each other).
    """
    seen = set()
    out = []
    for h in hits:
        did = h.get("drawer_id") or h.get("_parent_drawer_id")
        if did is None:
            out.append(h)
            continue
        if did in seen:
            continue
        seen.add(did)
        out.append(h)
    return out


# Closet pointer line format: "topic|entities|→drawer_id_a,drawer_id_b"
# Multiple lines may join with newlines inside one closet document.
_CLOSET_DRAWER_REF_RE = re.compile(r"→([\w,]+)")

logger = logging.getLogger("mempalace_mcp")


class SearchError(Exception):
    """Raised when search cannot proceed (e.g. no palace found)."""


_TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)


def _first_or_empty(results, key: str) -> list:
    """Return the first inner list of a query result field, or [].

    Accepts both the typed :class:`QueryResult` (attribute access) and the
    pre-typed chroma dict shape; this polymorphism is retained so test mocks
    still work and callers mid-migration do not crash. Preserves the empty-
    collection semantics from issue #195: when no queries returned hits, the
    outer list may be empty and indexing ``[0]`` would raise.
    """
    outer = getattr(results, key, None) if not isinstance(results, dict) else results.get(key)
    if not outer:
        return []
    return outer[0] or []


def _aligned_query_ids(results, document_count: int) -> list:
    """Return query IDs padded to match the document result column.

    Production backends return an ID for every document. Some legacy test
    mocks omit IDs, so pad with ``None`` instead of letting ``zip`` discard
    otherwise valid mocked results.
    """
    ids = list(_first_or_empty(results, "ids"))
    if len(ids) < document_count:
        ids.extend([None] * (document_count - len(ids)))
    return ids[:document_count]


def _result_drawer_id(meta, stored_drawer_id):
    """Return the ID that round-trips through ``mempalace_get_drawer``.

    Chunk metadata carries the logical-group id under ``parent_drawer_id``
    (``tool_add_drawer``) or ``parent_entry_id`` (``tool_diary_write``);
    resolving both means a hit on a chunked diary entry reports the id that
    fetches the WHOLE entry rather than the one chunk that matched (#2185).
    Kept in sync with ``mcp_server._PARENT_ID_KEYS``.

    The trailing fallback is OURS (merged in at 3.7.1, from the
    ``_drawer_id_from`` this function replaced): legacy chunked rows predate
    the parent-id metadata entirely, so with neither key present the raw
    record id still carries a ``_chunk_NNNNNN`` suffix. Returning it unstripped
    hands back an id that does not round-trip through mempalace_get_drawer, and
    defeats _dedupe_by_drawer_id — every chunk of one legacy drawer looks like
    a different drawer and they crowd out distinct results.
    """
    meta = meta or {}
    parent = meta.get("parent_drawer_id") or meta.get("parent_entry_id")
    if parent:
        return str(parent)
    if stored_drawer_id is None:
        return None
    return _CHUNK_ID_SUFFIX_RE.sub("", str(stored_drawer_id)) or None


def _tokenize(text: str, stop_words: frozenset = frozenset()) -> list:
    """Lowercase + strip to alphanumeric tokens of length ≥ 2.

    Tolerates ``None`` documents — Chroma can return ``None`` in the
    ``documents`` field for drawers without text content, which would
    otherwise raise ``AttributeError`` mid-rerank.

    When ``stop_words`` is non-empty, filters tokens that match any entry.
    The set is expected to already be lowercased so callers can share one
    instance across query + document tokenization.
    """
    if not text:
        return []
    tokens = _TOKEN_RE.findall(text.lower())
    if stop_words:
        return [t for t in tokens if t not in stop_words]
    return tokens


@functools.lru_cache(maxsize=16)
def _stopwords_for_canonical(canonical_lang: str) -> frozenset:
    """Cached stop-word set keyed by a canonical locale code.

    Splitting canonicalization out of the cache key avoids thrashing when
    callers pass equivalent variants (``"EN"``, ``"en"``, ``"en-US"``) —
    they all hit the same cache slot.
    """
    return frozenset(get_stopwords(canonical_lang))


def _stopwords_for_lang(lang: str) -> frozenset:
    """Resolve raw ``lang`` to its canonical form before cache lookup.

    Kept as the public-shaped helper (callers and tests reach for this
    name) while the lru_cache lives on ``_stopwords_for_canonical`` to
    keep the cache key normalized.
    """
    canonical = _canonical_lang(lang) or lang.lower()
    return _stopwords_for_canonical(canonical)


def _resolve_stop_words(lang: Optional[str]) -> frozenset:
    """Return the BM25 stop-word set for ``lang`` as an opt-in feature.

    When ``lang`` is an explicit string, loads that locale's stop words.
    When ``lang`` is ``None``, resolution order is:

    1. ``MEMPALACE_LANG`` / ``MEMPAL_LANG`` environment variable.
    2. ``MempalaceConfig().lang_explicit`` (which itself reads the env vars
       first, then ``config.json["lang"]``).

    The env-var fast path avoids constructing ``MempalaceConfig`` (which
    reads ``config.json`` from disk) on the hot search path when the user
    has set the env var — the common case for explicit-locale palaces.
    Palaces that never configured a language get an empty set, preserving
    pre-PR scoring byte-for-byte.
    """
    if lang is None:
        env_val = os.environ.get("MEMPALACE_LANG") or os.environ.get("MEMPAL_LANG")
        if env_val and env_val.strip():
            lang = env_val.strip()
        else:
            try:
                lang = MempalaceConfig().lang_explicit
            except Exception:
                logger.debug("lang resolution failed, skipping stop-word filter", exc_info=True)
                return frozenset()
        if lang is None:
            return frozenset()
    return _stopwords_for_lang(lang)


def _bm25_scores(
    query: str,
    documents: list,
    k1: float = 1.5,
    b: float = 0.75,
    stop_words: frozenset = frozenset(),
) -> list:
    """Compute Okapi-BM25 scores for ``query`` against each document.

    IDF is computed over the *provided corpus* using the Lucene/BM25+
    smoothed formula ``log((N - df + 0.5) / (df + 0.5) + 1)``, which is
    always non-negative. This is well-defined for re-ranking a small
    candidate set returned by vector retrieval — IDF then reflects how
    discriminative each query term is *within the candidates*, exactly
    what's needed to reorder them.

    Parameters mirror Okapi-BM25 conventions:
        k1 — term-frequency saturation (1.2-2.0 typical, 1.5 default)
        b  — length normalization (0.0 = none, 1.0 = full, 0.75 default)

    Returns a list of scores in the same order as ``documents``.
    """
    n_docs = len(documents)
    query_terms = set(_tokenize(query, stop_words))
    if not query_terms or n_docs == 0:
        return [0.0] * n_docs

    tokenized = [_tokenize(d, stop_words) for d in documents]
    doc_lens = [len(toks) for toks in tokenized]
    if not any(doc_lens):
        return [0.0] * n_docs
    avgdl = sum(doc_lens) / n_docs or 1.0

    # Document frequency: how many docs contain each query term?
    df = {term: 0 for term in query_terms}
    for toks in tokenized:
        seen = set(toks) & query_terms
        for term in seen:
            df[term] += 1

    idf = {term: math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1) for term in query_terms}

    scores = []
    for toks, dl in zip(tokenized, doc_lens):
        if dl == 0:
            scores.append(0.0)
            continue
        tf: dict = {}
        for t in toks:
            if t in query_terms:
                tf[t] = tf.get(t, 0) + 1
        score = 0.0
        for term, freq in tf.items():
            num = freq * (k1 + 1)
            den = freq + k1 * (1 - b + b * dl / avgdl)
            score += idf[term] * num / den
        scores.append(score)
    return scores


def _distance_to_similarity(distance, metric: str = "cosine") -> float:
    """Map a backend-reported ``distance`` to a [0, 1]-ish similarity.

    The backend contract for the ``distances`` field is *lower = closer*
    regardless of metric (RFC 001, backend metric declaration), so every
    mapping here is monotonic decreasing in ``distance``. The output stays
    bounded so it is
    commensurable with the min-max-normalized BM25 term in
    :func:`_hybrid_rank`.

    * ``cosine`` — distance ∈ [0, 2], 0 = identical: ``max(0, 1 - d)``.
    * ``l2`` — Euclidean ∈ [0, ∞): ``1 / (1 + d)`` (1 at d=0, →0 as d→∞).
    * ``ip`` — inner-product distance (e.g. pgvector ``<#>`` = -dot, lower =
      closer), unbounded and signed: logistic squash ``1 / (1 + e^d)``.
      Provisional until a real ip backend exercises it; no in-tree backend
      uses ip today.

    ``distance is None`` (vector-unknown, e.g. a BM25-only candidate) maps to
    0.0 so the candidate scores on its BM25 contribution alone.
    """
    if distance is None:
        return 0.0
    m = (metric or "cosine").lower()
    if m == "l2":
        return 1.0 / (1.0 + max(0.0, distance))
    if m == "ip":
        # Clamp the exponent so a large positive distance can't overflow.
        return 1.0 / (1.0 + math.exp(min(60.0, distance)))
    # cosine (default)
    return max(0.0, 1.0 - distance)


def _metric_for_collection(col) -> str:
    """Resolve a collection's declared distance metric, defaulting to cosine.

    Reads the ``distance_metric`` exposed by the backend collection (the
    RFC 001 backend metric declaration). ``EmbeddingCollection`` delegates the
    attribute to its inner collection; legacy Chroma palaces report their
    actual ``hnsw:space``.
    Any failure falls back to ``"cosine"`` — the value all in-tree backends
    use and the only metric MemPalace created palaces with historically.
    """
    try:
        metric = getattr(col, "distance_metric", "cosine")
    except Exception:
        return "cosine"
    metric = str(metric or "cosine").lower()
    return metric if metric in ("cosine", "l2", "ip") else "cosine"


FUSION_MODE_ENV = "MEMPALACE_FUSION"
FUSION_MODE_DEFAULT = "weighted"
RRF_K_ENV = "MEMPALACE_RRF_K"
RRF_K_DEFAULT = 60


def fusion_mode() -> str:
    """How the vector and BM25 lanes are fused into one score.

    * ``"weighted"`` (default) — convex combination
      ``0.6*vector_sim + 0.4*bm25_minmax``. The historical behavior.
    * ``"rrf"`` — Reciprocal Rank Fusion: ``Σ_lane 1/(k + rank_lane)`` with
      ``k`` from ``MEMPALACE_RRF_K`` (default 60). Rank-based, so the two
      lanes' incomparable score scales never mix.

    A/B'd on the 300-case eval 2026-08-09; see rerank/fusion measurements
    in the memaudit2 report. Unknown values fall back to the default
    loudly (warning) rather than silently changing ranking behavior.
    """
    raw = os.environ.get(FUSION_MODE_ENV, "").strip().lower()
    if not raw:
        return FUSION_MODE_DEFAULT
    if raw not in ("weighted", "rrf"):
        logger.warning("Invalid %s=%r; using %s", FUSION_MODE_ENV, raw, FUSION_MODE_DEFAULT)
        return FUSION_MODE_DEFAULT
    return raw


def _rrf_k() -> int:
    """RRF's k constant; larger flattens the rank curve. Default 60."""
    raw = os.environ.get(RRF_K_ENV, "").strip()
    if not raw:
        return RRF_K_DEFAULT
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", RRF_K_ENV, raw, RRF_K_DEFAULT)
        return RRF_K_DEFAULT
    return value if value > 0 else RRF_K_DEFAULT


def _rrf_base_scores(results: list, bm25_raw: list) -> list:
    """Reciprocal-rank-fused base scores for the candidate pool.

    Two lanes. The vector lane ranks candidates carrying a backend distance
    (ascending); a ``distance=None`` candidate is *not in* the vector lane
    and simply gets no contribution from it — no imputation needed, which
    removes the weighted mode's "not measured vs maximally far" problem by
    construction. The BM25 lane ranks candidates with non-zero local BM25;
    a zero-BM25 candidate has no lexical evidence and is not in that lane.
    Ties share the better rank so equal-scored candidates fuse equally.
    """
    k = _rrf_k()
    n = len(results)
    fused = [0.0] * n

    in_vector = [
        (i, results[i].get("distance")) for i in range(n) if results[i].get("distance") is not None
    ]
    in_vector.sort(key=lambda p: p[1])
    rank = 0
    prev = None
    for pos, (i, dist) in enumerate(in_vector):
        if prev is None or dist != prev:
            rank = pos
            prev = dist
        fused[i] += 1.0 / (k + rank + 1)

    in_bm25 = [(i, bm25_raw[i]) for i in range(n) if bm25_raw[i] > 0.0]
    in_bm25.sort(key=lambda p: -p[1])
    rank = 0
    prev = None
    for pos, (i, score) in enumerate(in_bm25):
        if prev is None or score != prev:
            rank = pos
            prev = score
        fused[i] += 1.0 / (k + rank + 1)
    return fused


def _hybrid_rank(
    results: list,
    query: str,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
    metric: str = "cosine",
    stop_words: frozenset = frozenset(),
    demote: bool = True,
) -> list:
    """Re-rank ``results`` by fusing vector similarity and BM25.

    Fusion is selected by :func:`fusion_mode`:

    * ``"weighted"`` (default) — convex combination:

      - Vector similarity is derived from each candidate's backend-reported
        ``distance`` via :func:`_distance_to_similarity`, interpreted in the
        collection's declared ``metric`` (per RFC 001) rather than assuming
        cosine. Absolute (not relative-to-max) means adding/removing a
        candidate can't reshuffle the others.
      - BM25 is real Okapi-BM25 with corpus-relative IDF over the candidates
        themselves. Since the absolute scale is unbounded, BM25 is min-max
        normalized within the candidate set so weights are commensurable.

    * ``"rrf"`` — Reciprocal Rank Fusion over the two lanes' *ranks*
      (:func:`_rrf_base_scores`), sidestepping the incomparable-scales
      problem entirely.

    Candidates with ``distance=None`` are treated as vector-unknown
    (no vector signal available) and scored on BM25 contribution alone.
    Used by candidate-union mode to merge BM25-only candidates that the
    vector index didn't surface.

    Mutates each result dict to add ``bm25_score`` (plus internal
    ``_fused_raw``/``_fused_score`` used by the second-stage rerank blend)
    and reorders the list in place. Returns the same list for convenience.

    ``demote=False`` skips the archive demotion: two-list search ranks each
    kind alone, so there is nothing to demote against.
    """
    if not results:
        return results

    docs = [r.get("text", "") for r in results]
    bm25_raw = _bm25_scores(query, docs, stop_words=stop_words)
    max_bm25 = max(bm25_raw) if bm25_raw else 0.0
    bm25_norm = [s / max_bm25 for s in bm25_raw] if max_bm25 > 0 else [0.0] * len(bm25_raw)

    # A candidate the vector lane never returned has no distance. Scoring that
    # as similarity 0.0 conflates "not measured" with "maximally far", and
    # since the vector term carries 60% of the weight it made a lexical-only
    # candidate structurally unable to win: its ceiling was 0.4, below any
    # decent vector hit. That is not a ranking, it is an exclusion wearing one.
    #
    # Impute the WEAKEST similarity actually observed among the vector
    # candidates instead. Conservative by construction — the imputed candidate
    # is treated as no better than the worst thing that did qualify — so BM25
    # decides among them, which is the entire reason the lexical lane exists.
    # Strictly BELOW the weakest observed similarity, not equal to it: a
    # candidate with a real vector signal must still outrank a vector-unknown
    # one when lexical overlap is equal (pinned by
    # test_hybrid_rank_l2_keeps_far_candidate_ranked_above_unknown). The shrink
    # is small enough that BM25 remains the deciding term in every realistic
    # pool, which is the point of admitting these candidates at all.
    known = [
        _distance_to_similarity(r.get("distance"), metric)
        for r in results
        if r.get("distance") is not None
    ]
    imputed_sim = min(known) * 0.999 if known else 0.0

    rrf_base = _rrf_base_scores(results, bm25_raw) if fusion_mode() == "rrf" else None

    archive = archive_wings() if demote else set()
    penalty = archive_rank_penalty()
    scored = []
    for idx, (r, raw, norm) in enumerate(zip(results, bm25_raw, bm25_norm)):
        vec_sim = (
            imputed_sim
            if r.get("distance") is None
            else _distance_to_similarity(r.get("distance"), metric)
        )
        r["bm25_score"] = round(raw, 3)
        if rrf_base is not None:
            score = rrf_base[idx]
        else:
            score = vector_weight * vec_sim + bm25_weight * norm
        r["_fused_raw"] = score
        # Attenuate, never exclude (decision f6639c96). An archive drawer that
        # is clearly the best answer still wins; one that merely ties a curated
        # drawer no longer takes the slot. This is the whole "dim" state: a
        # multiplier on the score, no metadata written, no drawer touched, and
        # reversible by one env var.
        if penalty < 1.0 and _is_archive_hit(r, archive):
            score *= penalty
            r["archive_demoted"] = True
        r["_fused_score"] = score
        scored.append((score, r))

    # Break exact score ties toward the more recently authored drawer so equal-score
    # candidates rank chronologically instead of in arbitrary backend order. ISO-8601
    # ``authored_at`` strings sort chronologically; missing dates sort oldest.
    # authored_at lives at the top level on the search_memories path and nested under
    # "metadata" on the candidate-union path; check both so the tie-break works for each.
    scored.sort(
        key=lambda pair: (
            pair[0],
            pair[1].get("authored_at") or pair[1].get("metadata", {}).get("authored_at") or "",
        ),
        reverse=True,
    )
    results[:] = [r for _, r in scored]
    return results


def build_where_filter(wing: str = None, room: str = None, source_file: str = None) -> dict:
    """Build a ChromaDB where filter from optional wing/room/source_file.

    ChromaDB needs a ``$and`` only when ≥2 clauses are present; a single
    clause is returned bare and zero clauses yield an empty filter (#1815).
    """
    clauses = []
    if wing:
        clauses.append({"wing": wing})
    if room:
        clauses.append({"room": room})
    if source_file:
        clauses.append({"source_file": source_file})
    if not clauses:
        return {}
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _extract_drawer_ids_from_closet(closet_doc: str) -> list:
    """Parse all `→drawer_id_a,drawer_id_b` pointers out of a closet document.

    Preserves order and dedupes.
    """
    seen: dict = {}
    for match in _CLOSET_DRAWER_REF_RE.findall(closet_doc):
        for did in match.split(","):
            did = did.strip()
            if did and did not in seen:
                seen[did] = None
    return list(seen.keys())


def _scoped_source_filter(source_file: str, parent_drawer_id=None) -> dict:
    """Build a Chroma ``where`` clause that scopes a query to ``source_file``,
    additionally constrained by ``parent_drawer_id`` when one is supplied.

    Two unrelated oversized ``tool_add_drawer`` writes (chunked path from
    #1539) can pass the same ``source_file`` (e.g. two pastes tagged
    ``"chat.log"``); each call stores its own ``parent_drawer_id`` group
    of chunks but the bare ``source_file`` filter pulls chunks from both
    groups as if they were siblings (#1580). When the matched chunk
    carries a ``parent_drawer_id`` the filter narrows to that logical
    group. Otherwise (pre-#1539 drawers, single-chunk writes, and
    ``diary_ingest`` drawers grouped by real file path) the original
    file-global shape is preserved. Mirrors the conditional-``$and``
    precedent in ``build_where_filter``.
    """
    if parent_drawer_id:
        return {
            "$and": [
                {"source_file": source_file},
                {"parent_drawer_id": parent_drawer_id},
            ]
        }
    return {"source_file": source_file}


def _expand_with_neighbors(drawers_col, matched_doc: str, matched_meta: dict, radius: int = 1):
    """Expand a matched drawer with its ±radius sibling chunks in the same source file.

    Motivation — "drawer-grep context" feature: a closet hit returns one
    drawer, but the chunk boundary may clip mid-thought (e.g., the matched
    chunk says "here's a breakdown:" and the actual breakdown lives in the
    next chunk). Fetching the small neighborhood around the match gives
    callers enough context without forcing a follow-up ``get_drawer`` call.

    Returns a dict with:
        ``text``            combined chunks in chunk_index order
        ``drawer_index``    the matched chunk's index in the source file
        ``total_drawers``   total drawer count for the source file (or None)

    On any ChromaDB failure or missing metadata, falls back to returning the
    matched drawer alone so search never breaks because neighbor expansion
    failed.
    """
    src = matched_meta.get("source_file")
    chunk_idx = matched_meta.get("chunk_index")
    if not src or not isinstance(chunk_idx, int):
        return {"text": matched_doc, "drawer_index": chunk_idx, "total_drawers": None}

    # Narrow by ``parent_drawer_id`` when present so chunks from unrelated
    # logical drawers sharing ``source_file`` do not stitch (#1580). See
    # ``_scoped_source_filter`` for the contract.
    parent_id = matched_meta.get("parent_drawer_id")
    target_indexes = [chunk_idx + offset for offset in range(-radius, radius + 1)]
    neighbor_clauses = [
        {"source_file": src},
        {"chunk_index": {"$in": target_indexes}},
    ]
    if parent_id:
        neighbor_clauses.append({"parent_drawer_id": parent_id})
    try:
        neighbors = drawers_col.get(
            where={"$and": neighbor_clauses},
            include=["documents", "metadatas"],
        )
    except Exception:
        return {"text": matched_doc, "drawer_index": chunk_idx, "total_drawers": None}

    indexed_docs = []
    for doc, meta in zip(neighbors.documents, neighbors.metadatas):
        ci = meta.get("chunk_index")
        if isinstance(ci, int):
            indexed_docs.append((ci, doc))
    indexed_docs.sort(key=lambda pair: pair[0])

    if not indexed_docs:
        combined_text = matched_doc
    else:
        combined_text = "\n\n".join(doc for _, doc in indexed_docs)

    # Cheap total_drawers lookup. When ``parent_drawer_id`` is present the
    # count is scoped to that group so the returned number matches the
    # text the caller gets back. Without a parent id, the legacy
    # file-global count is preserved.
    total_drawers = None
    try:
        all_meta = drawers_col.get(
            where=_scoped_source_filter(src, parent_id),
            include=["metadatas"],
        )
        total_drawers = len(all_meta.ids) if all_meta.ids else None
    except Exception:
        logger.debug("total_drawers lookup failed for %s", src, exc_info=True)

    return {
        "text": combined_text,
        "drawer_index": chunk_idx,
        "total_drawers": total_drawers,
    }


def _warn_if_legacy_metric(col) -> None:
    """Print a one-line notice if the palace was created without
    ``hnsw:space=cosine``.

    ChromaDB's default is L2 (Euclidean), under which cosine-based
    similarity interpretation falls apart — distances routinely exceed
    1.0 and the display ``max(0, 1 - dist)`` floors every result to 0.
    Legacy palaces (mined before this metadata was consistently set)
    need ``mempalace repair`` to rebuild with the correct metric.

    The warning fires only for palaces that clearly have the wrong
    metric; palaces with no metadata table at all (empty dict) also
    fall under this check since that is the signal of a pre-metadata
    palace.
    """
    try:
        meta = getattr(col, "metadata", None)
    except Exception:
        return
    if not isinstance(meta, dict):
        return
    space = meta.get("hnsw:space")
    if space == "cosine":
        return
    # Either missing or set to something else — both are suspect.
    import sys as _sys

    detail = f"hnsw:space={space!r}" if space else "no hnsw:space metadata"
    print(
        f"\n  NOTICE: this palace was created without cosine distance ({detail}).\n"
        "          Semantic similarity scores will not be meaningful.\n"
        "          Run `mempalace repair` to rebuild the index with the correct metric.",
        file=_sys.stderr,
    )


def _hnsw_capacity_diverged(palace_path: str) -> bool:
    """Return True if HNSW divergence is severe enough to crash ChromaDB.

    Thin, exception-safe wrapper around
    :func:`mempalace.backends.chroma.hnsw_capacity_status`. Used by the
    CLI search path to short-circuit to the BM25-only fallback before
    opening a Chroma client. Client construction and collection identity
    checks can themselves touch the damaged index, so guarding only
    ``col.query()`` is too late (#1222 covers the MCP path via the module-level
    ``_vector_disabled`` flag; this covers the CLI path).

    A probe that raises falls through to ``False`` so the caller proceeds
    to the normal vector path — the underlying query then either succeeds
    (probe was a false negative) or raises its own diagnostic error. The
    probe itself must never be the thing that crashes search.
    """
    try:
        from .backends.chroma import hnsw_capacity_status
        from .config import get_configured_collection_name

        info = hnsw_capacity_status(palace_path, get_configured_collection_name())
        return bool(info.get("diverged"))
    except Exception:
        logger.debug("HNSW capacity probe raised; proceeding to vector path", exc_info=True)
        return False


def _print_search_results_bm25_only(
    query: str,
    palace_path: str,
    wing: str,
    room: str,
    n_results: int,
    stop_words: frozenset = frozenset(),
    since_dt=None,
    before_dt=None,
) -> None:
    """CLI fallback printer for when HNSW divergence fences off vector search.

    Mirrors the vector-path output shape so users get lexical matches in
    the format they expect, plus a clear notice pointing at
    ``mempalace repair``. Replaces the silent SIGBUS users otherwise hit
    when the CLI called ``col.query()`` against a diverged segment.

    ``stop_words`` reaches the BM25 scorer here for the same reason
    :func:`_vector_disabled_search` forwards it on the MCP side: this path
    still ranks by BM25, so dropping the filter would rank a diverged
    palace by different rules than a healthy one.

    An active ``[since_dt, before_dt)`` window is forwarded to the BM25
    reader, which post-filters on it. A diverged index degrades the
    ranking; it must never widen the result set past the window the
    caller asked for.
    """
    result = _bm25_only_via_sqlite(
        query=query,
        palace_path=palace_path,
        wing=wing,
        room=room,
        n_results=n_results,
        stop_words=stop_words,
        since_dt=since_dt,
        before_dt=before_dt,
    )
    hits = result.get("results", [])

    print(
        "\n  NOTICE: vector search disabled — HNSW index has diverged from SQLite.\n"
        "          Showing BM25-only results. Run `mempalace repair` to restore "
        "vector search.\n"
    )
    print(f"{'=' * 60}")
    print(f'  Results for: "{query}"')
    if wing:
        print(f"  Wing: {wing}")
    if room:
        print(f"  Room: {room}")
    print(f"{'=' * 60}\n")

    if not hits:
        print(f'  No results found for: "{query}"')
        return

    for i, hit in enumerate(hits, 1):
        bm25 = hit.get("bm25_score", 0.0)
        wing_name = hit.get("wing", "?")
        room_name = hit.get("room", "?")
        source = Path(hit.get("source_file", "?")).name

        print(f"  [{i}] {wing_name} / {room_name}")
        if hit.get("drawer_id"):
            print(f"      ID:     {hit['drawer_id']}")
        print(f"      Source: {source}")
        print(f"      Match:  bm25={bm25}  (vector disabled)")
        print()
        for line in (hit.get("text", "") or "").strip().split("\n"):
            print(f"      {line}")
        print()
        print(f"  {'-' * 56}")

    print()
    log_retrieval(
        "search",
        source="cli",
        query=query,
        wing=wing,
        room=room,
        limit=n_results,
        returned=len(hits),
        drawer_ids=[h.get("drawer_id") for h in hits],
        fallback="bm25_only_via_sqlite",
    )


# Default vector-distance ceiling for the human CLI path. Mirrors the
# ``max_distance=1.5`` default on the MCP tool surface (tool_search) so bare
# `memp search` and `memp search --json` rank identically. Keep in sync.
SEARCH_MAX_DISTANCE_DEFAULT = 1.5


def search(
    query: str,
    palace_path: str,
    wing: str = None,
    room: str = None,
    n_results: int = 5,
    source_file: str = None,
    max_distance: float = None,
    since: str = None,
    before: str = None,
):
    """
    Search the palace. Returns verbatim drawer content.
    Optionally filter by wing (project), room (aspect) or source_file, and/or
    narrow to drawers whose ``filed_at`` falls in the ``[since, before)``
    window — same semantics as ``search_memories``/``list_drawers``
    (#1128/#463).

    This is a *printer* over :func:`search_memories` — the human CLI output
    over the exact pipeline the tool surface uses (lexical union lane, closet
    boost, hybrid rank, archive demotion, final dedup). It was previously a
    second, older pipeline: vector-only candidates from a pool of n*2, no
    lexical lane — which made bare `memp search` (the majority production
    path, ~70% of real searches) miss drawers the ``--json`` path ranked
    first. One pipeline, two output formats.

    ``max_distance=None`` selects :data:`SEARCH_MAX_DISTANCE_DEFAULT`;
    pass ``0.0`` explicitly to disable distance filtering.
    """
    # Resolved before the fence below: both exits from this function rank by
    # BM25, so the filter has to be in hand on either branch.
    stop_words = _resolve_stop_words(None)

    # Parse the window before probing the palace: an inverted or malformed
    # bound is a caller error and must raise identically whether or not the
    # index turns out to be diverged.
    try:
        since_dt, before_dt = parse_window(since, before)
    except ValueError as e:
        print(f"\n  {e}")
        raise SearchError(str(e)) from e

    # Probe a Chroma palace before get_collection(). Opening the client can
    # load native index state, and embedder-identity enforcement may call
    # collection.count(); both happen before the old query-only guard and can
    # hit the same native crash. Non-Chroma backends never use Chroma's HNSW
    # files or sqlite-specific fallback and proceed normally.
    try:
        backend_name = resolve_backend_name(palace_path)
    except (BackendMismatchError, KeyError):
        # Preserve _open_collection_or_explain's state-specific diagnostics
        # for mixed artifacts and unknown backend selections. This probe is
        # only an early Chroma safety fence; it must not become a second,
        # less-helpful backend validation path.
        backend_name = None

    if backend_name == "chroma" and _hnsw_capacity_diverged(palace_path):
        return _print_search_results_bm25_only(
            query,
            palace_path,
            wing,
            room,
            n_results,
            stop_words=stop_words,
            since_dt=since_dt,
            before_dt=before_dt,
        )

    # Read-only, like _open_search_collection: a writable open takes the
    # palace write lock to initialise the schema, so plain `memp search`
    # failed with MineAlreadyRunning whenever a mine was running (2026-10-24).
    col = _open_collection_or_explain(
        palace_path,
        opener=lambda path, **kw: get_collection(
            path, **{**kw, "create": False, "read_only": True}
        ),
    )
    if col is None:
        if not os.path.isdir(palace_path):
            raise SearchError(f"No palace found at {palace_path}")
        raise SearchError(f"No palace database at {palace_path}")

    # Alert the user if this palace predates hnsw:space=cosine being set on
    # creation — their similarity scores will be junk until they run repair.
    _warn_if_legacy_metric(col)

    if max_distance is None:
        max_distance = SEARCH_MAX_DISTANCE_DEFAULT

    result = search_memories(
        query,
        palace_path=palace_path,
        wing=wing,
        room=room,
        source_file=source_file,
        n_results=n_results,
        max_distance=max_distance,
        since=since,
        before=before,
    )
    if result.get("error"):
        msg = result["error"]
        display = msg if msg.lower().startswith("search error") else f"Search error: {msg}"
        print(f"\n  {display}")
        if result.get("hint"):
            print(f"  Hint: {result['hint']}")
        raise SearchError(msg)

    hits = result.get("results") or []
    if not hits:
        print(f'\n  No results found for: "{query}"')
        return

    metric = _metric_for_collection(col)

    print(f"\n{'=' * 60}")
    print(f'  Results for: "{query}"')
    if wing:
        print(f"  Wing: {wing}")
    if room:
        print(f"  Room: {room}")
    if since:
        print(f"  Since: {since}")
    if before:
        print(f"  Before: {before}")
    print(f"{'=' * 60}\n")

    seen_drawer_ids = []
    two_list = result.get("layout") == SEARCH_LAYOUT_TWO
    lists = result.get("lists") or {}
    section = None
    if two_list and not lists.get(CURATED):
        print(f"  ## {_LIST_HEADINGS[CURATED]} (0)\n")
    for i, hit in enumerate(hits, 1):
        # Two-list search: a heading before each list, so "what did we
        # decide" and "where was it discussed" read apart (fork delta).
        if two_list and hit.get("kind") != section:
            section = hit.get("kind")
            print(f"  ## {_LIST_HEADINGS.get(section, section)} ({lists.get(section, 0)})\n")
        sim = hit.get("similarity")
        bm25 = hit.get("bm25_score", 0.0)
        wing_name = hit.get("wing", "?")
        room_name = hit.get("room", "?")
        source = hit.get("source_file", "?")
        drawer_id = hit.get("drawer_id")
        seen_drawer_ids.append(drawer_id)

        print(f"  [{i}] {wing_name} / {room_name}")
        if drawer_id:
            print(f"      ID:     {drawer_id}")
        print(f"      Source: {source}")
        # Lexical-lane hits (matched_via="bm25_backend") have no vector
        # distance; show sim=n/a rather than a fake 0.0.
        sim_str = f"{metric}_sim={sim}" if sim is not None else f"{metric}_sim=n/a"
        via = hit.get("matched_via", "drawer")
        via_str = f"  via={via}" if via != "drawer" else ""
        print(f"      Match:  {sim_str}  bm25={bm25}{via_str}")
        print()
        # Print the verbatim text, indented
        for line in (hit.get("text") or "").strip().split("\n"):
            print(f"      {line}")
        print()
        print(f"  {'-' * 56}")

    if two_list and not lists.get(TRANSCRIPT):
        print(f"  ## {_LIST_HEADINGS[TRANSCRIPT]} (0)\n")
    print()
    log_retrieval(
        "search",
        source="cli",
        query=query,
        wing=wing,
        room=room,
        source_file=source_file,
        limit=n_results,
        returned=len(hits),
        drawer_ids=seen_drawer_ids,
        fallback=result.get("fallback"),
        lists=lists or None,
    )


def _window_sql_prefilters(since_dt, before_dt) -> list:
    """(operator, bound-string) pairs for the SQL date-window narrowing.

    A SQL-side *narrowing* on the ISO ``filed_at`` string, kept at
    whole-DAY granularity so it is provably wider than the window for
    every ISO-8601 spelling that shares the YYYY-MM-DD prefix (bare date,
    space separator, minute precision, Z/offset suffixes) — a
    full-isoformat bound would sort after some of those on the boundary
    day and drop an in-window row at the SQL layer, where the
    authoritative Python re-filter (offset drop, unparseable exclusion —
    mirroring the wing/room double-check) can't recover it. Day
    granularity costs at most one extra day of candidates per bound;
    Python decides the exact window.
    """
    prefilters = []
    if since_dt is not None:
        prefilters.append((">=", since_dt.date().isoformat()))
    if before_dt is not None:
        try:
            upper = (before_dt + timedelta(days=1)).date().isoformat()
        except OverflowError:
            # before at the calendar ceiling ("9999-12-31" as an open-ended
            # sentinel): there is no next day to bound by, so skip the SQL
            # narrowing entirely — the Python re-filter stays authoritative
            # and such a window is effectively unbounded above anyway.
            upper = None
        if upper is not None:
            prefilters.append(("<", upper))
    return prefilters


def _bm25_only_via_sqlite(
    query: str,
    palace_path: str,
    wing: str = None,
    room: str = None,
    source_file: str = None,
    n_results: int = 5,
    max_candidates: int = 500,
    _include_internal: bool = False,
    collection_name: str = None,
    stop_words: frozenset = frozenset(),
    since_dt=None,
    before_dt=None,
) -> dict:
    """BM25-only search reading drawers directly from chroma.sqlite3.

    Used when HNSW is diverged or unloadable (#1222). Bypasses chromadb's
    Python client entirely so a corrupt vector segment can't segfault the
    MCP server. Routes through chromadb's own FTS5 trigram index
    (``embedding_fulltext_search``) for candidate selection, then re-ranks
    with the same Okapi-BM25 used in :func:`_hybrid_rank` so the result
    shape matches the vector path.

    The query is split into ≥3-char trigram-tokens and OR-joined for the
    FTS5 MATCH — chromadb writes the index with ``tokenize='trigram'``,
    so single-character tokens never match. When no usable token survives
    (e.g. "is a"), candidate selection falls back to the most-recent
    ``max_candidates`` rows so we still return *something* rather than
    nothing.
    """
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return _search_error_result(
            "No palace found",
            hint="Run: mempalace init <dir> && mempalace mine <dir>",
        )
    if collection_name is None:
        from .config import get_configured_collection_name

        collection_name = get_configured_collection_name()

    def _metadata_filter_sql(row_id_expr: str) -> tuple[str, list[str]]:
        from .levels import chroma_access_sql

        access_sql, access_params = chroma_access_sql(row_id_expr)
        clauses = [access_sql] if access_sql else []
        params = list(access_params)
        for key, value in (("wing", wing), ("room", room), ("source_file", source_file)):
            if not value:
                continue
            clauses.append(
                f"""
                AND EXISTS (
                    SELECT 1
                    FROM embedding_metadata mf
                    WHERE mf.id = {row_id_expr}
                      AND mf.key = ?
                      AND COALESCE(
                        mf.string_value,
                        CAST(mf.int_value AS TEXT),
                        CAST(mf.float_value AS TEXT),
                        CAST(mf.bool_value AS TEXT)
                      ) = ?
                )
                """
            )
            params.extend([key, value])
        for op, sql_bound in _window_sql_prefilters(since_dt, before_dt):
            clauses.append(
                f"""
                AND EXISTS (
                    SELECT 1
                    FROM embedding_metadata mf
                    WHERE mf.id = {row_id_expr}
                      AND mf.key = 'filed_at'
                      AND mf.string_value {op} ?
                )
                """
            )
            params.append(sql_bound)
        return "".join(clauses), params

    try:
        conn = sqlite3.connect(sqlite_read_uri(db_path), uri=True)
    except sqlite3.Error as e:
        return _search_error_result(f"sqlite open failed: {e}")

    window_active = since_dt is not None or before_dt is not None
    try:
        # FTS5 MATCH expects whitespace-separated tokens. Drop tokens
        # shorter than 3 chars (trigram tokenizer can't match them).
        tokens = [t for t in _tokenize(query) if len(t) >= 3]
        candidate_ids: list[int] = []
        use_recency_fallback = not tokens
        if tokens:
            # OR-joined tokens match anything containing ANY of them, so the
            # candidate cap has to admit the BEST matches, not the first ones
            # sqlite happens to reach. Without `ORDER BY rank` the pool is the
            # oldest N rows containing any query word, and the answer is
            # dropped before BM25 scores anything — worsening as the palace
            # grows. Same fix as ChromaBackend._lexical_search_via_sqlite,
            # which carries the full measurement.
            fts_query = " OR ".join(tokens)
            filter_sql, filter_params = _metadata_filter_sql("embedding_fulltext_search.rowid")
            try:
                rows = conn.execute(
                    f"""
                    SELECT embedding_fulltext_search.rowid
                    FROM embedding_fulltext_search
                    JOIN embeddings e ON e.id = embedding_fulltext_search.rowid
                    JOIN segments s ON e.segment_id = s.id
                    JOIN collections c ON s.collection = c.id
                    WHERE embedding_fulltext_search MATCH ?
                      AND c.name = ?
                    {filter_sql}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, collection_name, *filter_params, max_candidates),
                ).fetchall()
                candidate_ids = [r[0] for r in rows]
            except sqlite3.Error:
                # FTS5 tokenizer mismatch or syntax error — fall through
                # to the recency-window selector below.
                logger.debug("FTS5 MATCH failed; using recency fallback", exc_info=True)
                use_recency_fallback = True

        if not candidate_ids and use_recency_fallback:
            # No usable FTS tokens, or FTS itself failed — pull the most
            # recent rows for the drawers segment so we can BM25-rank
            # something rather than return empty-handed. A clean FTS miss
            # must stay empty, especially after wing/room filtering, because
            # recency fallback would return unrelated scoped drawers.
            # Wrapped in try/except because the schema may differ on legacy
            # palaces (older chromadb without ``created_at``, missing
            # ``segments`` rows after partial restore, etc.); on schema
            # mismatch we fall back to ordering by primary-key id and finally
            # to an empty result rather than letting search raise.
            try:
                filter_sql, filter_params = _metadata_filter_sql("e.id")
                rows = conn.execute(
                    f"""
                    SELECT e.id
                    FROM embeddings e
                    JOIN segments s ON e.segment_id = s.id
                    JOIN collections c ON s.collection = c.id
                    WHERE c.name = ?
                    {filter_sql}
                    ORDER BY e.created_at DESC
                    LIMIT ?
                    """,
                    (collection_name, *filter_params, max_candidates),
                ).fetchall()
                candidate_ids = [r[0] for r in rows]
            except sqlite3.Error:
                logger.debug(
                    "recency-window query failed; trying id-ordered fallback",
                    exc_info=True,
                )
                try:
                    filter_sql, filter_params = _metadata_filter_sql("e.id")
                    rows = conn.execute(
                        f"""
                        SELECT e.id
                        FROM embeddings e
                        JOIN segments s ON e.segment_id = s.id
                        JOIN collections c ON s.collection = c.id
                        WHERE c.name = ?
                        {filter_sql}
                        ORDER BY e.id DESC
                        LIMIT ?
                        """,
                        (collection_name, *filter_params, max_candidates),
                    ).fetchall()
                    candidate_ids = [r[0] for r in rows]
                except sqlite3.Error:
                    logger.debug("id-ordered fallback also failed", exc_info=True)
                    candidate_ids = []

        # A full candidate page means rows beyond it never got a chance to
        # match the window — mirror the vector path's truncation honesty
        # (``date_filter_pool_truncated``) instead of a silently thin result.
        window_pool_truncated = window_active and len(candidate_ids) >= max_candidates

        if not candidate_ids:
            return {
                "query": query,
                "filters": {"wing": wing, "room": room, "source_file": source_file},
                "total_before_filter": 0,
                "results": [],
                "fallback": "bm25_only_via_sqlite",
            }

        placeholders = ",".join(["?"] * len(candidate_ids))
        meta_rows = conn.execute(
            f"""
            SELECT m.id, e.embedding_id, m.key, m.string_value, m.int_value
            FROM embedding_metadata AS m
            JOIN embeddings AS e ON e.id = m.id
            WHERE m.id IN ({placeholders})
            """,
            candidate_ids,
        ).fetchall()
        # NOTE (3.7.1 merge): our second "SELECT id, embedding_id" lookup used
        # to live here, mapping internal integer ids to backend record ids so
        # BM25-only hits carried the same public drawer_id as vector hits.
        # Upstream's rewritten query above already selects e.embedding_id and
        # carries it as _stored_drawer_id, so the extra round-trip is fully
        # superseded — same drawer_id, one query instead of two.
    finally:
        conn.close()

    # Group metadata rows into per-drawer dicts.
    drawers: dict[int, dict] = {}
    for emb_id, stored_drawer_id, key, sval, ival in meta_rows:
        d = drawers.setdefault(
            emb_id,
            {
                "_id": emb_id,
                "_stored_drawer_id": stored_drawer_id,
                "metadata": {},
                "text": "",
            },
        )
        if key == "chroma:document":
            d["text"] = sval or ""
        else:
            d["metadata"][key] = sval if sval is not None else ival

    # Apply wing/room filters in Python (FTS5 candidates may include
    # entries from other wings).
    candidates = []
    for d in drawers.values():
        meta = d["metadata"]
        if wing and meta.get("wing") != wing:
            continue
        if room and meta.get("room") != room:
            continue
        if source_file and meta.get("source_file") != source_file:
            continue
        if window_active and not filed_at_in_window(meta.get("filed_at"), since_dt, before_dt):
            continue
        full_source = meta.get("source_file", "") or ""
        candidates.append(
            {
                "drawer_id": _result_drawer_id(meta, d["_stored_drawer_id"]),
                "text": d["text"],
                "wing": meta.get("wing", "unknown"),
                "room": meta.get("room", "unknown"),
                "source_file": Path(full_source).name if full_source else "?",
                "source_path": full_source,
                "created_at": meta.get("filed_at", "unknown"),
                "authored_at": meta.get("authored_at", meta.get("filed_at", "unknown")),
                # No vector distance available in BM25-only mode.
                "similarity": None,
                "distance": None,
                "matched_via": "bm25_sqlite",
                # Internal: full path + chunk_index let callers (notably
                # candidate_strategy="union") dedupe at chunk granularity
                # rather than basename — two files in different directories
                # may share a basename, and one source_file is split across
                # multiple chunks. Stripped before this helper returns.
                "_source_file_full": full_source,
                "_chunk_index": meta.get("chunk_index"),
            }
        )

    # Local BM25 over the candidate set.
    docs = [c["text"] for c in candidates]
    bm25_raw = _bm25_scores(query, docs, stop_words=stop_words)
    max_bm25 = max(bm25_raw) if bm25_raw else 0.0
    for c, raw in zip(candidates, bm25_raw):
        c["bm25_score"] = round(raw, 3)
        c["_score"] = (raw / max_bm25) if max_bm25 > 0 else 0.0
    candidates.sort(key=lambda c: c["_score"], reverse=True)
    hits = _dedupe_by_drawer_id(candidates)[:n_results]
    for h in hits:
        h.pop("_score", None)
        # Strip internal fields by default so the public BM25-only fallback
        # response stays clean. Callers that need chunk-precise dedup
        # (notably the union-merge path) opt in via _include_internal.
        if not _include_internal:
            h.pop("_source_file_full", None)
            h.pop("_chunk_index", None)

    result = {
        "query": query,
        "filters": {"wing": wing, "room": room, "source_file": source_file},
        "total_before_filter": len(candidates),
        "results": hits,
        "fallback": "bm25_only_via_sqlite",
        "fallback_reason": "vector_search_disabled",
    }
    if window_pool_truncated:
        result["date_filter_pool_truncated"] = True
    return result


# Floor on how many lexical candidates to pull when the archive is in play.
#
# The archive dominates the lexical lane even harder than the vector one:
# measured 2026-08-08, 27 of the top 30 FTS hits and 90% of the top 400 were
# `sessions` rows. Asking for n*3 therefore bought ~3 curated candidates and
# the demotion downstream had nothing to promote.
#
# Over-fetching is close to free here, which is what makes this the right
# lever rather than a filtered query: FTS cost is flat in n — 88ms at n=30 and
# 87ms at n=500 on this 173k-drawer palace — because the work is the index
# scan, not the row count. The obvious alternative, excluding the archive in
# the query itself, costs 1,188ms: chromadb's metadata filter is an EXISTS
# subquery per row and there is no index for it.
_LEXICAL_CANDIDATE_FLOOR = 300

# Floor on how many vector candidates to fetch when the archive is in play —
# the vector-lane sibling of _LEXICAL_CANDIDATE_FLOOR, and the fix for the
# demotion ordering gap agent-03 flagged (2026-08-08): the archive demotion
# runs on the candidate pool, but with a fetch of only n*3 (=15) chunks the
# pool was ~90% sessions rows, so a curated drawer at vector rank 16+ was cut
# before the demotion could promote it and could only re-enter through the
# lexical floor. 60 chunks ≈ the reranker's widened fetch, keeps HNSW cost
# trivial, and gives the demotion actual curated candidates to work with.
_VECTOR_CANDIDATE_FLOOR = 60


def _vector_candidate_count(n_results: int) -> int:
    """How many vector-lane chunks to fetch for the rank pool.

    Same shape as :func:`_lexical_candidate_count`: floored at
    ``_VECTOR_CANDIDATE_FLOOR`` while the archive mechanism is on, so the
    demotion has curated candidates to promote, proportional (n*3) when it
    is disabled. When the second-stage reranker is enabled the fetch is
    additionally widened so its pool holds ~MAX_RERANK_POOL distinct
    drawers even after chunk dedup.

    The floor applies to wing-scoped searches too (until 2026-11-26 it did
    not). Since the wings split a project wing holds that project's
    transcripts, so it is crowded exactly like the unscoped palace. And a
    pool that grows with ``n_results`` moves the ranking:
    :func:`_hybrid_rank` normalises BM25 and imputes the missing vector
    similarity relative to the pool, so a filtered search ranked differently
    at k=10 and k=20. Chris, 2026-08-28: search rank must be stable under
    the requested result count (follow-up 072be8cb).
    """
    proportional = n_results * 3
    if archive_wings():
        proportional = max(proportional, _VECTOR_CANDIDATE_FLOOR)
    if rerank_enabled():
        proportional = max(proportional, MAX_RERANK_POOL * 2)
    return proportional


def _lexical_candidate_count(n_results: int) -> int:
    """How many lexical candidates to fetch.

    The floor applies whenever the archive mechanism is on, wing-scoped or
    not; see :func:`_vector_candidate_count` for why the scoped path needs
    it too.
    """
    proportional = n_results * 3
    if not archive_wings():
        return proportional
    return max(proportional, _LEXICAL_CANDIDATE_FLOOR)


def _merge_bm25_union_candidates(
    hits: list,
    drawers_col,
    query: str,
    wing: str,
    room: str,
    n_results: int,
    max_distance: float = 0.0,
    source_file: str = None,
    stop_words: frozenset = frozenset(),
    since_dt=None,
    before_dt=None,
    kind=None,
) -> None:
    """Append top-K backend lexical candidates into ``hits`` in place.

    Used by ``search_memories(..., candidate_strategy="union")`` to widen
    the rerank pool's *source* (not just its size) — vector-only candidate
    selection skips docs whose embeddings are far from the query even when
    BM25 signal is strong.

    Dedup is chunk-precise: the key is ``(_source_file_full, _chunk_index)``
    so two files sharing a basename in different directories don't collide,
    and a vector hit on chunk N of a file doesn't block BM25 from
    contributing chunk M of the same file. Falls back to ``source_file``
    only when full-path/chunk metadata is absent.

    BM25-only additions carry ``distance=None`` so ``_hybrid_rank`` scores
    them on BM25 contribution alone, and ``matched_via="bm25_backend"`` so a
    caller can tell which lane found them.

    ``max_distance`` bounds the VECTOR lane only (changed 2026-08-08). This
    used to skip the lexical lane entirely whenever a threshold was set,
    which meant it never ran for any default caller — the CLI and tool paths
    both pass ``max_distance=1.5``. The cost of that was a drawer whose first
    chunk contains the query words verbatim being unfindable: mempalace's own
    roadmap, 306th of 173k by embedding distance because its opening chunk is
    mostly drawer IDs, yet rank 3 lexically. A lexical hit has no vector
    distance to compare, so it cannot satisfy a vector threshold and cannot
    meaningfully violate one either; it is admitted on lexical relevance, which
    is a different and equally valid signal. The threshold still does its real
    job, which is keeping distant *vector* matches out.

    Returns ``"ok"`` or ``"failed"`` so the caller can surface a degraded
    (vector-only) search instead of hiding it. The lexical lane was
    silently off for months, three different ways at once; a lane that
    dies must at least say so.
    """
    # ``kind`` (two-list search) restricts the lane to one kind's rows, so
    # the lexical floor is spent on that list's candidates.
    where = _and_where(
        build_where_filter(wing, room, source_file), kind_where(kind) if kind else None
    )
    try:
        lexical = drawers_col.lexical_search(
            query=query,
            n_results=_lexical_candidate_count(n_results),
            where=where or None,
        )
    except UnsupportedCapabilityError:
        raise
    except Exception:
        # WARNING, not debug: this degrades search quality for the caller
        # (vector-only results) and must be visible in logs.
        logger.warning("candidate_strategy=union: lexical fetch failed", exc_info=True)
        return "failed"

    bm25_extra = []
    for hit in lexical.hits:
        meta = hit.metadata or {}
        # The window applies to every candidate source; a lexically strong
        # drawer outside [since, before) must not enter through this side
        # door (the vector-path candidates are filtered upstream).
        if (since_dt is not None or before_dt is not None) and not filed_at_in_window(
            meta.get("filed_at"), since_dt, before_dt
        ):
            continue
        full_source = meta.get("source_file", "") or ""
        bm25_extra.append(
            {
                "drawer_id": _result_drawer_id(meta, hit.id),
                "text": hit.document or "",
                "wing": meta.get("wing", "unknown"),
                "room": meta.get("room", "unknown"),
                "source_file": Path(full_source).name if full_source else "?",
                "source_path": full_source,
                "created_at": meta.get("filed_at", "unknown"),
                "authored_at": meta.get("authored_at", meta.get("filed_at", "unknown")),
                "similarity": None,
                "distance": None,
                "effective_distance": None,
                "closet_boost": 0.0,
                "matched_via": "bm25_backend",
                "bm25_score": round(float(hit.score), 3),
                "_source_file_full": full_source,
                "_chunk_index": meta.get("chunk_index"),
                "_ingest_mode": meta.get("ingest_mode"),
            }
        )

    def _dedup_key(entry: dict):
        full = entry.get("_source_file_full")
        ci = entry.get("_chunk_index")
        if full and ci is not None:
            return (full, ci)
        # Fall back to basename only when richer metadata is missing —
        # avoids silently dropping candidates on legacy data while still
        # giving chunk-precise dedup whenever the metadata is present.
        return entry.get("source_file")

    seen = {_dedup_key(h) for h in hits}
    for bh in bm25_extra:
        key = _dedup_key(bh)
        if not key or key == "?" or key in seen:
            continue
        bh["distance"] = None
        bh["effective_distance"] = None
        bh["closet_boost"] = 0.0
        hits.append(bh)
        seen.add(key)
    return "ok"


def _candidate_pool_size(n_results: int, date_window_active: bool) -> int:
    """Rerank-pool size for the drawer vector query.

    Without a date window this is the historical ``n_results * 3``
    over-fetch. With one, the window filters the pool AFTER retrieval
    (ChromaDB rejects string operands for ``$gte``/``$lt``, so ``filed_at``
    can't be range-filtered server-side), and a narrow window over a large
    palace would starve a 3x pool even though matching drawers exist —
    recall is the design requirement. Widen to ``n_results * 15``, capped
    at 500 (the ceiling the filter-fallback path already uses) — except
    the pool never drops below ``n_results`` itself, or an oversized
    request could return fewer rows than an unfiltered query would.
    ``date_filter_pool_truncated`` in the response flags a full pool so a
    capped result is never silent.
    """
    if not date_window_active:
        return n_results * 3
    return max(min(n_results * 15, 500), n_results)


# Strategy dispatch — keeps search_memories' branch count under the
# project's complexity ceiling (C901 max-complexity=25). New strategies
# register here.
_CANDIDATE_MERGERS = {
    "vector": None,  # vector candidates only
    "union": _merge_bm25_union_candidates,
}

# What a caller gets when it does not choose. "union" — vector candidates plus
# lexical ones — because vector-only retrieval cannot find a drawer whose
# embedding is poor even when its text matches the query word for word, and
# BM25 was only ever re-ranking what vector had already chosen.
#
# The difference between this and asking for "union" explicitly is failure
# handling: a backend without lexical search degrades to vector-only here,
# silently, while an explicit request still raises. Nobody should lose search
# because they took the default on a backend that cannot do half of it.
DEFAULT_CANDIDATE_STRATEGY = "union"


def _validate_candidate_strategy(strategy: str) -> None:
    """Raise ``ValueError`` for unknown strategies.

    Called eagerly at the top of ``search_memories`` so invalid values
    fail consistently regardless of whether the call routes through the
    vector path, the BM25-only fallback, or returns an early error dict.
    """
    if strategy not in _CANDIDATE_MERGERS:
        raise ValueError(
            f"candidate_strategy must be one of {tuple(_CANDIDATE_MERGERS)}, got {strategy!r}"
        )


def _resolve_candidate_strategy(candidate_strategy) -> tuple:
    """Return ``(strategy, was_explicit)``, validating the strategy.

    ``None`` means the caller did not choose, which selects
    ``DEFAULT_CANDIDATE_STRATEGY`` and marks the choice implicit so an
    unsupported backend degrades instead of erroring.
    """
    explicit = candidate_strategy is not None
    strategy = candidate_strategy if explicit else DEFAULT_CANDIDATE_STRATEGY
    _validate_candidate_strategy(strategy)
    return strategy, explicit


def _apply_candidate_strategy(
    strategy: str,
    hits: list,
    drawers_col,
    query: str,
    wing: str,
    room: str,
    n_results: int,
    max_distance: float = 0.0,
    source_file: str = None,
    since_dt=None,
    before_dt=None,
    kind=None,
) -> "str | None":
    """Dispatch to the registered merger for ``strategy``.

    Strategy validity is assumed (``_validate_candidate_strategy`` runs
    earlier); ``"vector"`` is a no-op returning ``None``. Union returns the
    merger's lane status (``"ok"`` / ``"failed"``).
    """
    merger = _CANDIDATE_MERGERS[strategy]
    if merger is None:
        return None
    return merger(
        hits,
        drawers_col,
        query,
        wing,
        room,
        n_results,
        max_distance=max_distance,
        source_file=source_file,
        since_dt=since_dt,
        before_dt=before_dt,
        kind=kind,
    )


RERANK_BLEND_ENV = "MEMPALACE_RERANK_BLEND"
RERANK_BLEND_DEFAULT = 0.5


def _rerank_blend_weight() -> float:
    """Weight of the rerank signal in the blended score, in [0, 1].

    0 ignores the reranker entirely, 1 reproduces the old (measured
    harmful) sort-by-rerank-alone behavior. Out-of-range or unparseable
    values fall back to the default rather than silently disabling.
    """
    raw = os.environ.get(RERANK_BLEND_ENV, "").strip()
    if not raw:
        return RERANK_BLEND_DEFAULT
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %.2f", RERANK_BLEND_ENV, raw, RERANK_BLEND_DEFAULT)
        return RERANK_BLEND_DEFAULT
    if not 0.0 <= value <= 1.0:
        logger.warning(
            "%s=%r out of range [0, 1]; using %.2f", RERANK_BLEND_ENV, raw, RERANK_BLEND_DEFAULT
        )
        return RERANK_BLEND_DEFAULT
    return value


def _minmax_norm(values: list) -> list:
    """Min-max normalize to [0, 1]; a constant list maps to all zeros."""
    lo, hi = min(values), max(values)
    if hi - lo <= 1e-12:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def _blend_rerank(query: str, hits: list, demote: bool = True) -> list:
    """Second-stage rerank as a BLENDED signal, never a replacement.

    The original reranker sorted the pool by raw bi-encoder cosine alone,
    discarding both the fused vector+BM25 score and the archive demotion.
    Measured on the 300-case eval (2026-08-08) it made recall worse:
    R@5 0.907→0.847, MRR 0.809→0.687, hurt 20 cases / rescued 2.

    Here instead: min-max normalize the rerank cosine and the PRE-demotion
    fused score within the pool (making the two scales commensurable),
    combine them at ``MEMPALACE_RERANK_BLEND`` (default 0.5), then re-apply
    the archive demotion multiplier to the blended score — so turning the
    reranker on can no longer un-demote the archive. Hits beyond
    MAX_RERANK_POOL keep first-stage order behind the pool. Fail-soft: if
    scoring fails, first-stage order is returned untouched.
    """
    pool = hits[:MAX_RERANK_POOL]
    tail = hits[MAX_RERANK_POOL:]
    if not annotate_rerank_scores(query, pool):
        return hits
    rerank_norm = _minmax_norm([h["rerank_score"] for h in pool])
    fused_norm = _minmax_norm([h.get("_fused_raw", 0.0) for h in pool])
    weight = _rerank_blend_weight()
    archive = archive_wings() if demote else set()
    penalty = archive_rank_penalty()
    scored = []
    for h, rr, fu in zip(pool, rerank_norm, fused_norm):
        blended = weight * rr + (1.0 - weight) * fu
        if penalty < 1.0 and _is_archive_hit(h, archive):
            blended *= penalty
        scored.append((blended, h))
    scored.sort(
        key=lambda pair: (
            pair[0],
            pair[1].get("authored_at") or pair[1].get("metadata", {}).get("authored_at") or "",
        ),
        reverse=True,
    )
    return [h for _, h in scored] + tail


def _finalize_candidate_hits(
    *,
    candidate_strategy: str,
    hits: list,
    drawers_col,
    query: str,
    wing: str,
    room: str,
    n_results: int,
    max_distance: float,
    source_file: str = None,
    strategy_was_explicit: bool = True,
    stop_words: frozenset = frozenset(),
    since_dt=None,
    before_dt=None,
    kind=None,
    demote: bool = True,
) -> tuple:
    """Returns ``(hits, error, lexical_lane)`` — ``lexical_lane`` is
    ``"ok"`` / ``"failed"`` / ``"unsupported"`` when the union lane was in
    play, ``None`` for pure-vector strategies.

    ``kind`` restricts the lexical lane to that kind and drops any candidate
    of the other kind before ranking, whatever path brought it in (the
    filter-fallback query post-filters wing/room/source_file only).
    ``demote=False`` ranks without the archive demotion. Every returned hit
    carries ``kind``."""
    try:
        lexical_lane = _apply_candidate_strategy(
            candidate_strategy,
            hits,
            drawers_col,
            query,
            wing,
            room,
            n_results,
            max_distance=max_distance,
            source_file=source_file,
            since_dt=since_dt,
            before_dt=before_dt,
            kind=kind,
        )
    except UnsupportedCapabilityError:
        if not strategy_was_explicit:
            # Took the default on a backend without lexical search: use the
            # vector candidates we already have rather than failing the search.
            logger.debug("lexical lane unavailable on this backend; vector candidates only")
            lexical_lane = "unsupported"
        else:
            # Three-tuple, not upstream's two: _finalize_candidate_hits also
            # reports lexical_lane so a degraded search is observable in the
            # response envelope rather than silent.
            return (
                [],
                _search_error_result(
                    "candidate_strategy='union' requires a backend with lexical_search support",
                    unsupported_capability="supports_lexical_search",
                    hint=(
                        "Use candidate_strategy='vector' or select a backend "
                        "that supports lexical search."
                    ),
                ),
                "unsupported",
            )

    if kind is not None:
        hits = [h for h in hits if kind_of(h.get("_ingest_mode")) == kind]
    ranked = _hybrid_rank(
        hits,
        query,
        metric=_metric_for_collection(drawers_col),
        stop_words=stop_words,
        demote=demote,
    )
    # Optional second-stage rerank on the deduped pool (opt-in, local,
    # fail-soft — see mempalace/rerank.py). Blended with the fused score,
    # never a replacement for it; see _blend_rerank. Then the final cut.
    deduped = _dedupe_by_drawer_id(ranked)
    if rerank_enabled():
        deduped = _blend_rerank(query, deduped, demote=demote)
    hits = deduped[:n_results]
    for h in hits:
        h["kind"] = kind or kind_of(h.get("_ingest_mode"))
        h.pop("_sort_key", None)
        h.pop("_source_file_full", None)
        h.pop("_chunk_index", None)
        h.pop("_parent_drawer_id", None)
        h.pop("_ingest_mode", None)
        h.pop("_fused_raw", None)
        h.pop("_fused_score", None)
    return hits, None, lexical_lane


def _search_error_result(error: str, **extra) -> dict:
    """Error envelope for programmatic search callers.

    Always includes ``results: []`` so callers can safely index
    ``result["results"]`` without a KeyError when the palace failed to
    open or the query raised mid-flight (Windows CI flake surface).
    """
    out = {"error": error, "results": []}
    out.update(extra)
    return out


def _backend_mismatch_result(error: BackendMismatchError) -> dict:
    return _search_error_result(
        "Backend mismatch",
        details=str(error),
        hint="Select the matching backend or use a fresh palace directory.",
    )


def _unknown_backend_result(error: KeyError) -> dict:
    return _search_error_result(
        "Unknown backend",
        details=str(error),
        hint="Check MEMPALACE_BACKEND or the configured backend name.",
    )


def _search_result_envelope(
    *,
    query: str,
    wing,
    room,
    source_file,
    since,
    before,
    hits: list,
    candidates_fetched: int,
    pool_size: int,
    date_window_active: bool,
    lexical_lane=None,
    pool_truncated=None,
) -> dict:
    """Assemble the ``search_memories`` response dict.

    When a date window is active and the widened candidate pool came back
    full, drawers beyond the pool never got a chance to match the window —
    ``date_filter_pool_truncated`` flags it so a thin result under a date
    filter is never mistaken for "that's all there was".

    ``lexical_lane`` is included only when the union lane was in play
    ("ok" / "failed" / "unsupported"), so a search degraded to vector-only is
    observable rather than silent — the lexical lane was off for months, three
    different ways at once, and nothing said so. (Ours; this field was carried
    over when the 3.7.1 merge adopted upstream's envelope name.)
    """
    result = {
        "query": query,
        "filters": {
            "wing": wing,
            "room": room,
            "source_file": source_file,
            "since": since,
            "before": before,
        },
        "total_before_filter": candidates_fetched,
        "results": hits,
    }
    # ``pool_truncated`` (two-list search) is decided per list by the caller,
    # since each list has its own pool; otherwise compare the one pool.
    if pool_truncated is None:
        pool_truncated = date_window_active and candidates_fetched >= pool_size
    if pool_truncated:
        result["date_filter_pool_truncated"] = True
    if lexical_lane is not None:
        result["lexical_lane"] = lexical_lane
    return result


def _window_and_fallback_gate(
    since,
    before,
    vector_disabled: bool,
    *,
    query: str,
    palace_path: str,
    wing,
    room,
    n_results: int,
    collection_name,
    source_file,
    stop_words: frozenset = frozenset(),
):
    """Front gate for ``search_memories``: parse the window, route the fallback.

    Returns ``(since_dt, before_dt, active, short_circuit)``.
    ``short_circuit`` is a complete response to return verbatim — the
    ``{"error": ...}`` payload for an invalid/inverted window, or the
    BM25-only fallback result when ``vector_disabled`` is set — and ``None``
    when the vector path should proceed. Extracted so the window plumbing
    doesn't push ``search_memories`` over the C901 complexity ceiling.
    """
    try:
        since_dt, before_dt = parse_window(since, before)
    except ValueError as e:
        return None, None, False, {"error": str(e)}
    active = since_dt is not None or before_dt is not None
    if vector_disabled:
        return (
            since_dt,
            before_dt,
            active,
            _vector_disabled_with_window(
                query=query,
                palace_path=palace_path,
                wing=wing,
                room=room,
                n_results=n_results,
                collection_name=collection_name,
                source_file=source_file,
                since=since,
                before=before,
                since_dt=since_dt,
                before_dt=before_dt,
                stop_words=stop_words,
            ),
        )
    return since_dt, before_dt, active, None


def _candidate_out_of_scope(dist, meta, max_distance, since_dt, before_dt) -> bool:
    """True when a drawer candidate fails the distance or date-window gate.

    Distance is checked on the raw value before rounding to avoid precision
    loss (pre-existing behavior); the date window applies whenever a bound
    is set, with the shared ``[since, before)`` semantics.
    """
    if max_distance > 0.0 and dist > max_distance:
        return True
    if (since_dt is not None or before_dt is not None) and not filed_at_in_window(
        meta.get("filed_at"), since_dt, before_dt
    ):
        return True
    return False


def _vector_disabled_with_window(
    *,
    query: str,
    palace_path: str,
    wing: str,
    room: str,
    n_results: int,
    collection_name: str,
    source_file: str,
    since: str,
    before: str,
    since_dt,
    before_dt,
    stop_words: frozenset = frozenset(),
) -> dict:
    """Run the BM25-only route and echo the raw window strings.

    The fallback helper takes parsed bounds; the caller's raw ``since``/
    ``before`` strings are stitched into the ``filters`` envelope here so
    both search paths report the same shape.
    """
    result = _vector_disabled_search(
        query=query,
        palace_path=palace_path,
        wing=wing,
        room=room,
        n_results=n_results,
        collection_name=collection_name,
        source_file=source_file,
        since_dt=since_dt,
        before_dt=before_dt,
        stop_words=stop_words,
    )
    if "filters" in result:
        result["filters"]["since"] = since
        result["filters"]["before"] = before
    return result


def _vector_disabled_search(
    *,
    query: str,
    palace_path: str,
    wing: str,
    room: str,
    n_results: int,
    collection_name: str,
    source_file: str = None,
    stop_words: frozenset = frozenset(),
    since_dt=None,
    before_dt=None,
) -> dict:
    try:
        backend_name = resolve_backend_name(palace_path)
    except BackendMismatchError as e:
        return _backend_mismatch_result(e)
    except KeyError as e:
        return _unknown_backend_result(e)
    if backend_name != "chroma":
        return _search_error_result(
            "vector_disabled fallback is Chroma-only",
            unsupported_capability="chroma_hnsw_fallback",
            backend=backend_name,
            hint="Disable vector_disabled for non-Chroma backends.",
        )
    return _bm25_only_via_sqlite(
        query,
        palace_path,
        wing=wing,
        room=room,
        source_file=source_file,
        n_results=n_results,
        collection_name=collection_name,
        stop_words=stop_words,
        since_dt=since_dt,
        before_dt=before_dt,
    )


def _open_search_collection(palace_path: str, collection_name: str):
    try:
        # read_only=True is the single most load-bearing use of the flag in the
        # tree: this is the one funnel every search opens through — the memp
        # CLI, the :4109 read API, the session hooks and the cron fleet. Since
        # upstream c6e8783 a non-read-only open runs _init_schema inside
        # mine_palace_lock, so without this every search started during a mine
        # raises MineAlreadyRunning before reading a byte.
        return (
            get_collection(
                palace_path,
                collection_name=collection_name,
                create=False,
                read_only=True,
            ),
            None,
        )
    except BackendMismatchError as e:
        return None, _backend_mismatch_result(e)
    except KeyError as e:
        return None, _unknown_backend_result(e)
    except (CollectionNotInitializedError, PalaceNotFoundError) as e:
        logger.error("No palace found at %s: %s", palace_path, e)
        return None, _search_error_result(
            "No palace found",
            hint="Run: mempalace init <dir> && mempalace mine <dir>",
        )
    except BackendError as e:
        logger.error("Backend error opening palace at %s: %s", palace_path, e)
        return None, _search_error_result(
            "Backend error",
            details=str(e),
            hint="Check the selected backend configuration and availability.",
        )
    except Exception as e:
        logger.error("No palace found at %s: %s", palace_path, e)
        return None, _search_error_result(
            "No palace found",
            hint="Run: mempalace init <dir> && mempalace mine <dir>",
        )


ARCHIVE_WINGS_ENV = "MEMPALACE_ARCHIVE_WINGS"
ARCHIVE_WINGS_DEFAULT = "sessions"


# Section headings the human CLI prints above each list.
_LIST_HEADINGS = {CURATED: "Saved notes", TRANSCRIPT: "From transcripts"}

SEARCH_LAYOUT_ENV = "MEMPALACE_SEARCH_LAYOUT"
SEARCH_LAYOUT_TWO = "two-list"
SEARCH_LAYOUT_ONE = "one"
_warned_layouts: set = set()


def search_layout() -> str:
    """How ``search_memories`` answers: two lists (default) or one.

    ``"two-list"``: a curated list, then a transcript list, each fetched and
    ranked alone, each up to ``n_results`` long (fork delta: two-list search;
    mp-searchrev 2026-11-26 measured real-query curated R@10 0.86 -> 0.89 and
    transcript R@10 0.46 -> 0.72 against the one blended list).

    ``"one"``: the single blended list with the archive demotion, as before
    2026-11-27. Set ``MEMPALACE_SEARCH_LAYOUT=one`` to roll back without a
    deploy. An empty ``MEMPALACE_ARCHIVE_WINGS`` turns the whole mechanism off
    and also means one list (flat, no demotion, no floors).
    """
    raw = os.environ.get(SEARCH_LAYOUT_ENV, "").strip().lower()
    if raw in ("one", "1", "single", "blended"):
        return SEARCH_LAYOUT_ONE
    if raw and raw not in ("two", "2", "two-list") and raw not in _warned_layouts:
        _warned_layouts.add(raw)  # once per value, not once per search
        logger.warning("Invalid %s=%r; using %s", SEARCH_LAYOUT_ENV, raw, SEARCH_LAYOUT_TWO)
    if not archive_wings():
        return SEARCH_LAYOUT_ONE
    return SEARCH_LAYOUT_TWO


def _and_where(where, extra):
    """``where`` AND ``extra``; either may be empty."""
    if not extra:
        return where or None
    if not where:
        return extra
    return {"$and": [where, extra]}


def archive_wings() -> set:
    """Wings holding auto-mined transcript backup rather than curated memory.

    The palace stores two different things in one index. Curated drawers are
    written deliberately — decisions, roadmaps, follow-ups, gotchas. Archive
    drawers are whole conversation transcripts, mined automatically, and they
    exist so nothing is lost on the ~half of sessions that never get a
    deliberate save. Both are verbatim and neither may ever be destroyed.

    They are not equally *relevant*, and treating them as one corpus is what
    degraded recall here: the archive outgrew the curated layer 3:1 and then
    crowded it out of every candidate pool.

    Set ``MEMPALACE_ARCHIVE_WINGS`` to a comma-separated list to change the
    set, or to an empty string to disable the whole mechanism and restore a
    single flat corpus. While the set is non-empty, transcripts are archive
    in every wing as well (:func:`_is_archive_hit`); the wing list only adds
    to that, it cannot exempt them.

    Under two-list search (the default layout, :func:`search_layout`) the
    wing list does nothing but switch the mechanism on (non-empty) or off
    (empty): kind is provenance alone (``mempalace/drawer_kind.py``), so a
    drawer in an archive wing without a transcript ``ingest_mode`` is in the
    curated list. On the Mini every ``sessions`` drawer is ``convos`` or
    ``registry`` (2026-11-27). The wing list still applies to the demotion of
    ``MEMPALACE_SEARCH_LAYOUT=one``.
    """
    raw = os.environ.get(ARCHIVE_WINGS_ENV)
    if raw is None:
        raw = ARCHIVE_WINGS_DEFAULT
    return {name.strip() for name in raw.split(",") if name.strip()}


# Producers whose drawers are transcripts: the convo miner and the sweeper.
ARCHIVE_INGEST_MODES = frozenset({"convos", "sweep"})


def _is_archive_hit(hit: dict, archive: set) -> bool:
    """Whether a candidate is archive (demoted) rather than curated memory.

    Archive is a matter of provenance, not of wing. A drawer counts when it
    sits in an archive wing OR was mined from a conversation transcript
    (``ingest_mode`` in :data:`ARCHIVE_INGEST_MODES`, carried on each
    candidate as ``_ingest_mode``).
    Wing alone stopped working on 2026-10-19: the wings split moved ~180k
    transcript drawers out of ``sessions`` into their project wings, and every
    transcript mined since is filed there directly. By 2026-11-26 365k of the
    palace's 411k drawers were transcripts and none was demoted, so curated
    drawers lost the top 10 to them, filtered and unfiltered alike.

    An empty archive set (``MEMPALACE_ARCHIVE_WINGS=""``) still turns the
    whole mechanism off, transcripts included.
    """
    if not archive:
        return False
    return hit.get("wing") in archive or hit.get("_ingest_mode") in ARCHIVE_INGEST_MODES


ARCHIVE_PENALTY_ENV = "MEMPALACE_ARCHIVE_RANK_PENALTY"
ARCHIVE_PENALTY_DEFAULT = 0.75


def archive_rank_penalty() -> float:
    """Score multiplier applied to archive candidates (:func:`_is_archive_hit`).

    1.0 disables it.

    A multiplier rather than a filter or a hard tier, deliberately. A hard tier
    ("curated always outranks archive") is easy to justify against the golden
    set — every golden target is a curated drawer — but the golden set cannot
    observe the harm, because it has no case whose right answer lives in a
    transcript. A multiplier degrades gracefully instead: the archive keeps
    competing and still wins when it is clearly better.

    Unparseable or out-of-range values fall back to the default rather than
    silently disabling the mechanism.
    """
    raw = os.environ.get(ARCHIVE_PENALTY_ENV, "").strip()
    if not raw:
        return ARCHIVE_PENALTY_DEFAULT
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using %.2f", ARCHIVE_PENALTY_ENV, raw, ARCHIVE_PENALTY_DEFAULT
        )
        return ARCHIVE_PENALTY_DEFAULT
    if not 0.0 < value <= 1.0:
        logger.warning(
            "%s=%r out of range (0, 1]; using %.2f",
            ARCHIVE_PENALTY_ENV,
            raw,
            ARCHIVE_PENALTY_DEFAULT,
        )
        return ARCHIVE_PENALTY_DEFAULT
    return value


def _query_drawers_with_filter_fallback(
    drawers_col, dkwargs, query, n_results, wing, room, source_file=None, kind=None
):
    """Run the filtered drawer query, falling back to an unfiltered query plus a
    Python-side post-filter when ChromaDB raises on the filtered query.

    A ChromaDB HNSW/SQLite index mismatch makes filtered queries fail with
    "Error finding id" even when unfiltered search works fine — it happens when
    drawers are ingested via two different paths (e.g. bulk import vs MCP tool
    calls), leaving the vector index inconsistent with the metadata store. We
    retry unfiltered (over-fetching) and re-apply the wing/room/source_file filter in Python.
    See #1245 / #1035.
    """
    where = dkwargs.get("where")
    try:
        return drawers_col.query(**dkwargs)
    except Exception as filter_err:
        if not where:
            raise
        logger.warning(
            "Filtered search failed (%s); falling back to unfiltered + post-filter",
            filter_err,
        )
        raw = drawers_col.query(
            query_texts=[query],
            n_results=min(n_results * 15, 500),
            include=["documents", "metadatas", "distances"],
        )
        raw_docs = _first_or_empty(raw, "documents")
        raw_ids = _aligned_query_ids(raw, len(raw_docs))
        fids, fdocs, fmetas, fdists = [], [], [], []
        for stored_drawer_id, doc, meta, dist in zip(
            raw_ids,
            raw_docs,
            _first_or_empty(raw, "metadatas"),
            _first_or_empty(raw, "distances"),
        ):
            meta = meta or {}
            if wing and meta.get("wing") != wing:
                continue
            if room and meta.get("room") != room:
                continue
            if source_file and meta.get("source_file") != source_file:
                continue
            # Two-list search: the kind clause is part of every list's where,
            # so the fallback must apply it too.
            if kind is not None and kind_of(meta.get("ingest_mode")) != kind:
                continue
            fids.append(stored_drawer_id)
            fdocs.append(doc)
            fmetas.append(meta)
            fdists.append(dist)
            # A kind list asks for its floor (``n_results`` = vector_fetch_n
            # here); keep no more, or a full fallback pool would read as a
            # truncated date window (``pool_truncated``).
            if kind is not None and len(fids) >= n_results:
                break
        return {
            "ids": [fids],
            "documents": [fdocs],
            "metadatas": [fmetas],
            "distances": [fdists],
        }


def _assemble_search_result(
    *,
    query: str,
    wing,
    room,
    source_file,
    total_before_filter: int,
    hits: list,
    lexical_lane,
) -> dict:
    """Build the public search_memories response dict.

    ``lexical_lane`` is included only when the union lane was in play
    ("ok" / "failed" / "unsupported"), so a search degraded to vector-only
    is observable rather than silent — the lexical lane was off for months,
    three different ways at once, and nothing said so.
    """
    result = {
        "query": query,
        "filters": {"wing": wing, "room": room, "source_file": source_file},
        "total_before_filter": total_before_filter,
        "results": hits,
    }
    if lexical_lane is not None:
        result["lexical_lane"] = lexical_lane
    return result


def search_memories(
    query: str,
    palace_path: str,
    wing: str = None,
    room: str = None,
    source_file: str = None,
    since: str = None,
    before: str = None,
    n_results: int = 5,
    max_distance: float = 0.0,
    vector_disabled: bool = False,
    candidate_strategy: str = None,
    collection_name: str = None,
    lang: Optional[str] = None,
) -> dict:
    """Programmatic search — returns a dict instead of printing.

    Used by the MCP server and other callers that need data.

    Args:
        query: Natural language search query.
        palace_path: Path to the ChromaDB palace directory.
        wing: Optional wing filter.
        room: Optional room filter.
        source_file: Optional exact source_file filter. Matches the full
            stored source_file value verbatim (#1815).
        since: Optional inclusive ISO date/datetime lower bound on a
            drawer's ``filed_at`` (ingest time, the ``created_at`` shown in
            results) — ``[since, before)`` window semantics shared with
            ``list_drawers`` (#1128): wall-clock naive comparison, drawers
            with missing/unparseable ``filed_at`` excluded while a bound is
            active. Filtering happens after retrieval (ChromaDB rejects
            string operands for ``$gte``/``$lt``), so the candidate pool is
            widened via ``_candidate_pool_size`` — see
            ``date_filter_pool_truncated`` in the response.
        before: Optional exclusive ISO upper bound; see ``since``.
        n_results: Max results to return.
        max_distance: Max cosine distance threshold. The palace collection uses
            cosine distance (hnsw:space=cosine) — 0 = identical, 2 = opposite.
            Results with distance > this value are filtered out. A value of
            0.0 disables filtering. Typical useful range: 0.3–1.0.
        vector_disabled: When True, route to the sqlite-only BM25 fallback
            (#1222). Set by the MCP server when the HNSW capacity probe
            detects a divergence that would segfault chromadb on segment
            load.
        candidate_strategy: How candidates for the hybrid re-rank are gathered.
            ``None`` (the common case) selects ``DEFAULT_CANDIDATE_STRATEGY``,
            which is ``"union"``.

            * ``"union"`` (default) — vector candidates plus top lexical
              candidates pulled through the backend's ``lexical_search``
              capability, merged into the rerank pool (chunk-precise dedup).
              Catches docs with strong BM25 signal that are vector-distant
              from the query — measured +18.7 points R@5 over vector-only on
              the 300-case eval (2026-08-08). ``max_distance`` bounds the
              vector lane only; lexical candidates have no vector distance
              and are admitted on lexical relevance.
            * ``"vector"`` — historical behavior: top ``n_results * 3`` rows
              from the vector index are the whole rerank pool. Cheaper
              (~50ms vs ~227ms p50), but cannot find a drawer whose embedding
              is poor even when its text matches the query word for word.

            The result carries ``lexical_lane`` ("ok" / "failed" /
            "unsupported") whenever the union lane was requested, so a
            degraded search is observable instead of silent.

              When ``max_distance > 0.0`` is also set, BM25-only candidates
              are skipped — they have no vector distance and would silently
              violate the requested distance threshold.
        lang: Locale code for BM25 stop-word filtering (opt-in). When
            omitted, reads ``MempalaceConfig().lang_explicit`` — returns an
            empty set unless the user has set ``MEMPALACE_LANG`` /
            ``MEMPAL_LANG`` or ``config.json["lang"]``. Palaces without an
            explicit language skip filtering entirely, preserving pre-PR
            byte-identical scoring.
    """
    # Validate the strategy eagerly so invalid values fail the same way
    # regardless of whether the call routes through the vector path or
    # the BM25-only fallback below.
    candidate_strategy, strategy_was_explicit = _resolve_candidate_strategy(candidate_strategy)

    # Resolve stop words once up-front so every BM25 site (the vector path's
    # `_hybrid_rank`, the `vector_disabled` fallback, and the union-merge
    # candidate gather) tokenizes against the same locale.
    stop_words = _resolve_stop_words(lang)

    since_dt, before_dt, date_window_active, short_circuit = _window_and_fallback_gate(
        since,
        before,
        vector_disabled,
        query=query,
        palace_path=palace_path,
        wing=wing,
        room=room,
        n_results=n_results,
        collection_name=collection_name,
        source_file=source_file,
        stop_words=stop_words,
    )
    if short_circuit is not None:
        # The BM25-only fallback (Chroma with a diverged HNSW index) answers
        # one unsplit list, without kinds; say so.
        if isinstance(short_circuit, dict) and short_circuit.get("results"):
            short_circuit.setdefault("layout", SEARCH_LAYOUT_ONE)
        return short_circuit

    drawers_col, open_error = _open_search_collection(palace_path, collection_name)
    if open_error:
        return open_error

    metric = _metric_for_collection(drawers_col)
    where = build_where_filter(wing, room, source_file)

    # Gather closet hits (best-per-source) to build a boost lookup.
    closet_boost_by_source: dict = {}  # source_file -> (rank, closet_dist, preview)
    try:
        closets_col = get_closets_collection(palace_path, create=False, read_only=True)
        ckwargs = {
            "query_texts": [query],
            "n_results": n_results * 2,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            ckwargs["where"] = where
        closet_results = closets_col.query(**ckwargs)
        for rank, (cdoc, cmeta, cdist) in enumerate(
            zip(
                _first_or_empty(closet_results, "documents"),
                _first_or_empty(closet_results, "metadatas"),
                _first_or_empty(closet_results, "distances"),
            )
        ):
            cmeta = cmeta or {}
            source = cmeta.get("source_file", "")
            if source and source not in closet_boost_by_source:
                closet_boost_by_source[source] = (rank, cdist, cdoc[:200])
    except Exception:
        # No closets yet — hybrid degrades to pure drawer search.
        logger.debug("Closet collection unavailable; using drawer-only search", exc_info=True)

    def _rank(kind):
        return _rank_one_list(
            kind=kind,
            demote=layout != SEARCH_LAYOUT_TWO,
            query=query,
            drawers_col=drawers_col,
            metric=metric,
            where=where,
            closet_boost_by_source=closet_boost_by_source,
            wing=wing,
            room=room,
            source_file=source_file,
            n_results=n_results,
            max_distance=max_distance,
            since_dt=since_dt,
            before_dt=before_dt,
            date_window_active=date_window_active,
            candidate_strategy=candidate_strategy,
            strategy_was_explicit=strategy_was_explicit,
            stop_words=stop_words,
        )

    layout = search_layout()
    ranked_lists = []
    for kind in KINDS if layout == SEARCH_LAYOUT_TWO else (None,):
        ranked = _rank(kind)
        if ranked.error:
            return ranked.error
        ranked_lists.append(ranked)

    hits = []
    for ranked in ranked_lists:
        hits.extend(ranked.hits)
    lanes = [r.lexical_lane for r in ranked_lists if r.lexical_lane is not None]
    result = _search_result_envelope(
        query=query,
        wing=wing,
        room=room,
        source_file=source_file,
        since=since,
        before=before,
        hits=hits,
        candidates_fetched=sum(r.fetched for r in ranked_lists),
        pool_size=0,
        date_window_active=date_window_active,
        lexical_lane=("failed" if "failed" in lanes else lanes[0]) if lanes else None,
        pool_truncated=any(r.pool_truncated for r in ranked_lists),
    )
    result["layout"] = layout
    if layout == SEARCH_LAYOUT_TWO:
        result["lists"] = {r.kind: len(r.hits) for r in ranked_lists}
    return result


class _RankedList:
    """One ranked result list: one kind's, or the single blended one."""

    __slots__ = ("kind", "hits", "error", "lexical_lane", "fetched", "pool_truncated")

    def __init__(
        self,
        kind=None,
        hits=None,
        error=None,
        lexical_lane=None,
        fetched=0,
        pool_truncated=False,
    ):
        self.kind = kind
        self.hits = hits or []
        self.error = error
        self.lexical_lane = lexical_lane
        self.fetched = fetched
        self.pool_truncated = pool_truncated


def _rank_one_list(
    *,
    kind,
    demote: bool,
    query: str,
    drawers_col,
    metric: str,
    where,
    closet_boost_by_source: dict,
    wing,
    room,
    source_file,
    n_results: int,
    max_distance: float,
    since_dt,
    before_dt,
    date_window_active: bool,
    candidate_strategy: str,
    strategy_was_explicit: bool,
    stop_words: frozenset,
) -> "_RankedList":
    """Fetch, score and rank one result list.

    ``kind`` (``"curated"`` / ``"transcript"``) restricts every candidate
    source, vector and lexical, to that kind, and the list is ranked alone
    with no archive demotion (``demote=False``): every hit in it is the same
    kind. ``kind=None`` is the single blended list of
    ``MEMPALACE_SEARCH_LAYOUT=one``, demotion on. The pool floors apply per
    list, so a curated drawer competes only with curated drawers for its
    slots (fork delta: two-list search).
    """
    list_where = _and_where(where, kind_where(kind) if kind else None)
    # Hybrid retrieval: always query drawers directly (the floor), then use
    # closet hits to boost rankings. Closets are a ranking SIGNAL, never a
    # GATE — direct drawer search is always the baseline.
    #
    # This avoids the "weak-closets regression" where narrative content
    # produces low-signal closets (regex extraction matches few topics)
    # and closet-first routing hides drawers that direct search would find.
    # NB (3.7.1 merge): named date_pool_size, not pool_size. Ours re-binds a
    # DIFFERENT pool_size further down (the rerank-pool cut). Leaving both
    # under one name meant the envelope's date_filter_pool_truncated check
    # compared the fetched count against the rerank pool instead of against
    # what was actually requested, so the flag never fired.
    date_pool_size = _candidate_pool_size(n_results, date_window_active)
    try:
        # Both floors apply. Ours (_vector_candidate_count) widens for archive
        # crowding and the local reranker; theirs (_candidate_pool_size) widens
        # so a date window — a POST-filter, since the backends cannot
        # range-compare string metadata — still has candidates left after
        # filtering. Taking only ours would silently under-fetch under a date
        # window; taking only theirs would reintroduce the archive demotion gap.
        vector_fetch_n = max(
            _vector_candidate_count(n_results),
            date_pool_size if date_window_active else 0,
        )
        dkwargs = {
            "query_texts": [query],
            # Over-fetch for hybrid re-ranking; floored when the archive can
            # crowd the lane, wider still when the local reranker is on. See
            # _vector_candidate_count.
            "n_results": vector_fetch_n,
            "include": ["documents", "metadatas", "distances"],
        }
        if list_where:
            dkwargs["where"] = list_where
        drawer_results = _query_drawers_with_filter_fallback(
            # vector_fetch_n, not n_results: the fallback over-fetches 15x
            # what it is given (max 500), and a kind-filtered list needs its
            # floor's worth of candidates to survive the post-filter.
            drawers_col,
            dkwargs,
            query,
            vector_fetch_n if kind else n_results,
            wing,
            room,
            source_file,
            kind=kind,
        )
    except Exception as e:
        return _RankedList(error=_search_error_result(f"Search error: {e}"))

    # Rank-based boost. The ordinal signal ("which closet matched best") is
    # more reliable than absolute distance on narrative content, where
    # closet distances cluster in 1.2-1.5 range regardless of match quality.
    CLOSET_RANK_BOOSTS = [0.40, 0.25, 0.15, 0.08, 0.04]
    CLOSET_DISTANCE_CAP = 1.5  # cosine dist > 1.5 = too weak to use as signal

    scored: list = []
    drawer_docs = _first_or_empty(drawer_results, "documents")
    stored_drawer_ids = _aligned_query_ids(drawer_results, len(drawer_docs))
    for stored_drawer_id, doc, meta, dist in zip(
        stored_drawer_ids,
        drawer_docs,
        _first_or_empty(drawer_results, "metadatas"),
        _first_or_empty(drawer_results, "distances"),
    ):
        meta = meta or {}
        doc = doc or ""
        if _candidate_out_of_scope(dist, meta, max_distance, since_dt, before_dt):
            continue

        meta = meta or {}
        source = meta.get("source_file", "") or ""
        boost = 0.0
        matched_via = "drawer"
        closet_preview = None
        if source in closet_boost_by_source:
            c_rank, c_dist, c_preview = closet_boost_by_source[source]
            if c_dist <= CLOSET_DISTANCE_CAP and c_rank < len(CLOSET_RANK_BOOSTS):
                boost = CLOSET_RANK_BOOSTS[c_rank]
                matched_via = "drawer+closet"
                closet_preview = c_preview

        # Clamp to the valid cosine-distance range [0, 2]. When a strong
        # closet boost (up to 0.40) exceeds the raw distance, the subtraction
        # can go negative — which (a) yields ``similarity > 1.0`` downstream
        # and (b) makes the sort key land *below* ordinary positive distances,
        # inverting the ranking so the best hybrid matches sort last.
        effective_dist = max(0.0, min(2.0, dist - boost))
        entry = {
            "drawer_id": _result_drawer_id(meta, stored_drawer_id),
            "text": doc,
            "wing": meta.get("wing", "unknown"),
            "room": meta.get("room", "unknown"),
            # source_file is the basename (display); source_path is the full
            # stored value, the round-trippable key for the source_file filter.
            "source_file": Path(source).name if source else "?",
            "source_path": source,
            "created_at": meta.get("filed_at", "unknown"),
            "authored_at": meta.get("authored_at", meta.get("filed_at", "unknown")),
            "similarity": round(_distance_to_similarity(effective_dist, metric), 3),
            "distance": round(dist, 4),
            "effective_distance": round(effective_dist, 4),
            "closet_boost": round(boost, 3),
            "matched_via": matched_via,
            # Internal: retain the full source_file path + chunk_index so the
            # enrichment step below doesn't have to reverse-lookup via
            # basename-suffix matching (which silently collides when two
            # files share a basename across different directories).
            "_sort_key": effective_dist,
            "_source_file_full": source,
            "_chunk_index": meta.get("chunk_index"),
            "_parent_drawer_id": meta.get("parent_drawer_id"),
            # Provenance for the archive demotion (_is_archive_hit).
            "_ingest_mode": meta.get("ingest_mode"),
        }
        if closet_preview:
            entry["closet_preview"] = closet_preview
        scored.append(entry)

    scored.sort(key=lambda h: h["_sort_key"])
    # Keep a wide pool alive through hydration and finalize. `_finalize_
    # candidate_hits` is where the *actual* ranking happens — the hybrid
    # 0.6*vector + 0.4*BM25 re-rank, plus the optional second-stage rerank —
    # and it can only rank what survives to it. Cutting to n_results here
    # meant the BM25 half of the hybrid score never saw a candidate that
    # vector distance alone had already dropped, which silently made the
    # hybrid rank a re-ordering of the pure-vector top-N rather than a
    # retrieval stage of its own.
    #
    # That cost real recall on the live palace (2026-08-02): the
    # `wings-registry` drawer — whose text literally contains the query
    # words — sat 13th by vector distance among 158k drawers, was cut here,
    # and never reached the BM25 pass that ranks it FIRST. The golden-recall
    # harness had it failing every night since 2026-07-26. It only ever
    # passed with the reranker on, because that widened this same pool.
    # Same defect class as the FTS candidate cap fixed in 4f42d25: rank
    # before capping, not after.
    #
    # The final cut to n_results still happens in `_finalize_candidate_hits`,
    # so callers see no change in result count.
    # The cut must never truncate the vector lane below what was fetched for
    # it — cutting to MAX_RERANK_POOL here re-created the demotion gap at 30
    # that _VECTOR_CANDIDATE_FLOOR exists to fix at 15 (the demotion can only
    # promote what survives to _hybrid_rank). Dedup alone shrinks the pool;
    # hydration cost is bounded by closet-boosted hits, not pool width.
    rerank_pool_size = max(n_results, MAX_RERANK_POOL, vector_fetch_n)
    hits = _dedupe_by_drawer_id(scored)[:rerank_pool_size]

    # Drawer-grep enrichment: for closet-boosted hits whose source has
    # multiple drawers, return the keyword-best chunk + its immediate
    # neighbors instead of just the drawer vector search landed on. The
    # closet said "this source is relevant"; vector may have picked the
    # wrong chunk within it; grep picks the right one.
    MAX_HYDRATION_CHARS = 10000
    for h in hits:
        if h["matched_via"] == "drawer":
            continue
        full_source = h.get("_source_file_full") or ""
        if not full_source:
            continue
        # Narrow by ``parent_drawer_id`` when present so unrelated
        # chunked drawers sharing ``source_file`` do not stitch (#1580).
        try:
            source_drawers = drawers_col.get(
                where=_scoped_source_filter(full_source, h.get("_parent_drawer_id")),
                include=["documents", "metadatas"],
            )
        except Exception:
            logger.debug("Neighbor fetch failed for %s", full_source, exc_info=True)
            continue
        docs = source_drawers.documents
        metas_ = source_drawers.metadatas
        if len(docs) <= 1:
            continue

        # Sort by chunk_index so best_idx + neighbors are positional.
        indexed = []
        for idx, (d, m) in enumerate(zip(docs, metas_)):
            ci = m.get("chunk_index", idx) if isinstance(m, dict) else idx
            if not isinstance(ci, int):
                ci = idx
            indexed.append((ci, d))
        indexed.sort(key=lambda p: p[0])
        ordered_docs = [d for _, d in indexed]

        query_terms = set(_tokenize(query, stop_words))
        best_idx, best_score = 0, -1
        for idx, d in enumerate(ordered_docs):
            d_lower = d.lower()
            s = sum(1 for t in query_terms if t in d_lower)
            if s > best_score:
                best_score, best_idx = s, idx

        start = max(0, best_idx - 1)
        end = min(len(ordered_docs), best_idx + 2)
        expanded = "\n\n".join(ordered_docs[start:end])
        if len(expanded) > MAX_HYDRATION_CHARS:
            expanded = (
                expanded[:MAX_HYDRATION_CHARS]
                + f"\n\n[...truncated. {len(ordered_docs)} total drawers. "
                "Use mempalace_get_drawer for full content.]"
            )
        h["text"] = expanded
        h["drawer_index"] = best_idx
        h["total_drawers"] = len(ordered_docs)

    hits, strategy_error, lexical_lane = _finalize_candidate_hits(
        candidate_strategy=candidate_strategy,
        hits=hits,
        drawers_col=drawers_col,
        query=query,
        wing=wing,
        room=room,
        n_results=n_results,
        max_distance=max_distance,
        source_file=source_file,
        strategy_was_explicit=strategy_was_explicit,
        stop_words=stop_words,
        since_dt=since_dt,
        before_dt=before_dt,
        kind=kind,
        demote=demote,
    )
    if strategy_error:
        return _RankedList(kind=kind, error=strategy_error)
    fetched = len(_first_or_empty(drawer_results, "documents"))
    return _RankedList(
        kind=kind,
        hits=hits,
        lexical_lane=lexical_lane,
        fetched=fetched,
        pool_truncated=date_window_active and fetched >= vector_fetch_n,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Virtual line numbering — read-time grid for drawers (3.3.6).
#
# Drawers are stored verbatim on disk. The reader applies a line-number grid
# at read time so any drawer — numbered or not — can be sectioned by a closet
# pointer like ``→2026-01-18:L55-L72`` without rewriting the corpus. Pure
# functions, no I/O. Source drawer text is never mutated.
# See docs/virtual-line-numbering.md for the full design rationale.
# ─────────────────────────────────────────────────────────────────────────────


# A line is "already numbered" iff it starts with [<digits>].
_ALREADY_NUMBERED_RE = re.compile(r"^\[\d+\]")


def render_with_line_numbers(text: "str | None", start_line: int = 1) -> str:
    """Prefix each line of ``text`` with ``[N] `` for read-time grid display.

    Lines that already begin with ``[<digits>]`` pass through unchanged,
    but the counter still advances on them so callers can rely on positional
    alignment with the original line indices.

    ``None`` is treated as empty string. Pure function.
    """
    if not text:
        return ""
    out = []
    for i, line in enumerate(text.split("\n"), start=start_line):
        if _ALREADY_NUMBERED_RE.match(line):
            out.append(line)
        else:
            out.append(f"[{i}] {line}")
    return "\n".join(out)


def extract_line_range(text: str, line_start: int, line_end: int) -> str:
    """Return the 1-indexed inclusive slice ``[line_start, line_end]`` rendered with line numbers.

    This is the closet-pointer read path. A pointer like ``→2026-01-18:L55-L72``
    resolves by opening the day-drawer and calling ``extract_line_range(drawer_text, 55, 72)``.
    Out-of-bounds ranges are clamped. Invalid ranges return ``""``.
    """
    if not text:
        return ""
    if line_end < line_start:
        return ""

    lines = text.split("\n")
    effective_start = max(1, line_start)
    effective_end = min(len(lines), line_end)

    if effective_start > effective_end:
        return ""

    section = "\n".join(lines[effective_start - 1 : effective_end])
    return render_with_line_numbers(section, start_line=effective_start)
