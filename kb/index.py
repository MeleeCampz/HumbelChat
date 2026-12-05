"""Persistent vector index for KB document retrieval.

Caches the in-memory ``KBVectorIndex`` to disk (SQLite) so bot restarts
don't require re-indexing the entire knowledge base — saving seconds of
startup time and avoiding repeated API calls to the embedding backend.

Concurrency (P0 #3)
-------------------
Every public index mutation — ``load`` / ``rebuild`` / ``update_single_document``
/ ``remove_document`` / ``sync_changes`` / ``shutdown`` — is serialized behind
a per-store ``asyncio.Lock`` held for the whole read → embed → merge →
persist sequence.  Without it, two concurrent ``/upload_kb`` (or
``/upload_kb`` + ``/sync_kb``) calls would each read the old doc list, embed,
and merge onto the *stale* read, and the last writer would win — silently
dropping the other file's chunks from memory **and** from the on-disk cache.
Queries (``get_index``) are read-only and run without the lock, so retrieval
latency is unaffected.

Blocking IO (P0 #4)
-------------------
Filesystem walks, SQLite writes and embedding serialization are offloaded to a
worker thread (``asyncio.to_thread``) at every async boundary so a large KB
scan never freezes the event loop (gateway, typing indicators).

Design
------
* Every chunk row stores a SHA-256 hash of its **content**.  On load, any
  chunk whose file is missing on disk or whose content hash changed is
  dropped; the remaining rows are reused as-is (cache HIT — no API calls).
* Files that are absent from the cache (new/changed) are re-chunked and
  re-embedded, then merged into the cache and the in-memory index.
* Embedding failures degrade gracefully: previously cached chunks stay
  usable, only the missing pieces fall back to keyword retrieval.

Usage
-----
    from kb.index import KBIndexStore

    # Default cache dir is <KB_PATH>/.vector_index_cache (pass persist_dir
    # to override).
    store = KBIndexStore("path/to/kb")

    # Load (uses disk cache when valid, else builds & saves)
    idx = await store.load()
    results = await idx.query("time system", top_n=5)

    # Incremental updates
    await store.update_single_document("new_doc.md")   # re-indexes only this file
    await store.remove_document("old_doc.txt")         # removes from index
    idx, report = await store.sync_changes()           # cheap diff-based sync (added/renamed/changed/removed)
    await store.rebuild()                              # full rebuild (force)

"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import array
import pathlib
import re
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Callable, TypedDict

from kb.vector_db import KBVectorIndex, _DocEntry, sidecar_key
from kb.embedder import Embedder, probe_remote
from config.settings import KB_INDEX_MAX_FILE_BYTES

if TYPE_CHECKING:  # only for the _rechunk return annotation
    from kb.chunker import ChunkInfo

logger = logging.getLogger("kb.index")

# The cache dir name, and the default one for the configured knowledge base.
# Single source of truth: KBIndexStore derives it from its kb_path, and the bot's
# fill loop / scripts/contextual_reindex.py use these to find the heartbeat file
# without re-deriving the path in three places.
CACHE_DIRNAME = ".vector_index_cache"
DEFAULT_PERSIST_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "knowledge" / CACHE_DIRNAME

# ──────────────────────────── Constants ────────────────────────────────

# File extensions eligible for KB indexing (must match vector_db.py).
KB_FILE_EXTENSIONS = {".txt", ".md", ".csv", ".html", ".xml", ".rtf"}
# P6 #3: ONE knob (config.settings.KB_INDEX_MAX_FILE_BYTES) now carries this cap
# for the directory walk below, Chunker.split_file_sync, kb.reader's keyword
# reader and kb.storage.validate_upload. The comment that used to sit here said
# "size guard lives in vector_db.Chunker" — wrong module (it lives in kb.chunker)
# and wrong fact: _iter_kb_files applied its OWN copy of the cap while
# _embed_files' whole-file fallback applied none, which is how a 1–20 MB upload
# got indexed and then silently reported as removed.
_MAX_BYTES_PER_FILE = KB_INDEX_MAX_FILE_BYTES  # 1 MB source-file cap

# ──────────────────────────── Schema ────────────────────────────────────

_SCHEMA_CREATE_DOC_INDEX = """\
CREATE TABLE IF NOT EXISTS document_index (
    id          INTEGER PRIMARY KEY,
    source_file TEXT NOT NULL,          -- original filename (cache bookkeeping)
    doc_name    TEXT NOT NULL,          -- display name "file [Section]"
    content     TEXT NOT NULL,
    content_hash TEXT NOT NULL,         -- sha256 of content
    file_hash   TEXT,                   -- P2 #19: sha256 of the SOURCE file (skip re-chunk)
    embedding   BLOB,                   -- packed float64 vector (not pickle)
    updated_at  REAL DEFAULT (strftime('%s','now'))
);
"""

_SCHEMA_CREATE_METADATA = """\
CREATE TABLE IF NOT EXISTS metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_SCHEMA_VERSION = "6"  # v4 file hash + v5 packed embeddings/model identity + v6 parent-header section paths


class _CacheRow(TypedDict):
    """One cached chunk row, keyed by source file (see ``_read_cache_rows``).

    Built from the SQLite cache; the value types are fixed so callers can index
    them without re-narrowing. ``file_hash`` is None on legacy v3 caches.
    """
    doc_name: str
    content: str
    content_hash: str
    embedding: list[float]
    file_hash: str | None


# ──────────────────────────── Helpers ────────────────────────────────────

def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _file_hash_bytes(data: bytes) -> str:
    """P2 #19: SHA-256 of a source file's raw bytes (already in memory).

    Reuses the exact bytes the chunker/chunk-fallback read, so the stored
    "file hash" and the content actually chunked are guaranteed consistent —
    a re-chunk later compares against the same content that produced the chunks.
    """
    return hashlib.sha256(data).hexdigest()


def _read_text_sync(path: pathlib.Path) -> str:
    """Whole-file read + decode (run via ``asyncio.to_thread`` — P0 #4)."""
    return path.read_bytes().decode("utf-8", errors="replace")


def _pack_embedding(values: list[float]) -> bytes:
    """Store a vector as raw float64 bytes. Pickle is not used: a cache file
    must not be able to execute code when it is loaded."""
    buf = array.array("d", (float(v) for v in values))
    return buf.tobytes()


def _unpack_embedding(blob: bytes | memoryview) -> list[float]:
    raw = bytes(blob)
    if not raw or len(raw) % 8:
        raise ValueError("embedding blob is not packed float64")
    buf = array.array("d")
    buf.frombytes(raw)
    return buf.tolist()


def _is_hidden_kb_path(kb_path: pathlib.Path, path: pathlib.Path) -> bool:
    """True when *path* is a dotfile or lives under a dot-directory of the KB."""
    try:
        parts = path.resolve().relative_to(kb_path.resolve()).parts
    except ValueError:
        parts = path.parts
    return any(part.startswith(".") for part in parts)


def _iter_kb_files(kb_path: pathlib.Path) -> list[pathlib.Path]:
    """All indexable files under *kb_path*, sorted for determinism."""
    files: list[pathlib.Path] = []
    for p in sorted(kb_path.rglob("*")):
        if not p.is_file() or "?" in p.name:
            continue
        if _is_hidden_kb_path(kb_path, p):
            continue
        ext = p.suffix.lower()
        if ext not in KB_FILE_EXTENSIONS:
            continue
        try:
            if p.stat().st_size > _MAX_BYTES_PER_FILE:
                continue
        except OSError:
            continue
        files.append(p)
    return files


def _rel_key(kb_path: pathlib.Path, path: pathlib.Path) -> str:
    """KB-relative POSIX path used as the stable identity for a file in the
    vector index.

    The index historically keyed documents by their *basename* alone.  That is
    ambiguous once a KB contains subfolders — the per-session notes folders live
    under ``session_notes/<date>_<idx>/`` and each holds a ``notes.md``, a
    ``transcript_01.md``, etc.  Keying by basename made every session's
    ``notes.md`` (and same-named attachments/transcripts) collapse onto the
    same cache key and silently overwrite one another.

    Keying by the path *relative to the KB root* makes each file unique while
    staying identical to the basename for flat (root-level) KBs, so existing
    caches and behaviour are unchanged for the common case.
    """
    try:
        return path.resolve().relative_to(kb_path.resolve()).as_posix()
    except ValueError:
        # Path is not under the KB root (e.g. a bare filename handed to
        # update_single_document / remove_document) — fall back to the basename
        # so those calls behave exactly as before.
        return pathlib.Path(path).name


# ── Session-note dedup helpers (#75) ────────────────────────────────────

def _doc_name_section(doc_name: str) -> str:
    """Section-chain suffix of a stored doc_name (``notes.md [A -> B]`` → ``A -> B``)."""
    i = doc_name.find(" [")
    if i == -1 or not doc_name.endswith("]"):
        return ""
    return doc_name[i + 2:-1]


def _is_raw_session_notes_chunk(doc_name: str) -> bool:
    """True when a stored doc_name's section chain contains the bare ``Notes``
    segment — i.e. a chunk from the live bullet section of a session notes.md
    (``Session: X -> Notes``).  Overview/merged-log chains never contain a bare
    ``Notes`` segment, and a rules/book section literally named ``Notes`` only
    matters for files that also carry the canonical merged-session-log header
    (checked by the caller before this is consulted)."""
    section = _doc_name_section(doc_name)
    if not section:
        return False
    return any(seg.strip() == "Notes" for seg in section.split(" -> "))


# ──────────────────────────── Index store ────────────────────────────────

class KBIndexStore:
    """Persistent vector index with content-hash based SQLite caching.

    Load order on each startup:
      1. If a valid cache exists, reuse rows whose file + content hash
         still match disk (HIT — zero embedding API calls).
      2. Re-embed only files that are new, changed, or whose cached rows
         are stale — one batched API call for all of them.
      3. Persist the merged result for the next run.
    """

    def __init__(
        self,
        kb_path: str | pathlib.Path,
        *,
        persist_dir: str | pathlib.Path | None = None,
        model_name: str = "",  # defaults to EMBEDDING_MODEL env var when empty
    ) -> None:
        self.kb_path = pathlib.Path(kb_path)
        # Default cache lives next to the KB itself (absolute) so the bot
        # works no matter which directory it is launched from. The old
        # CWD-relative "kb/.index_cache" default broke when the bot was
        # started from anywhere other than the repo root.
        if persist_dir is None:
            self.persist_dir = self.kb_path / CACHE_DIRNAME
        else:
            self.persist_dir = pathlib.Path(persist_dir)
            if not self.persist_dir.is_absolute():
                self.persist_dir = (pathlib.Path(__file__).resolve().parent.parent / persist_dir)
        # Default to the *effective* embedding model (backend-aware) when none is
        # given. This name is recorded in the index metadata, so switching between
        # the remote and local backends invalidates the cache and triggers a
        # one-time reindex (their vectors are incompatible).
        if not model_name:
            from config.settings import effective_embedding_model
            model_name = effective_embedding_model()
            # R4 (review 2026-11): the INDEX_EMBED_MODEL vs query-model
            # mismatch check below only makes sense for a store configured
            # purely from settings (the production path). Callers that pass
            # an explicit model_name (tests, tooling) bypass it.
            self._model_from_settings = True
        else:
            self._model_from_settings = False
        self.model_name = model_name

        self._db_path = self.persist_dir / "vector_index.db"
        # When True, _build_fresh must NOT reuse on-disk cached embeddings
        # (force-rebuild / stale-identity builds). The live cache file is left
        # untouched while the new index is built and only replaced afterwards
        # via the atomic temp-file swap in _persist_index_to_db.
        self._ignore_cache = False
        self._index: KBVectorIndex | None = None
        # Tier 2 (#39 item 7): Contextual Retrieval sidecar — content_hash →
        # one-line chunk context. Empty when the file is absent, which keeps
        # every code path at its legacy behaviour.
        self._context_lines = self._load_context_lines()
        # #80: the sidecar also carries a reserved ``__v__`` list — the hashes
        # whose DENSE vector is known to have been built from context_line +
        # content. A line without a stamp means "BM25/prompt see the framing but
        # the vector still describes the raw chunk", which is what the automatic
        # fill loop repairs (main.py::_contextual_sidecar_worker).
        self._context_vec: set[str] = set(self._ctx_stamp)
        # Index WRITES (build / update / sync) use a dedicated embedder that can run
        # on the GPU backend for speed while QUERIES stay on local CPU. Both must be
        # the same model (bge-m3) so their vectors are interchangeable.
        self._embedder = self._make_index_embedder()
        # P0 #3: serializes every index mutation (read → embed → merge →
        # persist) so concurrent updates can't lose each other's chunks.
        # Created lazily; asyncio primitives resolve the running loop on
        # use, so the one instance is safe to reuse across test loops.
        # (Do NOT recreate it per call — two distinct Lock objects never
        # exclude each other.  Python ≥3.10 locks carry no loop binding.)
        self._mut_lock: asyncio.Lock | None = None

    # Reserved key in the sidecar JSON holding the re-embed stamp (#80). A
    # leading-underscore key can never collide with a content hash.
    _CTX_STAMP_KEY = "__v__"
    # R5: format marker for the file-scoped sidecar keys (``source_file\0hash``).
    _CTX_FORMAT_KEY = "__v3__"

    def _ctx_lookup(self, source_file: str, content: str) -> str:
        """Sidecar line for a (file, content) pair — composite key first.

        The bare-hash fallback only ever fires on a not-yet-migrated legacy
        sidecar (:meth:`_migrate_sidecar_v3` rewrites the file once the chunk
        set is known, after which every key is file-scoped).
        """
        return (self._context_lines.get(sidecar_key(source_file, content))
                or self._context_lines.get(_content_hash(content), ""))

    def _load_context_lines(self) -> dict[str, str]:
        """Read the Contextual Retrieval sidecar (``context_lines.json``).

        Maps a chunk's ORIGINAL content hash to its one-line context. Lives
        next to the vector DB in *persist_dir*; absent or unreadable → empty
        map = legacy behaviour (no framing, no re-embedding needed).

        The file may also hold the reserved ``__v__`` key: the list of hashes
        whose dense vector was built WITH their context line. It is split out
        here into ``self._context_vec`` and never returned as a "line".
        """
        path = self.persist_dir / "context_lines.json"
        self._ctx_stamp: set[str] = set()
        self._sidecar_legacy = False
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            stamp = data.get(self._CTX_STAMP_KEY)
            if isinstance(stamp, list):
                self._ctx_stamp = {h for h in stamp if isinstance(h, str)}
            modern = bool(data.get("__v2__"))
            # R5: a file without the v3 marker still keys entries by bare
            # content hash; KBIndexStore.load() migrates it once the chunk set
            # is known (script twin: contextual_reindex.py --status migrates).
            self._sidecar_legacy = not bool(data.get(self._CTX_FORMAT_KEY))
            lines = {k: v for k, v in data.items()
                     if isinstance(k, str) and isinstance(v, str) and v
                     and not k.startswith("__")}
            if lines and not self._ctx_stamp and not modern:
                # Legacy sidecar (written before the stamp existed, e.g. the whole
                # pre-#77 fill). Those lines were embedded through the same
                # build/update path as everything else, so stamping them once is
                # the honest reading of the historical invariant — and it MUST
                # reach the disk with the ``__v2__`` marker: if only memory were
                # stamped, every later start would re-detect "legacy", report
                # every line as un-embedded, and the fill loop would re-embed the
                # whole index over and over. A file that HAS the marker but an
                # empty/partial stamp is deliberately NOT trusted — that is the
                # exact "lines written, vectors not refreshed" state #77 exists
                # to catch, and the fill loop repairs it chunk by chunk.
                self._ctx_stamp = set(lines)
                # Explicit stamped= : __init__ snapshots _context_vec from the
                # stamp AFTER this method returns, so the attribute is still the
                # pre-load value here.
                self.save_context_lines(lines, stamped=self._ctx_stamp)
                logger.info(
                    "Contextual sidecar: %d entr(y/ies) predate the re-embed stamp and "
                    "are recorded as vectorized; the stamp format is now written to '%s'. "
                    "Chunks embedded after this point are stamped by the path that "
                    "embeds them, and any un-stamped line stays lagging for the fill loop.",
                    len(lines), path,
                )
            return lines
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read contextual sidecar '%s': %s", path, exc)
            return {}

    def reload_context_lines(self) -> dict[str, str]:
        """Re-read the sidecar from disk (after an offline generation run)."""
        self._context_lines = self._load_context_lines()
        return self._context_lines

    def save_context_lines(
        self, lines: dict[str, str], *, stamped: set[str] | None = None
    ) -> None:
        """Persist the sidecar atomically (write tmp + rename) — #52.

        Used by the generation paths (background fill / offline script) after
        every batch so an interrupted run never loses finished work and never
        leaves readers a partial file.

        *stamped* (#80) replaces the ``__v__`` re-embed stamp; omitted means
        "keep the stamp this store last read/wrote", so a plain line-save never
        silently drops the bookkeeping.
        """
        if stamped is not None:
            self._context_vec = set(stamped)
        payload: dict[str, Any] = {k: v for k, v in lines.items() if not k.startswith("__")}
        payload["__v2__"] = 1  # stamp-aware format marker (see _load_context_lines)
        # R5 marker may ONLY be written once the keys really are file-scoped
        # composites — while the store is mid-migration the entries are still
        # bare hashes and a premature marker would hide them from migration.
        if not getattr(self, "_sidecar_legacy", False):
            payload[self._CTX_FORMAT_KEY] = 1
        # Defensive getattr: tests build stores with __new__ and no stamp state.
        stamp = getattr(self, "_context_vec", None)
        if stamp:
            payload[self._CTX_STAMP_KEY] = sorted(self._context_vec)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        path = self.persist_dir / "context_lines.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.replace(path)  # atomic: readers never see a partial file

    def stamp_context_vectors(self, hashes: set[str]) -> None:
        """Record that *hashes* now have a dense vector built WITH their line.

        In-memory only — cheap enough to call per batch; callers persist via
        :meth:`save_context_lines` / :meth:`save_stamp`.
        """
        if not hashes:
            return
        self._context_vec |= set(hashes)

    def save_stamp(self) -> None:
        """Persist the re-embed stamp (call once after stamping, not per chunk)."""
        self.save_context_lines(self._context_lines)

    async def _migrate_sidecar_v3(self) -> None:
        """R5: rewrite a bare-hash sidecar as file-scoped ``source\0hash`` entries.

        Runs once per legacy file, inside the load() mutation lock, after the
        chunk set is known. Rules:

        * a legacy line whose hash matches exactly ONE indexed chunk is carried
          over to that chunk's composite key (stamp included — its vector was
          demonstrably built with that line);
        * a legacy line whose hash matches SEVERAL chunks (the cross-file
          collision this fix exists for) is DROPPED everywhere: the affected
          chunks lose their context_line in memory too, so coverage reports
          them and the fill loop regenerates one correct, per-file line each;
        * legacy entries for chunks no longer indexed (orphans) are dropped.

        Duck-typed stores without the flag simply skip this method.
        """
        if not getattr(self, "_sidecar_legacy", False) or not self._context_lines:
            return
        inner = self._index
        if inner is None or not inner._docs:
            return  # no chunk set to key against yet — retry on next load
        docs = list(inner._docs)
        counts: dict[str, int] = {}
        for d in docs:
            if d.content and d.content.strip():
                h = _content_hash(d.content)
                counts[h] = counts.get(h, 0) + 1

        new_lines: dict[str, str] = {}
        new_stamp: set[str] = set()
        dropped_collisions = 0
        for d in docs:
            if not (d.content and d.content.strip()):
                continue
            h = _content_hash(d.content)
            line = self._context_lines.get(h)
            if not line:
                continue
            if counts[h] > 1:
                dropped_collisions += 1
                continue
            key = sidecar_key(d.source(), d.content)
            if key in new_lines:
                continue  # duplicate chunk in the SAME file: one entry serves both
            new_lines[key] = line
            if h in self._context_vec:
                new_stamp.add(key)

        # Collision chunks must stop carrying the shared framing NOW — coverage
        # and lag read doc.context_line, so clearing it is what actually frees
        # them for regeneration. Replace the DOC LIST OBJECT (cache invalidation
        # by identity, same rule as _reembed_window).
        stale = [d for d in docs if d.context_line
                 and counts.get(_content_hash(d.content), 0) > 1]
        if stale:
            stale_hashes = {_content_hash(d.content) for d in stale}
            inner._docs = [
                dataclasses.replace(d, context_line="")
                if _content_hash(d.content) in stale_hashes else d
                for d in docs
            ]
            inner._mat_cache = None
            await self._warm_retrieval_caches(inner)

        legacy_count = len(self._context_lines)
        legacy_orphans = len([h for h in self._context_lines
                              if h not in counts])
        self._context_lines = new_lines
        self._context_vec = new_stamp
        self._ctx_stamp = new_stamp
        self._sidecar_legacy = False
        self.save_context_lines(new_lines, stamped=new_stamp)
        logger.info(
            "Contextual sidecar re-keyed (R5): %d/%d entr%s moved to per-file keys, "
            "%d collision-sharing chunk(s) freed for per-file regeneration, %d orphan "
            "entr(ies) dropped; fill loop will regenerate %d line(s).",
            len(new_lines), legacy_count, "y" if legacy_count == 1 else "ies",
            dropped_collisions, legacy_orphans, dropped_collisions,
        )

    def contextual_vector_lag(self) -> int:
        """How many chunks have a context line but an un-stamped (raw) vector.

        The self-healing signal for the fill loop: >0 means dense retrieval is
        still ranking those chunks on their raw text while BM25 and the attached
        passage carry the framing. Chunks with no line are NOT lag — they are
        reported by :meth:`contextual_coverage` and need generation first.
        """
        inner = self._index
        if inner is None:
            return 0
        return sum(
            1 for d in inner._docs
            if d.context_line and sidecar_key(d.source(), d.content) not in self._context_vec
        )

    def contextual_coverage(self) -> tuple[int, int]:
        """(chunks with a context line, total chunks) — for the #52 warning."""
        inner = self._index
        if inner is None:
            return 0, 0
        docs = list(inner._docs)
        covered = sum(1 for d in docs if d.context_line)
        return covered, len(docs)

    def _make_index_embedder(self) -> Embedder:
        """Embedder used for index WRITES (build / update / sync).

        ``INDEX_EMBED_BACKEND`` selects the source: ``"backend"`` builds via
        INFER_URL's /embeddings (GPU — fast for one-time reindexes); ``"local"``
        builds in-process on CPU. When the build model differs from the local
        fallback model, a mid-build backend outage would silently mix two
        incompatible vector spaces into one index — so the local fallback is
        only enabled when both sides use the SAME model (then a reindex never
        hard-fails). With mismatched models a downed backend fails loudly and
        the existing index stays intact; re-run /sync_kb once it recovers.

        A WARNING is only emitted for the genuinely dangerous configuration —
        the operator explicitly enabled the fallback (INDEX_EMBED_FALLBACK_LOCAL)
        while the two models differ. The safe auto-disable of a mismatched
        fallback stays quiet: this method runs on every startup, and a name
        mismatch is normal whenever the local model isn't the one serving
        queries.
        """
        from config.settings import (
            INDEX_EMBED_BACKEND,
            INDEX_EMBED_FALLBACK_LOCAL,
            INDEX_EMBED_MODEL,
            LOCAL_EMBED_MODEL,
            RAG_EMBED_BATCH_SIZE,
        )
        if INDEX_EMBED_BACKEND == "backend":
            # Local CPU fallback only produces vectors in the same space when it
            # runs the identical model — otherwise a mid-build backend outage
            # would corrupt the index silently. "auto" decides by name equality;
            # explicit 1/0 overrides for same-model-different-name pairs.
            if INDEX_EMBED_FALLBACK_LOCAL in ("1", "true", "yes"):
                fallback = True
            elif INDEX_EMBED_FALLBACK_LOCAL in ("0", "false", "no"):
                fallback = False
            else:  # auto
                fallback = INDEX_EMBED_MODEL == LOCAL_EMBED_MODEL
            if fallback and INDEX_EMBED_MODEL != LOCAL_EMBED_MODEL:
                # The one genuinely dangerous configuration: the operator opted
                # in to a local CPU fallback that would embed in a DIFFERENT
                # vector space than the backend — a mid-build outage would mix
                # two incompatible spaces into one index silently.
                logger.warning(
                    "INDEX_EMBED_FALLBACK_LOCAL is enabled but INDEX_EMBED_MODEL "
                    "(%s) differs from the local fallback model LOCAL_EMBED_MODEL "
                    "(%s): a mid-build backend outage would mix incompatible "
                    "vector spaces into one index. Set INDEX_EMBED_FALLBACK_LOCAL=0 "
                    "unless they are the same model under different names.",
                    INDEX_EMBED_MODEL, LOCAL_EMBED_MODEL,
                )
            elif not fallback and INDEX_EMBED_MODEL != LOCAL_EMBED_MODEL:
                # Safe: auto mode already disabled the incompatible fallback (a
                # downed backend fails loudly instead). Not a warning — this is
                # the normal configuration whenever the local model isn't the one
                # serving queries, and it must stay quiet or it fires on every
                # startup.
                logger.debug(
                    "Local CPU index fallback disabled: INDEX_EMBED_MODEL (%s) "
                    "differs from LOCAL_EMBED_MODEL (%s).",
                    INDEX_EMBED_MODEL, LOCAL_EMBED_MODEL,
                )
            # R4 (RAG code review 2026-11): the index is WRITTEN with this
            # model but queries embed with self.model_name — if the names
            # differ the two vector spaces are incompatible and similarity
            # degrades silently (same width, nonsense distances). Fail
            # LOUDLY in the logs; the writer name is also stamped into the
            # cache metadata so identity checks validate the truth, not the
            # query-side assumption.
            if (INDEX_EMBED_MODEL != self.model_name
                    and getattr(self, "_model_from_settings", False)):
                logger.warning(
                    "Index WRITE model INDEX_EMBED_MODEL=%r differs from the query "
                    "embedding model %r: new index vectors would NOT be comparable "
                    "with query vectors (silent retrieval degradation). Set "
                    "INDEX_EMBED_MODEL=%r — or make it name the model the backend "
                    "actually serves on BOTH sides.",
                    INDEX_EMBED_MODEL, self.model_name, self.model_name,
                )
            return Embedder(
                model_name=INDEX_EMBED_MODEL,
                backend="remote",
                fallback_local=fallback,
                batch_size=RAG_EMBED_BATCH_SIZE,
            )
        return Embedder(
            model_name=self.model_name,
            backend="local",
            batch_size=RAG_EMBED_BATCH_SIZE,
        )

    def _mutation_lock(self) -> asyncio.Lock:
        """Return this store's mutation lock (created once, lazily)."""
        if self._mut_lock is None:
            self._mut_lock = asyncio.Lock()
        return self._mut_lock

    # ── Lifecycle ───────────────────────────────────────────────────────

    async def load(
        self,
        force_rebuild: bool = False,
        on_batch: Callable[[int, int], Any] | None = None,
    ) -> KBVectorIndex:
        """Load the vector index, using the disk cache when possible.

        *on_batch* (#70) is an optional ``(done, total)`` chunk-progress hook
        forwarded to the embedding step (used by /reindex_kb's status updates).

        P6 #1: ``force_rebuild=True`` is honored even when an index is already
        loaded. It used to be swallowed by the short-circuit below — a caller
        that asked for a rebuild got the loaded index back and a silent no-op.

        P6 #1 (failure semantics): a load whose embedding step FAILED returns an
        empty index WITHOUT adopting it, so the next ``load()`` retries and the
        on-disk cache it deliberately kept is used again. See :meth:`_load_inner`.
        """
        if force_rebuild and self._index is not None:
            logger.info("load(force_rebuild=True): dropping the loaded index to rebuild")
            self._index = None

        if self._index is not None:
            return self._index

        # P0 #3: building/loading is a full read → embed → persist mutation;
        # serialize it against concurrent updates/syncs on this store.
        async with self._mutation_lock():
            index = await self._load_inner(force_rebuild, on_batch=on_batch)
            # R5: one-time sidecar re-key, serialized against every other
            # mutation and always after the chunk set exists (keys need the
            # live (source, content) pairs to be assigned correctly).
            await self._migrate_sidecar_v3()
            # None = the load failed (embedding error). Hand back an empty index
            # for this call only; _index stays unset so a later load() retries.
            return index if index is not None else KBVectorIndex()

    async def _load_inner(
        self,
        force_rebuild: bool = False,
        on_batch: Callable[[int, int], Any] | None = None,
    ) -> KBVectorIndex | None:
        """Lock-free load core. Returns ``None`` when the load FAILED.

        ``load()`` wraps this in the mutation lock; ``sync_changes`` /
        ``update_single_document`` call it *while already holding* the lock
        (asyncio.Lock is not re-entrant — calling ``load()`` from there
        would deadlock).

        P6 #1: ``None`` means "nothing was embedded and the embedding step
        raised". ``self._index`` is deliberately left unset in that case. It
        used to be set to an empty index, which made every later ``load()`` /
        ``_load_inner()`` call short-circuit on it — a rebuild that failed once
        left the store serving ZERO chunks for the rest of the process even
        though the cache file it had just decided to preserve was still on disk.
        Callers must therefore treat a ``None`` result as "keep what you have".
        """
        if self._index is not None:
            return self._index

        if not self.kb_path.exists():
            logger.warning("KB path '%s' does not exist — empty index", self.kb_path)
            self._index = KBVectorIndex()
            await self._save_empty_cache()
            return self._index

        if force_rebuild or not self._db_path.exists():
            # Rebuild WITHOUT deleting the persisted cache up front. The old
            # code unlinked vector_index.db before building: a rebuild that
            # then failed (embedding backend down, crash) left NO on-disk
            # cache at all — the next start fell back to keyword-only retrieval
            # until a successful rebuild. Instead we build with the cache
            # ignored and publish via _persist_index_to_db's atomic swap.
            self._ignore_cache = True
            try:
                built = await self._build_fresh(on_batch=on_batch)
            finally:
                self._ignore_cache = False
            if built is None:
                return None
            self._index = built
        elif not await asyncio.to_thread(self._cache_identity_ok):
            logger.warning(
                "Vector cache was built for a different schema or embedding model "
                "— rebuilding (%s)", self._db_path,
            )
            # Same as above: never destroy the (unusable but recoverable) old
            # cache before the new one is ready to replace it atomically.
            self._ignore_cache = True
            try:
                built = await self._build_fresh(on_batch=on_batch)
            finally:
                self._ignore_cache = False
            if built is None:
                return None
            self._index = built
        else:
            loaded = await self._load_incremental(on_batch=on_batch)
            if loaded is None:
                return None
            self._index = loaded

        return self._index

    async def rebuild(self) -> KBVectorIndex:
        """Force a full rebuild (drops the existing cache)."""
        self._index = None
        return await self.load(force_rebuild=True)

    async def shutdown(self) -> None:
        """Persist the index before shutdown (belt-and-suspenders)."""
        async with self._mutation_lock():
            if self._index is not None and not self._index.is_empty():
                await self._save_to_disk()

    async def _warm_retrieval_caches(self, idx: KBVectorIndex) -> None:
        """Pre-build the numpy rank matrix + BM25 corpus right after a mutation.

        Every mutation replaces the doc-list object, which INVALIDATES both
        retrieval caches (KBVectorIndex._mat_cache by identity, the BM25 corpus
        by identity+length) — without a warm-up the next real query pays both
        rebuilds (~0.9 s of CPU for 5.9k chunks: 457 ms matrix + 456 ms BM25,
        R6 in the 2026-11 review) on the critical reply path. Building them
        here, off the event loop in a worker thread, moves the cost to the
        mutation. Non-fatal: the lazy path in _ensure_matrix/KBVectorIndex.bm25
        still works if this fails.

        Both caches are built THROUGH the index object (P7 §F). This used to be
        ``import kb.retrievers; R._get_bm25(idx)`` — kb.index importing the
        package that imports kb.index, the one edge that made the two a real
        cycle, and the reason the corpus cache had to move to the object whose
        mutation invalidates it.
        """
        if idx.is_empty():
            return

        def _warm() -> None:
            idx._ensure_matrix()
            idx.bm25()

        try:
            await asyncio.to_thread(_warm)
        except Exception as exc:  # noqa: BLE001 — warm caches are an optimization
            logger.debug("Retrieval cache warm-up failed (%s); first query rebuilds lazily", exc)

    # ── Public updates ──────────────────────────────────────────────────

    async def update_single_document(self, file_path: str | pathlib.Path) -> bool:
        """Re-index a single document (add or replace). Returns True on success."""
        path = pathlib.Path(file_path)

        # P0 #3: hold the mutation lock across the ENTIRE read → embed →
        # merge → persist sequence.  The embed call below awaits for seconds,
        # during which a second concurrent update used to read the same stale
        # doc list and both merges overwrote each other (lost chunks).
        async with self._mutation_lock():
            if not path.is_file():
                logger.warning("File '%s' does not exist; skipping update", file_path)
                return False

            # Ensure we have a working index to merge into.  (Held-lock
            # variant — ``load()`` would deadlock on the non-reentrant lock.)
            # P6 #1: a failed load returns None — keep whatever index we had.
            if self._index is None or self._index.is_empty():
                loaded = await self._load_inner()
                if loaded is not None:
                    self._index = loaded

            try:
                entries, embeddings, fh_map = await self._embed_one_file(path)
            except Exception as exc:
                logger.warning("Failed to embed '%s': %s", path.name, exc)
                return False

            old_docs = list(self._index._docs) if self._index is not None else []
            key = _rel_key(self.kb_path, path)
            merged = self._merge_replace(old_docs, key, entries, embeddings,
                                         file_hash=fh_map.get(key))  # P2 #19
            self._index = KBVectorIndex.from_entries(
                self._entries_from_docs(merged),
                [d.embedding for d in merged],
                context_lines=self._context_lines,
            )

            await self._save_to_disk(changed={key})  # P2 #20: incremental
            await self._warm_retrieval_caches(self._index)
            if not entries and old_docs:
                # P6 #3: "success" here means the file contributed NOTHING and any
                # chunks it used to have were just deleted. That is the right
                # outcome for an empty or over-cap file, but it must not be
                # reported as a plain update — /upload_kb tells the user the file
                # was indexed otherwise.
                dropped = sum(1 for d in old_docs if d.source().lower() == key.lower())
                logger.warning(
                    "'%s' produced no indexable chunk(s) — %d previous chunk(s) dropped "
                    "(empty file, or over the %s-byte cap). It stays on disk but RAG "
                    "cannot see it.", key, dropped, f"{_MAX_BYTES_PER_FILE:,}",
                )
            else:
                logger.info("Updated index with '%s' (%d chunk(s))", key, len(entries))
            return True

    async def reembed_contextualized(
        self,
        content_hashes: set[str] | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> int:
        """#77: rebuild the vectors of chunks whose context line postdates them.

        Contextual Retrieval prepends a one-line context to a chunk at BOTH
        embed time and passage-assembly time (``passage_text()``).  A chunk that
        received its line AFTER it was embedded therefore keeps a vector of the
        RAW content: BM25 and the attached passage see the framing, the dense
        leg does not — exactly the gap the fill left open (#52, backlog #77).
        This rebuilds precisely those vectors from ``context_line + content``.

        *content_hashes* selects the chunks to rebuild; they are sidecar keys,
        i.e. the ``source_file\0content_hash`` composites (R5) that
        :func:`kb.contextual_gen._sidecar_key_of` produces.  ``None`` means
        "every chunk that has a context line" — the repair path for lines
        generated before this method existed.  Chunks without a line are never
        touched, so a run can never make an uncontextualized chunk behave
        differently.

        Vectors come from ``self._embedder`` — the index-WRITE embedder
        ``_embed_files`` uses — so refreshed rows stay in the same vector space
        as the rest of the cache (query-time embedding is untouched).

        Never corrupts: an embedding failure leaves the in-memory index and the
        on-disk cache exactly as they were and returns 0.  The sidecar lines
        already written still help, and the call is safely re-runnable.

        Windows (#80): a lag-only repair of a whole KB is ~5700 chunks, which is
        minutes of embedding, not a mutation. It therefore runs in windows of
        ``CONTEXTUAL_REEMBED_WINDOW`` chunks — each window is its own
        lock/persist/stamp cycle (so ``/upload_kb`` and ``/sync_kb`` are not
        frozen for minutes), completed windows survive a restart via the stamp,
        and the run stops early when *should_stop* fires or the embedding backend
        goes away (the GPU switching into ``image`` mode is the ordinary case).
        The next fill round picks up where it stopped.
        """
        from config.settings import (
            CONTEXTUAL_FILL_BATCH_PAUSE_S,
            CONTEXTUAL_REEMBED_WINDOW,
        )

        window = max(1, CONTEXTUAL_REEMBED_WINDOW)
        planned = self._reembed_candidates(content_hashes)
        if not planned:
            return 0
        hashes = [h for h, _src in planned]
        total_done = 0
        total_failed = 0
        windows = (len(hashes) + window - 1) // window
        for w in range(windows):
            chunk = set(hashes[w * window:(w + 1) * window])
            if should_stop is not None and should_stop():
                logger.info(
                    "Contextual re-embed: stopping after %d/%d window(s) (%d chunk(s) "
                    "refreshed) — the rest stays un-stamped for the next round.",
                    w, windows, total_done,
                )
                break
            if w and not await probe_remote():
                logger.info(
                    "Contextual re-embed: embedding backend went away at window %d/%d "
                    "(%d chunk(s) refreshed so far) — resuming on the next fill round.",
                    w + 1, windows, total_done,
                )
                break
            done, failed = await self._reembed_window(chunk)
            total_done += done
            total_failed += failed
            if windows > 1:
                logger.info(
                    "Contextual re-embed window %d/%d: %d chunk(s) refreshed "
                    "(%d/%d of the backlog)",
                    w + 1, windows, done, total_done, len(hashes),
                )
            if windows > 1 and total_done:
                # Give the embedder a beat between windows and let other mutations
                # in (the mutation lock is released inside _reembed_window).
                await asyncio.sleep(CONTEXTUAL_FILL_BATCH_PAUSE_S * 0.2)
        return total_done

    def _reembed_candidates(
        self, content_hashes: set[str] | None
    ) -> list[tuple[str, str]]:
        """(sidecar_key, source_file) of chunks whose vector lags their line.

        Idempotence (#80): already-stamped chunks are only included when the
        caller named them explicitly — a periodic repair can never re-embed the
        whole KB in a loop. Chunks without a line are never candidates.
        """
        inner = self._index
        if inner is None:
            return []
        return [
            (sidecar_key(doc.source(), doc.content), doc.source())
            for doc in inner._docs
            if doc.context_line
            and doc.content.strip()
            and (content_hashes is None
                 or sidecar_key(doc.source(), doc.content) in content_hashes)
            and (content_hashes is not None
                 or sidecar_key(doc.source(), doc.content) not in self._context_vec)
        ]

    async def _reembed_window(self, content_hashes: set[str]) -> tuple[int, int]:
        """One window of :meth:`reembed_contextualized` → (refreshed, failed).

        Holds the P0 #3 mutation lock for exactly this window: read → embed →
        swap → persist → stamp. Returns (0, 0) for an empty/unchanged window.
        """
        async with self._mutation_lock():
            if self._index is None:
                # Already holding the lock — call the lock-free core (load()
                # would deadlock on the non-reentrant lock).
                loaded = await self._load_inner()
                if loaded is not None:
                    self._index = loaded
            if self._index is None or self._index.is_empty():
                return 0, 0

            docs = list(self._index._docs)
            targets = [
                (i, doc) for i, doc in enumerate(docs)
                if sidecar_key(doc.source(), doc.content) in content_hashes
            ]
            if not targets:
                return 0, 0

            dim = next((len(d.embedding) for d in docs if d.embedding), 0)
            vectors = await self._encode_contextual_passages(
                [doc.passage_text() for _i, doc in targets], expected_dim=dim
            )

            new_docs = list(docs)
            changed_keys: set[str] = set()
            done = 0
            failed = 0
            for (i, doc), vec in zip(targets, vectors):
                if not vec:
                    failed += 1
                    continue
                new_docs[i] = dataclasses.replace(doc, embedding=vec)
                changed_keys.add(doc.source())
                done += 1
            if not done:
                logger.warning(
                    "Contextual re-embed: no vector could be refreshed for %d "
                    "candidate chunk(s) — index and cache left unchanged",
                    len(targets),
                )
                return 0, len(targets)

            # Replace the DOC LIST OBJECT, don't mutate entries in place: both
            # KBVectorIndex._ensure_matrix (P2 #17) and KBVectorIndex.bm25 (P7 §F)
            # cache by list IDENTITY + length, so an in-place embedding swap
            # would keep serving the stale matrix and the stale BM25 corpus.
            self._index._docs = new_docs
            self._index._mat_cache = None  # belt-and-braces (identity already changed)
            # P2 #20: only the files holding refreshed chunks are upserted.
            await self._save_to_disk_from(self._index, changed=changed_keys)
            await self._warm_retrieval_caches(self._index)
            # #80: only REFRESHED chunks get stamped. A failed one stays un-stamped
            # so the fill loop reports and repairs it on the next check instead of
            # hiding a mixed-space index behind a "covered" sidecar.
            self.stamp_context_vectors(
                {sidecar_key(d.source(), d.content)
                 for (i, d), vec in zip(targets, vectors) if vec}
            )
            self.save_stamp()
            logger.info(
                "Contextual re-embed: %d chunk(s) re-embedded with their context "
                "line (%d file(s) upserted%s)",
                done, len(changed_keys),
                f", {failed} left unrefreshed" if failed else "",
            )
            return done, failed

    async def _encode_contextual_passages(
        self, passages: list[str], *, expected_dim: int
    ) -> list[list[float] | None]:
        """Encode passages; fall back to one call per chunk when a batch fails.

        The write embedder has a fixed context window and some KB chunks tokenize
        close to it — a context line can push one chunk over.  One oversized
        chunk must not take its batch siblings down: on a batch failure every
        passage is retried alone and the unencodable ones come back as ``None``
        (the caller keeps their old vectors).
        """
        try:
            batch = await self._embedder.encode(list(passages))
            if len(batch) == len(passages):
                return [v if len(v) == expected_dim else None for v in batch]
            logger.warning(
                "Contextual re-embed: backend returned %d vector(s) for %d passage(s) "
                "— retrying chunk by chunk", len(batch), len(passages),
            )
        except Exception as exc:  # EmbeddingError / transport — handled per chunk below
            logger.warning(
                "Contextual re-embed batch of %d failed (%s) — retrying chunk by chunk",
                len(passages), exc,
            )
        out: list[list[float] | None] = []
        for doc_text in passages:
            try:
                vecs = await self._embedder.encode([doc_text])
            except Exception as exc:  # noqa: BLE001 — this chunk keeps its old vector
                logger.warning("Contextual re-embed: chunk failed individually (%s)", exc)
                out.append(None)
                continue
            vec = vecs[0] if vecs else None
            out.append(vec if vec and len(vec) == expected_dim else None)
        return out

    async def remove_document(self, file_path: str | pathlib.Path) -> bool:
        """Remove a document from the index. Returns True if something was removed."""
        async with self._mutation_lock():
            if self._index is None or self._index.is_empty():
                return False

            target = _rel_key(self.kb_path, pathlib.Path(file_path)).lower()
            old_count = self._index.count()
            self._index._docs = [
                doc for doc in self._index._docs
                if doc.source().lower() != target
            ]

            removed = old_count - self._index.count()
            if removed > 0:
                # P2 #20: incremental persist — the file's rows are gone from the
                # index, so the upsert path deletes them from the cache.
                await self._save_to_disk(changed=set())
                await self._warm_retrieval_caches(self._index)
                logger.info("Removed %d chunk(s) for '%s'", removed, target)
                return True

            logger.warning("No matching chunks found to remove for '%s'", file_path)
            return False

    async def sync_changes(self) -> tuple[KBVectorIndex, dict[str, object]]:
        """Sync the index with files added, renamed, changed, or deleted on disk.

        Cheap counterpart to :meth:`rebuild`: it reuses the disk cache and only
        re-embeds files whose chunks are missing or no longer match disk.  This
        covers documents that were never added through the Discord upload
        command (dropped into the KB folder, renamed, edited, or removed
        externally).

        Returns ``(index, report)`` where *report* contains
        ``added / changed / renamed / removed / failed`` lists (renamed is a
        list of ``(old_name, new_name)`` pairs) plus ``changed_count`` (files
        that needed re-embedding) and ``ok`` (False when the embedding backend
        failed for at least one file).
        """
        # P0 #3: serialize the whole scan → embed → merge → persist run so a
        # concurrent upload/sync cannot interleave and lose chunks.
        async with self._mutation_lock():
            if self._index is None or self._index.is_empty():
                # P6 #1: _load_inner returns None when the load FAILED (embedding
                # error) — then _index keeps what it had and the sync proceeds
                # from the current state instead of adopting an empty index.
                loaded = await self._load_inner()  # lock-free core — held
                if loaded is not None:
                    self._index = loaded

            files = await self._iter_files()
            rows = await self._read_cache_rows_async() if self._db_path.exists() else {}

            added: list[pathlib.Path] = []
            changed: list[pathlib.Path] = []
            removed: list[str] = []

            for path in files:
                cached = rows.get(_rel_key(self.kb_path, path))
                if cached is None:
                    added.append(path)
                elif not await self._chunks_valid(cached, path):
                    changed.append(path)

            disk_names = {_rel_key(self.kb_path, p).lower() for p in files}
            for name in rows:
                if name.lower() not in disk_names:
                    removed.append(name)

            # A file whose old name disappeared and whose new name is unindexed —
            # with identical content — is a rename, not remove+add.  Pair them by
            # content signature so the report stays honest and the user sees the
            # rename instead of two noisy entries.
            # Signatures are strip-normalized because cached chunk content is
            # stored stripped (chunker output) while raw disk text often keeps a
            # trailing newline — an un-stripped compare would miss plain renames.
            old_sig: dict[str, str] = {}
            for name in removed:
                chunks = rows.get(name) or []
                if chunks:
                    old_sig[name] = "\0".join(c["content"] for c in chunks)

            async def _new_sig(path: pathlib.Path) -> str:
                try:
                    return (await self._read_file_text(path)).strip()
                except OSError:
                    return ""

            async def _chunked_sig(path: pathlib.Path) -> str:
                """Signature in the shape *old_sig* has: cached chunk contents joined by NUL.

                P6 #8: comparing cached chunks against the raw file text can only
                ever match a file that chunked into ONE chunk. A renamed file with
                header-split sections therefore never paired, and /sync_kb reported
                one rename as "removed a.md" plus "added b.md" — a user reading that
                looks for a document that was never lost. (The chunks themselves came
                out right either way; only the report lied.)
                """
                try:
                    chunks = await self._rechunk(path)
                except Exception:  # noqa: BLE001 — reporting helper, never fatal
                    chunks = []
                if chunks:
                    return "\0".join(c.content for c in chunks)
                try:
                    return (await self._read_file_text(path)).strip()
                except OSError:
                    return ""

            used_old: set[str] = set()
            renamed: list[tuple[str, str]] = []
            still_added: list[pathlib.Path] = []
            for path in added:
                sig = await _new_sig(path)
                match = next(
                    (old for old in removed if old not in used_old and old_sig.get(old) == sig),
                    None,
                )
                if match is None and removed:
                    # Cheap compare above only fits single-chunk files; pay the one
                    # extra chunk pass before declaring it a fresh document.
                    csig = await _chunked_sig(path)
                    match = next(
                        (old for old in removed
                         if old not in used_old and old_sig.get(old) == csig),
                        None,
                    )
                if match:
                    used_old.add(match)
                    renamed.append((match, _rel_key(self.kb_path, path)))
                    changed.append(path)
                else:
                    still_added.append(path)

            # De-dup: a renamed file lands in both `still_added` (via `changed`)
            # and `changed` — embedding it twice would duplicate its chunks.
            to_embed: list[pathlib.Path] = []
            for p in still_added + changed:
                if p not in to_embed:
                    to_embed.append(p)

            failures: list[str] = []
            if to_embed:
                try:
                    new_entries, new_embeddings, new_fh = await self._embed_files(to_embed)
                except Exception as exc:
                    logger.warning("Sync-embed failed for %d file(s): %s", len(to_embed), exc)
                    failures = [_rel_key(self.kb_path, p) for p in to_embed]
                    new_entries, new_embeddings, new_fh = [], [], {}

            if to_embed or removed:
                old_docs = list(self._index._docs) if self._index is not None else []
                merged = old_docs
                for path in to_embed:
                    # Each replace targets exactly one source_file (relative path),
                    # so only hand it this file's own rows — keeps other files' rows
                    # intact and drops the old rows of a renamed file.
                    key = _rel_key(self.kb_path, path)
                    file_entries = [e for e in new_entries if e[2].lower() == key.lower()]
                    file_embs = [new_embeddings[i] for i, e in enumerate(new_entries) if e[2].lower() == key.lower()]
                    if file_entries:
                        merged = self._merge_replace(merged, key, file_entries, file_embs,
                                                     file_hash=new_fh.get(key))  # P2 #19
                # Drop rows for files that are gone from disk (renamed-away names
                # too, so a rename ends up as replace instead of duplicate).
                stale = {n.lower() for n in removed}
                merged = [d for d in merged if d.source().lower() not in stale]
                self._index = KBVectorIndex.from_entries(
                    self._entries_from_docs(merged),
                    [d.embedding for d in merged],
                    [d.file_hash for d in merged],  # P2 #19
                    context_lines=self._context_lines,
                )
                # Only persist a non-empty index — never wipe a good on-disk cache
                # with an empty one when the embedding backend is down.
                if not self._index.is_empty():
                    # P2 #20: incremental persist — only the embedded files changed;
                    # removed files' rows are pruned by the upsert path.
                    await self._save_to_disk(changed={_rel_key(self.kb_path, p) for p in to_embed})
                    await self._warm_retrieval_caches(self._index)

            added_keys = [_rel_key(self.kb_path, p) for p in still_added]
            changed_keys = [
                _rel_key(self.kb_path, p) for p in changed
                if _rel_key(self.kb_path, p) not in {r[1] for r in renamed}
            ]
            removed_keys = [n for n in removed if n not in used_old]
            report: dict[str, object] = {
                "added": added_keys,
                "changed": changed_keys,
                "renamed": renamed,
                "removed": removed_keys,
                "failed": failures,
                "changed_count": len(to_embed),
                "ok": not failures,
            }
            logger.info(
                "KB sync: %d added, %d changed, %d renamed, %d removed, %d failed (%d chunk(s) total)",
                len(added_keys), len(changed_keys), len(renamed),
                len(removed_keys), len(failures),
                self._index.count() if self._index else 0,
            )
            # P6 #1: when the load itself failed, _index stays unset (so the next
            # load retries). Hand back an EMPTY index for this call only — never
            # assign it, or this call would adopt the empty state the fix is about.
            return self._index if self._index is not None else KBVectorIndex(), report

    # ── Querying ────────────────────────────────────────────────────────

    def get_index(self) -> KBVectorIndex | None:
        """Return the in-memory vector index (or None if not loaded)."""
        return self._index

    @property
    def db_path(self) -> pathlib.Path:
        return self._db_path

    # ── Build paths ─────────────────────────────────────────────────────

    async def _build_fresh(
        self, on_batch: Callable[[int, int], Any] | None = None
    ) -> KBVectorIndex | None:
        """Build the full index from disk, reusing cached embeddings where possible.

        Returns ``None`` when the embedding step raised and nothing could be
        built (P6 #1) — the caller then leaves ``self._index`` unset so the next
        load retries instead of serving an empty index forever.
        """
        files = await self._iter_files()
        if not files:
            logger.warning("No indexable files found in '%s'", self.kb_path)
            idx = KBVectorIndex()
            await self._save_empty_cache()
            return idx

        # _ignore_cache: rebuilds must not resurrect vectors they were told to
        # ignore (force-rebuild, or a cache built for another model/schema).
        cached_rows = (
            {} if self._ignore_cache or not self._db_path.exists()
            else await self._read_cache_rows_async()
        )
        to_embed_files: list[pathlib.Path] = []

        entries: list[tuple[str, str, str]] = []   # (display_name, content, source_file)
        embeddings: list[list[float]] = []
        file_hash_by_key: dict[str, str] = {}      # P2 #19
        embed_failed = False                       # P6 #1

        for path in files:
            key = _rel_key(self.kb_path, path)
            cached = cached_rows.get(key)
            if cached is not None and await self._chunks_valid(cached, path):
                for c in cached:
                    entries.append((c["doc_name"], c["content"], key))
                    embeddings.append(c["embedding"])
                fh = cached[0].get("file_hash")    # P2 #19: carry forward (None on legacy)
                if fh:
                    file_hash_by_key[key] = fh
                continue

            # Not cached, changed, or stale — re-embed the whole file.
            to_embed_files.append(path)

        logger.info(
            "Index build: %d file(s) — %d chunk(s) from cache, %d file(s) need embedding",
            len(files), len(entries), len(to_embed_files),
        )

        if to_embed_files:
            try:
                new_entries, new_embeddings, new_fh = await self._embed_files(
                    to_embed_files, on_batch=on_batch
                )
            except Exception as exc:
                embed_failed = True
                logger.warning(
                    "Fresh index build failed: %s — embedding backend may be down", exc
                )
                new_entries, new_embeddings, new_fh = [], [], {}
            entries.extend(new_entries)
            embeddings.extend(new_embeddings)
            file_hash_by_key.update(new_fh)          # P2 #19

        if not embeddings:
            if embed_failed:
                # P6 #1: the backend failed and NOTHING was built. Return None
                # so _load_inner does NOT adopt an empty index: the cache file
                # this path deliberately kept is then used by the next load(),
                # instead of being shadowed forever by an empty in-memory index.
                logger.error(
                    "Index build produced no chunks for '%s' and the embedding step "
                    "failed — keeping the cached index for the next load; RAG runs on "
                    "keyword fallback until the backend answers",
                    self.kb_path,
                )
                return None
            logger.error("Index build produced no chunks for '%s' — check embedding backend connectivity", self.kb_path)
            # A rebuild that embedded NOTHING (backend down) must NOT clobber
            # the existing on-disk cache with an empty one — keep it so the
            # next start still serves cached vectors. Only persist the empty
            # cache when there was nothing to embed (genuinely empty KB).
            if not (self._ignore_cache and to_embed_files):
                await self._save_empty_cache()
            return KBVectorIndex()

        aligned_hashes = [file_hash_by_key.get(e[2]) for e in entries]  # P2 #19
        idx = KBVectorIndex.from_entries(entries, embeddings, aligned_hashes,
                                         context_lines=self._context_lines)
        await self._save_to_disk_from(idx)
        await self._warm_retrieval_caches(idx)
        logger.info("Index ready: %d chunk(s) from %d file(s), persisted to %s",
                    idx.count(), len(files), self._db_path)
        return idx

    async def _load_incremental(
        self, on_batch: Callable[[int, int], Any] | None = None
    ) -> KBVectorIndex | None:
        """Load from cache, re-embedding only changed/missing files.

        Never raises: if the embedding backend is down, the previously
        cached chunks are still returned (minus the stale ones) so RAG
        degrades to "cached subset + keyword fallback" instead of failing.

        Returns ``None`` when NOTHING was reusable and the re-embed failed
        (P6 #2): persisting an empty index there would delete every cached row
        (``_persist_upsert`` prunes rows for files the index no longer holds),
        which is the exact cache-wipe :meth:`_build_fresh` and
        :meth:`sync_changes` both refuse.
        """
        files = await self._iter_files()
        cached_rows = await self._read_cache_rows_async()

        entries: list[tuple[str, str, str]] = []
        embeddings: list[list[float]] = []
        to_embed_files: list[pathlib.Path] = []
        file_hash_by_key: dict[str, str] = {}      # P2 #19
        purged_keys: set[str] = set()              # #75: stale Notes rows dropped

        for path in files:
            key = _rel_key(self.kb_path, path)
            cached = cached_rows.get(key)
            if cached is None or not await self._chunks_valid(cached, path):
                # New file, or any chunk changed → re-embed the whole file.
                to_embed_files.append(path)
                continue
            cached = self._purge_superseded_notes(cached, path)
            if len(cached) < len(cached_rows[key]):
                purged_keys.add(key)
            for c in cached:
                entries.append((c["doc_name"], c["content"], key))
                embeddings.append(c["embedding"])
            fh = cached[0].get("file_hash")         # P2 #19: carry forward (None on legacy)
            if fh:
                file_hash_by_key[key] = fh

        reused = len(entries)
        embed_failed = False                       # P6 #2
        if to_embed_files:
            try:
                new_entries, new_embeddings, new_fh = await self._embed_files(
                    to_embed_files, on_batch=on_batch
                )
            except Exception as exc:
                embed_failed = True
                logger.warning(
                    "Incremental update failed (%d file(s) not re-embedded: %s): %s — "
                    "serving %d cached chunk(s) only",
                    len(to_embed_files), [_rel_key(self.kb_path, p) for p in to_embed_files], exc, reused,
                )
                new_entries, new_embeddings, new_fh = [], [], {}
            entries.extend(new_entries)
            embeddings.extend(new_embeddings)
            file_hash_by_key.update(new_fh)         # P2 #19
            logger.info(
                "Incremental load: %d cached + %d newly embedded chunk(s) (%d file(s) refreshed)",
                reused, len(new_entries), len(to_embed_files),
            )
        else:
            logger.info("Cache HIT: %d chunk(s) loaded from disk, 0 API calls", reused)

        aligned_hashes = [file_hash_by_key.get(e[2]) for e in entries] if embeddings else None  # P2 #19
        if embed_failed and reused == 0:
            # P6 #2: no cached chunk survived and the backend refused to embed
            # any of them. Writing the empty index here would DELETE every row
            # in the cache (the upsert prunes rows for files the index no longer
            # holds), so the next start would have nothing to fall back to. Keep
            # the cache, hand back nothing, and let the next load retry.
            logger.warning(
                "Incremental load: 0 reusable chunk(s) and %d file(s) could not be "
                "re-embedded — on-disk cache left UNTOUCHED (%s)",
                len(to_embed_files), self._db_path,
            )
            return None
        idx = (KBVectorIndex.from_entries(entries, embeddings, aligned_hashes,
                                          context_lines=self._context_lines)
               if embeddings else KBVectorIndex())
        # P2 #20: incremental persist — only the refreshed files changed; rows
        # for files deleted since the cache was written are pruned by the upsert path.
        if idx is not None:
            changed = {_rel_key(self.kb_path, p) for p in to_embed_files} | purged_keys
            await self._save_to_disk_from(idx, changed=changed)
            await self._warm_retrieval_caches(idx)
        return idx

    # ── Embedding helpers ───────────────────────────────────────────────

    async def _embed_files(
        self,
        paths: list[pathlib.Path],
        on_batch: Callable[[int, int], Any] | None = None,
    ) -> tuple[list[tuple[str, str, str]], list[list[float]], dict[str, str]]:
        """Chunk + embed a set of files. Returns (entries, embeddings, file_hashes).

        *file_hashes* maps each file's KB-relative key to its SHA-256 (P2 #19),
        so the cache can skip re-chunking unchanged files on the next load.
        """
        from kb.chunker import Chunker

        flat: list[tuple[str, str, str]] = []  # (display_name, content, source_file)
        file_hashes: dict[str, str] = {}
        for path in paths:
            key = _rel_key(self.kb_path, path)
            # P2 #19: record the source file's hash (off-loop) while we're here,
            # so a later load can skip re-chunking if the file is unchanged.
            fh = await self._file_hash(path)
            if fh is not None:
                file_hashes[key] = fh
            try:
                chunks = await Chunker.split_file(path)
            except Exception as exc:
                logger.warning("Chunking failed for '%s': %s", path.name, exc)
                chunks = []
            if not chunks:
                # Whole-file fallback (small/unsupported files).
                #
                # P6 #3: the fallback must obey the SAME cap the walk and the
                # chunker already applied. It used to call _read_file_text() — a
                # whole-file read with no cap — so update_single_document() on a
                # 1.5 MB file embedded ONE 1 500 000-char chunk: far past the
                # embedder's context window (silently truncated there) and far
                # past anything the chunker will ever produce for that file again.
                # The next load/sync then skipped the file as "over the cap" and
                # reported it as REMOVED — index it, then delete it, silently.
                try:
                    size = await asyncio.to_thread(lambda: path.stat().st_size)
                except OSError:
                    continue
                if size > _MAX_BYTES_PER_FILE:
                    logger.warning(
                        "Not indexing '%s': %s bytes exceed the %s-byte KB file cap "
                        "(_iter_kb_files, Chunker and validate_upload all refuse it) — "
                        "split the file to index it",
                        key, f"{size:,}", f"{_MAX_BYTES_PER_FILE:,}",
                    )
                    continue
                try:
                    text = (await self._read_file_text(path)).strip()
                except OSError:
                    continue
                if text:
                    flat.append((path.name, text, key))
                continue
            for c in chunks:
                flat.append((f"{c.display_name} [{c.section_path}]", c.content, key))

        if not flat:
            return [], [], file_hashes

        # Tier 2: embed the CONTEXTUAL passage (context line + original text)
        # when a sidecar entry exists, so vectors carry chunk-specific framing.
        passages = [
            f"{ctx}\n\n{content}"
            if (ctx := self._ctx_lookup(_key, content))
            else content
            for _display, content, _key in flat
        ]
        # Only forward the hook when a caller asked for it — keeps duck-typed
        # stand-ins with a plain encode(texts) signature working.
        if on_batch is not None:
            embeddings = await self._embedder.encode(passages, on_batch=on_batch)
        else:
            embeddings = await self._embedder.encode(passages)
        return flat, embeddings, file_hashes

    async def _embed_one_file(self, path: pathlib.Path) -> tuple[list[tuple[str, str, str]], list[list[float]], dict[str, str]]:
        return await self._embed_files([path])

    async def _file_hash(self, path: pathlib.Path) -> str | None:
        """P2 #19: SHA-256 of *path*'s bytes, off the event loop (P0 #4)."""
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError:
            return None
        return _file_hash_bytes(data)

    async def _chunks_valid(self, cached: list[_CacheRow], file: pathlib.Path) -> bool:
        """True when cached chunks for *file* match the on-disk chunking exactly.

        P2 #19 fast path: if the cached rows carry a *source file hash* and it
        matches the file on disk, the chunks are guaranteed valid — the chunker
        is a deterministic function of the file's bytes, so unchanged bytes mean
        unchanged chunks.  This skips the expensive re-chunk entirely (one file
        read for the hash instead of read + regex-split + ChunkInfo build).

        When no file hash is stored (legacy v3 cache) we fall back to the
        original re-chunk-and-compare path.
        """
        if not cached:
            return False
        if any(_content_hash(c["content"]) != c["content_hash"] for c in cached):
            return False
        # P2 #19: source-file hash decides validity when available.
        stored_fh = cached[0].get("file_hash")
        if stored_fh:
            disk_fh = await self._file_hash(file)
            if disk_fh is None:
                return False  # file vanished / unreadable → stale
            # Unchanged bytes → chunks still valid; changed bytes → stale.
            # (Re-chunking on mismatch is unnecessary: different bytes always
            # produce different chunks, so the hash is a sufficient test.)
            return disk_fh == stored_fh
        # Legacy (no stored file hash): re-chunk the file from disk and compare.
        try:
            chunks = await self._rechunk(file)
        except Exception as exc:  # noqa: BLE001 — the weaker comparison decides below
            # P14 §B3: with no chunks to compare, the fallback compares the file's raw
            # text against the cached passage list — a WEAKER test that can call a cache
            # fresh on a single-chunk file even though the chunker could not reproduce
            # anything. That fallback is defensible; choosing it in silence is not.
            logger.warning(
                "Cache validity check for '%s': could not re-chunk the file (%s: %s) — "
                "falling back to a whole-file text comparison, which accepts a cache it "
                "cannot prove is current",
                file.name, type(exc).__name__, exc,
            )
            chunks = []

        expected: list[str] = []
        if chunks:
            expected = [c.content for c in chunks]
        else:
            # Fallback mirrors _embed_files: whole-file raw text.
            try:
                text = (await self._read_file_text(file)).strip()
            except OSError:
                return False
            if text:
                expected = [text]

        if len(expected) != len(cached):
            return False
        return all(ec == c["content"] for ec, c in zip(expected, cached))

    # ── In-memory merge helpers ─────────────────────────────────────────

    # ── Session-log dedup purge (#75) ───────────────────────────────────

    def _purge_superseded_notes(self, cached: list[_CacheRow], path: pathlib.Path) -> list[_CacheRow]:
        """Drop stale raw-``Notes`` chunks from a file that has the canonical
        merged Session Log (pipeline review #74 F1 companion, backlog #75).

        The chunker already strips that region at split time, but files whose
        bytes are unchanged since before the change still carry their Notes
        chunks in the cache (file-hash validation skips re-chunking — by
        design). This purge removes them from the loaded rows using the
        already-validated embeddings (zero re-embedding); the caller adds the
        file to the ``changed`` upsert set so the DB rows are pruned too.

        Files WITHOUT the canonical merged header — an active session (no log
        yet, live notes must stay searchable) or a session that ended without
        a merge — keep their Notes chunks untouched.
        """
        if not any(_is_raw_session_notes_chunk(c["doc_name"]) for c in cached):
            return cached
        from kb.chunker import (  # lazy: kb.index ← kb.chunker
            CANON_SESSION_LOG_RE, SESSION_NOTES_HEADER_RE,
        )
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return cached
        # Same guard as the chunker strip: a live Notes region is superseded
        # only when it sits BEFORE the canonical merged-log header (a `## Notes`
        # written inside the merged log body is part of the chronicle, not
        # superseded scratch).
        canon = CANON_SESSION_LOG_RE.search(text)
        notes_at = SESSION_NOTES_HEADER_RE.search(text)
        if canon is None or notes_at is None or notes_at.start() > canon.start():
            return cached
        kept = [c for c in cached if not _is_raw_session_notes_chunk(c["doc_name"])]
        if len(kept) != len(cached):
            logger.info(
                "Session-note dedup (#75): dropped %d superseded `## Notes` chunk(s) "
                "for '%s' — the canonical merged log is the session's RAG content",
                len(cached) - len(kept), _rel_key(self.kb_path, path),
            )
        return kept

    # ── P0 #4: blocking-IO helpers (offloaded to a worker thread) ──

    async def _iter_files(self) -> list[pathlib.Path]:
        """Directory walk off the event loop (P0 #4)."""
        return await asyncio.to_thread(_iter_kb_files, self.kb_path)

    async def _read_cache_rows_async(self) -> dict[str, list[_CacheRow]]:
        """SQLite cache read off the event loop (P0 #4)."""
        return await asyncio.to_thread(self._read_cache_rows)

    async def _read_file_text(self, path: pathlib.Path) -> str:
        """Whole-file read + decode off the event loop (P0 #4)."""
        return await asyncio.to_thread(
            _read_text_sync, path
        )

    async def _rechunk(self, path: pathlib.Path) -> list[ChunkInfo]:
        """Re-chunk from disk off the event loop (P0 #4).

        ``Chunker.split_file`` is a pure CPU/IO pass (read file, regex
        split) — running it on the loop froze the whole bot for large docs.
        """
        from kb.chunker import Chunker
        return await asyncio.to_thread(Chunker.split_file_sync, path)

    # ── In-memory merge helpers ─────────────────────────────────────────

    @staticmethod
    def _entries_from_docs(docs: list[_DocEntry]) -> list[tuple[str, str, str]]:
        return [(d.display_name, d.content, d.source()) for d in docs]

    @staticmethod
    def _merge_replace(
        docs: list[_DocEntry],
        source_file: str,
        new_entries: list[tuple[str, str, str]],
        new_embeddings: list[list[float]],
        file_hash: str | None = None,  # P2 #19
    ) -> list[_DocEntry]:
        """Replace all chunks for *source_file* with the newly embedded ones."""
        kept = [d for d in docs if d.source().lower() != source_file.lower()]
        for (name, content, src), emb in zip(new_entries, new_embeddings):
            kept.append(_DocEntry(display_name=name, content=content, embedding=emb,
                                  source_file=src, file_hash=file_hash))
        return kept

    # ── SQLite persistence ──────────────────────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        os.makedirs(self.persist_dir, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path))
        conn.execute(_SCHEMA_CREATE_DOC_INDEX)
        conn.execute(_SCHEMA_CREATE_METADATA)
        # P2 #19: migrate v3 caches that lack the file_hash column
        # (CREATE TABLE IF NOT EXISTS won't add a new column to an existing table).
        cols = {r[1] for r in conn.execute("PRAGMA table_info(document_index)")}
        if "file_hash" not in cols:
            conn.execute("ALTER TABLE document_index ADD COLUMN file_hash TEXT")
        return conn

    def _read_cache_rows(self) -> dict[str, list[_CacheRow]]:
        """Return cached chunks keyed by source file (ALL rows per file, in id order).

        Returns an empty dict for legacy/corrupt caches (no content-hash schema),
        which callers treat as "nothing cached — re-embed everything".
        Synchronous — call via ``_read_cache_rows_async`` (P0 #4) from async code.
        """
        if not self._db_path.exists():
            return {}
        try:
            conn = sqlite3.connect(str(self._db_path))
            # Tolerate pre-v3 schemas (no content_hash / embedding columns).
            cols = {r[1] for r in conn.execute("PRAGMA table_info(document_index)")}
            if "content_hash" not in cols or "embedding" not in cols:
                conn.close()
                return {}
            # Uniform 6-column select (aliases) so unpacking is stable across
            # v2 (no source_file) / v3 (no file_hash) / v4 caches.
            src_col = "source_file" if "source_file" in cols else "doc_name"
            fh_col = "file_hash" if "file_hash" in cols else "NULL"  # P2 #19
            select = (f"SELECT {src_col} AS s, doc_name AS d, content AS c, "
                      f"content_hash AS ch, {fh_col} AS fh, embedding AS e "
                      f"FROM document_index ORDER BY id")
            rows = conn.execute(select).fetchall()
            conn.close()
        except sqlite3.Error as exc:
            logger.warning("Could not read index cache: %s", exc)
            return {}

        result: dict[str, list[_CacheRow]] = {}
        # P2 #22: legacy rows are keyed by *basename* (no "/").  Re-keying
        # those used to run a full ``_iter_kb_files`` rglob *per row*.  Instead
        # resolve the KB file list ONCE (lazily, only when a legacy row is seen)
        # and match every row against it in a single pass.  A fully modern
        # cache (all keys already contain "/") never walks the directory.
        basename_map: dict[str, list[str]] | None = None
        # P14 §B2: rows whose embedding cannot be unpacked are skipped — that part is
        # correct (a corrupt BLOB must not poison the load, P6 §1) but it used to be
        # silent, and the log line an operator then reads is whichever *other* failure
        # happened to be nearby. Measured on a 2-chunk cache with one BLOB broken:
        #   backend down   -> "Incremental update failed … serving 1 cached chunk(s) only"
        #                     (the chunk was lost to the BLOB, not the backend, and it
        #                     will not come back when the backend returns)
        #   file deleted   -> "Cache HIT: 1 chunk(s) loaded from disk" — the cache reads
        #                     as if it had ever held one chunk.
        # The drop is now named, so the two cases say which one happened.
        dropped: list[tuple[str, str]] = []

        def _resolve_legacy(source: str) -> str:
            if "/" in source:
                return source
            nonlocal basename_map
            if basename_map is None:
                basename_map = {}
                for p in _iter_kb_files(self.kb_path):  # exactly one walk
                    basename_map.setdefault(p.name, []).append(
                        _rel_key(self.kb_path, p)
                    )
            matches = basename_map.get(source)
            if matches and len(matches) == 1:
                return matches[0]
            # Ambiguous (or absent) basename — leave as-is; the caller will
            # re-embed that file rather than guess wrong.
            return source

        for source, display, content, content_hash, file_hash, emb_blob in rows:
            try:
                emb = _unpack_embedding(emb_blob)
            except Exception as exc:  # noqa: BLE001 — a bad row must not lose the whole cache
                dropped.append((display, type(exc).__name__))
                continue
            if not emb:
                dropped.append((display, "empty embedding"))
                continue
            # v2 caches: source == display (both are the display name).
            # Derive the real source filename from it.
            if source == display and " [" in source:
                m = re.match(r"^\S+\.(?:txt|md|csv|html|xml|rtf)\b", source)
                source = m.group(0) if m else source.split(" [")[0]
            # v3 caches that predate the per-session folder layout keyed rows by
            # *basename* — re-key to the file's KB-relative path (single pass,
            # one directory walk total; ambiguous rows fall through unchanged).
            source = _resolve_legacy(source)
            result.setdefault(source, []).append({
                "doc_name": display,
                "content": content,
                "content_hash": content_hash,
                "embedding": emb,
                "file_hash": file_hash,  # P2 #19 (None on legacy v3 caches)
            })
        if dropped:
            preview = ", ".join(f"{name} ({reason})" for name, reason in dropped[:5])
            more = f" (+{len(dropped) - 5} more)" if len(dropped) > 5 else ""
            logger.warning(
                "Index cache: %d cached chunk(s) dropped — unreadable embedding blob: %s%s. "
                "They are re-embedded only if the source file is still on disk and the "
                "embedding backend answers; until then the served index is short this many "
                "passage(s).",
                len(dropped), preview, more,
            )
        return result

    def _embedding_dim(self, idx: KBVectorIndex | None) -> str:
        if idx is None:
            return ""
        for doc in idx._docs:
            if doc.embedding:
                return str(len(doc.embedding))
        return ""

    def _write_metadata(self, conn: sqlite3.Connection, idx: KBVectorIndex | None, now: float) -> None:
        rows = {
            "kb_path": str(self.kb_path),
            "schema_version": _SCHEMA_VERSION,
            "updated_at": str(now),
            "embedding_model": self.model_name,
            # R4 (review 2026-11): stamp the model that ACTUALLY wrote the
            # vectors (the store's write-side embedder), not just the
            # query-side model name the identity check previously assumed
            # equaled it. _cache_identity_ok validates both. getattr guard:
            # tests swap in duck-typed fake embedders without a model_name.
            "index_embedding_model": getattr(self._embedder, "model_name",
                                             self.model_name),
            "embedding_dim": self._embedding_dim(idx),
        }
        conn.executemany(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            list(rows.items()),
        )

    def _cache_identity_ok(self) -> bool:
        """False when the on-disk cache was built for another model or schema.

        Old vectors must not be ranked against a new model's query embedding:
        the same width returns nonsense, and a different width matches nothing.
        """
        if not self._db_path.exists():
            return False
        try:
            conn = sqlite3.connect(str(self._db_path))
            meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
            conn.close()
        except sqlite3.Error:
            return False
        if meta.get("schema_version") != _SCHEMA_VERSION:
            return False
        if meta.get("embedding_model") != self.model_name:
            return False
        # R4 (review 2026-11): legacy caches carry only the query-side stamp
        # (which historically equaled the writer); newer ones also stamp the
        # WRITE-side model — if present it must match the current writer, or
        # the on-disk vectors were embedded by a different model than this
        # store would use.
        stamped_writer = meta.get("index_embedding_model")
        if stamped_writer is not None and stamped_writer != getattr(
                self._embedder, "model_name", self.model_name):
            return False
        return True

    def _persist_index_to_db(self, idx: KBVectorIndex) -> None:
        """Synchronous SQLite persistence — atomic temp-file swap.

        Runs in a worker thread via ``asyncio.to_thread`` (P0 #4) so a large
        index never blocks the event loop.  The connection is created and
        used entirely within that one thread.
        """
        tmp_path = self._db_path.with_suffix(".tmp")
        try:
            os.makedirs(self.persist_dir, exist_ok=True)
            if tmp_path.exists():
                tmp_path.unlink()

            conn = sqlite3.connect(str(tmp_path))
            # Some filesystems (e.g. the sandbox's Windows mount) cannot create
            # SQLite journal files — "attempt to write a readonly database".
            # An in-memory journal needs no extra file; harmless elsewhere since
            # this tmp DB is written by exactly one connection.
            conn.execute("PRAGMA journal_mode=MEMORY")
            conn.execute(_SCHEMA_CREATE_DOC_INDEX)
            conn.execute(_SCHEMA_CREATE_METADATA)

            now = time.time()
            rows = []
            for doc in idx._docs:
                if doc.embedding is None:
                    continue
                emb_bytes = _pack_embedding(doc.embedding)
                rows.append(
                    (doc.source(), doc.display_name, doc.content,
                     _content_hash(doc.content), doc.file_hash,  # P2 #19
                     emb_bytes, now)
                )

            conn.executemany(
                "INSERT INTO document_index "
                "(source_file, doc_name, content, content_hash, file_hash, embedding, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._write_metadata(conn, idx, now)
            conn.commit()
            conn.close()

            os.replace(tmp_path, self._db_path)  # atomic on POSIX
            logger.debug("Saved %d chunk(s) to %s", len(rows), self._db_path)
        except Exception as exc:
            logger.error("Failed to save index to disk: %s", exc, exc_info=True)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    def _persist_upsert(self, idx: KBVectorIndex, changed: set[str]) -> None:
        """P2 #20: incrementally persist — replace changed files, delete removed
        ones — WITHOUT rewriting the whole cache.

        Runs in a worker thread (P0 #4) directly on the LIVE db (no tmp-file
        swap), so only the affected rows are written and every other row keeps
        its SQLite page/offset.  ``changed`` holds the source_file keys whose
        rows were (re)embedded; rows for files that are in the cache but absent
        from *idx* are deleted (covers remove_document / removed-in-sync).

        The full rewrite (:meth:`_persist_index_to_db`) is kept as the periodic
        compaction path — it's used for fresh builds, which is the one case that
        legitimately touches every row.
        """
        conn = self._conn()  # ensures schema + file_hash migration on the live DB
        try:
            # A pre-v3 (v2) cache has no source_file column — the incremental
            # upsert can't target rows by key on it.  Fall back to the atomic
            # full rewrite, which rebuilds the table with the current schema.
            cols = {r[1] for r in conn.execute("PRAGMA table_info(document_index)")}
            if "source_file" not in cols:
                conn.close()
                self._persist_index_to_db(idx)
                return  # finally's close() is a safe no-op on a closed connection
            now = time.time()
            # 1. Replace rows for the changed files (delete old, insert new).
            for key in changed:
                conn.execute("DELETE FROM document_index WHERE source_file = ?", (key,))
                file_rows = []
                for doc in idx._docs:
                    if doc.source().lower() != key.lower() or doc.embedding is None:
                        continue
                    file_rows.append(
                        (doc.source(), doc.display_name, doc.content,
                         _content_hash(doc.content), doc.file_hash,  # P2 #19
                         _pack_embedding(doc.embedding), now)
                    )
                if file_rows:
                    conn.executemany(
                        "INSERT INTO document_index "
                        "(source_file, doc_name, content, content_hash, file_hash, "
                        "embedding, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        file_rows,
                    )
            # 2. Delete rows for files no longer present in the index.
            kept = {doc.source().lower() for doc in idx._docs}
            for (src,) in conn.execute(
                "SELECT source_file FROM document_index"
            ).fetchall():
                if src.lower() not in kept:
                    conn.execute("DELETE FROM document_index WHERE source_file = ?", (src,))
            # 3. Refresh metadata (schema/model may be unset on a legacy cache).
            self._write_metadata(conn, idx, now)
            conn.commit()
            logger.debug("Incremental save: %d changed file(s) upserted, pruned removed → %s",
                         len(changed), self._db_path)
        except Exception as exc:
            logger.error("Failed to incrementally save index: %s", exc, exc_info=True)
            raise
        finally:
            try:
                conn.close()
            except Exception as exc:
                logger.debug("index: closing the incremental-save connection failed: %r", exc)

    async def _save_to_disk(self, *, changed: set[str] | None = None) -> None:
        if self._index is not None:
            await self._save_to_disk_from(self._index, changed=changed)

    async def _save_to_disk_from(
        self, idx: KBVectorIndex, *, changed: set[str] | None = None
    ) -> None:
        """Persist the index to SQLite, off the event loop (P0 #4).

        P2 #20: when *changed* is provided (a set of source_file keys, possibly
        empty), persist incrementally — upsert those files + delete removed ones
        instead of rewriting the whole cache.  When it is ``None`` (a full build
        or shutdown flush), do the atomic full rewrite (which also serves as the
        periodic compaction pass).
        """
        if changed is not None:
            await asyncio.to_thread(self._persist_upsert, idx, changed)
        else:
            await asyncio.to_thread(self._persist_index_to_db, idx)

    async def _save_empty_cache(self) -> None:
        """Persist an empty (but schema-valid) cache so we don't retry forever."""
        await self._save_to_disk_from(KBVectorIndex())
