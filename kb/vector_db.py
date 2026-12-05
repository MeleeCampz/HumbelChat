"""In-memory vector index for KB document retrieval using OpenAI-compatible backend embeddings.

Provides cosine-similarity based document ranking as an alternative to the
keyword-matching engine in reader.py.  Documents are **chunked** semantically
before embedding so that queries for specific topics (e.g., "time system")
hit only relevant sections — not drowned out by unrelated content.

Uses ``kb.embedder.Embedder`` powered by the configured INFER_URL
(OpenAI-compatible) backend with model from ``EMBEDDING_MODEL`` env var (default: ``nomic-embed-text:latest``).
"""
from __future__ import annotations

import hashlib
import logging
import math
import pathlib
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

logger = logging.getLogger(__name__)


# ──────────────────────────── Chunking provider ──────────────────────

from kb.chunker import Chunker
from kb.reader import _extract_ext


# ──────────────────────────── Embedding provider ──────────────────────

from kb.embedder import Embedder


def _wrap_query_instruct(text: str) -> str:
    """Apply the optional query-side task instruction (Qwen3-Embedding style).

    Instruction-aware embedding models rank queries better when each query is
    prefixed with a short English task description while documents stay plain.
    Reads ``config.settings.EMBED_QUERY_INSTRUCT`` at call time so tests can
    monkeypatch it; empty (default) = pass-through, which keeps every existing
    vector space untouched. Applied to QUERIES only — index/document embedding
    paths never call this.
    """
    from config import settings
    instr = settings.EMBED_QUERY_INSTRUCT
    if instr:
        return f"Instruct: {instr}\nQuery:{text}"
    return text


# ──────────────────────────── Data structures ─────────────────────────

def _content_hash(content: str) -> str:
    """SHA-256 of a chunk's ORIGINAL text — the key into the contextual sidecar."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def sidecar_key(source_file: str, content: str) -> str:
    """R5: the context-sidecar lookup key — the (file, content) PAIR.

    Keying by content hash alone made byte-identical chunks in different files
    share ONE generated context line, so ``passage_text()`` told the model the
    wrong provenance (live case: the same item-index header in three parts of
    one book). NUL-separated so no path/content ambiguity is possible; the hash
    part is unchanged, so a legacy bare-hash key can always be recognized.
    """
    return f"{source_file}\0{_content_hash(content)}"


@dataclass
class _DocEntry:
    """Internal representation of an indexed document chunk."""
    display_name: str
    content: str
    embedding: list[float] | None = field(default=None, repr=False)
    source_file: str | None = field(default=None, repr=False)
    # P2 #19: SHA-256 of the SOURCE file on disk. Lets the cache skip
    # re-chunking a file whose content is unchanged (chunker is deterministic).
    file_hash: str | None = field(default=None, repr=False)
    # Tier 2 (#39 item 7): one-line chunk-specific context (Contextual
    # Retrieval). Empty when no contextual sidecar exists — every consumer
    # then sees exactly the legacy behaviour.
    context_line: str = field(default="", repr=False)

    def source(self) -> str:
        """Best-effort original filename for this chunk (for cache bookkeeping)."""
        if self.source_file:
            return self.source_file
        # Legacy entries: display name is "name.md [Section]" — the stem is the file.
        return self.display_name.split(" [")[0]

    def retrieval_name(self) -> str:
        """Name used to group chunks for a reply.

        The stored display name is often just the basename (``notes.md [Full
        Document]``). The source path is unique across session folders, so
        retrieval uses that when it differs from the basename.
        """
        source = (self.source_file or "").replace("\\", "/")
        name = self.display_name
        if not source:
            return name
        if " [" in name:
            file_part, section = name.split(" [", 1)
            section = " [" + section
        else:
            file_part, section = name, ""
        if file_part.replace("\\", "/") == source:
            return name
        return f"{source}{section}"

    def passage_text(self) -> str:
        """The text a consumer (embedding, attachment, BM25) sees for this chunk.

        Contextual Retrieval: the context line is prepended so BOTH the vector
        and the attached passage carry chunk-specific framing (e.g. which
        session a log excerpt belongs to). Without a context line this is
        exactly ``content`` — legacy behaviour unchanged.
        """
        if self.context_line:
            return f"{self.context_line}\n\n{self.content}"
        return self.content


# ──────────────────────────── Helpers ─────────────────────────────────

# ──────────────────────────── Vector Index ───────────────────────────

class KBVectorIndex:
    """Lightweight in-memory vector index for KB documents.

    Build once at startup with ``KBVectorIndex.from_kb_path()``, then query
    with ``index.query("some text", top_n=5)``.

    Uses the configured inference backend (see ``kb.embedder``).
    Returns an empty index when the embedding backend is unreachable — caller
    should fall back to keyword search (see ``kb.retrievers._keyword_fallback``).
    """

    # P7 §F defaults for the lexical corpus. Every construction path must find
    # both attributes: this class is built by __init__, by from_entries
    # (cls.__new__, no __init__ at all — the same reason _mat_cache is set
    # there), and by test doubles that skip both. The defaults are a shared
    # lock; the real constructors give each index its own.
    _bm25_cache: tuple[Any, list[_DocEntry], int] | None = None
    # NOT a ClassVar (P14 §E): both real constructors hand the index its own lock, and
    # ClassVar forbids exactly that (`Cannot assign to class variable via instance`,
    # which is what __init__ and from_entries do). As a plain class attribute the
    # default is still there for an instance built by `cls.__new__` with no constructor
    # at all — the shared Lock is what that fallback wants.
    # P14 §B4: same reason as the two above — this class is also built by
    # `from_entries` (cls.__new__, no __init__) and by test doubles that skip both, so
    # the flag the numpy-fallback report reads has to exist on every instance.
    _rank_fallback_reported: bool = False

    def __init__(self) -> None:
        self._docs: list[_DocEntry] = []
        # P2 #17: lazily-built numpy (matrix, norms) cache, invalidated whenever
        # _docs is *replaced* (tracked by object identity + length). None until
        # first query.
        # (matrix, norms, docs, n) — the two arrays are numpy (Any: numpy is
        # imported lazily inside _ensure_matrix); invalidated on _docs replace.
        self._mat_cache: tuple[Any, Any, list[_DocEntry], int] | None = None
        # P7 §F: the BM25 corpus lives here, next to the doc list it tokenizes
        # (see bm25()). It used to be a kb.retrievers module global.
        self._bm25_cache: tuple[Any, list[_DocEntry], int] | None = None
        self._bm25_lock = threading.Lock()
        # P14 §B4: the numpy ranking path falls back to pure Python on any failure.
        # One report per index, not one per query (see _rank).
        self._rank_fallback_reported = False
        from config.settings import effective_embedding_model
        self._embedder = Embedder(model_name=effective_embedding_model())

    # ── Construction ────────────────────────────────────────────────

    @classmethod
    async def from_kb_path(
        cls,
        kb_path: str | pathlib.Path,
        max_bytes_per_file: int = 1024 * 1024,
    ) -> KBVectorIndex:
        """Scan a KB directory and build the vector index.

        Documents are **semantically chunked** (by Markdown headers or paragraphs)
        before embedding so that each chunk targets a specific topic area.

        Returns an (possibly empty) ``KBVectorIndex``.  When embedding fails
        the caller should fall back to keyword retrieval.
        """
        root = pathlib.Path(kb_path)
        if not root.exists():
            return cls()  # empty index

        index = cls()

        entries: list[tuple[str, str, str]] = []  # (display_name_with_section, content, source_file)
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "?" in p.name:
                continue
            ext = _extract_ext(p.name)
            if ext not in {".txt", ".md", ".csv", ".html", ".xml", ".rtf"}:
                continue

            # Key by the KB-relative path (unique across subfolders) so per-session
            # files with identical basenames don't collide.  Mirrors the keying
            # used by KBIndexStore in kb.index (computed inline here rather than
            # imported, to avoid a circular import between the two modules).
            try:
                src_key = p.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                src_key = p.name

            # Let Chunker handle file reading and sizing internally
            chunks = await Chunker.split_file(p)
            for chunk in chunks:
                display_name = f"{chunk.display_name} [{chunk.section_path}]"
                entries.append((display_name, chunk.content, src_key))


        # Build the index (embeds all chunks via OpenWebUI backend)
        if entries:
            names, contents, sources = zip(*entries)
            try:
                embeddings = await index._embedder.encode(list(contents))
                index._docs = [
                    _DocEntry(display_name=n, content=c, embedding=e, source_file=s)
                    for n, c, e, s in zip(names, contents, embeddings, sources)
                ]
            except Exception as exc:
                index._log_error(str(exc))

        return index

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[tuple[str, str, str]],  # (display_name, content, source_file)
        embeddings: Sequence[list[float] | None],
        file_hashes: Sequence[str | None] | None = None,  # P2 #19
        context_lines: dict[str, str] | None = None,  # Tier 2: content_hash → line
    ) -> KBVectorIndex:
        """Build an index from pre-embedded entries (no API calls).

        *context_lines* maps a chunk's sidecar key (``sidecar_key(source, content)``,
        #R5; bare content hashes for a not-yet-migrated legacy file) to its
        one-line context (Contextual Retrieval sidecar); matching chunks carry
        the line so ``passage_text()`` can prepend it.
        """
        index = cls.__new__(cls)
        from config.settings import effective_embedding_model
        index._embedder = Embedder(model_name=effective_embedding_model())
        index._mat_cache = None  # P2 #17
        index._bm25_cache = None  # P7 §F (from_entries skips __init__)
        index._bm25_lock = threading.Lock()
        docs: list[_DocEntry] = []
        for (n, c, s), e in zip(entries, embeddings):
            fh = file_hashes[len(docs)] if file_hashes else None
            # Composite key first; a bare-hash fallback covers the legacy sidecar
            # during the one-time migration window (see KBIndexStore._migrate_sidecar_v3).
            ctx = ""
            if context_lines:
                ctx = context_lines.get(sidecar_key(s, c)) or context_lines.get(_content_hash(c), "")
            docs.append(_DocEntry(display_name=n, content=c, embedding=e,
                                  source_file=s, file_hash=fh, context_line=ctx))
        index._docs = docs
        return index

    def iter_chunks(self) -> Iterator[tuple[str, str]]:
        """Yield ``(display_name, passage_text)`` for every indexed chunk.

        Name-space note (RAG code review 2026-11, R1): the stored display
        name is what the chunker wrote — for files in subfolders that is a
        BARE basename (``Warlock.md [Warlock -> Class Features]``); only a
        root-level KB has a path-shaped display name. The name space every
        RETRIEVAL output uses (search_kb hits, turn records) is
        :meth:`_DocEntry.retrieval_name` — the KB-relative path + section.
        Name-based lookups that must match *directory* arguments should use
        :meth:`iter_retrieval_chunks`; basename-style matching tolerates
        either shape (``kb.tools._file_matches``).

        The passage carries the contextual line when one exists, so
        read_section output matches what the main retrieval path attaches.
        """
        return ((d.display_name, d.passage_text()) for d in self._docs)

    def iter_retrieval_chunks(self) -> Iterator[tuple[str, str]]:
        """Yield ``(retrieval_name, passage_text)`` for every indexed chunk.

        ``retrieval_name`` is always path-shaped
        (``humblewood/DnDRules/books/Warlock.md [A -> B]``) — the name space
        ``search_kb`` hits and ranked-tuple selection use. Agent tools that
        accept a *directory* argument can only match against this shape
        (R1: matching the bare display name made ``dir=`` unreachable).
        """
        return ((d.retrieval_name(), d.passage_text()) for d in self._docs)

    def embedding_map(self) -> dict[str, list[float]]:
        """retrieval_name → embedding for every chunk that has one.

        Built per call (a few ms for ~5K chunks) so callers never hold a
        stale view across index reloads. Used by the selection-time near-
        duplicate dedup (Tier 1 item 4).

        Keyed by the chunk's **retrieval name** (KB-relative path + section),
        which is the name space the ranked tuples handed to
        :func:`kb.retrievers.select_ranked_chunks` actually iterate — not the
        bare display name. Keying by display_name made every lookup miss for
        files in subfolders (i.e. the entire production KB), silently
        disabling dedup — pipeline review #74, finding F1.
        """
        return {d.retrieval_name(): d.embedding for d in self._docs if d.embedding}

    def is_empty(self) -> bool:
        return len(self._docs) == 0

    def count(self) -> int:
        return len(self._docs)

    def iter_passages(self) -> Iterator[tuple[str, str]]:
        """``(retrieval_name, passage_text)`` for every chunk, in index order.

        The public surface for the readers that need BOTH the label and the text
        (the tool chunk scans). They used to walk ``idx._docs`` and call the
        entry methods themselves — a private reach-in from a package that only
        owns retrieval (P7 §F).

        *passage_text* is the FRAMED text (context line + content when a
        contextual fill produced one), so a lexical reader sees what the dense
        leg ranked.
        """
        for doc in list(self._docs):
            yield doc.retrieval_name(), doc.passage_text()

    def _bm25_state(self) -> tuple[Any, list[_DocEntry]]:
        """``(BM25 corpus, the doc list it was built from)``, built once per list.

        Lock-guarded (review 2026-11 R6b): concurrent first queries used to each
        build a full corpus (BM25 over ~6k passages ≈ 0.5 s) on the shared thread
        pool — one builds, the rest wait and reuse. Callers reach this through
        ``asyncio.to_thread``, so a ``threading.Lock`` is the right guard.
        """
        docs = self._docs
        cache = self._bm25_cache
        if cache is not None and cache[1] is docs and cache[2] == len(docs):
            return cache[0], docs
        with self._bm25_lock:
            cache = self._bm25_cache
            docs = self._docs
            if cache is not None and cache[1] is docs and cache[2] == len(docs):
                return cache[0], docs
            from kb.lexical import BM25

            # Contextual passages: the lexical leg frames the text the same way
            # the dense leg does, so a context line ("Session 7 of …") is
            # matchable here too.
            bm = BM25([doc.passage_text() for doc in docs])
            self._bm25_cache = (bm, docs, len(docs))
            return bm, docs

    def bm25(self) -> Any:
        """The BM25 corpus over the current doc list.

        Owned here, next to the doc list it tokenizes, because every kb.index
        mutation REPLACES that list: a corpus cached in kb.retrievers could only
        be invalidated by kb.index importing kb.retrievers — the one import edge
        that made the two packages a real cycle (P7 §F). A corpus that outlives
        the list it describes silently ranks the pre-mutation text.
        """
        return self._bm25_state()[0]

    def lexical_corpus(self) -> tuple[Any, list[tuple[str, str]]]:
        """``(BM25 corpus, [(retrieval_name, passage_text), …])`` — one doc list.

        Returned together so a ranker can zip ``bm25.scores(query)`` with the
        labels without re-reading ``self._docs`` in between: a mutation landing
        between two reads would misalign scores against names.
        """
        bm, docs = self._bm25_state()
        return bm, [(doc.retrieval_name(), doc.passage_text()) for doc in docs]

    # ── P2 #17: numpy-accelerated ranking (pure-Python fallback) ──

    def _ensure_matrix(self) -> tuple[Any, Any, int]:
        """Build (matrix, norms, n) from ``_docs``, caching the result.

        *matrix* is a float32 ``(n, D)`` array holding every document's
        embedding (rows with no embedding are all-zero). *norms* are its
        per-row L2 norms.  Rebuilt only when ``_docs`` is *replaced* (a new
        list object or a different length), so repeated queries reuse the
        matrix and each query is a single C-level matmul rather than an
        O(N·D) Python loop.
        """
        cache = self._mat_cache
        if (cache is not None and cache[2] is self._docs
                and cache[3] == len(self._docs)):
            return cache[0], cache[1], cache[3]
        import numpy as np

        docs = self._docs
        n = len(docs)
        d = next((len(doc.embedding) for doc in docs if doc.embedding), 0)
        if n and d:
            mat = np.zeros((n, d), dtype="float32")
            for i, doc in enumerate(docs):
                emb = doc.embedding
                if emb:
                    mat[i] = emb
        else:
            mat = np.zeros((n, 0), dtype="float32")
        norms = np.linalg.norm(mat, axis=1)
        self._mat_cache = (mat, norms, docs, n)
        return mat, norms, n

    def _rank_py(self, q_emb: list[float], top_n: int) -> list[tuple[float, int]]:
        """Pure-Python cosine ranking (fallback when numpy is unavailable).

        Returns ``[(similarity, doc_index), ...]`` sorted descending, where
        *doc_index* is an index into ``self._docs``.
        """
        scored: list[tuple[float, int]] = []
        for i, doc in enumerate(self._docs):
            emb = doc.embedding
            if emb is None:
                continue
            sim = _cosine_similarity(q_emb, emb)
            if sim > 0:
                scored.append((sim, i))
        scored.sort(key=lambda t: -t[0])
        return scored[:top_n]

    def _rank(self, q_emb: list[float], top_n: int) -> list[tuple[float, int]]:
        """Top-*top_n* docs for *q_emb* as ``[(similarity, doc_index), ...]``.

        Uses a numpy matmul (P2 #17); any failure (numpy missing, ragged
        embeddings, …) falls back to :meth:`_rank_py`.
        """
        if self.is_empty() or not q_emb:
            return []
        try:
            import numpy as np
        except Exception:
            return self._rank_py(q_emb, top_n)
        try:
            matrix, norms, n = self._ensure_matrix()
            if matrix.size == 0:
                return []
            q = np.asarray(q_emb, dtype="float32")
            qn = float(np.linalg.norm(q))
            if qn == 0.0:
                return []
            with np.errstate(invalid="ignore", divide="ignore"):
                sims = (matrix @ q) / (norms * qn)
            sims = np.where(np.isfinite(sims) & (sims > 0), sims, 0.0)
            if top_n >= n:
                order = np.argsort(-sims)
            else:
                part = np.argpartition(-sims, top_n - 1)[:top_n]
                order = part[np.argsort(-sims[part])]
            out: list[tuple[float, int]] = []
            for i in order:
                s = float(sims[i])
                if s <= 0.0:
                    break
                out.append((s, int(i)))
                if len(out) >= top_n:
                    break
            return out
        except Exception as exc:  # noqa: BLE001 — a different algorithm answers below
            # P14 §B4: "numpy missing" (the except above) is a supported deployment and
            # stays quiet. This one is not: a ragged matrix, a bad norm, a shape mismatch
            # means the matmul path died and _rank_py produced the ranking instead — a
            # DIFFERENT algorithm answering the same query, with nothing in the log to say
            # the scores came from somewhere else. Reported once per index so a broken
            # cache does not add a line to every query.
            if not self._rank_fallback_reported:
                self._rank_fallback_reported = True
                logger.warning(
                    "numpy ranking failed (%s: %s) — ranking %d chunk(s) with the pure-Python "
                    "path instead (reported once per index)",
                    type(exc).__name__, exc, self.count(),
                )
            return self._rank_py(q_emb, top_n)

    # ── Querying ────────────────────────────────────────────────────

    async def query(
        self,
        text: str,
        top_n: int = 5,
    ) -> list[tuple[str, float]]:
        """Return the *top_n* most similar documents for *text*.

        Returns ``[(display_name, similarity_score), ...]`` sorted descending.
        Scores are cosine similarities in [0, 1].
        """
        if self.is_empty() or not text.strip():
            return []

        try:
            q_embs = await self._embedder.encode([_wrap_query_instruct(text)])
            q_emb = q_embs[0]
        except Exception as exc:  # noqa: BLE001 — callers degrade to the lexical leg
            # P14 §B1: `[]` is the answer to two different questions here — "the
            # embedder is down" and "nothing in the corpus matches" — and the caller
            # cannot tell them apart. query_with_embeddings() got this log in P7 §A for
            # exactly that reason; this is the method the module docstring advertises
            # (``index.query("some text", top_n=5)``), so the trap belonged to the next
            # caller. The degradation is fine; not saying which leg failed is not.
            logger.warning(
                "Dense query failed (%s: %s) — query() ranks no chunks for %r",
                type(exc).__name__, exc, text[:80],
            )
            return []

        # P2 #17: numpy matmul ranking (falls back to pure Python internally).
        ranked = self._rank(q_emb, top_n)
        return [(self._docs[i].retrieval_name(), sim) for sim, i in ranked]

    async def query_with_embeddings(
        self,
        text: str,
        top_n: int = 5,
    ) -> tuple[list[tuple[str, str, float]], list[float]]:
        """Query and also return the query embedding.

        Returns ``(results, q_embedding)`` where ``results`` is
        ``[(display_name, content, similarity), ...]`` sorted descending.
        Callers that need to score additional chunks (e.g. disk-backed
        fallbacks) can reuse *q_embedding* instead of paying for a second
        embedding API call.
        """
        if self.is_empty() or not text.strip():
            return [], []

        try:
            q_emb = (await self._embedder.encode([_wrap_query_instruct(text)]))[0]
        except Exception as exc:  # noqa: BLE001 — callers degrade to the lexical leg
            # P7 §A: answering ([], []) here is indistinguishable, one layer up,
            # from "nothing in the corpus matches" — and the old caller read it as
            # permission to skip BM25 and scan the first 300 lines of the files.
            # The degradation is fine; not saying which leg failed is not.
            logger.warning(
                "Dense query failed (%s: %s) — no chunks ranked for %r",
                type(exc).__name__, exc, text[:80],
            )
            return [], []

        # P2 #17: numpy matmul ranking (falls back to pure Python internally).
        ranked = self._rank(q_emb, top_n)
        scored = [
            (self._docs[i].retrieval_name(), self._docs[i].passage_text(), sim)
            for sim, i in ranked
        ]
        return scored, q_emb

    async def rank_texts(
        self,
        texts: list[str],
        top_n: int = 5,
    ) -> list[list[tuple[str, str, float]]]:
        """Embed multiple queries in one batched call and rank the index against each.

        Returns one ranked ``[(display_name, content, similarity), ...]`` list
        per input text (same order as *texts*).  Used by the low-confidence
        query-rewrite path to merge several query rankings via RRF without
        paying for a separate embedding call per expansion.  Raises whatever
        the embedder raises when the backend is unreachable.
        """
        if self.is_empty():
            return [[] for _ in texts]

        # one batched call (dedups inside); queries get the optional instruct wrap
        embeddings = await self._embedder.encode([_wrap_query_instruct(t) for t in texts])

        results: list[list[tuple[str, str, float]]] = []
        for emb in embeddings:
            if emb:
                # P2 #17: numpy matmul ranking (falls back to pure Python internally).
                ranked = self._rank(emb, top_n)
                scored = [
                    (self._docs[i].retrieval_name(), self._docs[i].passage_text(), sim)
                    for sim, i in ranked
                ]
            else:
                scored = []
            results.append(scored)
        return results

    @staticmethod
    def _log_error(msg: str) -> None:
        try:
            import logging
            logging.getLogger("kb.vector_db").warning("Vector index build failed: %s", msg)
        except Exception:
            # The logging call itself is what failed — there is nowhere left to
            # report it. The caller still gets the exception it was reporting on.
            pass


# ──────────────────────────── Utility ─────────────────────────────────

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
