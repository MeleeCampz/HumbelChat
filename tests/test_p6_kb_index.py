"""P6 — KB storage / index package regression tests.

Every test here was written against the package AS IT WAS on the sweep trunk
(`refactor/quality-sweep` @ f608d0d) and each one fails on that code; the fix
commit follows in the same package. Findings and evidence:
docs/internal/quality/P6_kb_index.md.

#1  a failed rebuild/loading poisons the store: the empty index was ADOPTED, so
    every later load() short-circuited on it and the on-disk cache the code had
    just decided to preserve was never read again.
#2  the incremental load WIPED the on-disk cache when the embed backend was down
    (persisting an empty index prunes every row).
#3  three copies of the 1 MB cap, only some enforced: an upload between the
    upload limit and the index cap was embedded as one giant chunk by the
    whole-file fallback, then reported as REMOVED by the next sync.
#4  load(force_rebuild=True) was a silent no-op on an already-loaded store.
#5  the contextual-fill model fallback returned the alphabetically-first hosted
    id — the 70 B quantization — while its own comment claimed a shortest-name
    preference.
#6  the fill mutated context_line on the live doc entries instead of replacing
    the doc-list object the retrieval caches key on, so BM25 kept ranking the
    pre-fill passage.
#7  a failed fill batch slept 3 + 6 + 9 s — the third sleep after there were no
    attempts left.
#8  rename detection could not see a multi-chunk file: cached chunks vs raw text.
#9  the local CPU embed path escaped with ImportError/RuntimeError instead of the
    EmbeddingError its own docstring promises.
#10 one vanished file aborted the whole /list_kb_docs scan (stat() unguarded).
#11 an upload whose name sanitizes to dots wrote a hidden KB file that neither
    the indexer nor the listing could ever see.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest


# ──────────────────────── fake embedder harness ────────────────────────

class FakeEmbedder:
    """Drop-in for kb.embedder.Embedder — deterministic, no network, counts calls."""

    instances: list["FakeEmbedder"] = []

    def __init__(self, model_name: str = "fake", *, batch_size: int = 8,
                 backend: str = "auto", fallback_local: bool = False) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.backend = backend
        self.fallback_local = fallback_local
        self.encodes: list[list[str]] = []
        FakeEmbedder.instances.append(self)

    async def encode(self, texts: list[str], on_batch=None) -> list[list[float]]:
        self.encodes.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]


class DownEmbedder(FakeEmbedder):
    """Embedding backend that refuses every request (the llama.cpp-down case)."""

    async def encode(self, texts: list[str], on_batch=None) -> list[list[float]]:
        self.encodes.append(list(texts))
        raise ConnectionError("embedding backend unreachable")


def _make_store(kb: pathlib.Path, cls=FakeEmbedder, persist: pathlib.Path | None = None):
    from kb.index import KBIndexStore

    with patch("kb.index.Embedder", cls):
        return KBIndexStore(kb, persist_dir=persist, model_name="fake")


def _rows(store) -> dict[str, list]:
    """Chunk rows actually on disk (the SQLite cache), independent of _index."""
    return store._read_cache_rows()


def _write(kb: pathlib.Path, name: str, content: str) -> pathlib.Path:
    p = kb / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def _reset_instances():
    FakeEmbedder.instances = []
    yield


# ─────────────── #1 a failed load must not poison the store ───────────────

class TestFailedLoadIsNotAdopted:

    @pytest.mark.asyncio
    async def test_failed_rebuild_leaves_no_index_adopted(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        for n in ("a.md", "b.md", "c.md"):
            _write(kb, n, f"{n} content about {n}")

        store = _make_store(kb, FakeEmbedder, persist)
        idx = await store.load()
        assert idx.count() == 3
        rows_before = len(_rows(store))
        assert rows_before == 3

        # A second store (a restart) with the backend DOWN asks for a rebuild.
        broken = _make_store(kb, DownEmbedder, persist)
        out = await broken.load(force_rebuild=True)
        assert out.count() == 0                       # degraded answer, expected
        assert broken._index is None, (
            "the failed build was adopted: _index is an empty index, and every "
            "later load() short-circuits on it"
        )
        # …and the cache the rebuild deliberately kept is still there, intact.
        assert len(_rows(broken)) == rows_before


    @pytest.mark.asyncio
    async def test_cache_survives_a_failed_load_for_a_new_store(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "alpha content")
        _write(kb, "b.md", "beta content")

        await _make_store(kb, FakeEmbedder, persist).load()

        broken = _make_store(kb, DownEmbedder, persist)
        await broken.load()
        fresh = _make_store(kb, FakeEmbedder, persist)
        assert (await fresh.load()).count() == 2      # cache was never clobbered

    @pytest.mark.asyncio
    async def test_model_identity_mismatch_with_a_dead_backend_keeps_the_cache(self, tmp_path):
        """The 'cache built for another model' rebuild must fail the way §1 says."""
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        for n in ("a.md", "b.md"):
            _write(kb, n, f"{n} content about {n}")
        await _make_store(kb, FakeEmbedder, persist).load()

        from kb.index import KBIndexStore

        with patch("kb.index.Embedder", DownEmbedder):
            swapped = KBIndexStore(kb, persist_dir=persist, model_name="a-different-model")
        idx = await swapped.load()
        assert idx.count() == 0
        assert swapped._index is None
        assert len(_rows(swapped)) == 2, (
            "the model-mismatch rebuild failed; it must not have deleted the rows it "
            "was about to replace"
        )

    @pytest.mark.asyncio
    async def test_a_genuinely_empty_kb_is_not_a_failed_load(self, tmp_path):
        """No chunks because there is nothing to index is NOT no chunks because the
        backend died: the empty KB adopts (and persists) an empty index."""
        kb = tmp_path / "kb"
        kb.mkdir()
        _write(kb, "empty.md", "")          # indexable extension, nothing inside
        store = _make_store(kb, FakeEmbedder, tmp_path / "cache")
        idx = await store.load()
        assert idx.count() == 0
        assert store._index is not None, "an empty KB is a valid state, not a failed load"
        assert store._index.is_empty()

    @pytest.mark.asyncio
    async def test_update_single_document_reports_an_embed_failure(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "alpha content")
        store = _make_store(kb, FakeEmbedder, persist)
        await store.load()

        store._embedder = DownEmbedder()
        new = _write(kb, "b.md", "beta content")
        assert await store.update_single_document(new) is False
        assert {d.source() for d in store.get_index()._docs} == {"a.md"}, (
            "a failed single-file update must leave the working index untouched"
        )
        assert len(_rows(store)) == 1, "the failed update must not prune the cached row"

# ─────────────── #4 force_rebuild means rebuild, always ───────────────

class TestForceRebuildIsHonored:

    @pytest.mark.asyncio
    async def test_force_rebuild_on_a_loaded_store_actually_rebuilds(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "alpha content")
        _write(kb, "b.md", "beta content")

        store = _make_store(kb, FakeEmbedder, persist)
        first = await store.load()
        embeds_after_load = len(store._embedder.encodes)
        assert embeds_after_load >= 1

        second = await store.load(force_rebuild=True)
        assert len(store._embedder.encodes) > embeds_after_load, (
            "load(force_rebuild=True) on an already-loaded store did nothing at all: "
            "it returned the loaded index and reported success"
        )
        assert second is not first
        assert second.count() == 2

    @pytest.mark.asyncio
    async def test_plain_load_still_short_circuits(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        _write(kb, "a.md", "alpha content")
        store = _make_store(kb, FakeEmbedder, tmp_path / "cache")
        await store.load()
        n = len(store._embedder.encodes)
        await store.load()
        await store.load()
        assert len(store._embedder.encodes) == n


# ─────────── #2 the incremental load must not wipe the cache ───────────

class TestIncrementalLoadKeepsCache:

    @pytest.mark.asyncio
    async def test_all_files_stale_and_backend_down_keeps_every_row(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        for n in ("a.md", "b.md", "c.md"):
            _write(kb, n, f"{n} original")
        await _make_store(kb, FakeEmbedder, persist).load()
        assert len(_rows(_make_store(kb, FakeEmbedder, persist))) == 3

        # Every file edited on disk → every cached chunk stale.
        for n in ("a.md", "b.md", "c.md"):
            _write(kb, n, f"{n} edited content, different bytes")

        broken = _make_store(kb, DownEmbedder, persist)
        idx = await broken.load()
        assert idx.count() == 0
        rows = _rows(broken)
        assert len(rows) == 3, (
            "the failed incremental load persisted an EMPTY index, and the upsert "
            "pruned every row it no longer had: the cache was destroyed by the "
            "failure it was supposed to survive"
        )
        assert broken._index is None

    @pytest.mark.asyncio
    async def test_partial_failure_still_serves_the_reusable_subset(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "alpha content")
        _write(kb, "b.md", "beta content")
        _write(kb, "c.md", "gamma content")
        await _make_store(kb, FakeEmbedder, persist).load()

        _write(kb, "c.md", "gamma content, changed")   # only c is stale

        broken = _make_store(kb, DownEmbedder, persist)
        idx = await broken.load()
        names = {d.source() for d in idx._docs}
        assert names == {"a.md", "b.md"}, (
            "a partial re-embed failure must degrade to the cached subset, not "
            "throw the whole index away"
        )

    @pytest.mark.asyncio
    async def test_next_load_after_a_failure_retries_and_uses_the_cache(self, tmp_path):
        """The store that failed must be able to recover in-process (no restart)."""
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        for n in ("a.md", "b.md"):
            _write(kb, n, f"{n} content about {n}")

        good = _make_store(kb, FakeEmbedder, persist)
        await good.load()
        # Make the cached rows stale so the next load MUST reach the backend.
        for n in ("a.md", "b.md"):
            _write(kb, n, f"{n} content about {n}, revised")

        broken = _make_store(kb, DownEmbedder, persist)
        assert (await broken.load()).count() == 0     # backend down → degrade
        broken._embedder = FakeEmbedder()             # backend comes back
        idx = await broken.load()
        assert idx.count() == 2, (
            "load() returned the empty index the failed load had adopted instead of "
            "re-embedding the 2 stale files that are still on disk"
        )


