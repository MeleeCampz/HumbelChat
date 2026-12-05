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
import errno
import json
import os
import time
from typing import Any
import pathlib
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest


# ──────────────────────── fake embedder harness ────────────────────────

from tests.kb_mocks import FakeEmbedder, embedder_class

# The llama.cpp-down case: the ask is recorded, then the connection refuses.
DownEmbedder = embedder_class(fail=True, error=ConnectionError("embedding backend unreachable"))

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
    FakeEmbedder.instances.clear()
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


# ───────────── #3 one cap, enforced everywhere (1 MB) ─────────────

class TestOneSizeCap:

    def test_settings_knob_is_the_single_source(self):
        from config.settings import KB_INDEX_MAX_FILE_BYTES
        from kb import chunker, index

        assert index._MAX_BYTES_PER_FILE == KB_INDEX_MAX_FILE_BYTES
        assert chunker.Chunker.MAX_SOURCE_FILE_BYTES == KB_INDEX_MAX_FILE_BYTES

    def test_chunker_guard_uses_the_knob(self, tmp_path):
        from kb.chunker import Chunker

        big = _write(tmp_path, "big.txt", "x" * (1024 * 1024 + 500))
        assert Chunker.split_file_sync(big) == []

    @pytest.mark.asyncio
    async def test_over_cap_file_is_never_embedded_as_one_giant_chunk(self, tmp_path):
        """The hole was the whole-file fallback in _embed_files: uncapped read."""
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        store = _make_store(kb, FakeEmbedder, persist)
        await store.load()

        big = _write(kb, "big.txt", "y" * (1024 * 1024 + 1000))
        await store.update_single_document(big)

        texts = [t for call in store._embedder.encodes for t in call]
        assert not any(len(t) > 1024 * 1024 for t in texts), (
            "the whole-file fallback read the file uncapped and embedded a "
            f"{max((len(t) for t in texts), default=0):,}-char chunk"
        )
        assert all(d.source() != "big.txt" for d in store.get_index()._docs)

    @pytest.mark.asyncio
    async def test_sync_after_an_over_cap_upload_does_not_claim_a_removal(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "alpha content")
        store = _make_store(kb, FakeEmbedder, persist)
        await store.load()

        big = _write(kb, "big.txt", "z" * (1024 * 1024 + 1000))
        await store.update_single_document(big)
        idx, report = await store.sync_changes()
        # The over-cap file was never indexed, so the sync must not report it as
        # something that used to be here and is now gone.
        assert "big.txt" not in report["removed"]
        assert "big.txt" not in report["added"]

    def test_upload_refuses_a_file_the_indexer_cannot_index(self, tmp_path):
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        data = b"q" * (1024 * 1024 + 1)
        with pytest.raises(ValueError, match="indexes files up to"):
            validate_upload(data, "chapter.md", kb_path=kb)
        assert not list(kb.glob("*.md")), "a rejected upload must not leave a file behind"

    def test_reader_uses_the_same_cap(self):
        import inspect

        import kb.reader
        src = inspect.getsource(kb.reader)
        assert "1024 * 1024" not in src, (
            "kb.reader carried its own copies of the cap (3 of them); it must read "
            "the shared knob so the walk, the chunker and the reader agree"
        )

    @pytest.mark.asyncio
    async def test_whole_file_fallback_still_indexes_a_chunker_less_file(self, tmp_path):
        """The cap must not break the path it was added to: files the Chunker hands
        back empty (no headers, unsupported shape) are indexed whole."""
        kb = tmp_path / "kb"
        kb.mkdir()
        store = _make_store(kb, FakeEmbedder, tmp_path / "cache")
        await store.load()

        p = _write(kb, "table.csv", "name,cost\nrope,1\nlamp,3\nlantern,2\n")
        assert await store.update_single_document(p) is True
        assert "table.csv" in {d.source() for d in store.get_index()._docs}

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


# ─────────── #5 the fill's model fallback picks the small model ───────────

class TestFillModelChoice:

    @pytest.mark.asyncio
    async def test_fallback_prefers_the_small_hosted_model(self, monkeypatch):
        from kb import contextual_gen

        hosted = ["Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf", "llama3.1:8b"]
        monkeypatch.setattr(contextual_gen, "_defer_log", lambda *a, **k: None)
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_MODEL", "")
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK", True)
        monkeypatch.setattr("config.settings.DEFAULT_MODEL", "not-hosted-model:latest")

        client = object()
        with patch("bot_core.ai_client._backend_model_ids",
                   new=AsyncMock(return_value=set(hosted))):
            ok, picked = await contextual_gen.resolve_fill_model(client, timeout=1)

        assert ok is True
        assert picked == "llama3.1:8b", (
            "the fallback returned the alphabetically-first id — the 36-char 70 B "
            "quantization — while its comment claimed a shortest-name preference"
        )

    @pytest.mark.asyncio
    async def test_choice_is_deterministic_whatever_order_the_backend_lists(self, monkeypatch):
        """Same two models, given in the other order: the same model must be picked.

        The backend returns a SET, so the old pick could not depend on listing
        order either — it depended on the alphabet, which is the same accident
        wearing a different hat. This test pins the rule the other way round:
        the ranking decides, not the spelling of the names.
        """
        from kb import contextual_gen

        hosted = ["llama3.1:8b", "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf"]
        monkeypatch.setattr(contextual_gen, "_defer_log", lambda *a, **k: None)
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_MODEL", "")
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK", True)
        monkeypatch.setattr("config.settings.DEFAULT_MODEL", "not-hosted-model:latest")

        with patch("bot_core.ai_client._backend_model_ids",
                   new=AsyncMock(return_value=set(hosted))):
            ok, picked = await contextual_gen.resolve_fill_model(object(), timeout=1)
        assert picked == "llama3.1:8b"

    @pytest.mark.asyncio
    async def test_the_fill_reads_its_model_from_settings_not_the_reexport(self, monkeypatch):
        """`DEFAULT_MODEL` has two names in this repo and only one is the source.

        `bot_core.ai_client.DEFAULT_MODEL` is a re-export of
        `config.settings.DEFAULT_MODEL`, and `resolve_fill_model` reads the
        settings one (P14 §E made that explicit, because an implicit re-export is
        something mypy will not vouch for). The P6 rehearsal kept patching the
        re-export for eleven packages and passed; after the read moved it measured
        nothing and reported `picked None`. Which name is authoritative is
        therefore a promise, and this is where it is pinned — in both directions.
        """
        from kb import contextual_gen
        import bot_core.ai_client as AI

        hosted = {"settings-side-model:latest", "llama3.1:8b"}
        monkeypatch.setattr(contextual_gen, "_defer_log", lambda *a, **k: None)
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_MODEL", "")
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK", True)
        # The settings value IS hosted, the re-export value is not.
        monkeypatch.setattr("config.settings.DEFAULT_MODEL", "settings-side-model:latest")
        monkeypatch.setattr(AI, "DEFAULT_MODEL", "reexport-side-model:9")

        with patch("bot_core.ai_client._backend_model_ids",
                   new=AsyncMock(return_value=set(hosted))):
            ok, picked = await contextual_gen.resolve_fill_model(object(), timeout=1)
        assert (ok, picked) == (True, None), (
            "the fill chose a fallback model although the model config.settings names "
            "is hosted — something is reading DEFAULT_MODEL from the wrong module"
        )

        # The mirror: a hosted re-export must NOT stop the fallback that the
        # settings value triggers.
        monkeypatch.setattr("config.settings.DEFAULT_MODEL", "not-hosted-model:latest")
        monkeypatch.setattr(AI, "DEFAULT_MODEL", "settings-side-model:latest")
        with patch("bot_core.ai_client._backend_model_ids",
                   new=AsyncMock(return_value=set(hosted))):
            ok, picked = await contextual_gen.resolve_fill_model(object(), timeout=1)
        assert (ok, picked) == (True, "llama3.1:8b"), (
            "the re-export silenced the fallback — the settings value is the one that "
            "must decide"
        )

    @pytest.mark.asyncio
    async def test_pinned_model_that_is_not_hosted_still_defers(self, monkeypatch):
        """The refusal path is unchanged: a pinned id the backend does not host."""
        from kb import contextual_gen

        notices: list[str] = []
        monkeypatch.setattr(contextual_gen, "_defer_log",
                            lambda msg, *a, **k: notices.append(msg % a if a else msg))
        monkeypatch.setattr("config.settings.CONTEXTUAL_FILL_MODEL", "pinned-but-absent:1")

        with patch("bot_core.ai_client._backend_model_ids",
                   new=AsyncMock(return_value={"llama3.1:8b"})):
            ok, picked = await contextual_gen.resolve_fill_model(object(), timeout=1)
        assert (ok, picked) == (False, None)
        assert any("round deferred" in n for n in notices)


# ─────────── #6 the fill must invalidate the retrieval caches ───────────

def _fill_store(tmp_path):
    """A duck-typed store whose _index behaves like KBVectorIndex for the caches.

    Three docs, one source file: the fill batches PER FILE, so a fixture spread
    across files would be two batches and need two replies. Three docs also matter
    for the lexical leg — BM25's IDF is negative for a term that appears in EVERY
    document (n=1 → log(0.5/1.5)+1 < 0) and `_lexical_ranking` drops scores ≤ 0,
    so a one-document corpus can never produce a hit whatever the corpus says.
    """
    from kb.vector_db import _DocEntry

    docs = [
        _DocEntry(display_name="session.md [Old Bridge]",
                  content="the party met at the old bridge and argued about the toll.",
                  source_file="session.md",
                  embedding=[0.1, 0.2, 0.3]),
        _DocEntry(display_name="session.md [Crossroads]",
                  content="the crossroads market sold rope, lamps and dried fish.",
                  source_file="session.md",
                  embedding=[0.2, 0.1, 0.3]),
        _DocEntry(display_name="session.md [Night Watch]",
                  content="toll rules for the bridge guard and who may pass at night.",
                  source_file="session.md",
                  embedding=[0.3, 0.2, 0.1]),
    ]
    # A KBVectorIndex that never calls super().__init__: the fill and the lexical
    # leg need the real caches (P7 §F moved the corpus onto the index), not an
    # embedder.
    from kb.vector_db import KBVectorIndex

    class _DuckIndex(KBVectorIndex):
        def __init__(self, entries):
            self._docs = entries
            self._mat_cache = None
            self._bm25_cache = None
            self._bm25_lock = threading.Lock()

    inner = _DuckIndex(docs)
    return SimpleNamespace(
        _index=inner,
        _context_lines={},
        persist_dir=tmp_path,
        reembed_contextualized=lambda hashes: len(hashes),
        save_context_lines=lambda ls: (tmp_path / "context_lines.json").write_text(
            json.dumps(ls, ensure_ascii=False), encoding="utf-8"),
        reload_context_lines=lambda: None,
    )


def _fake_fill_ai(replies):
    async def fake_complete(client, *, model, messages, **kw):
        return replies.pop(0) if replies else "[]"

    return (
        patch("bot_core.ai_client.complete_text", new=AsyncMock(side_effect=fake_complete)),
        patch("bot_core.ai_client._make_client", return_value=object()),
        patch("bot_core.ai_client._validate_model", new=AsyncMock(return_value="m")),
        patch("bot_core.ai_client._backend_model_ids", new=AsyncMock(return_value=None)),
    )


class TestFillRefreshesRetrievalCaches:

    @pytest.mark.asyncio
    async def test_bm25_corpus_sees_the_generated_context_line(self, tmp_path):
        """The lexical leg must rank the FRAMED passage, not the pre-fill one."""
        import kb.retrievers as R
        from kb.contextual_gen import generate_missing_context_lines

        store = _fill_store(tmp_path)
        inner = store._index

        # Warm the lexical caches BEFORE the fill, exactly as a boot does
        # (KBIndexStore.load → _warm_retrieval_caches). _get_bm25 reuses its corpus
        # while `cache[1] is docs and cache[2] == len(docs)`, so a fill that only
        # mutates entries keeps the pre-fill corpus alive for the process's life.
        warm = R._lexical_ranking(inner, "bridge toll", 5)
        assert warm and not any("zephyrtoll" in t[1] for t in warm)

        p1, p2, p3, p4 = _fake_fill_ai([
            '["Session 7 of Humblewood: zephyrtoll framing", "second framing line", "third framing line"]',
        ])
        with p1, p2, p3, p4:
            n = await generate_missing_context_lines(
                store, batch_pause=0, reembed=False,
            )
        assert n == 3
        assert all(d.context_line for d in inner._docs), "the fill wrote no line"

        hits = R._lexical_ranking(inner, "zephyrtoll", 5)
        assert hits, (
            "BM25 still ranks the pre-fill passage: the fill mutated context_line "
            "in place, so neither _mat_cache nor the retrievers' BM25 cache rebuilt"
        )
        assert "zephyrtoll" in hits[0][1]

    @pytest.mark.asyncio
    async def test_doc_list_object_is_replaced_after_a_fill(self, tmp_path):
        from kb.contextual_gen import generate_missing_context_lines

        store = _fill_store(tmp_path)
        before = store._index._docs
        p1, p2, p3, p4 = _fake_fill_ai(['["a framing line", "b framing line", "c framing line"]'])
        with p1, p2, p3, p4:
            await generate_missing_context_lines(store, batch_pause=0, reembed=False)
        assert store._index._docs is not before, (
            "the retrieval caches key on the doc-list identity; mutating entries in "
            "place leaves every cache serving the old passages"
        )


# ───────────── #7 no sleep after the final failed attempt ─────────────

class TestFillRetrySleeps:

    @pytest.mark.asyncio
    async def test_failed_batch_sleeps_only_between_attempts(self, tmp_path, monkeypatch):
        from kb import contextual_gen

        slept: list[float] = []

        async def fake_sleep(delay, *a, **k):
            slept.append(delay)

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)

        store = _fill_store(tmp_path)
        async def boom(client, *, model, messages, **kw):
            raise RuntimeError("backend down")

        with patch("bot_core.ai_client.complete_text", new=AsyncMock(side_effect=boom)), \
             patch("bot_core.ai_client._make_client", return_value=object()), \
             patch("bot_core.ai_client._validate_model", new=AsyncMock(return_value="m")), \
             patch("bot_core.ai_client._backend_model_ids", new=AsyncMock(return_value=None)):
            n = await contextual_gen.generate_missing_context_lines(
                store, batch_pause=0, reembed=False,
            )

        assert n == 0
        assert slept == [3, 6], (
            f"3 attempts must sleep twice, not three times — got {slept}. The old "
            "loop slept 3+6+9 = 18 s per batch on a dead backend, per batch, while "
            "holding the fill task open"
        )


# ─────────── #8 rename detection must see a multi-chunk file ───────────

_MULTI_CHUNK = "\n\n".join(
    f"## Section {i}\n" + (f"Body text for section {i}. " * 120)
    for i in range(1, 5)
)   # ~9.5k chars → Chunker splits it into several chunks (cap for section 1)


class TestRenameDetection:

    @pytest.mark.asyncio
    async def test_renamed_multi_chunk_file_is_reported_as_a_rename(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "alpha.md", _MULTI_CHUNK)

        store = _make_store(kb, FakeEmbedder, persist)
        idx = await store.load()
        sources = [d.source() for d in idx._docs]
        assert sources.count("alpha.md") >= 2, "test fixture must produce a multi-chunk file"

        (kb / "alpha.md").unlink()
        _write(kb, "beta.md", _MULTI_CHUNK)          # same bytes, new name

        idx, report = await store.sync_changes()
        assert ("alpha.md", "beta.md") in report["renamed"], (
            f"the rename was not paired: renamed={report['renamed']} "
            f"removed={report['removed']} added={report['added']} — cached chunk "
            "contents were compared against the RAW file text, which can only ever "
            "match a single-chunk file"
        )
        assert "alpha.md" not in report["removed"]
        assert "beta.md" not in report["added"]
        assert {d.source() for d in idx._docs} == {"beta.md"}

    @pytest.mark.asyncio
    async def test_single_chunk_rename_still_pairs(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "short document content")
        store = _make_store(kb, FakeEmbedder, persist)
        await store.load()

        (kb / "a.md").unlink()
        _write(kb, "b.md", "short document content\n")   # trailing newline, as disk text has

        _, report = await store.sync_changes()
        assert ("a.md", "b.md") in report["renamed"]

    @pytest.mark.asyncio
    async def test_rechunk_failure_falls_back_to_raw_text_pairing(self, tmp_path):
        """§8's signature helper must not turn a chunker crash into a lost rename."""
        kb = tmp_path / "kb"
        kb.mkdir()
        persist = tmp_path / "cache"
        _write(kb, "a.md", "short document content")
        store = _make_store(kb, FakeEmbedder, persist)
        await store.load()

        (kb / "a.md").unlink()
        _write(kb, "b.md", "short document content\n")

        async def boom(path):        # Chunker blows up (bad disk, bad encoding)
            raise RuntimeError("chunker exploded")

        store._rechunk = boom        # type: ignore[method-assign]
        _, report = await store.sync_changes()
        assert ("a.md", "b.md") in report["renamed"], (
            f"renamed={report['renamed']} removed={report['removed']} "
            f"added={report['added']} — the chunk-signature helper crashed and the "
            "pairing was lost entirely instead of falling back to raw text"
        )

# ───────────── #9 the local fallback raises EmbeddingError ─────────────

class TestLocalEncodeFailureIsClassified:

    @pytest.mark.asyncio
    async def test_local_backend_failure_raises_embedding_error(self):
        from kb.embedder import Embedder, EmbeddingError

        emb = Embedder(model_name="m", backend="remote")
        emb._use_local = True                    # the in-process backend is chosen
        with patch.object(Embedder, "_local_encode",
                          side_effect=RuntimeError("no in-process model available")):
            with pytest.raises(EmbeddingError, match="Local"):
                await emb.encode(["some text"])

    @pytest.mark.asyncio
    async def test_per_batch_local_fallback_failure_raises_embedding_error(self):
        from kb.embedder import Embedder, EmbeddingError

        emb = Embedder(model_name="m", backend="remote", fallback_local=True)
        with patch.object(Embedder, "_call_api",
                          side_effect=EmbeddingError("backend down")), \
             patch("kb.embedder._local_available", return_value=True), \
             patch.object(Embedder, "_local_encode",
                          side_effect=ImportError("sentence_transformers missing")):
            with pytest.raises(EmbeddingError, match="Local") as ei:
                await emb.encode(["some text"])
        assert isinstance(ei.value.__cause__, ImportError), (
            "the real cause (an ImportError out of the in-process model) must stay "
            "in the chain — the log line is what a human reads"
        )

    def test_embedding_error_is_an_exception_with_a_cause_chain(self):
        from kb.embedder import Embedder, EmbeddingError

        emb = Embedder(model_name="m", backend="local")
        with patch.object(Embedder, "_local_encode", side_effect=ValueError("bad model")):
            with pytest.raises(EmbeddingError) as ei:
                emb._local_encode_checked(["t"])
        assert isinstance(ei.value.__cause__, ValueError), (
            "the original failure must stay reachable for the log line"
        )


# ─────────── #10 one vanished file must not kill the listing ───────────

class TestListingSurvivesARacingDelete:

    def test_vanished_file_is_skipped_not_fatal(self, tmp_path):
        from kb.storage import list_kb_files

        kb = tmp_path / "kb"
        kb.mkdir()
        for n in ("a.md", "b.md", "gone.md"):
            _write(kb, n, f"{n} content")

        real_stat = pathlib.Path.stat

        def flaky_stat(self, *_a, **_k):
            if self.name == "gone.md":
                # A REAL vanished file raises FileNotFoundError with errno=ENOENT, which pathlib's
                # `is_file()` tolerates. A bare FileNotFoundError(self) carries errno=None, which
                # 3.12's `is_file()` RE-RAISES — so the old test failed on the host for a shape the
                # filesystem never produces (suite312b.log, P18).
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), self)
            return real_stat(self, *_a, **_k)

        with patch.object(pathlib.Path, "stat", flaky_stat):
            docs = list_kb_files(kb)

        names = {d["filename"] for d in docs}
        assert names == {"a.md", "b.md"}, (
            "one vanished file aborted the whole scan: /list_kb_docs answered with "
            "an error instead of the documents that were there"
        )

    def test_the_second_stat_is_the_guard_a_real_race_needs(self, tmp_path):
        """`Path.is_file()` stats the entry itself on 3.12, so the race a listing must survive is
        the second `entry.stat()` further down. Force `is_file()` True for the victim and let only
        the guarded stat fail — the shape the P6 #10 fix actually added."""
        from kb.storage import list_kb_files

        kb = tmp_path / "kb"
        kb.mkdir()
        for n in ("a.md", "b.md", "gone.md"):
            _write(kb, n, f"{n} content")

        real_stat = pathlib.Path.stat
        real_is_file = pathlib.Path.is_file

        def flaky_stat(self, *_a, **_k):
            if self.name == "gone.md":
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), self)
            return real_stat(self, *_a, **_k)

        def flaky_is_file(self, *_a, **_k):
            return True if self.name == "gone.md" else real_is_file(self, *_a, **_k)

        with patch.object(pathlib.Path, "stat", flaky_stat), \
                patch.object(pathlib.Path, "is_file", flaky_is_file):
            docs = list_kb_files(kb)

        assert {d["filename"] for d in docs} == {"a.md", "b.md"}

    def test_unreadable_file_is_still_reported_as_unreadable(self, tmp_path):
        """The read guard already degraded per file; the fix must not remove it."""
        from kb.storage import list_kb_files

        kb = tmp_path / "kb"
        kb.mkdir()
        _write(kb, "a.md", "content")
        with patch.object(pathlib.Path, "read_bytes", side_effect=OSError("denied")):
            docs = list_kb_files(kb)
        assert docs and docs[0]["sha256"] == "unreadable"


# ─────────── #11 a dot-only name must not write a hidden KB file ───────────

class TestUploadNameCannotHideAFile:

    @pytest.mark.parametrize("raw", ["..", "...", "..txt", "...txt", "…", "．．"])
    def test_dotted_names_cannot_produce_a_hidden_kb_file(self, tmp_path, raw):
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        dest, summary = validate_upload(b"real content here", raw, kb_path=kb)
        assert not dest.name.startswith("."), (
            f"'{raw}' produced {dest.name!r}: a dot-prefixed file is skipped by the "
            "indexer (_is_hidden_kb_path) AND by /list_kb_docs — the upload reported "
            "success for a document nothing can ever see"
        )
        assert summary["name"] == dest.name

    def test_normal_names_are_untouched(self, tmp_path):
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        dest, _ = validate_upload(b"content", "Session 5 Notes.md", kb_path=kb)
        assert dest.name == "Session 5 Notes.md"

    def test_indexer_and_listing_agree_that_the_written_file_is_visible(self, tmp_path):
        from kb.index import _iter_kb_files
        from kb.storage import list_kb_files, validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        dest, _ = validate_upload(b"content of the document", "..", kb_path=kb)
        assert dest in _iter_kb_files(kb), "written but never indexable"
        assert {d["filename"] for d in list_kb_files(kb)} == {dest.name}


# ─────────────── P12 coverage: the reachability probe nobody visited ───────────────
# `probe_remote` is what the contextual-fill loop asks every 30 minutes instead of
# costing a real /embeddings call (which would force the diffusion/embed model into
# VRAM). Its two documented rules — ANY HTTP answer means up, and only a
# connect/DNS failure opens the breaker — had no test, so the P6 floor was recorded
# on a file whose cheapest guard was unasserted.
class TestReachabilityProbe:
    @pytest.fixture(autouse=True)
    def _clean_breaker(self):
        from kb import embedder as E
        saved = dict(E._circuit_open_until)
        E._circuit_open_until.clear()
        yield
        E._circuit_open_until.clear()
        E._circuit_open_until.update(saved)

    @staticmethod
    def _client(monkeypatch, replies: list[Any], calls: list[str]):
        from kb import embedder as E

        class _Resp:
            def __init__(self, status: int) -> None:
                self.status_code = status

            def json(self):
                return {"data": []}

        class _Client:
            async def get(self, url, **kw):
                calls.append(url)
                item = replies[len(calls) - 1]
                if isinstance(item, Exception):
                    raise item
                return _Resp(item)

        async def _get_client():
            return _Client()

        monkeypatch.setattr(E, "_get_client", _get_client)
        return _Client

    async def test_any_http_answer_means_up_and_clears_the_breaker(self, monkeypatch):
        """A 404 is a live container that does not implement /models."""
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test/v1")
        monkeypatch.setattr(settings, "RAG_SIDECAR_CIRCUIT_COOLDOWN_S", 60.0)
        calls: list[str] = []
        self._client(monkeypatch, [404], calls)
        E._circuit_open_until["http://embed.test/v1"] = time.monotonic() + 60

        assert await E.probe_remote() is True
        assert calls == ["http://embed.test/v1/models"], calls
        assert E.remote_circuit_open() is False, "an answer of any kind closes it"

    async def test_a_bare_host_is_probed_on_both_conventions(self, monkeypatch):
        """EMBED_URL without /v1: try /v1/models, then /models."""
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test")
        calls: list[str] = []
        self._client(monkeypatch, [404, 200], calls)

        assert await E.probe_remote() is True
        assert calls == ["http://embed.test/v1/models"], "the first answer wins"

    async def test_a_connect_failure_opens_the_breaker(self, monkeypatch):
        """Stopped compose service: DNS/connect refuses on BOTH candidates."""
        import httpx
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test")
        monkeypatch.setattr(settings, "RAG_SIDECAR_CIRCUIT_COOLDOWN_S", 60.0)
        calls: list[str] = []
        boom = httpx.ConnectError("no such host")
        self._client(monkeypatch, [boom, boom], calls)

        assert await E.probe_remote() is False
        assert len(calls) == 2, calls
        assert E.remote_circuit_open() is True

        # …and the encode path then costs nothing at all.
        from kb.embedder import Embedder, EmbeddingError
        posted: list[str] = []

        class _NoPost:
            async def post(self, url, **kw):
                posted.append(url)
                raise AssertionError("must not even try")

        async def _get_client():
            return _NoPost()

        monkeypatch.setattr(E, "_get_client", _get_client)
        with pytest.raises(EmbeddingError, match="circuit-breaker"):
            await Embedder(model_name="m", backend="remote").encode(["one text"])
        assert posted == []

    async def test_a_non_connect_failure_does_not_open_the_breaker(self, monkeypatch):
        """A 500-shaped error means the service is up and wrong, not down."""
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test/v1")
        monkeypatch.setattr(settings, "RAG_SIDECAR_CIRCUIT_COOLDOWN_S", 60.0)
        calls: list[str] = []
        self._client(monkeypatch, [RuntimeError("boom")], calls)

        assert await E.probe_remote() is False
        assert E.remote_circuit_open() is False, "wrong is not unreachable"
