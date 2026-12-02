"""Blind excepts that hid something (P14 §B).

193 `except Exception` / `except BaseException` sites sit in production code. 144
of them log, 10 re-raise, and **42 do neither** — the shape where the failure is
converted into a value the caller cannot tell apart from a normal answer.

Most of those 42 are honest: they are annotated, and the value they return is the
documented fallback (a cosmetic progress-message edit, a last-resort apology send,
a probe that only informs a log line). Four are not, and they are grouped here
because they share one finding class rather than one module:

| # | where | what the swallow hid |
|---|---|---|
| §B1 | `kb/vector_db.py::KBVectorIndex.query` | `[]` for "the embedder is down" and "nothing matches" |
| §B2 | `kb/index.py::KBIndexStore._read_cache_rows` | a cache chunk dropped because its embedding blob could not be read |
| §B3 | `kb/index.py::KBIndexStore._cache_is_current` | the re-chunk comparison failed, so a *weaker* validity test decided the cache was fresh |
| §B4 | `kb/vector_db.py::_rank` | the numpy ranking path failed and a different algorithm answered |
| §B5 | `kb/embedder.py::close_client` | `main.py`'s "Embeddings client shutdown failed" log line could never fire |
| §B6 | `utils/typing_loop.py` | a typing indicator that never appeared, retried in silence every 8 s |

Each test is written against the shipped code first: run it before the fix and it
fails, which is the proof the swallow was load-bearing.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import pytest

import kb.embedder as embedder_mod
from kb.index import KBIndexStore, _content_hash, _pack_embedding
from kb.vector_db import KBVectorIndex
from tests.kb_mocks import FakeEmbedder, embedder_class, text_vector
from utils import typing_loop


def _records(caplog, level: int, logger: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level and r.name.startswith(logger)]


@pytest.fixture
def kb_dir(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "lore.md").write_text(
        "# Lore\n\nThe mossy arch of the Old Bridge marks the old trading road through Humblewood."
    )
    (kb / "plants.txt").write_text(
        "Coppercap, lantern moss and widow's lace grow along the road; the herbers gather them "
        "after the third moon of each year."
    )
    return kb


async def build_index(store: KBIndexStore) -> KBVectorIndex:
    idx = await store._load_inner(force_rebuild=True)
    assert idx is not None and idx.count() > 0
    return idx


class TestB5CloseClientFailureIsVisible:
    """`main.py` says "Embeddings client shutdown failed" — but the callee swallowed,
    so that line was unreachable code wearing a log call."""

    class _WedgedClient:
        def __init__(self) -> None:
            self.closed = False

        async def aclose(self) -> None:
            raise RuntimeError("connection pool is wedged")

    async def test_a_failed_close_is_logged(self, caplog):
        client = self._WedgedClient()
        embedder_mod._shared_client = client
        with caplog.at_level(logging.WARNING, logger="kb.embedder"):
            await embedder_mod.close_client()

        assert _records(caplog, logging.WARNING, "kb.embedder"), (
            "close_client() swallowed the failure, so main.py's shutdown warning can never run"
        )
        assert "client" in " ".join(_records(caplog, logging.WARNING, "kb.embedder")).lower()

    async def test_the_client_is_still_reset_and_close_stays_idempotent(self, caplog):
        """Reporting the failure must not turn a shutdown cleanup into an exception."""
        client = self._WedgedClient()
        embedder_mod._shared_client = client
        with caplog.at_level(logging.WARNING, logger="kb.embedder"):
            await embedder_mod.close_client()
            await embedder_mod.close_client()  # second call: nothing to close, nothing to report
        assert embedder_mod._shared_client is None
        assert len(_records(caplog, logging.WARNING, "kb.embedder")) == 1

    async def test_the_rerank_client_close_does_swallow_nothing(self, caplog):
        """The sibling close in the same shutdown block propagates — the asymmetry is
        the evidence that §B5 was an accident, not a policy."""
        import kb.reranker as reranker_mod

        class Boom:
            async def aclose(self) -> None:
                raise RuntimeError("nope")

        reranker_mod._http_client = Boom()
        with pytest.raises(RuntimeError, match="nope"):
            await reranker_mod.close_client()
        assert reranker_mod._http_client is None


class TestB2CacheChunksDroppedOnLoad:
    """A chunk whose embedding blob cannot be unpacked is skipped — silently, so the
    served index is smaller than the cache and nothing says which passage went missing."""

    async def _store_with_cache(self, tmp_path, kb_dir) -> tuple[KBIndexStore, sqlite3.Connection]:
        store = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        store._embedder = FakeEmbedder()
        await build_index(store)
        return store, sqlite3.connect(str(store._db_path))

    async def test_a_corrupt_blob_is_named_in_the_log(self, tmp_path, kb_dir, caplog):
        store, conn = await self._store_with_cache(tmp_path, kb_dir)
        rows = conn.execute("SELECT id, doc_name, embedding FROM document_index ORDER BY id").fetchall()
        assert len(rows) >= 2
        victim_id, victim_name, good_blob = rows[0]
        conn.execute("UPDATE document_index SET embedding = ? WHERE id = ?", (b"\x01\x02\x03", victim_id))
        conn.commit()
        conn.close()

        store2 = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        # The backend is DOWN, which is the case the log currently gets wrong: the
        # line that appears says "incremental update failed … serving 1 cached chunk
        # only", and the operator goes to fix the sidecar. The chunk that actually
        # vanished did so because its BLOB could not be read, and it will not come back.
        store2._embedder = embedder_class(fail=True, error=ConnectionError("embedder-llama is down"))()
        with caplog.at_level(logging.WARNING, logger="kb.index"):
            idx = await store2._load_inner()

        assert idx is not None, "a single unreadable blob must not poison the whole cache load (P6 §1)"
        assert idx.count() == 1, [n for n, _ in idx.iter_chunks()]
        msgs = " ".join(_records(caplog, logging.WARNING, "kb.index"))
        assert "unreadable embedding" in msgs, msgs

    async def test_a_live_backend_repairs_the_row_and_keeps_the_other_chunk(self, tmp_path, kb_dir, caplog):
        """Today's good half, pinned: while the file is still on disk and the backend
        answers, the unreadable row is re-embedded and the cache heals itself."""
        store, conn = await self._store_with_cache(tmp_path, kb_dir)
        rows = conn.execute("SELECT id, doc_name FROM document_index ORDER BY id").fetchall()
        conn.execute("UPDATE document_index SET embedding = ? WHERE id = ?", (b"junk", rows[0][0]))
        conn.commit()
        conn.close()

        store2 = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        store2._embedder = FakeEmbedder()
        with caplog.at_level(logging.WARNING, logger="kb.index"):
            idx = await store2._load_inner()
        kept = {name for name, _content in idx.iter_chunks()}
        assert rows[1][1] in kept, kept
        assert idx.count() == 2, kept
        # and the drop is still reported, because between the drop and the repair the
        # served index was short one passage
        assert "unreadable embedding" in " ".join(_records(caplog, logging.WARNING, "kb.index"))


class TestB1QueryAnswersEmptyForTwoDifferentReasons:
    async def test_a_dead_embedder_is_said_out_loud(self, tmp_path, kb_dir, caplog):
        store = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        store._embedder = FakeEmbedder()
        idx = await build_index(store)
        Down = embedder_class(fail=True, error=ConnectionError("embedder-llama is down"))
        idx._embedder = Down()

        with caplog.at_level(logging.WARNING, logger="kb.vector_db"):
            results = await idx.query("old bridge", top_n=3)

        assert results == []
        msgs = _records(caplog, logging.WARNING, "kb.vector_db")
        assert msgs, (
            "query() returned [] for a dead embedder with the same face as 'nothing matches' — "
            "query_with_embeddings() got this log in P7 §A, this method did not"
        )

    async def test_an_empty_query_is_still_silent(self, tmp_path, kb_dir, caplog):
        """The other [] is normal, and must stay quiet: a blank query is not a failure."""
        store = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        store._embedder = FakeEmbedder()
        idx = await build_index(store)
        with caplog.at_level(logging.WARNING, logger="kb.vector_db"):
            assert await idx.query("   ", top_n=3) == []
        assert not _records(caplog, logging.WARNING, "kb.vector_db")


class TestB4RankingAlgorithmSwapIsVisible:
    async def test_the_numpy_path_failing_is_reported_once(self, tmp_path, kb_dir, caplog, monkeypatch):
        store = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        store._embedder = FakeEmbedder()
        idx = await build_index(store)

        def boom() -> None:
            raise ValueError("ragged embeddings")

        monkeypatch.setattr(idx, "_ensure_matrix", boom)
        with caplog.at_level(logging.WARNING, logger="kb.vector_db"):
            first = idx._rank(text_vector("old bridge"), top_n=3)
            second = idx._rank(text_vector("old bridge"), top_n=3)

        assert first and second, "the pure-Python fallback must still answer"
        msgs = _records(caplog, logging.WARNING, "kb.vector_db")
        assert msgs, "a different ranking algorithm answered without saying the first one died"
        assert len(msgs) == 1, f"the fallback spams the log on every query: {msgs}"
        assert "ragged embeddings" in msgs[0] or "ValueError" in msgs[0]

    async def test_a_missing_numpy_is_not_reported_as_an_error(self, tmp_path, kb_dir, caplog, monkeypatch):
        """numpy absent is a supported deployment, not a fault — that path stays quiet."""
        store = KBIndexStore(kb_dir, persist_dir=tmp_path / "cache", model_name="test-model")
        store._embedder = FakeEmbedder()
        idx = await build_index(store)
        import builtins

        real_import = builtins.__import__

        def no_numpy(name, *a, **kw):
            if name == "numpy":
                raise ImportError("numpy is not installed")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", no_numpy)
        with caplog.at_level(logging.WARNING, logger="kb.vector_db"):
            out = idx._rank(text_vector("old bridge"), top_n=3)
        assert out
        assert not _records(caplog, logging.WARNING, "kb.vector_db")


class TestB3CacheValidityFallbackIsStated:
    """When the legacy re-chunk comparison fails, the whole-file comparison decides —
    a weaker test, taken without a word."""

    async def test_a_rechunk_failure_says_so_and_still_decides(self, tmp_path, kb_dir, caplog, monkeypatch):
        persist = tmp_path / "cache"
        store = KBIndexStore(kb_dir, persist_dir=persist, model_name="test-model")
        store._embedder = FakeEmbedder()
        await build_index(store)

        conn = sqlite3.connect(str(store._db_path))
        rows = conn.execute(
            "SELECT source_file, doc_name, content, content_hash, embedding FROM document_index ORDER BY id"
        ).fetchall()
        assert len(rows) >= 1
        conn.execute("DELETE FROM document_index")  # rebuild as a legacy row: no file_hash column value
        conn.execute(
            "INSERT INTO document_index (id, source_file, doc_name, content, content_hash, embedding) "
            "VALUES (1, ?, ?, ?, ?, ?)",
            (rows[0][0], rows[0][1], rows[0][2], _content_hash(rows[0][2]), _pack_embedding(text_vector(rows[0][2]))),
        )
        conn.execute("UPDATE document_index SET file_hash = NULL WHERE id = 1")
        conn.commit()
        conn.close()

        store2 = KBIndexStore(kb_dir, persist_dir=persist, model_name="test-model")
        store2._embedder = FakeEmbedder()

        async def boom(_path):
            raise RuntimeError("chunker exploded")

        monkeypatch.setattr(store2, "_rechunk", boom)
        cached = [
            {
                "doc_name": rows[0][1],
                "content": rows[0][2],
                "content_hash": _content_hash(rows[0][2]),
                "embedding": text_vector(rows[0][2]),
                "file_hash": None,
            }
        ]
        path = kb_dir / rows[0][0].split("/")[-1]
        with caplog.at_level(logging.WARNING, logger="kb.index"):
            current = await store2._chunks_valid(cached, path)  # type: ignore[arg-type]

        msgs = _records(caplog, logging.WARNING, "kb.index")
        assert msgs, "the weaker validity test was taken silently"
        assert isinstance(current, bool)


class TestB6TypingIndicatorFailureIsRetriedInWords:
    class _FlakyChannel:
        def __init__(self, failures: int) -> None:
            self.calls = 0
            self.failures = failures

        async def typing(self) -> None:
            self.calls += 1
            if self.calls <= self.failures:
                raise RuntimeError("429 rate limited")

    async def test_a_failing_typing_send_is_logged(self, monkeypatch, caplog):
        monkeypatch.setattr(typing_loop, "_TYPING_INTERVAL_S", 0.01)
        ch = self._FlakyChannel(failures=2)
        with caplog.at_level(logging.DEBUG, logger="utils.typing_loop"):
            await typing_loop.typing_loop_task(ch, duration_sec=0.08)

        assert ch.calls >= 2, "the loop must keep retrying"
        msgs = _records(caplog, logging.DEBUG, "utils.typing_loop")
        assert msgs, "the indicator never appeared and the log never mentioned it"

    async def test_cancellation_still_ends_cancelled(self, monkeypatch):
        """The logging must not re-swallow CancelledError (P3 #24)."""
        monkeypatch.setattr(typing_loop, "_TYPING_INTERVAL_S", 0.01)
        ch = self._FlakyChannel(failures=0)

        class Hanging:
            async def typing(self) -> None:
                await asyncio.sleep(5)

        task = asyncio.create_task(typing_loop.typing_loop_task(Hanging(), duration_sec=None))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ch.calls == 0
