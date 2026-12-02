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


