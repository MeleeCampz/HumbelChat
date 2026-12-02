"""bot_core/sessions.py::index_current_session — reindexing a resumed session.

Written in the P12 pass because the coverage ratchet named it: P5 recorded 86.3 % for
sessions.py but nothing drove this function, so its failure branch — the log line that
tells the operator to run /reindex_kb instead of failing silently — sat outside the
floor P5 had written down.
"""
from __future__ import annotations

import logging

import pytest

import bot_core.sessions as S


@pytest.fixture(autouse=True)
def _clean_sessions():
    """Sessions live in module state; every case starts with none."""
    S._state["session"] = None
    yield
    S._state["session"] = None

# ─────────── P12 coverage: re-indexing a session resumed after a restart ───────────
# `index_current_session` is the on_ready path that makes RAG serve a resumed
# session's latest notes. Nothing drove it, so the failure branch — the one that
# tells the operator to run /reindex_kb instead of failing silently — was outside
# P5's floor even though P5 documented the number.
class TestReindexResumedSession:
    @pytest.mark.asyncio
    async def test_no_session_means_nothing_to_index(self):
        from bot_core.sessions import index_current_session
        S._state["session"] = None
        assert await index_current_session() is False

    @pytest.mark.asyncio
    async def test_a_failed_reindex_is_said_out_loud(self, tmp_path, monkeypatch):
        from bot_core.sessions import index_current_session
        import kb.retrievers as R

        S.start_session(name="Resumed")
        S.add_note("what happened while the bot was down", author="Alice")
        calls: list[str] = []

        async def failing_update(path):
            calls.append(str(path))
            return False

        monkeypatch.setattr(R, "update_kb_document", failing_update)
        records: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = _Capture()
        S.log.addHandler(handler)
        S.log.setLevel(logging.DEBUG)
        try:
            assert await index_current_session() is False
        finally:
            S.log.removeHandler(handler)

        assert calls, "the session's notes file must be the thing it tried"
        assert any("Re-index of resumed session 'Resumed' failed" in m for m in records), \
            records

    @pytest.mark.asyncio
    async def test_a_successful_reindex_reports_success(self, monkeypatch):
        from bot_core.sessions import index_current_session
        import kb.retrievers as R

        S.start_session(name="Resumed ok")
        S.add_note("note", author="Alice")

        async def ok_update(path):
            return True

        monkeypatch.setattr(R, "update_kb_document", ok_update)
        assert await index_current_session() is True
