"""Regression tests for the second code-review scan (bugfix batch).

Each test pins down a specific bug that was found, reproduced, and fixed:

1. Conversation history must store the *clean* user message — not the
   RAG-inflated / username-decorated ``user_content``.
2. validate_upload must reject path-traversal subfolders and unsupported
   file types.
3. /upload_kb URL path: defers, caps download size, reports failures.
4. /list_kb_docs must not crash on 0-byte files.
5. /summarize <url> must actually fetch (httpx was never imported).
6. /ocr and /translate must surface backend errors instead of dying silently.
7. rearm_pending_reminders must cancel the previous task (no double-fire).

Renamed by P12 (was `test_scan_fixes.py`): "scan" says where the bug came
from, not what it breaks. These are the command-layer regressions — history
cleanliness, /upload_kb validation and its URL path, /list_kb_docs, /summarize
on a URL, /ocr + /translate error surfacing, the reminder re-arm.
"""

from __future__ import annotations

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from tests.ai_mocks import FakeStream, chunk


# ─────────────────────── 1. History not polluted by RAG ──────────────────────

class TestHistoryCleanliness:

    @pytest.mark.asyncio
    async def test_ask_ai_stores_clean_user_message(self):
        """History must contain the raw prompt, never the RAG blob (bug #2)."""
        from bot_core import ai_client
        from bot_core.history import get_history

        g, c = 111, 222
        marker = "UNIQUE_KB_MARKER_DO_NOT_LEAK"

        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock(message=MagicMock(content="Hi there!"))]
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=mock_resp)
        client.models.list = AsyncMock(return_value=MagicMock(data=[]))

        with patch.object(ai_client, "_make_client", return_value=client), \
             patch("kb.retrievers.retrieve_kb_documents",
                   new=AsyncMock(return_value=[("doc.md", marker)])):
            reply, _extra = await ai_client.ask_ai(
                user_message="hello world",
                model_slug="test-model",
                guild_id=g,
                channel_id=c,
                username="Alice",
                user_id=None,
            )

        assert reply == "Hi there!"
        history = get_history(g, c)
        user_msgs = [m for m in history if m["role"] == "user"]
        assert user_msgs, "no user message stored in history"
        # Clean prompt only — no RAG blob, no "**Alice:**" decoration.
        assert user_msgs[-1]["content"] == "hello world"
        for m in history:
            assert marker not in m["content"], "RAG context leaked into history"
            assert "Alice" not in m["content"], "username decoration leaked into history"

# ─────────────────────── 2. Upload validation hardening ──────────────────────

class TestUploadValidation:

    def test_traversal_subfolder_rejected(self, tmp_path):
        """subfolder='../../evil' must not escape the KB root (bug #4)."""
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        with pytest.raises(ValueError, match="Invalid subfolder"):
            validate_upload(b"data", filename="x.txt", kb_path=kb, subfolder="../../evil")
        assert not (tmp_path / "evil").exists()

    def test_traversal_subfolder_inside_kb_allowed(self, tmp_path):
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        dest, _ = validate_upload(b"data", filename="x.txt", kb_path=kb, subfolder="a/b")
        assert dest.parent.is_relative_to(kb.resolve())

    @pytest.mark.parametrize("fname", ["malware.exe", "archive.zip", "script.sh"])
    def test_unsupported_extension_rejected(self, tmp_path, fname):
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        with pytest.raises(ValueError, match="not supported"):
            validate_upload(b"data", filename=fname, kb_path=kb)
        assert not (kb / fname).exists(), "rejected file must not touch disk"

    def test_supported_extension_accepted(self, tmp_path):
        from kb.storage import validate_upload

        kb = tmp_path / "kb"
        kb.mkdir()
        dest, summary = validate_upload(b"data", filename="notes.md", kb_path=kb)
        assert dest.exists()
        assert summary["name"] == "notes.md"


# ─────────────────────── 3. /upload_kb URL hardening ─────────────────────────

class _FakeStream:
    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *a):
        return False


# RFC 5737 TEST-NET-3: a documentation address that is never a real host. The
# URL tests below need one because fetch_url resolves the host ITSELF before
# connecting (`_checked_connect_ip` is the SSRF guard that stops a redirect
# hopping to a link-local metadata address), so standing in for the client was
# not enough to keep them off the network — they were doing live DNS lookups of
# example.com and their outcome leaned on a public resolver. The conftest
# tripwire (P12 §C4) now refuses that.
TEST_NET_IP = "203.0.113.7"


def _stub_resolver():
    """Patch the one url_fetch call that touches DNS."""
    return patch("utils.url_fetch._checked_connect_ip", return_value=TEST_NET_IP)


def _streaming_client_factory(url, body: bytes, chunks: int = 1):
    """Build a stand-in for ``httpx.AsyncClient`` whose ``stream()`` yields
    *body* in *chunks* slices — this drives the REAL ``url_fetch.fetch_url``
    streaming path (scheme guard + size cap) without touching the network.

    Pair it with `_stub_resolver()`: the streaming path is not the only part of
    fetch_url that would otherwise reach out — see the note above.
    """
    import httpx as _httpx

    resp = MagicMock()
    resp.url = _httpx.URL(url)
    resp.raise_for_status = lambda: None

    async def _aiter():
        step = max(1, len(body) // chunks)
        for i in range(0, len(body), step):
            yield body[i:i + step]

    resp.aiter_bytes = _aiter

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            return _FakeStream(resp)

    return _Client


class TestUploadKBUrl:

    @pytest.mark.asyncio
    async def test_url_upload_defers_first(self, ix, temp_kb_dir):
        """The interaction must be deferred before any download starts (bug #3)."""
        from commands.kb_commands import handle_upload_kb

        factory = _streaming_client_factory("https://example.com/doc.txt", b"tiny remote file")

        with patch("utils.url_fetch.httpx.AsyncClient", factory), \
             _stub_resolver(), \
             patch("kb.storage.KB_PATH", temp_kb_dir):
            await handle_upload_kb(ix, attachment=None, url="https://example.com/doc.txt")

        assert ix.response.defer.called, "must defer before downloading"
        assert any("stored" in s for s in ix._sent)

    @pytest.mark.asyncio
    async def test_url_upload_oversized_rejected(self, ix, temp_kb_dir):
        """Downloads above the cap are rejected mid-stream, before validate_upload.

        P1 #16: the cap must trip *while* streaming, so 5000 bytes with a 1000
        cap is aborted (not buffered whole) and surfaced as a friendly error.
        """
        from commands.kb_commands import handle_upload_kb

        factory = _streaming_client_factory("https://example.com/big.bin", b"x" * 5000, chunks=50)

        with patch("utils.url_fetch.httpx.AsyncClient", factory), \
             _stub_resolver(), \
             patch("commands.kb_commands.UPLOAD_MAX_DOWNLOAD_BYTES", 1000), \
             patch("kb.storage.KB_PATH", temp_kb_dir):
            await handle_upload_kb(ix, attachment=None, url="https://example.com/big.bin")

        assert any("too large" in s for s in ix._sent)

    @pytest.mark.asyncio
    async def test_url_download_failure_reports_error(self, ix, temp_kb_dir):
        import httpx as _httpx

        from commands.kb_commands import handle_upload_kb

        def _raising(*a, **k):
            raise _httpx.ConnectError("refused")

        with patch("utils.url_fetch.httpx.AsyncClient", _raising), \
             patch("kb.storage.KB_PATH", temp_kb_dir):
            await handle_upload_kb(ix, attachment=None, url="https://dead.example/f.txt")

        assert any("Failed to download" in s for s in ix._sent)


# ─────────────────────── 4. /list_kb_docs 0-byte files ───────────────────────

class TestListKBDocsZeroByte:

    @pytest.mark.asyncio
    async def test_zero_byte_file_does_not_crash(self, ix, tmp_path):
        """0-byte KB files used to raise ValueError in the size format (bug #6)."""
        from commands.kb_commands import handle_list_kb_docs

        kb = tmp_path / "kb"
        kb.mkdir()
        (kb / "empty.txt").write_bytes(b"")
        (kb / "normal.txt").write_text("some content here")

        with patch("config.settings.KB_PATH", kb):
            await handle_list_kb_docs(ix)  # must not raise

        listing = "\n".join(ix._sent)
        assert "empty.txt" in listing
        assert "0.0 KB" in listing


# ─────────────────────── 5. /summarize URL fetch ─────────────────────────────

class TestSummarizeUrl:

    @pytest.mark.asyncio
    async def test_summarize_url_fetches_and_succeeds(self, ix):
        """The happy path: a fetchable URL is summarized end-to-end.

        P1 #16: the fetch now goes through ``utils.url_fetch.fetch_url``
        (streaming + scheme guard), so we drive the real streaming path with a
        fake ``httpx.AsyncClient``.
        """
        from commands.utility_commands import handle_summarize_command

        factory = _streaming_client_factory(
            "https://example.com/doc.txt", b"A long document to summarize.")

        # /summarize goes through complete_text, which consumes a stream.
        ai_client = MagicMock()
        ai_client.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("SUMMARY_TEXT", "stop")]))

        with patch("utils.url_fetch.httpx.AsyncClient", factory), \
             _stub_resolver(), \
             patch("commands.utility_commands._make_client", return_value=ai_client), \
             patch("commands.utility_commands._resolve_utility_model",
                   return_value=("test-model", None, None)):
            await handle_summarize_command(ix, file_url="https://example.com/doc.txt")

        assert any("SUMMARY_TEXT" in s for s in ix._sent)


# ─────────────── 6. OCR / translate error surfacing ──────────────────────────

class TestUtilityErrorSurfacing:

    @pytest.mark.asyncio
    async def test_ocr_backend_error_shows_message(self, ix):
        from commands.utility_commands import handle_ocr_command

        image = MagicMock()
        image.filename = "pic.png"
        image.read = AsyncMock(return_value=b"\x89PNG\r\n\x1a\n")

        ai_client = MagicMock()
        ai_client.chat.completions.create = AsyncMock(side_effect=Exception("backend down"))

        with patch("commands.utility_commands._make_client", return_value=ai_client), \
             patch("commands.utility_commands._validated_utility_model",
                   new=AsyncMock(return_value="test-model")):
            await handle_ocr_command(ix, image=image)  # must not raise

        assert any("OCR failed" in s for s in ix._sent)

    @pytest.mark.asyncio
    async def test_translate_backend_error_shows_message(self, ix):
        from commands.utility_commands import handle_translate_command

        ai_client = MagicMock()
        ai_client.chat.completions.create = AsyncMock(side_effect=Exception("timeout"))

        with patch("commands.utility_commands._make_client", return_value=ai_client), \
             patch("commands.utility_commands._validated_utility_model",
                   new=AsyncMock(return_value="test-model")):
            await handle_translate_command(ix, target_language="Spanish: hola")  # must not raise

        assert any("Translation failed" in s for s in ix._sent)


# ─────────────── 7. Reminder re-arm cancels old task ─────────────────────────

class TestReminderRearm:

    @pytest.mark.asyncio
    async def test_rearm_cancels_previous_task(self):
        """A second on_ready (full reconnect) must not double-fire (bug #8)."""
        from bot_core import reminders as R

        rid = R.schedule_reminder(999, "wake up", delay_sec=60)
        old_task = R._tasks.get(rid)
        assert old_task is not None and not old_task.done()

        n = R.rearm_pending_reminders()
        assert n >= 1

        new_task = R._tasks.get(rid)
        assert new_task is not None
        assert new_task is not old_task, "old task was replaced but not cancelled"
        # Give the loop a moment to process the cancellation.
        await asyncio.sleep(0)
        assert old_task.cancelled(), "previous reminder task must be cancelled"

        # Cleanup: don't leave a pending 60 s sleep around.
        new_task.cancel()
        R._tasks.pop(rid, None)
        R._reminders.pop(rid, None)

    @pytest.mark.asyncio
    async def test_rearm_cancels_pending_retry(self):
        """A reconnect must not leave a retry task running beside the new fire."""
        from bot_core import reminders as R

        rid = R.schedule_reminder(999, "wake up", delay_sec=60)
        R._schedule_retry(rid, 0)
        retry = R._retry_tasks.get(rid)
        assert retry is not None and not retry.done()

        R.rearm_pending_reminders()
        await asyncio.sleep(0)
        assert retry.cancelled()

        new_task = R._tasks.get(rid)
        if new_task is not None:
            new_task.cancel()
        R._tasks.pop(rid, None)
        R._retry_tasks.pop(rid, None)
        R._reminders.pop(rid, None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
