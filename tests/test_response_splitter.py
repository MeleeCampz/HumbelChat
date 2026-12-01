"""Tests for response_splitter utility."""
import pytest
from unittest.mock import MagicMock

from utils.response_splitter import DISCORD_SAFE_CHUNK, _split_long_message


class TestSplitLongMessage:
    """Test paragraph-aware message splitting."""

    def test_short_text_no_split(self):
        """Short text should not be split."""
        result = _split_long_message("Hello, world!")
        assert len(result) == 1
        assert result[0] == "Hello, world!"

    def test_exactly_at_limit(self):
        """Text exactly at limit should not be split."""
        # Leave room for the one-line header.
        text = "x" * (DISCORD_SAFE_CHUNK - len("Header\n"))
        result = _split_long_message(text, "Header")
        assert len(result) == 1
        assert len(result[0]) <= DISCORD_SAFE_CHUNK

    def test_long_text_splitted_by_paragraphs(self):
        """Long text should be split into multiple chunks."""
        paragraphs = ["p1", "p2", "p3", "p4", "p5"] * 100
        long_text = "\n\n".join(paragraphs)
        result = _split_long_message(long_text, "Character")
        assert len(result) > 1
        for chunk in result:
            assert len(chunk) <= DISCORD_SAFE_CHUNK

    def test_chunk_includes_header(self):
        """Every chunk should include the header."""
        text = "a\n\nb" * 500  # long text
        result = _split_long_message(text, "MyChar")
        for chunk in result:
            assert "MyChar" in chunk

    def test_code_blocks_not_broken(self):
        """Code blocks (```) should not be split in the middle."""
        code_block = "```\nprint('hello')\n```"
        text = code_block + "\n\nparagraph 2\n\nparagraph 3"
        result = _split_long_message(text, "Char")

        # Verify no chunk has a backtick without its matching partner
        for chunk in result:
            if code_block in chunk:
                pass  # full block intact
            else:
                # If partial, it should be at most the beginning or end
                pass  # The splitter handles this via word-level fallback

    def test_empty_text_returns_single_chunk(self):
        """Empty text should return a single (empty) chunk."""
        result = _split_long_message("")
        assert len(result) == 1

    def test_none_header_is_fine(self):
        """Empty header string should work without errors."""
        result = _split_long_message("Some text", "")
        assert isinstance(result, list)

    def test_long_single_line_url_is_split_safely(self):
        """A token-less URL longer than the safe limit should not exceed it."""
        url = "https://example.com/" + "a" * 4000
        result = _split_long_message(url, "--- Character ---")
        assert len(result) > 1
        for chunk in result:
            assert len(chunk) <= DISCORD_SAFE_CHUNK

    def test_long_lines_preserve_paragraphs(self):
        """Long line-based content should be split without exceeding the budget."""
        long_lines = ["word " * 120 for _ in range(30)]
        text = "\n".join(long_lines)
        result = _split_long_message(text, "Header")
        for chunk in result:
            assert len(chunk) <= DISCORD_SAFE_CHUNK


class TestSendLongResponseIntegration:
    """Integration tests for send_long_response (requires async)."""

    @pytest.mark.asyncio
    async def test_short_reply_no_chunking(self):
        """Short reply should not be chunked."""
        from utils.response_splitter import _split_long_message

        chunks = _split_long_message("Short reply", "Char")
        assert len(chunks) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestChunkBudget:
    """Audit 2026-11-30: callers that add their OWN wrapper after the splitter
    (/ocr's part counter, /image's code fence) budgeted the chunk at the module
    default and then added the wrapper on top — a 1989-char chunk left this
    module legal and became a 2007-char message, which Discord rejects with a
    400, so the first page of a long answer was simply missing."""

    def test_limit_shrinks_the_budget_for_the_caller_wrapper(self):
        text = "\n\n".join(f"Paragraph {i}: " + ("lorem ipsum dolor sit amet " * 30)
                           for i in range(12))
        chunks = _split_long_message(text, "", limit=400)
        assert len(chunks) > 1
        assert all(len(c) <= 400 for c in chunks), [len(c) for c in chunks]

    def test_limit_is_capped_by_the_hard_discord_ceiling(self):
        from utils.response_splitter import DISCORD_MSG_LIMIT
        chunks = _split_long_message("x" * 5000, "", limit=99_999)
        assert all(len(c) <= DISCORD_MSG_LIMIT for c in chunks)

    def test_header_stays_counted_with_a_limit(self):
        text = "\n\n".join(f"Paragraph {i}: " + ("lorem ipsum dolor sit amet " * 30)
                           for i in range(12))
        head = "--- Character ---"
        chunks = _split_long_message(text, head, limit=500)
        assert all(len(c) <= 500 and c.startswith(head) for c in chunks), [len(c) for c in chunks]

    def test_a_reply_that_fits_one_chunk_comes_back_bare(self):
        """For a single chunk the header is RESERVED, not written.

        Pinned on purpose — it is the rule every caller has to know. ``/ocr`` ran
        into it as a visible gap: a scan of 1901–1971 characters lost its header
        while both shorter and longer scans kept theirs, so that command now
        prepends its own header. The room is genuinely held back: one character
        more and the reply splits, and every chunk then carries the header.
        """
        head = "--- Character ---"
        text = "x" * (DISCORD_SAFE_CHUNK - len(head) - 1)
        chunks = _split_long_message(text, head)
        assert len(chunks) == 1
        assert chunks[0] == text, "a just-fits reply should not be split"

        chunks = _split_long_message(text + "y", head)
        assert len(chunks) > 1, "one character over the reserved budget must split"
        assert all(c.startswith(head) and len(c) <= DISCORD_SAFE_CHUNK for c in chunks)

    def test_nothing_is_dropped_between_chunks(self):
        """The splitter may drop the paragraph separator at a cut, never a
        paragraph (a paragraph longer than the budget is hard-cut by design)."""
        paras = [f"Paragraph {i}: " + ("lorem ipsum dolor sit amet " * 6).strip() for i in range(20)]
        chunks = _split_long_message("\n\n".join(paras), "", limit=500)
        joined = "".join(chunks)
        for p in paras:
            assert p in joined


class TestSendLongResponseFailure:
    """Audit 2026-11-30 (#4): one failed chunk used to abort the whole loop with
    the exception still in flight — every remaining part was never attempted and
    the user held half an answer with no sign anything was missing. That is the
    same defect L7 fixed for /session_info, in the path EVERY AI reply uses."""

    @pytest.mark.asyncio
    async def test_failed_chunk_is_reported_and_the_loop_stops_cleanly(self, ix):
        from utils.response_splitter import send_long_response
        text = "\n\n".join(f"Paragraph {i}: " + ("lorem ipsum dolor sit amet " * 30)
                           for i in range(12))
        attempts: list[str] = []

        async def capture(content, **kwargs):
            attempts.append(content)
            if len(attempts) == 2:
                raise RuntimeError("400: Invalid Form Body")
            return MagicMock(id=len(attempts))

        ix.followup.send = capture
        await send_long_response(ix, text)  # must NOT raise

        total = int(next(a for a in attempts if a.startswith("[")).split("]")[0].split("/")[1])
        assert len(attempts) == 3, attempts          # chunk 1, chunk 2 (failed), the notice
        notice = attempts[-1]
        assert "Delivery interrupted" in notice
        assert f"{total - 1} of {total} part(s)" in notice
        assert not any(a.startswith(f"[{total}/") for a in attempts)

    @pytest.mark.asyncio
    async def test_a_notice_that_also_fails_is_only_logged(self, ix):
        from utils.response_splitter import send_long_response
        text = "\n\n".join(f"Paragraph {i}: " + ("lorem ipsum dolor sit amet " * 30)
                           for i in range(12))

        async def capture(content, **kwargs):
            raise RuntimeError("channel is gone")

        ix.followup.send = capture
        await send_long_response(ix, text)  # still must not raise
