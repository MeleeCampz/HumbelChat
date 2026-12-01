"""P9 §A–§D: the shared reply surface every slash command answers through.

Mapped on the P8 tip, measured in a scratch harness before anything was fixed
(`/tmp/p9/probe2.py`). The four findings this file pins:

§A  `/summarize` and `/translate` cut the text at a hand-written 1900, then
    PREPEND a `[1/N] ` header, so the body they hand Discord is longer than the
    budget they measured. Measured: a 59 100-character /summarize answer produced
    a first part of 2023 characters, a 32 000-character /translate a 2048-character
    one — Discord answers 400 Invalid Form Body to the FIRST part and the rest of
    the answer is never sent. 60 000 characters became 32 follow-ups.
§B  Text a user typed is echoed back unescaped: `/character name` is interpolated
    straight into the reply, and `/botperms` pastes `channel.mention`, which is a
    `<#id>` mention token. Measured: `<@123456789>` typed into a slash option came
    out as a live ping, and an option of `@everyone` pinged the whole server.
§C  An echo is not measured at all. Discord caps a slash-option string at 6000
    characters, so `/kb_search` with a 6000-character query replies with a 6048-
    character "Query too long (6000 characters, limit is 6000)" — the refusal of a
    too-long query is itself too long to send. `/botperms` quotes the bad option
    back (`{option!r}`) the same way.
§D  `repr(exc)` of a library exception is posted publicly. Measured with a Discord
    HTTPException carrying `{'token': 'sekret'}` in its body: the private reply
    contained the token.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from bot_core import channel_delivery as cd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# --------------------------------------------------------------------------
# A double that behaves like the API, not like a wish
# --------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, done: bool) -> None:
        self._done = done
        self.calls: list[dict] = []

    def is_done(self) -> bool:
        return self._done

    async def defer(self, **kw):
        self._done = True

    async def send_message(self, content, **kw):
        if self._done:
            raise discord.NotFound(MagicMock(status=404), "Interaction has already been acknowledged")
        self.calls.append({"content": content, **kw})
        self._done = True
        return MagicMock()


class FakeFollowup:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def send(self, content, **kw):
        self.calls.append({"content": content, **kw})
        return MagicMock()


def make_ix(*, response_done: bool = True, channel_send_error: Exception | None = None, **attrs):
    """An interaction double that REJECTS an over-limit body, like Discord does.

    Every recorded body is checked against Discord's 2000-character ceiling: a
    command that builds a bigger one fails here instead of in production.
    """
    violations: list[tuple[str, int]] = []

    def _check(where: str, content) -> None:
        if isinstance(content, str) and len(content) > cd.MESSAGE_TEXT_CHARS:
            violations.append((where, len(content)))
            raise discord.HTTPException(
                f"{where}: a {len(content)}-character body exceeds Discord's "
                f"{cd.MESSAGE_TEXT_CHARS}-character limit"
            )

    ix = MagicMock(name="interaction")
    ix.id = 1
    ix.command = MagicMock()
    ix.command.name = "probe"
    ix.user = MagicMock(id=7, display_name="Tester")
    ix.response = FakeResponse(response_done)
    ix.followup = FakeFollowup()

    chan = MagicMock(name="channel")
    chan.id = 55
    chan.name = "game-talk"

    async def _chan_send(content, **kw):
        _check("channel.send", content)
        if channel_send_error is not None:
            raise channel_send_error
        return MagicMock()

    chan.send = AsyncMock(side_effect=_chan_send)
    ix.channel = chan
    ix.channel_id = 55

    # Wrap the interaction sends with the same limit check.
    real_response_send = ix.response.send_message
    real_followup_send = ix.followup.send

    async def _resp_send(content, **kw):
        _check("interaction.response.send_message", content)
        return await real_response_send(content, **kw)

    async def _followup_send(content, **kw):
        _check("interaction.followup.send", content)
        return await real_followup_send(content, **kw)

    ix.response.send_message = _resp_send
    ix.followup.send = _followup_send
    ix.violations = violations
    ix.response_calls = ix.response.calls
    ix.followup_calls = ix.followup.calls
    for k, v in attrs.items():
        setattr(ix, k, v)
    cd.register_bot(_logged_in_bot())
    return ix


@pytest.fixture(autouse=True)
def _delivery_globals_untouched():
    """Put back what channel_delivery keeps in module state.

    make_ix() registers a stand-in bot so a command's fallback paths have
    something to deliver with, and a successful fallback writes the layer's
    module-level slot. Left in place, the last test that ran decides which bot
    the REST of the suite believes is connected — and the P3 delivery tests that
    read that slot answer to the wrong bot. Today the file order hides it; a
    reordering makes it look like P3 regressed.

    (What it cannot fix: those P3 tests FIND a bot by scanning live objects, so a
    fake bot still reachable from a test's locals can satisfy them. That fragility
    is the P3 helper's, not this file's.)
    """
    saved = getattr(cd, "_bot", None), getattr(cd, "_ws_delivery", None)
    try:
        yield
    finally:
        cd._bot, cd._ws_delivery = saved


def bodies(ix) -> list[str]:
    """Every body this interaction was asked to post, in order."""
    return [c["content"] for c in ix.response_calls + ix.followup_calls]


def _logged_in_bot():
    bot = MagicMock(name="bot")
    bot.user = MagicMock(id=1)
    bot.http = MagicMock()
    return bot


ALL_SENT: str = "all sent"

# --------------------------------------------------------------------------
# §B1 — the mention policy is on every send the surface makes
# --------------------------------------------------------------------------


class TestMentionPolicy:
    def test_policy_exists_and_refuses_everything_expandable(self):
        m = cd.DEFAULT_ALLOWED_MENTIONS
        assert m.everyone is False
        assert m.roles is False
        assert m.users is False
        assert m.replied_user is False

    def test_reply_carries_the_policy_on_both_send_paths(self):
        async def run():
            ix = make_ix(response_done=False)
            assert await cd.reply_to_interaction(ix, "hello") is True
            assert ix.response_calls[0]["allowed_mentions"] is cd.DEFAULT_ALLOWED_MENTIONS
            ix2 = make_ix(response_done=True)
            assert await cd.reply_to_interaction(ix2, "hello") is True
            assert ix2.followup_calls[0]["allowed_mentions"] is cd.DEFAULT_ALLOWED_MENTIONS
        asyncio_run(run())

    def test_followup_of_a_split_reply_carries_it_too(self):
        async def run():
            ix = make_ix(response_done=False)
            await cd.reply_to_interaction(ix, "x" * 3000)
            assert len(ix.response_calls) + len(ix.followup_calls) > 1
            for call in ix.response_calls + ix.followup_calls:
                assert call["allowed_mentions"] is cd.DEFAULT_ALLOWED_MENTIONS
        asyncio_run(run())

    def test_outside_the_window_the_channel_send_carries_it(self):
        """The fallback half of the policy: post_outside_interaction is used by
        /end_session, /image and the reminder layer, not only by a command reply."""
        async def run():
            ix = make_ix(response_done=True)
            assert await cd.post_outside_interaction(ix, "a recap") is True
            assert ix.channel.send.await_args.kwargs["allowed_mentions"] is cd.DEFAULT_ALLOWED_MENTIONS
        asyncio_run(run())

    def test_send_to_channel_carries_it_by_default(self):
        async def run():
            bot = _logged_in_bot()
            chan = MagicMock()
            chan.send = AsyncMock(return_value=MagicMock())
            bot.get_channel = MagicMock(return_value=chan)
            await cd.send_to_channel(bot, 111, "reminder text")
            assert chan.send.await_args.kwargs["allowed_mentions"] is cd.DEFAULT_ALLOWED_MENTIONS
        asyncio_run(run())

    def test_a_command_option_cannot_ping_through_an_echo(self):
        async def run():
            ix = make_ix(response_done=True)
            await cd.reply_to_interaction(ix, "Character set to <@123456789>: @everyone")
            body = ix.followup_calls[0]["content"]
            assert "<@123456789>" not in body
            assert "@everyone" not in body
        asyncio_run(run())


# --------------------------------------------------------------------------
# §A — one reply body becomes parts that FIT
# --------------------------------------------------------------------------


class TestReplyParts:
    def test_short_text_is_one_part_with_no_header(self):
        assert cd.reply_parts("short") == ["short"]

    def test_counter_is_budgeted_inside_the_limit(self):
        parts = cd.reply_parts("x" * 6000)
        assert all(len(p) <= cd.MESSAGE_TEXT_CHARS for p in parts), [len(p) for p in parts]
        assert parts[0].startswith("[1/4] ")
        assert "".join(p.split("] ", 1)[1] for p in parts) == "x" * 6000

    def test_fan_out_is_capped_and_the_cut_is_named(self):
        text = "\n".join(f"line {i} " + "y" * 180 for i in range(400))
        parts = cd.reply_parts(text)
        assert len(parts) == cd.MAX_REPLY_PARTS
        assert all(len(p) <= cd.MESSAGE_TEXT_CHARS for p in parts)
        assert "not posted" in parts[-1]

    def test_the_reply_helper_never_builds_an_over_limit_body(self):
        """The measured §A shape: 60 000 characters answered at once."""
        async def run():
            ix = make_ix(response_done=True)
            assert await cd.reply_to_interaction(ix, "s" * 60_000) is True
            assert ix.violations == []
            assert len(ix.followup_calls) == cd.MAX_REPLY_PARTS
        asyncio_run(run())


# --------------------------------------------------------------------------
# §C — a reply is measured before it is sent
# --------------------------------------------------------------------------


class TestReplyDelivery:
    def test_a_long_answer_lands_as_several_accepted_messages(self):
        async def run():
            ix = make_ix(response_done=True)
            assert await cd.reply_to_interaction(ix, "a" * 4200) is True
            assert ix.violations == []
            bodies = [c["content"].split("] ", 1)[1] for c in ix.followup_calls]
            assert "".join(bodies) == "a" * 4200          # nothing lost
            assert all(len(c["content"]) <= cd.MESSAGE_TEXT_CHARS for c in ix.followup_calls)
            assert len(bodies) == 3
        asyncio_run(run())

    def test_first_part_uses_the_interaction_when_it_is_still_open(self):
        async def run():
            ix = make_ix(response_done=False)
            assert await cd.reply_to_interaction(ix, "hello") is True
            assert len(ix.response_calls) == 1
            assert not ix.followup_calls
        asyncio_run(run())

    def test_ephemeral_is_said_on_every_part(self):
        """A private answer stays private when it has to be split: a follow-up that
        quietly loses the flag shows part 2 to the whole channel."""
        async def run():
            ix = make_ix(response_done=False)
            await cd.reply_to_interaction(ix, "a" * 3000, ephemeral=True)
            assert ix.response_calls[0]["ephemeral"] is True
            for call in ix.followup_calls:
                assert call["ephemeral"] is True
        asyncio_run(run())

    def test_channel_text_is_escaped_before_it_is_sent(self):
        async def run():
            ix = make_ix(response_done=True)
            await cd.reply_to_interaction(ix, "row says <@123456789> and @here")
            assert ix.violations == []
            body = ix.followup_calls[0]["content"]
            assert "<@123456789>" not in body and "@here" not in body
        asyncio_run(run())

    def test_when_the_window_is_dead_the_remainder_goes_out_as_a_message(self):
        """§E's shape too: a follow-up fired after 15 minutes gets 401/50027, and
        the answer must still reach the channel."""
        async def run():
            ix = make_ix(response_done=True)

            async def _dead(content, **kw):
                raise discord.NotFound(MagicMock(status=404), "Invalid Webhook Token (50027)")

            ix.followup.send = _dead
            assert await cd.reply_to_interaction(ix, "a" * 3000, label="/summarize") is True
            assert ix.channel.send.await_count >= 1
        asyncio_run(run())

    def test_a_file_rides_on_the_first_part_only(self):
        async def run():
            ix = make_ix(response_done=True)
            f = MagicMock(name="png")
            await cd.reply_to_interaction(ix, "🎨 prompt", file=f)
            assert ix.followup_calls[0].get("file") is f
            assert all("file" not in c for c in ix.followup_calls[1:])
        asyncio_run(run())


# --------------------------------------------------------------------------
# §C — echoing user text is escaped AND clamped
# --------------------------------------------------------------------------


class TestEcho:
    def test_echo_cannot_become_a_ping(self):
        out = cd.echo("keep <@123456789> and @everyone here")
        assert "<@123456789>" not in out
        assert "@everyone" not in out

    def test_a_legal_six_thousand_char_option_echoes_within_the_reply_cap(self):
        """Measured: a 6000-character /kb_search query produced a 6048-character
        reply, which Discord rejected — the refusal of a too-long message was too
        long to send."""
        out = cd.echo("q" * 6000, limit=200)
        assert len(out) <= 200
        assert out.endswith("…")

    def test_clamping_happens_after_escaping(self):
        raw = "<@1" + "2" * 300
        out = cd.echo(raw, limit=8)
        assert "<@1" not in out


# --------------------------------------------------------------------------
# §D — a library's exception text is not a public message
# --------------------------------------------------------------------------


class TestErrorPhrase:
    def test_our_own_sentence_is_shown(self):
        exc = ValueError("File too large: 8 MB exceeds the 1 MB cap.")
        assert "8 MB" in cd.error_phrase(exc, own=True)

    def test_a_foreign_exception_contributes_only_its_class(self):
        resp = MagicMock(status=400, reason="Bad Request")
        resp.read.return_value = {"token": "sekret", "urls": [{"name": "body"}]}
        exc = discord.HTTPException(resp, "400 Bad Request: {'token': 'sekret'}")
        out = cd.error_phrase(exc)
        assert out == "HTTPException"
        assert "sekret" not in out

    def test_our_own_long_sentence_is_clipped_and_escaped(self):
        exc = RuntimeError("@everyone " + "x" * 900)
        out = cd.error_phrase(exc, own=True, limit=120)
        assert len(out) <= 120 + len("RuntimeError") + 2
        assert "@everyone" not in out

    def test_an_exception_with_no_message_still_says_something(self):
        assert cd.error_phrase(KeyError(), own=True) == "KeyError"


# --------------------------------------------------------------------------
# §A at the command level — the two handlers that were measured
# --------------------------------------------------------------------------


class TestCommandReplyShapes:
    """The measured shapes, driven through the real command handlers with the
    reply surface doing the sending. Every body these tests let through is
    checked against Discord's 2000 by the double itself."""

    @pytest.mark.asyncio
    async def test_a_59100_char_summary_is_not_a_2023_char_first_message(self):

        from commands.utility_commands import handle_summarize_command

        ix = make_ix(response_done=True)
        ix.guild_id = 1
        ix.channel_id = 2
        summary = "s" * 59_100
        with patch("commands.utility_commands._make_client"), \
                patch("commands.utility_commands.complete_text", AsyncMock(return_value=summary)), \
                patch("commands.utility_commands.get_history",
                      return_value=[{"role": "user", "content": "a session"}]):
            await handle_summarize_command(ix)

        bodies = [c["content"] for c in ix.followup_calls]
        assert bodies, ix.followup_calls
        # Pre-fix this was one 2023-character first message: 400 Invalid Form Body,
        # and the other 30 parts of a finished summary never sent.
        assert max(len(b) for b in bodies) <= cd.MESSAGE_TEXT_CHARS
        assert len(bodies) <= cd.MAX_REPLY_PARTS
        # The header and the part counters sit BETWEEN the pieces, so what must be
        # true is that the head of the answer is on screen and the fan-out is bounded.
        assert bodies[0].startswith("[1/31] 📄 **Summary**"), bodies[0][:40]
        assert bodies[0].count("s") >= 1900, len(bodies[0])
        assert sum(b.count("s") for b in bodies) >= 18_000
        assert "not posted" in bodies[-1]

    @pytest.mark.asyncio
    async def test_a_32000_char_translation_is_not_a_2048_char_first_message(self):

        from commands.utility_commands import handle_translate_command

        ix = make_ix(response_done=True)
        ix.guild_id = 1
        ix.channel_id = 2
        translated = "t" * 32_000
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content=translated))]
        with patch("commands.utility_commands._make_client"), \
                patch("commands.utility_commands._create_with_reasoning_fallback",
                      AsyncMock(return_value=resp)):
            await handle_translate_command(ix, target_language="Spanish: Hello world")

        bodies = [c["content"] for c in ix.followup_calls]
        assert max(len(b) for b in bodies) <= cd.MESSAGE_TEXT_CHARS
        assert len(bodies) <= cd.MAX_REPLY_PARTS
        assert "🌐 Translated to **Spanish**:" in bodies[0]
# --------------------------------------------------------------------------
# The conftest `ix` double must stay realistic (it is used by 158 tests)
# --------------------------------------------------------------------------


class TestSharedDoubleStillDelivers:
    def test_the_shared_interaction_double_records_what_was_sent(self, ix):
        async def run():
            await cd.reply_to_interaction(ix, "shared double answer")
        asyncio_run(run())
        assert any("shared double answer" in str(c) for c in ix._sent)


def asyncio_run(coro) -> None:
    import asyncio

    asyncio.run(coro)


# ══════════════════════════════════════════════════════════════════════════
#  The commands, through the surface — the measured leaks, at the call site
# ══════════════════════════════════════════════════════════════════════════


class TestOcrReplyBudget:
    """§A: /ocr sized a chunk at its own 1900 and then prefixed a header AND an
    "[i/n]" counter on top of it. A 1 980-character OCR — inside the band the old
    code only reached in one shape — shipped as a 2 004-character message: Discord
    400s it and the extracted text never arrives.
    """

    HEAD = "🔍 Extracted text:"

    async def _ocr(self, text: str) -> list[str]:
        from unittest.mock import AsyncMock, MagicMock, patch
        from commands.utility_commands import handle_ocr_command

        image = MagicMock()
        image.url = "https://example.com/i.png"
        image.filename = "i.png"
        image.read = AsyncMock(return_value=b"\x89PNG\r\n\x1a\n")
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content=text))]
        ix = make_ix()
        with patch("commands.utility_commands._make_client") as MockClient:
            inst = MagicMock()
            inst.chat.completions.create = AsyncMock(return_value=resp)
            MockClient.return_value = inst
            await handle_ocr_command(ix, image=image)
        return ix._sends

    async def test_1980_chars_delivers_within_the_cap(self):
        text = ("word " * 396).strip()  # 1 979 characters, one paragraph
        assert 1900 < len(text) < 2000
        parts = await self._ocr(text)
        assert parts, "the OCR result was not delivered at all"
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]

    async def test_every_part_carries_the_header(self):
        """The 1901–1971 band used to lose the header that both shorter and
        longer replies got."""
        text = ("word " * 396).strip()
        parts = await self._ocr(text)
        assert all(self.HEAD in p for p in parts)


class TestSummarizeUrlEcho:
    """§B/§D in /summarize's URL branch: the refusal sentences quote the URL back."""

    async def _summarize(self, error: Exception):
        from utils import url_fetch
        import commands.utility_commands as uc

        ix = make_ix(response_done=False)
        with patch.object(url_fetch, "fetch_url", new=AsyncMock(side_effect=error)):
            await uc.handle_summarize_command(
                ix, file_url="http://example.com/" + "q" * 300,
            )
        return bodies(ix)

    async def test_an_unsafe_url_refusal_is_clamped_and_not_a_second_error(self):
        from utils import url_fetch

        parts = await self._summarize(url_fetch.UnsafeUrlError("blocked host: " + "x" * 4000))
        assert any("URL not allowed" in p for p in parts), parts
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]

    async def test_a_transport_failure_says_its_class_not_its_body(self):
        boom = discord.HTTPException(
            MagicMock(status=404, reason="Not Found"), "404 body={'apikey': 'sekret'}",
        )
        parts = await self._summarize(boom)
        assert any("Error fetching URL" in p for p in parts), parts
        assert not any("sekret" in p for p in parts), parts
