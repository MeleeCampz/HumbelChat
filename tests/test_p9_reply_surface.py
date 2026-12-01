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

# A PNG-shaped payload for the /image tests — the delivery layer never decodes it.
_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40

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

    @pytest.mark.asyncio
    async def test_an_option_cannot_ping_through_a_real_command(self):
        """§B at the command level: /botperms pastes `channel.mention` (a <#id>
        token) into a public embed, and a bad option is quoted back with {x!r}."""
        from commands.perms_command import handle_botperms_command

        ix = make_ix(response_done=True)
        ix.guild_id = 9
        ix.channel = MagicMock(id=44, name="talk", mention="<@44> @everyone",
                               guild=MagicMock(id=9, name="Guild"))
        ix.app_permissions = MagicMock()
        ix.guild_permissions = MagicMock()
        await handle_botperms_command(ix, channel="<@123456789> @everyone")

        texts = []
        for call in ix.response_calls + ix.followup_calls:
            texts.append(str(call.get("content", "")))
            embed = call.get("embed")
            if embed is not None:
                texts.append(str(getattr(embed, "description", "") or ""))
                for f in getattr(embed, "fields", []):
                    texts.append(f"{f.name} {f.value}")
        blob = "\n".join(texts)
        assert "<@123456789>" not in blob
        assert "@everyone" not in blob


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


class TestCharacterEcho:
    """§B/§C: /character pasted the option it was given straight into the channel."""

    HEAD = "Unknown character"

    async def _set(self, name: str) -> list[str]:
        from unittest.mock import patch
        from commands.character_commands import handle_character_command

        ix = make_ix(guild_id=1, channel_id=2)
        with patch("commands.character_commands.get_character", return_value=None), \
             patch("commands.character_commands.all_characters", return_value=[]), \
             patch("commands.character_commands.get_active_char_key", return_value="k"), \
             patch("commands.character_commands.get_character") as gc:
            gc.return_value = None
            await handle_character_command(ix, action="set", name=name)
        return bodies(ix)

    async def test_a_mention_option_is_not_live(self):
        parts = await self._set("<@123456789> @everyone")
        assert any(self.HEAD in p for p in parts)
        assert not any("@everyone" in p for p in parts)
        assert not any("<@123456789>" in p for p in parts)

    async def test_a_long_option_does_not_produce_an_oversized_reply(self):
        parts = await self._set("x" * 6000)
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]
        # and the echo is cut, not the whole reply dropped: the user still learns
        # the character is unknown
        assert any(self.HEAD in p for p in parts)

    async def test_the_unknown_action_is_bounded_too(self):
        from unittest.mock import patch
        from commands.character_commands import handle_character_command

        ix = make_ix(guild_id=1, channel_id=2)
        with patch("commands.character_commands.get_active_char_key", return_value="k"):
            await handle_character_command(ix, action="y" * 6000)
        assert all(len(p) <= 2000 for p in bodies(ix)), [len(p) for p in bodies(ix)]


class TestAiUnknownCharacter:
    """§B: /ai quoted a character option it could not resolve straight back."""

    async def test_unknown_character_name_is_escaped(self):
        from unittest.mock import patch
        from commands.ai_command import handle_ai_command

        ix = make_ix(guild_id=1, channel_id=2)
        with patch("commands.ai_command.resolve_turn_character", return_value=(None, None)):
            await handle_ai_command(ix, message="hi", character_name="<@123456789>")
        assert any("not found" in p for p in bodies(ix))
        assert not any("<@123456789>" in p for p in bodies(ix))


class TestOneLengthRule:
    """§G: five hand-rolled copies of Discord's message length, four of them in
    commands/, while the delivery layer published the real one under two names.

    Not a cosmetics point: each copy was the number a command measured its body
    against, so the command that added a header after measuring was the one that
    got a 400. This asserts the derived numbers rather than repeating literals.
    """

    def test_message_limit_is_stated_once_and_reused(self):
        import commands.session_commands as sc
        import bot_core.perms_report as pr
        from utils.response_splitter import DISCORD_MSG_LIMIT

        assert cd.MAX_MESSAGE_CHARS == DISCORD_MSG_LIMIT == 2000
        assert cd.MESSAGE_TEXT_CHARS is cd.MAX_MESSAGE_CHARS
        # session_commands carried a 1900 and a 2000; perms_report a third 1900
        assert sc._DISCORD_MESSAGE_LIMIT == cd.MAX_MESSAGE_CHARS
        assert sc._VIEW_MSG_LIMIT == cd.MAX_MESSAGE_CHARS - 100
        assert sc._OVERVIEW_POST_LIMIT == cd.MAX_MESSAGE_CHARS - 200
        assert pr.MAX_REPORT_CHARS == cd.MAX_MESSAGE_CHARS - 100

    def test_the_fan_out_budget_is_derived_from_the_message_limit(self):
        assert cd.MAX_TOTAL_REPLY_CHARS == cd.MAX_REPLY_PARTS * cd.MAX_MESSAGE_CHARS

    def test_no_command_in_the_package_declares_its_own_message_cap(self):
        """The point of the package: the caps live in the layer that sends."""
        import re

        root = Path("commands")
        assert root.is_dir()  # the sweep runs from the repo root
        offenders: list[str] = []
        pattern = re.compile(
            r"^[A-Z_]*(LIMIT|MAX_LEN|CAP)[A-Z_]*\s*=\s*(1900|1990|1999|2000|1024|256|1\d{3})\b"
        )
        for file in sorted(root.glob("*.py")):
            for n, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.match(line.strip()):
                    offenders.append(f"{file.name}:{n}: {line.strip()}")
        assert offenders == [], offenders


class TestSyncCommandReport:
    """§A/§C/§D in `/sync`: the one command whose whole answer is a list.

    A purge of many stale registrations builds a report longer than one message,
    and the reply was a single unbounded `followup.send`. Discord answers 400 and
    the `/sync` that had just cleaned the registrations reported NOTHING — the
    same shape as the 2026-11-30 /sync_kb audit, in the command that exists to fix
    duplicate command listings.
    """

    def _report(self, n_guild: int, n_global: int) -> dict:
        return {
            "guilds": list(range(n_guild)),
            "guild_names": [(f"guild-{i}", [f"old-command-{i}-{k}" for k in range(4)])
                            for i in range(n_guild)],
            "global_deleted": [f"stale-global-{i}" for i in range(n_global)],
            "error": None,
        }

    async def test_a_big_purge_report_is_delivered_in_parts(self, monkeypatch):
        import commands.sync_command as sc
        from bot_core import command_sync

        monkeypatch.setattr(command_sync, "sync_commands", AsyncMock(return_value=self._report(60, 40)))
        ix = make_ix(response_done=True)
        await sc.handle_sync_command(ix)

        parts = bodies(ix)
        assert parts, "the /sync report was not delivered at all"
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]
        # nothing silently dropped: the whole list is still in the reply
        joined = "\n".join(parts)
        assert "old-command-59-3" in joined and "stale-global-39" in joined

    async def test_a_sync_failure_does_not_quote_the_transport(self, monkeypatch):
        import commands.sync_command as sc
        from bot_core import command_sync

        boom = discord.HTTPException(
            MagicMock(status=400, reason="Bad Request"),
            "400 Bad Request: body={'token': 'sekret'}",
        )
        monkeypatch.setattr(command_sync, "sync_commands", AsyncMock(side_effect=boom))
        ix = make_ix(response_done=True)
        await sc.handle_sync_command(ix)

        parts = bodies(ix)
        assert any("Sync failed" in p for p in parts), parts
        assert not any("sekret" in p for p in parts), parts

    async def test_a_report_missing_keys_is_not_a_crash(self, monkeypatch):
        """The handler indexed report["guild_names"] / ["global_deleted"] directly;
        every other key in this report is read with .get()."""
        import commands.sync_command as sc
        from bot_core import command_sync

        monkeypatch.setattr(command_sync, "sync_commands", AsyncMock(return_value={"error": None}))
        ix = make_ix(response_done=True)
        await sc.handle_sync_command(ix)
        assert any("already clean" in p for p in bodies(ix)), bodies(ix)

    async def test_the_failed_upload_reason_is_kept_and_clamped(self, monkeypatch):
        """The operator needs Discord's complaint about their own command
        definitions — but clamped, and logged whole."""
        import commands.sync_command as sc
        from bot_core import command_sync

        report = dict(self._report(0, 0))
        report["error"] = "description too long: " + ("detail " * 2000)
        monkeypatch.setattr(command_sync, "sync_commands", AsyncMock(return_value=report))
        ix = make_ix(response_done=True)
        await sc.handle_sync_command(ix)

        parts = bodies(ix)
        assert any("NOT updated" in p for p in parts), parts
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]


class TestAiStopCommand:
    """`/ai stop` had no test at all: 10 statements, 0 % covered, and it is the
    only way a user cancels a stuck generation."""

    async def test_a_live_run_is_cancelled_and_confirmed(self, monkeypatch):
        import commands.ai_stop_command as sc

        cancelled: list[int] = []
        monkeypatch.setattr(sc, "cancel_run", lambda key: cancelled.append(key) or True)
        ix = make_ix(response_done=False, channel_id=4242)
        await sc.handle_ai_stop_command(ix)
        assert cancelled == [4242]
        assert any("Cancelling" in p for p in bodies(ix))

    async def test_no_run_says_so_instead_of_claiming_a_stop(self, monkeypatch):
        import commands.ai_stop_command as sc

        monkeypatch.setattr(sc, "cancel_run", lambda key: False)
        ix = make_ix(response_done=False, channel_id=4242)
        await sc.handle_ai_stop_command(ix)
        assert any("no in-flight" in p.lower() for p in bodies(ix))

    async def test_a_dm_uses_the_same_channel_key_as_the_run_was_registered_under(self, monkeypatch):
        """ai_command registers a run under 0 when channel_id is None; a stop that
        used a different key could never cancel its own DM run."""
        import commands.ai_stop_command as sc

        keys: list[int] = []
        monkeypatch.setattr(sc, "cancel_run", lambda key: keys.append(key) or True)
        ix = make_ix(response_done=False, channel_id=None)
        await sc.handle_ai_stop_command(ix)
        assert keys == [0]


class TestRemindNextSessionEcho:
    """§B in /remind_next_session: the queued reminder was quoted back raw.

    The delivery side of this feature was already mention-safe — `send_to_channel`
    carries the bot-wide policy — but the CONFIRMATION answered straight off the
    interaction, and Discord's default expands everything: `@everyone` typed into
    the reminder option pinged the whole server at the moment the reminder was
    queued, before anything was delivered.
    """

    async def _queue(self, message: str):
        from unittest.mock import patch
        import commands.session_commands as sc
        from bot_core import sessions as S

        ix = make_ix(response_done=False, channel=MagicMock(id=99))
        with patch.object(S, "queue_next_session_reminder",
                          return_value={"channel_id": 99, "message": message}), \
             patch.object(S, "list_queued_reminders", return_value=[{"channel_id": 99}]), \
             patch.object(S, "get_current_session", return_value={"id": 1}), \
             patch.object(sc.cd, "can_post_in_channel", new=AsyncMock(return_value=True)):
            await sc.handle_remind_next_session(ix, message=message)
        return bodies(ix)

    async def test_the_echoed_reminder_cannot_ping(self):
        parts = await self._queue("bring the map, @everyone <@123456789>")
        assert any("reminder queued" in p for p in parts), parts
        assert not any("@everyone" in p for p in parts), parts
        assert not any("<@123456789>" in p for p in parts), parts

    async def test_a_long_reminder_does_not_make_an_oversized_confirmation(self):
        parts = await self._queue("r" * 5000)
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]


class TestUploadKbReply:
    """§C/§D/§F: the filename came back raw, the download error text came from a
    transport, and the chunk estimate read the whole stored file back to count it."""

    async def _upload(self, attachment, url=None, kb=None):
        from unittest.mock import AsyncMock, patch
        from commands.kb_commands import handle_upload_kb

        ix = make_ix()
        with patch("kb.storage.KB_PATH", kb), \
             patch("kb.retrievers.update_kb_document", AsyncMock(return_value=True)):
            await handle_upload_kb(ix, attachment=attachment, url=url)
        return bodies(ix)

    async def test_oversized_attachment_names_the_file_safely(self, tmp_path):
        att = MagicMock()
        att.filename = "@everyone.png"
        att.size = 21 * 1024 * 1024
        att.read = AsyncMock(return_value=b"x")
        parts = await self._upload(att, kb=tmp_path)
        assert any("too large" in p for p in parts)
        assert not any("@everyone" in p for p in parts)

    async def test_the_download_failure_does_not_quote_the_transport(self, tmp_path):
        """§D: the transport's own words came back out of the reply.

        The URL the user typed is theirs — echoing it (clamped) is fine. What is
        not fine is the exception's sentence: a transport quotes the URL it
        reached, and a redirect means that is not the URL that was typed. The
        measured shape put a query string with a token into a public message.
        """
        from unittest.mock import patch
        from commands.kb_commands import handle_upload_kb

        ix = make_ix()
        typed = "https://example.com/report.txt"
        with patch(
            "utils.url_fetch.fetch_url",
            side_effect=OSError("connect to https://cdn.internal/get?token=sekret failed"),
        ):
            await handle_upload_kb(ix, attachment=None, url=typed)
        assert any("Failed to download" in p for p in bodies(ix))
        assert not any("sekret" in p for p in bodies(ix)), bodies(ix)
        assert any(typed in p for p in bodies(ix)), "the user's own URL should still be named"

    async def test_the_chunk_estimate_does_not_read_the_file_back(self, tmp_path):
        """§F: the reply used to read the stored file back — up to the 20 MB the
        upload guard above allows — only to divide its length by CHUNK_TARGET,
        inside `except Exception: pass`. The byte count was already in hand
        (`summary["size"]`, measured by the validator that wrote the file), the
        read was a second full pass over the file for a display number, and when
        it failed the chunk count silently disappeared from the reply.

        The stand-in validator returns a summary for a path that is NOT on disk:
        the estimate must come from the summary either way.
        """
        from unittest.mock import AsyncMock, patch
        from config.settings import CHUNK_TARGET
        from commands.kb_commands import handle_upload_kb

        att = MagicMock()
        att.filename = "big.txt"
        att.size = 300_000
        att.read = AsyncMock(return_value=b"a" * 300_000)

        summary = {"name": "big.txt", "size": 300_000, "sha256": "abc123def"}
        ix = make_ix()
        with patch(
            "commands.kb_commands.validate_upload_async",
            new=AsyncMock(return_value=(tmp_path / "kb" / "big.txt", summary)),
        ):
            await handle_upload_kb(ix, attachment=att, url=None)

        parts = bodies(ix)
        assert any("stored" in p for p in parts), parts
        expected = 300_000 // int(CHUNK_TARGET)
        assert any(f"approx {expected} chunks" in p for p in parts), parts


class TestImageFailureDelivery:
    """§E: /image's success path knows the interaction window can close mid-command;
    its two failure replies did not.

    A rewrite that waits on the previous paint window, plus the queue behind
    `_gen_lock`, spends the 15-minute token. The finished PNG then goes out as an
    ordinary channel message (that fallback was fixed in 2026-11). A FAILED paint
    on the same expired window answered with `followup.send`, which raises
    `NotFound` — and the handler then ran `_cleanup()`, deleting the "Painting…"
    placeholder. The command ends having deleted its only message and posted
    nothing: silence, after a failure the bot logged.
    """

    def _expired_interaction(self):
        """An interaction whose window closes AFTER the command's first message.

        That is the measured shape: the placeholder goes out at defer time, the
        rewrite and the paint window spend the token, and the answer — or the
        failure — is the send that finds it gone.
        """
        ix = make_ix(response_done=True)
        state = {"n": 0}

        async def _expired(content, **kw):
            state["n"] += 1
            if state["n"] == 1:
                return MagicMock()  # the placeholder lands
            raise discord.NotFound(MagicMock(status=401), "Invalid Webhook Token")

        ix.followup.send = _expired
        chan_sends: list[str] = []

        async def _chan(content, **kw):
            chan_sends.append(content)
            return MagicMock()

        ix.channel.send = _chan
        ix._chan_sends = chan_sends
        return ix

    async def test_a_failure_after_the_window_closed_still_reaches_the_channel(
        self, monkeypatch
    ):
        import commands.generate_image_command as cmd
        from bot_core.images import ImageGenError

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "generate_image", AsyncMock(side_effect=ImageGenError("Studio unreachable")))

        ix = self._expired_interaction()
        await cmd.handle_generate_image_command(ix, prompt="a bird")

        # The failure is said out loud — in the channel, because the interaction
        # window is the thing that died.
        assert any("Image generation failed" in c for c in ix._chan_sends), ix._chan_sends

    async def test_the_placeholder_does_not_outlive_a_failure(self, monkeypatch):
        import commands.generate_image_command as cmd
        from bot_core.images import ImageGenError

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "generate_image", AsyncMock(side_effect=ImageGenError("Studio unreachable")))

        ix = self._expired_interaction()
        # discord.py turns an exception raised by a command into a logged
        # "Ignoring exception"; the placeholder it left behind is the bug.
        await cmd.handle_generate_image_command(ix, prompt="a bird")
        assert ix._chan_sends, "the command raised out of a failure path"

    async def test_the_backend_exception_text_is_not_posted(self, monkeypatch):
        import commands.generate_image_command as cmd

        from bot_core.images import OpenAIError as _OpenAIError

        class _Backend(_OpenAIError):
            def __str__(self) -> str:
                return "400 bad request: body={'api_key': 'sekret'}"

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "generate_image", AsyncMock(side_effect=_Backend()))

        ix = make_ix(response_done=True)
        await cmd.handle_generate_image_command(ix, prompt="a bird")
        bodies_ = bodies(ix)
        assert any("Image generation failed" in b for b in bodies_)
        assert not any("sekret" in b for b in bodies_), bodies_


class TestImageFailureDeliveryLastResort:
    """§E's third branch: when neither the interaction nor a fresh channel post can
    carry the notice, the failure is written ONTO the progress message — and when
    even that fails, the placeholder stays as the only trace."""

    def _window_closed_mid_command(self):
        """Placeholder lands; every later interaction send finds the token dead;
        the REST-fallback channel send is dead too.

        This is what a long paint window plus a channel the bot cannot post to
        looks like from inside the failure path.
        """
        ix = make_ix(response_done=True)
        progress = MagicMock()
        progress.edit = AsyncMock()
        progress.delete = AsyncMock()
        state = {"n": 0}

        async def _expired(content, **kw):
            state["n"] += 1
            if state["n"] == 1:
                return progress          # the placeholder lands
            raise discord.NotFound(MagicMock(status=401), "Invalid Webhook Token")

        ix.followup.send = _expired
        ix.channel.send = AsyncMock(side_effect=RuntimeError("REST fallback down too"))
        return ix, progress

    async def test_the_progress_message_is_edited_when_nothing_else_works(self, monkeypatch):
        import commands.generate_image_command as cmd
        from bot_core.images import ImageGenError

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "generate_image",
                            AsyncMock(side_effect=ImageGenError("Studio unreachable")))

        ix, progress = self._window_closed_mid_command()
        await cmd.handle_generate_image_command(ix, prompt="a bird")

        texts = [c.args[1].get("content") if len(c.args) > 1 else c.kwargs.get("content")
                 for c in progress.edit.await_args_list]
        assert any(t and "Image generation failed" in t for t in texts), texts
        progress.delete.assert_not_awaited()  # the placeholder IS the notice now

    async def test_a_last_resort_that_also_fails_leaves_the_placeholder_as_the_trace(
        self, monkeypatch, caplog
    ):
        import commands.generate_image_command as cmd
        from bot_core.images import ImageGenError

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "generate_image",
                            AsyncMock(side_effect=ImageGenError("Studio unreachable")))

        ix, progress = self._window_closed_mid_command()
        progress.edit = AsyncMock(side_effect=RuntimeError("window closed"))

        with caplog.at_level("ERROR", logger="bot.commands.generate_image"):
            await cmd.handle_generate_image_command(ix, prompt="a bird")

        progress.delete.assert_not_awaited()
        assert any("could not deliver the failure notice" in r.getMessage()
                   for r in caplog.records), [r.getMessage() for r in caplog.records]

    async def test_a_long_prompt_is_previewed_within_the_cap(self, monkeypatch):
        """The dry-run answer is a PREVIEW (80 chars + ellipsis), not the prompt."""
        import commands.generate_image_command as cmd

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="p" * 400))

        ix = make_ix(response_done=False)
        await cmd.handle_generate_image_command(ix, prompt="x" * 500, dry_run=True)

        parts = bodies(ix)
        assert any(p.endswith("…") for p in parts), parts
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]

    async def test_a_png_the_edit_cannot_carry_is_posted_as_a_channel_message(self, monkeypatch):
        """The final answer is an EDIT of the progress message (text + image in one
        message). When the webhook token is gone the fresh follow-up is bound by the
        same token, so the painted PNG goes out as an ordinary channel message
        instead of being lost with a text-only 'command failed'."""
        import commands.generate_image_command as cmd

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "resolve_size", lambda *a, **kw: 1024)  # called positionally
        monkeypatch.setattr(cmd, "generate_image", AsyncMock(return_value=_PNG))

        ix, progress = self._window_closed_mid_command()
        progress.edit = AsyncMock(side_effect=discord.NotFound(MagicMock(status=401), "token dead"))
        chan_sends: list = []

        async def _chan(content, **kw):
            chan_sends.append(kw)
            return MagicMock()

        ix.channel.send = _chan
        await cmd.handle_generate_image_command(ix, prompt="a bird")

        assert chan_sends, "the finished PNG was not posted as a channel message"
        assert chan_sends[0].get("file") is not None, chan_sends[0]
        progress.delete.assert_awaited_once()  # the placeholder sits above the answer

    async def test_a_png_that_can_neither_be_edited_nor_posted_is_said_to_be_lost(
        self, monkeypatch, caplog
    ):
        import commands.generate_image_command as cmd

        monkeypatch.setattr(cmd, "image_gen_configured", lambda: True)
        monkeypatch.setattr(cmd, "prepare_prompt", AsyncMock(return_value="a painted scene"))
        monkeypatch.setattr(cmd, "resolve_size", lambda *a, **kw: 1024)  # called positionally
        monkeypatch.setattr(cmd, "generate_image", AsyncMock(return_value=_PNG))

        ix, progress = self._window_closed_mid_command()
        progress.edit = AsyncMock(side_effect=RuntimeError("edit failed"))
        with caplog.at_level("ERROR", logger="bot.commands.generate_image"):
            await cmd.handle_generate_image_command(ix, prompt="a bird")

        assert any("could not be posted" in r.getMessage() for r in caplog.records), [
            r.getMessage() for r in caplog.records
        ]
        progress.delete.assert_not_awaited()


class TestKbReportAndListing:
    """§A/§C: the two KB commands whose whole answer is a report."""

    async def test_a_reindex_report_longer_than_one_message_is_not_truncated(
        self, temp_kb_dir, monkeypatch, caplog
    ):
        """A rebuild report is assembled by interpolation — nothing bounds its
        length by construction. Before this package the finished report was EDITED
        as one string: everything past 2000 characters was silently cut on the one
        command that reports the whole KB.
        """
        from tests._shared import Interaction
        import commands.kb_commands as cmd

        # `default_method` is imported inside the handler from kb.retrievers, so
        # that is the attribute to aim at. A strategy name is normally short; this
        # is how a report longer than one message reaches the delivery code at all.
        monkeypatch.setattr("kb.retrievers.default_method", lambda: "s" * 3000)
        idx = MagicMock()
        idx.count.return_value = 1234
        idx.is_empty.return_value = False
        idx.search = AsyncMock(return_value=[MagicMock()])
        store = AsyncMock()
        store.load = AsyncMock(return_value=idx)
        store.shutdown = AsyncMock()
        store.get_index = MagicMock(return_value=idx)

        ix = Interaction(channel_id=55, guild_id=1)
        await ix.response.defer(ephemeral=True)
        posted: list[str] = []

        async def _chan(content, **kw):
            posted.append(str(content))
            return MagicMock()

        ix.channel = MagicMock(id=55, send=_chan)

        with patch("kb.index.KBIndexStore", return_value=store), \
             patch("config.settings.KB_PATH", temp_kb_dir), \
             patch("kb.retrievers.retrieve_kb_documents", new=AsyncMock(return_value=[MagicMock()])), \
             caplog.at_level("INFO", logger="bot.commands.kb"):
            await cmd.handle_reindex_kb(ix)

        # What Discord was given: the placeholder, the part edited onto it, and
        # the tail parts posted as ordinary messages.
        texts = (
            [m.content for m in ix.followup.messages]
            + [e for m in ix.followup.messages for e in m.edits]
            + posted
        )
        assert any("Successfully rebuilt" in t for t in texts), texts
        assert all(len(t) <= 2000 for t in texts), [len(t) for t in texts]
        # Nothing was cut: the report's own content survives the split in full.
        assert "".join(texts).count("s") >= 3000, [len(t) for t in texts]
        assert any("part 1 edited in place" in r.getMessage() for r in caplog.records), \
            "the fan-out was not logged — a silently cut report is invisible in the logs"

    async def test_an_empty_folder_says_so_rather_than_posting_a_bare_header(
        self, temp_kb_dir, tmp_path
    ):
        from tests._shared import Interaction
        import commands.kb_commands as cmd

        empty = tmp_path / "empty_kb"
        empty.mkdir()
        ix = Interaction(channel_id=55, guild_id=1)
        await ix.response.defer(ephemeral=True)
        ix.channel = MagicMock(id=55)

        with patch("config.settings.KB_PATH", empty):
            await cmd.handle_list_kb_docs(ix)

        assert any("(no files found)" in t for t in ix._sent), ix._sent
        assert all(len(t) <= 2000 for t in ix._sent), [len(t) for t in ix._sent]

    async def test_the_subfolder_view_quotes_the_requested_path_safely(self, temp_kb_dir):
        from tests._shared import Interaction
        import commands.kb_commands as cmd

        ix = Interaction(channel_id=55, guild_id=1)
        await ix.response.defer(ephemeral=True)
        ix.channel = MagicMock(id=55)

        with patch("config.settings.KB_PATH", temp_kb_dir):
            await cmd.handle_list_kb_docs(ix, subfolder_path="subfolder")

        assert any("subfolder" in t for t in ix._sent), ix._sent
        assert all(len(t) <= 2000 for t in ix._sent), [len(t) for t in ix._sent]

    async def test_a_subfolder_path_cannot_become_a_live_ping(self, temp_kb_dir):
        """`subfolder_path` is a slash option and it is echoed in the header."""
        from tests._shared import Interaction
        import commands.kb_commands as cmd

        ix = Interaction(channel_id=55, guild_id=1)
        await ix.response.defer(ephemeral=True)
        ix.channel = MagicMock(id=55)

        with patch("config.settings.KB_PATH", temp_kb_dir):
            await cmd.handle_list_kb_docs(ix, subfolder_path="docs` @everyone <@123456789>")

        assert not any("@everyone" in t for t in ix._sent), ix._sent
        assert not any("<@123456789>" in t for t in ix._sent), ix._sent


class TestSessionEchoSites:
    """§B in the two session replies that quote an attachment name or a session name.

    `_add_document_from_attachment` echoed `file.filename` four times — a Discord
    filename is the uploader's text, up to 255 characters, and this is a public
    reply. `/start_session` echoed the refusal that names the session in the way,
    and a session name comes from `name:`.
    """

    async def _upload(self, filename: str, *, content: str = "hello", read_error=None):
        from bot_core import sessions as S
        import commands.session_commands as sc

        att = MagicMock()
        att.filename = filename
        att.size = len(content.encode("utf-8"))
        att.read = (AsyncMock(side_effect=read_error) if read_error
                    else AsyncMock(return_value=content.encode("utf-8")))
        ix = make_ix(response_done=False)
        with patch.object(S, "get_current_session",
                          return_value={"id": 1, "name": "s", "file": "f.md", "dir": "/tmp"}):
            await sc.handle_session_notes(ix, note=None, file=att)
        return bodies(ix)

    async def test_an_attachment_name_cannot_ping(self):
        parts = await self._upload("@everyone<@123456789>.txt", read_error=RuntimeError("disk read failed"))
        assert any("Could not read" in p for p in parts), parts
        assert not any("@everyone" in p for p in parts), parts
        assert not any("<@123456789>" in p for p in parts), parts

    async def test_a_max_length_name_does_not_make_an_oversized_reply(self):
        parts = await self._upload("a" * 251 + ".txt", read_error=RuntimeError("disk read failed"))
        assert all(len(p) <= 2000 for p in parts), [len(p) for p in parts]

    async def test_an_empty_upload_names_the_file_without_echoing_it_raw(self):
        parts = await self._upload("@everyone.md", content="")
        assert any("empty" in p for p in parts), parts
        assert not any("@everyone" in p for p in parts), parts

    async def test_a_start_refusal_that_names_a_session_cannot_ping(self):
        from bot_core import sessions as S
        import commands.session_commands as sc

        ix = make_ix(response_done=False)
        boom = ValueError("A session named “@everyone <@123456789>” is still active — end it first.")
        with patch.object(S, "start_session", side_effect=boom):
            await sc.handle_start_session(ix, name="new")
        parts = bodies(ix)
        assert any("still active" in p for p in parts), parts
        assert not any("<@123456789>" in p for p in parts), parts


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
