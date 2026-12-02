"""Tests for the session slash-command handlers (commands.session_commands)."""
from __future__ import annotations

import pathlib
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot_core import sessions as S
from tests.ai_mocks import FakeStream, chunk


@pytest.fixture(autouse=True)
def clean_state():
    S._state["session"] = None
    S._state["last_ended"] = None
    S._state["last_start_at"] = None
    S._state["next_session_reminders"] = []
    yield
    S._state["session"] = None
    S._state["last_ended"] = None
    S._state["last_start_at"] = None
    S._state["next_session_reminders"] = []


def _mock_ai(content="We did great work today.", fail=False):
    """Patch the AI client used by session_commands."""
    inst = MagicMock()
    if fail:
        inst.chat.completions.create = AsyncMock(side_effect=RuntimeError("backend down"))
    else:
        # complete_text consumes its completion as a stream (idle watchdog),
        # so the fake must be stream-shaped — a bare MagicMock would hang.
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk(content, "stop")]))
    return patch("commands.session_commands._make_client", return_value=inst), \
           patch("commands.session_commands._validate_model", new=AsyncMock(return_value="test-model"))


class TestStartSessionCommand:

    @pytest.mark.asyncio
    async def test_start_success(self, ix):
        from commands.session_commands import handle_start_session
        await handle_start_session(ix, name="Kickoff")
        assert any("Session started" in m and "Kickoff" in m for m in ix._sent)
        assert S.get_current_session() is not None

    @pytest.mark.asyncio
    async def test_start_while_active_refused(self, ix):
        from commands.session_commands import handle_start_session
        S.start_session(name="A")
        await handle_start_session(ix, name="B")
        assert any("end it first" in m for m in ix._sent)
        assert S.get_current_session()["name"] == "A"

    @pytest.mark.asyncio
    async def test_start_refused_while_active(self, ix):
        from commands.session_commands import handle_start_session
        S.start_session(name="A")
        S._state["last_start_at"] = time.time() - 2 * 3600
        S.get_current_session()["started_at"] = time.time() - 2 * 3600
        await handle_start_session(ix, name="B")
        assert any("end it first" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_start_delivers_previous_overview_and_reminders(self, ix):
        from commands.session_commands import handle_start_session
        # Previous session with an overview + a queued reminder.
        S.start_session(name="Prev")
        S.end_session(overview="Did the old stuff.")
        S._state["last_start_at"] = time.time() - 2 * 3600  # past cooldown
        S.queue_next_session_reminder(777, "bring coffee")

        chan = MagicMock()
        chan.send = AsyncMock()
        bot = MagicMock()
        bot.get_channel.side_effect = lambda cid: chan if cid == 777 else None

        with patch("commands.session_commands._get_bot", return_value=bot):
            await handle_start_session(ix, name="Next")

        assert any("Previous session recap" in m and "Did the old stuff." in m for m in ix._sent)
        assert S._state["last_ended"]["overview_delivered"] is True
        assert any("Delivered 1 queued next-session reminder" in m for m in ix._sent)
        chan.send.assert_awaited_once()
        assert "bring coffee" in chan.send.await_args.args[0]
        assert S.list_queued_reminders() == []

    @pytest.mark.asyncio
    async def test_start_stale_session_note(self, ix):
        from commands.session_commands import handle_start_session
        S.start_session(name="Ancient")
        old = S.get_current_session()
        old["started_at"] = time.time() - 13 * 3600
        S._state["last_start_at"] = time.time() - 13 * 3600
        await handle_start_session(ix, name="Fresh")
        assert any("auto-ended" in m for m in ix._sent)


class TestStartSessionRecap:
    """The previous session's recap (what happened + next steps) is generated at
    ITS /end_session and simply delivered at the next /start_session — no AI
    call happens at start time."""

    @pytest.mark.asyncio
    async def test_start_delivers_stored_recap_without_ai_call(self, ix):
        from commands.session_commands import handle_start_session
        S.start_session(name="Prev")
        S.add_note("found the dungeon key", author="Alice")
        S.end_session(overview="**What happened:** got the key.\n**Next steps:** open the door.")
        S._state["last_start_at"] = time.time() - 2 * 3600
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("should not be called", "stop")]))
        with patch("commands.session_commands._make_client", return_value=inst), \
             patch("commands.session_commands._validate_model",
                   new=AsyncMock(return_value="test-model")):
            await handle_start_session(ix, name="Next")
        assert any("Previous session recap" in m and "Prev" in m
                   and "got the key" in m for m in ix._sent)
        inst.chat.completions.create.assert_not_awaited()
        assert S._state["last_ended"]["overview_delivered"] is True

    @pytest.mark.asyncio
    async def test_start_plain_digest_for_stale_auto_end(self, ix):
        """Stale auto-end has no stored recap → plain digest of the last notes (no AI)."""
        from commands.session_commands import handle_start_session
        S.start_session(name="Ancient")
        S.add_note("defeated the dragon", author="Bob")
        old = S.get_current_session()
        old["started_at"] = time.time() - 13 * 3600
        S._state["last_start_at"] = time.time() - 13 * 3600
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("should not be called", "stop")]))
        with patch("commands.session_commands._make_client", return_value=inst), \
             patch("commands.session_commands._validate_model",
                   new=AsyncMock(return_value="test-model")):
            await handle_start_session(ix, name="Fresh")
        assert any("auto-ended" in m for m in ix._sent)
        assert any("Previous session recap" in m and "defeated the dragon" in m
                   for m in ix._sent)
        inst.chat.completions.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_start_no_recap_without_sources(self, ix):
        """Stale auto-end with no notes and no documents → no recap message at all."""
        from commands.session_commands import handle_start_session
        S.start_session(name="Empty")
        old = S.get_current_session()
        old["started_at"] = time.time() - 13 * 3600
        S._state["last_start_at"] = time.time() - 13 * 3600
        await handle_start_session(ix, name="Fresh")
        assert not any("Previous session recap" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_start_failed_send_keeps_recap_undelivered(self, ix):
        """A failed recap post must NOT mark it delivered — a later
        /start_session retries delivery instead of losing the recap."""
        from commands.session_commands import handle_start_session
        S.start_session(name="Prev")
        S.end_session(overview="**What happened:** got the key.")
        S._state["last_start_at"] = time.time() - 2 * 3600
        ix.followup.send = AsyncMock(side_effect=RuntimeError("discord down"))
        with pytest.raises(RuntimeError):
            await handle_start_session(ix, name="Next")
        assert S._state["last_ended"]["overview_delivered"] is False
        assert S._pending_manual_overview() is not None


class TestEndSessionCommand:

    @pytest.mark.asyncio
    async def test_end_without_active(self, ix):
        from commands.session_commands import handle_end_session
        await handle_end_session(ix)
        assert any("no active session" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_end_with_ai_overview(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="Workday")
        S.add_note("shipped the feature", author="Alice")
        p1, p2 = _mock_ai(content="Shipped X; follow up on Y.")
        with p1, p2:
            await handle_end_session(ix)
        assert any("Session ended" in m and "Workday" in m for m in ix._sent)
        assert any("Shipped X; follow up on Y." in m for m in ix._sent)
        ended = S.get_last_session()
        assert ended["overview"] == "Shipped X; follow up on Y."
        import pathlib
        content = pathlib.Path(ended["file"]).read_text(encoding="utf-8")
        assert "## Overview" in content and "Shipped X" in content

    @pytest.mark.asyncio
    async def test_end_ai_failure_falls_back(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="BrokenAI")
        S.add_note("note that survives", author="Bob")
        p1, p2 = _mock_ai(fail=True)
        with p1, p2:
            await handle_end_session(ix)
        ended = S.get_last_session()
        assert "AI recap unavailable" in ended["overview"]
        assert "note that survives" in ended["overview"]

    @pytest.mark.asyncio
    async def test_end_uses_custom_recap_prompt(self, ix, monkeypatch):
        """SESSION_RECAP_PROMPT from settings is used as the system prompt."""
        import commands.session_commands as sc
        from commands.session_commands import handle_end_session
        S.start_session(name="Custom")
        S.add_note("a note", author="Bob")  # something recorded → recap AI call happens
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("ok", "stop")]))
        monkeypatch.setattr(sc, "_make_client", lambda: inst)
        monkeypatch.setattr(sc, "_validate_model", AsyncMock(return_value="test-model"))
        monkeypatch.setattr(sc, "SESSION_RECAP_PROMPT", "MY CUSTOM PROMPT")

        await handle_end_session(ix)

        sys_msg = inst.chat.completions.create.await_args.kwargs["messages"][0]
        assert sys_msg["role"] == "system"
        assert sys_msg["content"] == "MY CUSTOM PROMPT"

    @pytest.mark.asyncio
    async def test_end_falls_back_to_default_prompt(self, ix, monkeypatch):
        """Empty SESSION_RECAP_PROMPT → built-in default prompt is used."""
        import commands.session_commands as sc
        from commands.session_commands import handle_end_session
        S.start_session(name="Default")
        S.add_note("a note", author="Bob")  # something recorded → recap AI call happens
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("ok", "stop")]))
        monkeypatch.setattr(sc, "_make_client", lambda: inst)
        monkeypatch.setattr(sc, "_validate_model", AsyncMock(return_value="test-model"))
        monkeypatch.setattr(sc, "SESSION_RECAP_PROMPT", "")

        await handle_end_session(ix)

        sys_msg = inst.chat.completions.create.await_args.kwargs["messages"][0]
        # The built-in default is the strict single-session recap prompt,
        # written in English.
        assert "brief recap of exactly ONE session" in sys_msg["content"]
        assert "STRICT RULES" in sys_msg["content"]

    @pytest.mark.asyncio
    async def test_end_renames(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="Old")
        p1, p2 = _mock_ai(content="ok")
        with p1, p2:
            await handle_end_session(ix, name="Renamed")
        assert S.get_last_session()["name"] == "Renamed"

    @pytest.mark.asyncio
    async def test_end_claims_interaction_before_the_ai_calls(self, ix):
        """The status follow-up must go out BEFORE the recap/merge calls start.

        A deferred interaction's webhook token lives 15 minutes from the
        INTERACTION, not from the last send; the AI calls used to sit between
        the defer and the only reply (recap 4 m 53 s + merge 15 m 26 s live on
        2026-11-24), so that reply hit 401 50027 Invalid Webhook Token 21 min
        after the defer and the user saw nothing.
        """
        from commands.session_commands import handle_end_session
        S.start_session(name="SlowMerge")
        S.add_note("the long session", author="Alice")
        sent_at_ai_time: list[list[str]] = []

        async def fake_recap(*_a, **_kw):
            sent_at_ai_time.append(list(ix._sent))   # what the user can see already
            return "What happened: the long session."

        async def fake_merge(*_a, **_kw):
            sent_at_ai_time.append(list(ix._sent))
            return None

        with patch("commands.session_commands._generate_recap", side_effect=fake_recap), \
             patch("commands.session_commands._generate_merged_log", side_effect=fake_merge):
            await handle_end_session(ix)

        assert len(sent_at_ai_time) == 2
        for already_sent in sent_at_ai_time:
            assert any("ending the session" in m for m in already_sent), \
                "the interaction must be answered while its token is still fresh"
        # …and the recap itself arrives afterwards.
        assert any("Session ended" in m and "What happened" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_end_recap_posted_as_channel_message_when_followup_token_is_dead(self, ix):
        """A dead interaction webhook (401 / 50027) must not lose the recap."""
        from types import SimpleNamespace
        import discord
        from commands.session_commands import handle_end_session
        S.start_session(name="ExpiredToken")
        S.add_note("note", author="Bob")
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))
        p1, p2 = _mock_ai(content="Shipped the thing.")
        with p1, p2:
            await handle_end_session(ix)   # must not raise
        ix.channel.send.assert_awaited_once()
        posted = ix.channel.send.await_args.args[0]
        assert "Session ended" in posted and "Shipped the thing." in posted
        assert S.get_last_session()["overview"] == "Shipped the thing."
        # Undelivered recaps stay recoverable: the next /start_session posts it.
        assert S._state["last_ended"]["overview_delivered"] is False

    @pytest.mark.asyncio
    async def test_end_highlights_spawn_even_when_the_reply_cannot_be_posted(self, ix):
        """A refused reply used to cancel the #69 highlight task (SESSION_12).

        Both delivery paths fail here — the follow-up exactly as Discord refused
        it on 2026-11-24 (401 / 50027) and the channel post — because the old
        handler spawned the painting AFTER its only send, so the exception took
        the art with it.
        """
        from types import SimpleNamespace
        import discord
        from commands.session_commands import handle_end_session
        S.start_session(name="ArtMustSurvive")
        S.add_note("a scene worth painting", author="Alice")
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))
        ix.channel.send = AsyncMock(side_effect=RuntimeError("channel down"))
        spawn = MagicMock()
        images = MagicMock()
        images.will_generate.return_value = True
        images.generate_session_highlights = MagicMock(return_value=object())
        p1, p2 = _mock_ai(content="ok")
        with p1, p2, \
             patch("commands.session_commands.spawn_tracked_task", spawn), \
             patch("bot_core.session_images.will_generate", images.will_generate), \
             patch("bot_core.session_images.generate_session_highlights", images.generate_session_highlights), \
             patch("commands.session_commands._get_bot", return_value=None):
            await handle_end_session(ix)
        assert spawn.call_count == 1
        assert S.get_last_session() is not None

    @pytest.mark.asyncio
    async def test_end_survives_the_interaction_token_window(self, ix):
        """Whole-handler simulation of the 2026-11-24 incident with a clock.

        The fake follow-up enforces discord.py's own rule
        (``Interaction.expires_at = created_at + 15 minutes``) and the fake AI
        calls advance the clock by the measured durations (recap 4 m 53 s, log
        merge 15 m 26 s), so the recap is produced 20+ minutes stale — exactly
        the state that used to end in 401 / 50027 with the user seeing nothing.
        """
        from types import SimpleNamespace
        import discord
        from commands.session_commands import handle_end_session
        S.start_session(name="Marathon")
        S.add_note("a long night", author="Alice")

        elapsed = {"s": 0.0}          # simulated seconds since the interaction
        followups: list[tuple[float, str]] = []

        async def followup(content, **_kw):
            followups.append((elapsed["s"], str(content)))
            if elapsed["s"] > 900:     # 15 minutes: the token is dead
                raise discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                            {"code": 50027, "message": "Invalid Webhook Token"})
            ix._sent.append(str(content))

        ix.followup.send = followup

        async def fake_recap(*_a, **_kw):
            elapsed["s"] += 293        # recap call, measured
            return "**Was passiert:** die lange Nacht."

        async def fake_merge(*_a, **_kw):
            elapsed["s"] += 926        # log merge, measured
            return None

        with patch("commands.session_commands._generate_recap", side_effect=fake_recap), \
             patch("commands.session_commands._generate_merged_log", side_effect=fake_merge):
            await handle_end_session(ix)

        assert followups, "the interaction must be answered at all"
        assert followups[0][0] == 0.0, "…and it must be answered while the token is fresh"
        assert all(elapsed_s <= 900 for elapsed_s, _ in followups), \
            "no follow-up may be attempted after the interaction expired"
        ix.channel.send.assert_awaited_once()
        posted = ix.channel.send.await_args.args[0]
        assert "Session ended" in posted and "die lange Nacht" in posted

    @pytest.mark.asyncio
    async def test_end_never_echoes_the_raw_name_option(self, ix):
        """The status line shows the STORED (sanitized) name, never the raw
        slash-command option.

        The bot HAS declared a global mention policy since P10 §A
        (`channel_delivery.DEFAULT_ALLOWED_MENTIONS` on `commands.Bot`), so an
        echoed ``@everyone`` / ``<@id>`` would not ping — but this test is about
        the stronger guarantee, that user input never reaches the channel at all.
        It passes with the policy removed, and it should: the handler sanitizes.
        """
        from commands.session_commands import handle_end_session
        S.start_session(name="RealName")
        S.add_note("note", author="Bob")
        p1, p2 = _mock_ai(content="recap")
        with p1, p2:
            await handle_end_session(ix, name="@everyone <@123> rename")
        status = ix._sent[0]
        assert "@everyone" not in status and "<@" not in status
        assert "RealName" in status
        posted = ix.channel.send.await_args.args[0]
        assert "@everyone" not in posted and "<@" not in posted
        # …and the rename itself went through the store's sanitizer.
        assert "@" not in S.get_last_session()["name"]

    @pytest.mark.asyncio
    async def test_end_in_a_non_messageable_channel_is_reported_not_crashed(self, ix):
        """A forum / media parent has no send() in discord.py (only its posts,
        which are Threads). No crash, no pointless REST retry, and the recap
        stays deliverable at the next /start_session.

        The follow-up is dead as well, which is the combination that used to
        raise out of the handler and lose the recap entirely.
        """
        from types import SimpleNamespace
        import discord
        from commands.session_commands import handle_end_session
        S.start_session(name="ForumPost")
        S.add_note("note", author="Bob")
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))

        forum = discord.ForumChannel.__new__(discord.ForumChannel)   # has no send()
        forum.id = 55
        ix.channel = forum
        ix.channel_id = 55
        sent = AsyncMock()
        p1, p2 = _mock_ai(content="recap text")
        with p1, p2, patch("bot_core.channel_delivery.send_to_channel", sent):
            await handle_end_session(ix)   # must not raise
        sent.assert_not_awaited()
        ended = S.get_last_session()
        assert ended["overview"] == "recap text"
        assert ended["overview_delivered"] is False   # still pending for the next start
        assert S._pending_manual_overview() is not None

    @pytest.mark.asyncio
    async def test_end_channel_stub_still_takes_the_rest_path(self, ix):
        """A bare discord.Object in the channel cache has no send() either, but
        it is NOT a guild channel — the REST lookup can still resolve it, so the
        non-messageable shortcut must not swallow it."""
        import discord
        from commands.session_commands import handle_end_session
        S.start_session(name="StubChannel")
        S.add_note("note", author="Bob")
        ix.channel = discord.Object(id=55)
        ix.channel_id = 55
        sent = AsyncMock()
        p1, p2 = _mock_ai(content="recap text")
        with p1, p2, patch("bot_core.channel_delivery.send_to_channel", sent):
            await handle_end_session(ix)
        sent.assert_awaited_once()
        assert sent.await_args.args[1] == 55
        assert "recap text" in sent.await_args.args[2]

    def test_end_reply_text_clips_an_absurd_stored_name(self):
        """The budget leaves room for a MAX_NAME_LEN name; a store edited by hand
        must still never hand Discord a body over its cap (a 400 is invisible to
        the user, which is the failure class this whole path exists to end)."""
        from commands.session_commands import _end_reply_text, _DISCORD_MESSAGE_LIMIT
        ended = {"name": "n" * 3000, "file": "/kb/SESSION_01/notes.md"}
        text = _end_reply_text(ended, "r" * 5000, "merged log", True)
        assert len(text) <= _DISCORD_MESSAGE_LIMIT
        assert text.endswith("…")

    @pytest.mark.asyncio
    async def test_end_reply_is_built_to_fit_one_discord_message(self, ix):
        """A long recap must be cut to what is LEFT after the wrapper lines,
        not truncated at a fixed 1800 and then have lines appended on top."""
        from commands.session_commands import handle_end_session, _DISCORD_MESSAGE_LIMIT
        S.start_session(name="LongRecap")
        S.add_note("note", author="Bob")
        long_recap = ("Long recap sentence that keeps going. " * 90).strip()
        async def fake_recap(*_a, **_kw):
            return long_recap
        async def fake_merge(*_a, **_kw):
            return "x" * 500
        with patch("commands.session_commands._generate_recap", side_effect=fake_recap), \
             patch("commands.session_commands._generate_merged_log", side_effect=fake_merge):
            await handle_end_session(ix)
        posted = ix.channel.send.await_args.args[0]
        assert len(posted) <= _DISCORD_MESSAGE_LIMIT
        assert "(truncated — full overview in the session file)" in posted
        # The stored recap is untouched — only the POST is cut.
        assert S.get_last_session()["overview"] == long_recap


class TestRemindNextSessionCommand:

    @pytest.mark.asyncio
    async def test_reminder_with_no_active_session_starts_one(self, ix):
        from commands.session_commands import handle_remind_next_session
        await handle_remind_next_session(ix, "check the build")
        assert len(S.list_queued_reminders()) == 1
        assert S.get_current_session() is not None
        assert any("a new one has been started" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_reminder_with_active_session_waits(self, ix):
        from commands.session_commands import handle_remind_next_session
        S.start_session(name="Active")
        await handle_remind_next_session(ix, "later thing")
        assert len(S.list_queued_reminders()) == 1
        assert any("waits for the NEXT session" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_reminder_after_ended_session_starts_new_one(self, ix):
        """No cooldown: after a session ends, /remind_next_session starts a fresh one."""
        from commands.session_commands import handle_remind_next_session
        S.start_session(name="A")
        S.end_session(overview=None)
        await handle_remind_next_session(ix, "queued anyway")
        assert len(S.list_queued_reminders()) == 1
        assert S.get_current_session() is not None
        assert any("a new one has been started" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_refused_when_bot_cannot_post_here(self, ix):
        """Regression: a next-session reminder destined for a channel the bot
        cannot post to must be refused up front (it could never be delivered).
        """
        from commands.session_commands import handle_remind_next_session

        channel = MagicMock()
        perm = MagicMock()
        perm.view_channel = False
        perm.send_messages = True
        channel.permissions_for.return_value = perm
        ix.channel = channel
        ix.guild_id = 1
        ix.guild.me = MagicMock()

        await handle_remind_next_session(ix, "never delivered")
        assert any("can't send messages" in m for m in ix._sent)
        assert S.list_queued_reminders() == []


class TestSessionNotesCommand:

    @pytest.mark.asyncio
    async def test_add_without_active_refused(self, ix):
        from commands.session_commands import handle_session_notes
        await handle_session_notes(ix, note="hello")
        assert any("no active session" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_requires_note_or_file(self, ix):
        """No action parameter any more: nothing supplied -> usage hint pointing at /session_info."""
        from commands.session_commands import handle_session_notes
        S.start_session(name="N")
        await handle_session_notes(ix)
        assert any("Provide a `note`" in m for m in ix._sent)
        assert any("/session_info" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_add(self, ix):
        from commands.session_commands import handle_session_notes
        ix.user = MagicMock()
        ix.user.display_name = "Alice"
        S.start_session(name="Notes")
        await handle_session_notes(ix, note="remember the deploy")
        assert any("Note added" in m for m in ix._sent)


class TestSessionInfo:
    """``/session_info`` — info about the current session (or the last ended one)."""

    @pytest.mark.asyncio
    async def test_current_session_shows_notes(self, ix):
        from commands.session_commands import handle_session_info
        S.start_session(name="Notes")
        S.add_note("remember the deploy", author="Alice")
        await handle_session_info(ix)
        info_msgs = [m for m in ix._sent if "Session info" in m]
        assert info_msgs and "**current**" in info_msgs[0]
        assert any("remember the deploy" in m for m in info_msgs)

    @pytest.mark.asyncio
    async def test_after_end_shows_last(self, ix):
        from commands.session_commands import handle_session_info
        S.start_session(name="Done")
        S.add_note("final note")
        S.end_session(overview="wrapped up")
        await handle_session_info(ix)
        info_msgs = [m for m in ix._sent if "Session info" in m]
        assert any("last (ended)" in m and "final note" in m for m in info_msgs)
        assert any("wrapped up" in m for m in info_msgs)  # stored recap shown

    @pytest.mark.asyncio
    async def test_no_sessions(self, ix):
        from commands.session_commands import handle_session_info
        await handle_session_info(ix)
        assert any("No sessions yet" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_lists_documents_with_size(self, ix):
        from commands.session_commands import handle_session_info
        S.start_session(name="Docs")
        session, n = S.add_document("hello world", title="doc.txt")
        assert n == 1
        att_dir = pathlib.Path(session["dir"]) / ".attachments"
        files = [f for f in att_dir.iterdir()
                 if f.is_file() and f.name != "notes.md"]  # uploads only
        assert files
        await handle_session_info(ix)
        info_msgs = [m for m in ix._sent if "Session info" in m]
        assert any("Attachments" in m and files[0].name in m for m in info_msgs)
        # the listing carries a human-readable size, not just a bare pointer
        import re
        assert any(re.search(rf"{re.escape(files[0].name)}\` — \d+(\.\d+)? (B|KB|MB)", m) for m in info_msgs)


def _doc_attachment(name: str, content: str, size: int | None = None) -> MagicMock:
    """A fake discord.Attachment exposing only the fields the handler reads."""
    att = MagicMock()
    att.filename = name
    att.size = size if size is not None else len(content.encode("utf-8"))
    att.read = AsyncMock(return_value=content.encode("utf-8"))
    return att


class TestSessionNotesDocumentUpload:
    """``/session_notes`` with a ``.txt`` / ``.md`` file attached."""

    @pytest.mark.asyncio
    async def test_add_txt_success_and_view(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("notes.txt", "ship the API key fix"))
        assert any("Document" in m and "notes.txt" in m for m in ix._sent)
        # the document is stored as its OWN file in the session's attachments/ folder
        session = S.get_current_session()
        att_dir = pathlib.Path(session["dir"]) / ".attachments"
        assert any("ship the API key fix" in f.read_text(encoding="utf-8")
                   for f in att_dir.iterdir() if f.is_file())
        # …and shows up in /session_info with its stored name. A second command
        # is a second interaction (tests/doubles.py): re-arm before it.
        from commands.session_commands import handle_session_info
        ix._fresh_response()
        await handle_session_info(ix)
        stored = [f.name for f in att_dir.iterdir() if f.is_file() and f.name != "notes.md"]
        info = [m for m in ix._sent if "Session info" in m]
        assert any("Attachments" in m and name in m for m in info for name in stored)

    @pytest.mark.asyncio
    async def test_add_md_success(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("plan.md", "# Plan\n- step one\n- step two"))
        assert any("plan.md" in m and "added to session" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_disallowed_extension_refused(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("photo.png", "binary-ish"))
        assert any("Only text documents" in m for m in ix._sent)
        assert S.get_notes(S.get_current_session()) == []

    @pytest.mark.asyncio
    async def test_oversized_refused(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("huge.txt", "x" * 2_000_000, size=3_000_000))
        assert any("too large" in m for m in ix._sent)
        assert S.get_notes(S.get_current_session()) == []

    @pytest.mark.asyncio
    async def test_empty_file_refused(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("empty.txt", ""))
        assert any("nothing to add" in m for m in ix._sent)
        assert S.get_notes(S.get_current_session()) == []

    @pytest.mark.asyncio
    async def test_invalid_utf8_refused(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        att = MagicMock()
        att.filename = "binary.txt"
        att.size = 4
        att.read = AsyncMock(return_value=b"\xff\xfe\x00\x01")
        await handle_session_notes(ix, note=None, file=att)
        assert any("not valid UTF-8" in m for m in ix._sent)
        assert S.get_notes(S.get_current_session()) == []

    @pytest.mark.asyncio
    async def test_no_active_session_refused(self, ix):
        from commands.session_commands import handle_session_notes
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("a.txt", "hello"))
        assert any("no active session" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_file_wins_over_inline_note(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note="inline note",
                                   file=_doc_attachment("doc.txt", "from the file"))
        session = S.get_current_session()
        att_dir = pathlib.Path(session["dir"]) / ".attachments"
        # the file's content is stored (in attachments/), the inline note is not
        assert any("from the file" in f.read_text(encoding="utf-8") for f in att_dir.iterdir())
        assert S.get_notes(session) == []

    @pytest.mark.asyncio
    async def test_long_document_stored_as_single_file(self, ix):
        from commands.session_commands import handle_session_notes
        S.start_session(name="Docs")
        await handle_session_notes(ix, note=None,
                                   file=_doc_attachment("long.md", ("word " * 2000).strip()))
        session = S.get_current_session()
        att_dir = pathlib.Path(session["dir"]) / ".attachments"
        files = [f for f in att_dir.iterdir()
                 if f.is_file() and f.name != "notes.md"]
        # one file, not pre-chunked bullets; the whole doc is preserved verbatim
        assert len(files) == 1
        assert ("word " * 2000).strip() in files[0].read_text(encoding="utf-8")


class TestOverviewSourceAssembly:
    """The session's own documents (attachments/transcripts) must feed the AI
    overview — the previous bug was that only notes + a tiny recent-chat slice
    were passed, so the model had no real session content to work from."""

    def test_session_documents_text_includes_attachments_and_transcripts(self):
        from commands.session_commands import _session_documents_text
        S.start_session(name="Src")
        S.add_document("Wir reisen über die Brücke nach Alderheart und treffen die Hexe.",
                       title="session3.md")
        # legacy voice transcript (pre-STT-removal): a raw file in the hidden folder
        session = S.get_current_session()
        tdir = pathlib.Path(session["dir"]) / ".transcripts"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "transcript_01.md").write_text(
            "# Voice transcript\n\nColum erzählt von der Taverne und dem Elch am Weg.\n",
            encoding="utf-8")
        text, refs = _session_documents_text(session)
        assert "Source: .attachments/session3.md" in text
        assert "Source: .transcripts/" in text
        # the verbatim document bodies are present, not just pointers
        assert "über die Brücke" in text
        assert "Colum erzählt" in text
        # refs are <subdir>/<filename> labels
        assert any(r.startswith(".attachments/session3.md") for r in refs)
        assert any(r.startswith(".transcripts/") for r in refs)

    def test_session_documents_text_respects_budget(self, monkeypatch):
        # The helper (and its budget) now lives in bot_core.sessions — shared
        # with the automatic highlight images (#69).
        from commands.session_commands import _session_documents_text
        monkeypatch.setattr(S, "SESSION_DOCS_BUDGET", 20_000)
        S.start_session(name="Big")
        S.add_document("A" * 50_000, title="a.md")
        S.add_document("B" * 50_000, title="b.md")
        session = S.get_current_session()
        text, refs = _session_documents_text(session)
        # first document is trimmed to the budget, second dropped…
        assert "a.md" in text and "[document truncated]" in text
        # …but still listed so the model knows it exists
        assert "additional documents not included due to size" in text
        assert len(refs) == 2


class TestMergedSessionLog:
    """#11 follow-up: at end, the AI merges all player logs into ONE canonical
    session log that replaces the mechanical full-text copy in notes.md."""

    @pytest.mark.asyncio
    async def test_no_documents_returns_none(self):
        from commands.session_commands import _generate_merged_log
        S.start_session(name="Empty")
        assert await _generate_merged_log(S.get_current_session(), None, 1) is None

    @pytest.mark.asyncio
    async def test_ai_failure_returns_none(self):
        """Backend down → None → the mechanical fallback section is kept."""
        from commands.session_commands import _generate_merged_log
        S.start_session(name="Down")
        S.add_document("some log body", title="a.md")
        p1, p2 = _mock_ai(fail=True)
        with p1, p2:
            assert await _generate_merged_log(S.get_current_session(), None, 1) is None

    @pytest.mark.asyncio
    async def test_success_returns_merged_text(self):
        from commands.session_commands import _generate_merged_log
        S.start_session(name="Merge")
        S.add_document("Player A: we looted the cave.", title="a.md")
        p1, p2 = _mock_ai(content="## The Cave\nCombined log text.")
        with p1, p2:
            out = await _generate_merged_log(S.get_current_session(), None, 1)
        assert out == "## The Cave\nCombined log text."

    @pytest.mark.asyncio
    async def test_custom_merge_prompt_respected(self, monkeypatch):
        import commands.session_commands as sc
        from commands.session_commands import _generate_merged_log
        S.start_session(name="CustomMerge")
        S.add_document("body", title="a.md")
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("merged", "stop")]))
        monkeypatch.setattr(sc, "_make_client", lambda: inst)
        monkeypatch.setattr(sc, "_validate_model", AsyncMock(return_value="test-model"))
        monkeypatch.setattr(sc, "SESSION_MERGE_PROMPT", "MY MERGE PROMPT")

        await _generate_merged_log(S.get_current_session(), None, 1)

        sys_msg = inst.chat.completions.create.await_args.kwargs["messages"][0]
        assert sys_msg["content"] == "MY MERGE PROMPT"

    @pytest.mark.asyncio
    async def test_end_session_writes_merged_log_into_notes(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="EndMerge")
        S.add_document("Player A: we looted the cave.", title="a.md")
        # overview call first, merge call second — distinguish by content
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(side_effect=[
            FakeStream([chunk("Short overview.", "stop")]),
            FakeStream([chunk("## The Cave\nCombined: we looted the cave.",
                              "stop")]),
        ])
        import commands.session_commands as sc
        with patch.object(sc, "_make_client", return_value=inst), \
             patch.object(sc, "_validate_model", new=AsyncMock(return_value="test-model")):
            await handle_end_session(ix)

        ended = S.get_last_session()
        assert ended["merged_log"].startswith("## The Cave")
        content = pathlib.Path(ended["file"]).read_text(encoding="utf-8")
        assert "## Session Log (combined from all uploads — AI-merged)" in content
        assert "Combined: we looted the cave." in content
        assert "## Documents" not in content  # mechanical copy replaced
        assert any("📜" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_end_session_merge_failure_keeps_mechanical(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="EndMergeFail")
        S.add_document("Player A: we looted the cave.", title="a.md")
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(side_effect=[
            FakeStream([chunk("Short overview.", "stop")]),
            RuntimeError("merge backend down"),
        ])
        import commands.session_commands as sc
        with patch.object(sc, "_make_client", return_value=inst), \
             patch.object(sc, "_validate_model", new=AsyncMock(return_value="test-model")):
            await handle_end_session(ix)

        ended = S.get_last_session()
        assert ended["merged_log"] is None
        content = pathlib.Path(ended["file"]).read_text(encoding="utf-8")
        # fallback: the raw document text is still indexed via ## Documents
        assert "## Documents" in content
        assert "Player A: we looted the cave." in content


class TestOverviewPromptIncludesSources:
    """Regression: the AI prompt must contain the session's own documents, and the
    system prompt (not hard-coded bot logic) must make the model determine the
    language of the sources itself and write the overview in that language."""

    def test_system_prompt_instructs_model_to_detect_language(self):
        from commands.session_commands import _recap_prompt
        prompt = _recap_prompt()
        # the default prompt is written in English and is language-neutral …
        assert "brief recap of exactly ONE session" in prompt
        # … and makes the model itself determine the sources' language
        assert "Determine the language of the provided sources yourself" in prompt
        assert "LANGUAGE" in prompt

    def test_no_hardcoded_language_detection_in_code(self):
        import commands.session_commands as sc
        assert not hasattr(sc, "_detect_language")
        assert not hasattr(sc, "_GERMAN_MARKERS")

    @pytest.mark.asyncio
    async def test_prompt_contains_document_body_and_english_labels(self, ix, monkeypatch):
        import commands.session_commands as sc
        from commands.session_commands import handle_end_session
        S.start_session(name="Lang")
        german_log = (
            "Wir reisen über die Brücke nach Alderheart und treffen die Hexe in "
            "der Taverne. Die Banditen haben das Dorf überfallen, und die Eule "
            "flüstert dem Igel zu, dass alles in Ordnung sein soll. Die Wachen "
            "warnen uns vor Susan, die einen grünen Bären beschworen hat."
        ) * 4
        S.add_document(german_log, title="log.md")
        inst = MagicMock()
        # Same (exhausted-after-first-use) stream for every call: the overview
        # consumes it; the follow-up merge gets zero chunks and fails cleanly.
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("Wir reisen nach Alderheart.", "stop")]))
        monkeypatch.setattr(sc, "_make_client", lambda: inst)
        monkeypatch.setattr(sc, "_validate_model", AsyncMock(return_value="test-model"))

        await handle_end_session(ix)

        # First AI call is the overview (the second, when documents exist,
        # is the session-log merge — a different prompt/user message).
        messages = inst.chat.completions.create.await_args_list[0].kwargs["messages"]
        system_content = messages[0]["content"]
        user_content = messages[1]["content"]
        # 1) the session document's verbatim text feeds the recap
        assert "über die Brücke" in user_content
        # 2) the prompt is in English and carries no hard-coded language pin
        assert "Session name:" in user_content
        assert "## Session files" in user_content
        assert "## Session notes" in user_content
        assert "OUTPUT LANGUAGE" not in user_content
        assert "LANGUAGE" in system_content


class TestMergePromptNoEcho:
    """#74 regression: with a SINGLE document there is nothing to de-duplicate — the
    merge prompt must demand a PROCESSED narrative record (restructured, polished),
    never a near-verbatim echo of the player's own file."""

    def test_default_merge_prompt_demands_processed_output(self):
        from commands.session_commands import _merge_prompt
        prompt = _merge_prompt()
        assert "canonical session log for exactly ONE session" in prompt
        # handles the single-document case explicitly …
        assert "SINGLE document" in prompt
        # … and forbids echoing the sources back.
        assert "not as a copy of the input" in prompt
        assert "near-verbatim copy" in prompt

    @pytest.mark.asyncio
    async def test_merge_user_message_flags_raw_drafts(self, monkeypatch):
        from commands import session_commands as sc
        S.start_session(name="Echo")
        S.add_document("Wir reisen nach Alderheart.", title="log.md")
        inst = MagicMock()
        inst.chat.completions.create = AsyncMock(
            return_value=FakeStream([chunk("merged", "stop")]))
        monkeypatch.setattr(sc, "_make_client", lambda: inst)
        monkeypatch.setattr(sc, "_validate_model", AsyncMock(return_value="test-model"))

        await sc._generate_merged_log(S.get_current_session(), None, 1)

        user_content = inst.chat.completions.create.await_args.kwargs["messages"][1]["content"]
        assert "raw draft" in user_content


# ── /session_file (#43) ──────────────────────────────────────────────────────

class TestSessionFile:
    """Old-session file access: roster, ordinal/name resolution, attachment."""

    @pytest.fixture()
    def kb_tree(self, tmp_path, monkeypatch):
        logs = tmp_path / "vault" / "SessionLogs"
        for name in ("2026-09-09_01_DerAnfang",
                     "2026-09-14_02_Die_zweite_Session",
                     "2026-10-20_02_Back_to_Alderheart"):
            d = logs / name
            d.mkdir(parents=True)
            (d / "notes.md").write_text(
                f"# {name}\nSession: {name}\nReal note content for {name}.\n",
                encoding="utf-8")
        # a folder without notes.md must not appear in the roster
        (logs / "2026-12-31_99_Empty").mkdir()
        monkeypatch.setattr("config.settings.KB_PATH", str(tmp_path / "vault"))

    @pytest.mark.asyncio
    async def test_no_arg_sends_roster_with_ordinals(self, ix, kb_tree):
        from commands.session_commands import handle_session_file
        await handle_session_file(ix)
        msg = ix._sent[0]
        assert "3 campaign sessions" in msg
        assert "Session 1 · 2026-09-09 · DerAnfang" in msg
        assert "Session 3 · 2026-10-20 · Back_to_Alderheart" in msg
        assert "/session_file 3" in msg

    @pytest.mark.asyncio
    async def test_ordinal_attaches_notes_file(self, ix, kb_tree):
        from commands.session_commands import handle_session_file
        await handle_session_file(ix, session="2")
        text = ix._sent[0]
        assert "Session 2" in text and "2026-09-14" in text
        f = ix.response.send_message.call_args.kwargs["file"]
        assert f.filename == "session_2_20260914_notes.md"
        raw = f.fp.read() if hasattr(f.fp, "read") else b""
        assert b"Real note content for 2026-09-14_02_Die_zweite_Session" in raw

    @pytest.mark.asyncio
    async def test_name_fragment_resolves_unique_match(self, ix, kb_tree):
        from commands.session_commands import handle_session_file
        await handle_session_file(ix, session="alderheart")
        assert "Session 3" in ix._sent[0]

    @pytest.mark.asyncio
    async def test_ambiguous_fragment_lists_roster_hint(self, ix, kb_tree):
        # 'session' appears in no folder/title; a fragment matching nothing
        # falls back to the roster hint with an explicit warning.
        from commands.session_commands import handle_session_file
        await handle_session_file(ix, session="zzz")
        msg = ix._sent[0]
        assert "No session matching **zzz**" in msg
        assert "/session_file 1" in msg

    @pytest.mark.asyncio
    async def test_no_sessions(self, ix, tmp_path, monkeypatch):
        from commands.session_commands import handle_session_file
        monkeypatch.setattr("config.settings.KB_PATH", str(tmp_path))
        await handle_session_file(ix)
        assert "No session logs found" in ix._sent[0]

    def test_roster_helper_shared_with_tool(self, kb_tree):
        from kb.tools import _session_roster_entries
        entries = _session_roster_entries()
        assert [e.ordinal for e in entries] == ["1", "2", "3"]
        assert entries[0].folder == "2026-09-09_01_DerAnfang"
        assert "Real note content" in entries[0].teaser
