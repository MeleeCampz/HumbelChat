"""Tests for bot_core.channel_delivery + reminder delivery semantics.

Covers the 2026-08-28 root cause: reminders must not be silently skipped
when the target channel is missing from the local cache, and a failed
delivery must never be marked "fired".

Hermeticity notes:
  * The /remind guard tests stub ``bot_core.reminders.schedule_reminder`` so
    no real asyncio task is spawned (a live background sleep would outlive
    the test and pollute later ones).
  * ``main.bot`` mutations in the _fire tests are always restored.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from bot_core import channel_delivery as cd
from bot_core.channel_delivery import (
    EMBED_FIELD_VALUE_CHARS,
    EMBED_MAX_FIELDS,
    EMBED_TOTAL_CHARS,
    MAX_COMPONENTS,
    ChannelNotDeliverableError,
    can_post_in_channel,
    clamp_field,
    clamp_with_tail,
    fit_fields,
    fit_text,
    get_bot,
    resolve_channel,
    safe_text,
    send_to_channel,
)


@pytest.fixture
def store_path(tmp_path, monkeypatch):
    """Point the reminder store at a temp file and clear shared state."""
    from bot_core import reminders as R
    p = tmp_path / "reminders_cd.json"
    monkeypatch.setenv("REMINDERS_PERSIST_FILE", str(p))
    monkeypatch.setattr(R, "_store_path", None, raising=False)
    R._reminders.clear()
    R._tasks.clear()
    R._retry_tasks.clear()
    yield p
    # Cancel any in-session retry tasks so no 30s/120s sleep outlives the test.
    for t in list(R._retry_tasks.values()):
        try:
            t.cancel()
        except Exception:
            pass
    R._reminders.clear()
    R._tasks.clear()
    R._retry_tasks.clear()


def _forbidden():
    # Real discord.py signature: HTTPException(response, message).
    return discord.Forbidden(MagicMock(), "Missing Access")


def _not_found():
    return discord.NotFound(MagicMock(), "no such channel")


def _bot(cache_get=None, rest_get=None, ready=True):
    bot = MagicMock()
    # get_bot() only considers a bot usable once logged in (user is set).
    bot.user = MagicMock()
    bot.is_ready.return_value = ready
    if cache_get is not None:
        bot.get_channel = MagicMock(side_effect=cache_get)
    else:
        bot.get_channel.return_value = None
    if rest_get is not None:
        bot.http.get_channel = AsyncMock(side_effect=rest_get)
    else:
        bot.http.get_channel = AsyncMock()  # trackable: assert_not_awaited()
    return bot


class TestGetBot:
    """get_bot must find the LIVE logged-in bot from sys.modules WITHOUT
    re-importing main — a lazy `from main import bot` inside a running script
    re-executes main.py's module level and returns a fresh, never-logged-in
    duplicate (the 2026-08-28 "no bot object available" incident)."""

    def test_returns_logged_in_bot_from_main_module(self, monkeypatch):
        fake = types.ModuleType("fake_main")
        live = _bot()
        fake.bot = live
        real = sys.modules.get("main")
        try:
            monkeypatch.setitem(sys.modules, "main", fake)
            assert get_bot() is live
        finally:
            if real is not None:
                sys.modules["main"] = real

    def test_skips_unlogged_duplicate_and_finds_logged_in_one(self):
        """Encodes the 2026-08-28 incident: a fresh duplicate module (bot.user is
        None — what a re-executed main.py looks like) must be SKIPPED, and the
        logged-in bot cached in another module wins. This is exactly why get_bot
        checks ``user`` instead of trusting the first ``bot`` it finds."""
        dup = types.ModuleType("fake_dup")
        fresh = MagicMock()
        fresh.user = None          # re-executed main.py: never logged in
        dup.bot = fresh
        live_mod = types.ModuleType("fake_live")
        live = _bot()              # user is set → usable
        live_mod.bot = live
        saved = {k: sys.modules.get(k) for k in ("main", "__main__")}
        try:
            sys.modules["__main__"] = dup       # duplicate shadows __main__
            sys.modules["main"] = live_mod      # real logged-in bot cached elsewhere
            assert get_bot() is live, "logged-in bot must win over fresh duplicate"
        finally:
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v
                else:
                    sys.modules.pop(k, None)

    def test_returns_none_when_no_logged_in_bot_and_import_blocked(self):
        """With no cached module exposing a logged-in bot AND ``import main``
        blocked (sys.modules['main'] = None → ImportError), get_bot must
        return None — it never raises and the miss was logged."""
        real_main = sys.modules.get("main")     # conftest's import
        main_mod = sys.modules.get("__main__")
        had_bot = hasattr(main_mod, "bot") if main_mod else False
        saved_bot = getattr(main_mod, "bot", None) if (main_mod and had_bot) else None
        try:
            if main_mod is not None and had_bot:
                delattr(main_mod, "bot")       # __main__ offers no usable bot either
            sys.modules["main"] = None          # blocks `import main` in get_bot
            assert get_bot() is None
        finally:
            sys.modules.pop("main", None)
            if real_main is not None:
                sys.modules["main"] = real_main
            if main_mod is not None and had_bot:
                main_mod.bot = saved_bot


class TestSendToChannel:

    @pytest.mark.asyncio
    async def test_fast_path_cache_hit(self):
        chan = MagicMock()
        chan.send = AsyncMock()
        bot = _bot(cache_get=lambda cid: chan)
        result = await send_to_channel(bot, 111, "hello")
        assert result is chan
        chan.send.assert_awaited_once_with("hello", allowed_mentions=cd.DEFAULT_ALLOWED_MENTIONS)
        bot.http.get_channel.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rest_fallback_when_cache_misses(self):
        """Core regression: a channel missing from the local cache must still
        be reached via REST instead of being silently skipped."""
        fetched = MagicMock()  # what http.get_channel returns
        fetched.send = AsyncMock()
        bot = _bot(cache_get=lambda cid: None, rest_get=lambda cid: fetched)
        result = await send_to_channel(bot, 222, "hi")
        assert result is fetched
        bot.http.get_channel.assert_awaited_once_with(222)
        fetched.send.assert_awaited_once_with("hi", allowed_mentions=cd.DEFAULT_ALLOWED_MENTIONS)

    @pytest.mark.asyncio
    async def test_no_bot_instance_raises(self):
        with pytest.raises(ChannelNotDeliverableError):
            await send_to_channel(None, 333, "x")

    @pytest.mark.asyncio
    async def test_forbidden_on_lookup_raises_clean_error(self):
        bot = _bot(cache_get=lambda cid: None,
                   rest_get=lambda cid: (_ for _ in ()).throw(_forbidden()))
        with pytest.raises(ChannelNotDeliverableError) as ei:
            await send_to_channel(bot, 444, "x")
        assert "no access" in str(ei.value).lower()

    @pytest.mark.asyncio
    async def test_not_found_on_lookup_raises_clean_error(self):
        bot = _bot(cache_get=lambda cid: None,
                   rest_get=lambda cid: (_ for _ in ()).throw(_not_found()))
        with pytest.raises(ChannelNotDeliverableError) as ei:
            await send_to_channel(bot, 555, "x")
        assert "does not exist" in str(ei.value)

    @pytest.mark.asyncio
    async def test_forbidden_on_send_raises_clean_error(self):
        chan = MagicMock()
        chan.guild = None
        chan.name = "private-bot"
        chan.send = AsyncMock(side_effect=_forbidden())
        bot = _bot(cache_get=lambda cid: chan)
        with pytest.raises(ChannelNotDeliverableError) as ei:
            await send_to_channel(bot, 666, "x")
        assert "cannot post" in str(ei.value).lower()


class TestResolveChannel:
    """resolve_channel (#69): channel resolution WITHOUT sending — so
    background senders can post several messages (or edit/delete one they
    sent) through a single resolved channel."""

    @pytest.mark.asyncio
    async def test_cache_hit_returns_channel_and_via(self):
        chan = MagicMock()
        chan.send = AsyncMock()
        bot = _bot(cache_get=lambda cid: chan)
        result, via = await resolve_channel(bot, 111)
        assert result is chan
        assert via == "cache"
        bot.http.get_channel.assert_not_awaited()
        chan.send.assert_not_awaited()  # resolution must not send anything

    @pytest.mark.asyncio
    async def test_rest_fallback_when_cache_misses(self):
        fetched = MagicMock()
        bot = _bot(cache_get=lambda cid: None, rest_get=lambda cid: fetched)
        result, via = await resolve_channel(bot, 222)
        assert result is fetched
        assert via == "rest"
        bot.http.get_channel.assert_awaited_once_with(222)

    @pytest.mark.asyncio
    async def test_no_bot_instance_raises(self):
        with pytest.raises(ChannelNotDeliverableError):
            await resolve_channel(None, 333)

    @pytest.mark.asyncio
    async def test_not_found_on_lookup_raises_clean_error(self):
        bot = _bot(cache_get=lambda cid: None,
                   rest_get=lambda cid: (_ for _ in ()).throw(_not_found()))
        with pytest.raises(ChannelNotDeliverableError) as ei:
            await resolve_channel(bot, 555)
        assert "does not exist" in str(ei.value)


class TestCanPostInChannel:

    def _ix(self, view: bool, send: bool, guild_id=1, channel=None):
        ix = MagicMock()
        if channel is None:
            channel = MagicMock()
            perm = MagicMock()
            perm.view_channel = view
            perm.send_messages = send
            channel.permissions_for.return_value = perm
        ix.channel = channel
        ix.guild_id = guild_id
        if guild_id:
            ix.guild.me = MagicMock()
        return ix

    @pytest.mark.asyncio
    async def test_allows_when_permissions_present(self):
        assert await can_post_in_channel(self._ix(True, True)) is True

    @pytest.mark.asyncio
    async def test_denies_without_view_channel(self):
        """The exact private-bot scenario: View Channel denied on @everyone."""
        assert await can_post_in_channel(self._ix(False, True)) is False

    @pytest.mark.asyncio
    async def test_denies_without_send_messages(self):
        assert await can_post_in_channel(self._ix(True, False)) is False

    @pytest.mark.asyncio
    async def test_dm_is_permissive(self):
        ix = self._ix(True, True, guild_id=None)
        assert await can_post_in_channel(ix) is True

    @pytest.mark.asyncio
    async def test_missing_channel_denies(self):
        ix = self._ix(True, True)
        ix.channel = None
        assert await can_post_in_channel(ix) is False


class TestReminderFireDelivery:
    """_fire() must only mark a reminder fired after real delivery, and a
    failed delivery must keep it queued (bounded retries)."""

    @pytest.mark.asyncio
    async def test_success_marks_fired(self, store_path):
        from bot_core import reminders as R
        chan = MagicMock()
        chan.send = AsyncMock()
        bot = _bot(cache_get=lambda cid: chan)

        import main
        old = getattr(main, "bot", None)
        try:
            main.bot = bot
            rid = "abcd1234"
            R._reminders[rid] = {"channel_id": 9, "message": "m", "delay_sec": 0,
                                 "fires_at": 0, "created_at": 0, "fired": False}
            await R._fire(rid, 9, "m", 0)  # noqa: SLF001 - whitebox
            # Delivered reminders are DELETED (memory + disk), not kept as a
            # `fired: true` tombstone — the store must not grow forever.
            assert rid not in R._reminders, "delivered reminder must be removed"
            payload = json.loads(store_path.read_text())
            assert rid not in payload, "delivery must prune the persisted file too"
        finally:
            if old is not None:
                main.bot = old
            R._reminders.pop(rid, None)

        chan.send.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_failure_keeps_queued_and_counts_attempt(self, store_path):
        from bot_core import reminders as R
        bot = _bot(cache_get=lambda cid: None,
                   rest_get=lambda cid: (_ for _ in ()).throw(_forbidden()))

        import main
        old = getattr(main, "bot", None)
        rid = "efgh5678"
        try:
            main.bot = bot
            R._reminders[rid] = {"channel_id": 999, "message": "will fail",
                                 "delay_sec": 0, "fires_at": 0,
                                 "created_at": 0, "fired": False}
            await R._fire(rid, 999, "will fail", 0)  # noqa: SLF001
            assert rid in R._reminders, "failed reminder must stay queued"
            assert R._reminders[rid]["fired"] is False
            assert R._reminders[rid]["attempts"] == 1
        finally:
            if old is not None:
                main.bot = old
            R._reminders.pop(rid, None)

    @pytest.mark.asyncio
    async def test_failure_drops_after_max_attempts(self, store_path):
        from bot_core import reminders as R
        bot = _bot(cache_get=lambda cid: None,
                   rest_get=lambda cid: (_ for _ in ()).throw(_not_found()))

        import main
        old = getattr(main, "bot", None)
        rid = "ijkl9012"
        try:
            main.bot = bot
            R._reminders[rid] = {"channel_id": 998, "message": "doomed",
                                 "delay_sec": 0, "fires_at": 0,
                                 "created_at": 0, "fired": False}
            for _ in range(R.MAX_DELIVERY_ATTEMPTS):
                if rid not in R._reminders:
                    break
                await R._fire(rid, 998, "doomed", 0)  # noqa: SLF001
            assert rid not in R._reminders, "must be dropped after max attempts"
        finally:
            if old is not None:
                main.bot = old
            R._reminders.pop(rid, None)

    @pytest.mark.asyncio
    async def test_transient_failure_schedules_in_session_retry(self, store_path, monkeypatch):
        """2026-08-28 regression: a fire that hits an unavailable bot
        (gateway blip / mid-reconnect / teardown) must schedule an in-session
        retry (30s, then 120s) instead of only waiting for the next restart.

        NOTE: a connected-but-is_ready()-False bot is NOT transient here —
        discord.py sets that flag after dispatching READY, so sends succeed
        during on_ready and the flag-lag window.  See channel_delivery docstring.
        """
        from bot_core import reminders as R
        monkeypatch.setattr(R, "_resolve_bot", lambda: None)  # bot unavailable
        rid = "trans001"
        try:
            R._reminders[rid] = {"channel_id": 7, "message": "m", "delay_sec": 0,
                                 "fires_at": 0, "created_at": 0, "fired": False}
            await R._fire(rid, 7, "m", 0)  # noqa: SLF001
            assert rid in R._reminders, "transient failure must keep it queued"
            assert R._reminders[rid]["attempts"] == 1
            assert rid in R._retry_tasks, "in-session retry must be scheduled"
        finally:
            R.cancel_reminder(rid)
            R._reminders.pop(rid, None)

    @pytest.mark.asyncio
    async def test_hard_failure_does_not_schedule_in_session_retry(self, store_path):
        from bot_core import reminders as R
        import main
        bot = _bot(cache_get=lambda cid: None,
                   rest_get=lambda cid: (_ for _ in ()).throw(_forbidden()))
        old = getattr(main, "bot", None)
        rid = "hard0002"
        try:
            main.bot = bot
            R._reminders[rid] = {"channel_id": 8, "message": "m", "delay_sec": 0,
                                 "fires_at": 0, "created_at": 0, "fired": False}
            await R._fire(rid, 8, "m", 0)  # noqa: SLF001
            assert rid in R._reminders
            assert rid not in R._retry_tasks, "permission failures must not auto-retry"
        finally:
            if old is not None:
                main.bot = old
            R.cancel_reminder(rid)
            R._reminders.pop(rid, None)

    @pytest.mark.asyncio
    async def test_retry_recovers_when_bot_returns(self, store_path, monkeypatch):
        """The whole point of the in-session retry: a bot-availability blip at
        fire time must not lose the reminder — once the bot is back (and the
        backoff elapses) the same reminder delivers normally."""
        from bot_core import reminders as R
        monkeypatch.setattr(R, "_RETRY_DELAYS", (0,))  # no real waiting in tests
        rid = "rec0v3r4"
        state = {"bot": None}                          # unavailable during fire #1
        monkeypatch.setattr(R, "_resolve_bot", lambda: state["bot"])
        try:
            R._reminders[rid] = {"channel_id": 7, "message": "recover me", "delay_sec": 0,
                                 "fires_at": 0, "created_at": 0, "fired": False}
            await R._fire(rid, 7, "recover me", 0)  # noqa: SLF001
            assert rid in R._retry_tasks, "retry must be pending"

            state["bot"] = _bot(cache_get=lambda cid: MagicMock(send=AsyncMock()))
            await asyncio.sleep(0.05)                 # let sleep(0) retry + fire run
            # Delivered on retry -> removed from the store (see above).
            assert rid not in R._reminders, "retry must deliver after recovery"
        finally:
            R.cancel_reminder(rid)
            R._reminders.pop(rid, None)

    def test_is_transient_classification(self):
        from bot_core import reminders as R
        # Process/connection-layer failures: retry in-session.
        assert R._is_transient("no ready bot instance available to deliver the message")
        assert R._is_transient("no bot object available to deliver")
        assert R._is_transient(
            "channel lookup failed (ServerDisconnectedError('connection closed by peer'))")
        # Channel-level errors: keep failing identically -> NOT transient.
        assert not R._is_transient("channel 123 not deliverable: bot has no access to this channel (permission denied)")
        assert not R._is_transient("channel does not exist or is outside every guild the bot is in")
        assert not R._is_transient("bot cannot post in #x — check View Channel / Send Messages permissions and role overwrites")


class TestRemindCommandPermissionGuard:

    @pytest.mark.asyncio
    async def test_refuses_when_bot_cannot_post(self, ix):
        """Regression: /remind in a channel where the bot lacks View Channel
        must be refused up front instead of scheduling an undeliverable
        reminder. schedule_reminder is stubbed so nothing real is scheduled."""
        from commands.utility_commands import handle_remind_command

        channel = MagicMock()
        channel.id = 123456
        perm = MagicMock()
        perm.view_channel = False
        perm.send_messages = True
        channel.permissions_for.return_value = perm
        ix.channel = channel
        ix.guild_id = 1
        ix.guild.me = MagicMock()
        ix.channel_id = 123456

        with patch("bot_core.reminders.schedule_reminder") as sched:
            await handle_remind_command(ix, time_value=30, time_unit="seconds",
                                        message="never delivered")
        assert any("can't send messages" in m for m in ix._sent)
        sched.assert_not_called()

    @pytest.mark.asyncio
    async def test_schedules_when_bot_can_post(self, ix):
        from commands.utility_commands import handle_remind_command

        channel = MagicMock()
        channel.id = 123456
        perm = MagicMock()
        perm.view_channel = True
        perm.send_messages = True
        channel.permissions_for.return_value = perm
        ix.channel = channel
        ix.guild_id = 1
        ix.guild.me = MagicMock()
        ix.channel_id = 123456

        with patch("bot_core.reminders.schedule_reminder",
                   return_value="stub-rid") as sched:
            await handle_remind_command(ix, time_value=30, time_unit="seconds",
                                        message="will deliver")
        assert any("Reminder set for" in m for m in ix._sent)
        sched.assert_called_once()
        args = sched.call_args.args
        assert args[0] == 123456 and "will deliver" in args[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestPostOutsideInteraction:
    """Audit 2026-11-30 (#L10 class): every long-running command's ANSWER used
    to be posted through the interaction webhook, which dies 15 minutes after
    the INTERACTION (discord.Interaction.is_expired) — /end_session lost a
    21-minute recap, /reindex_kb a finished report, /image a finished PNG.
    post_outside_interaction is the shared replacement: an ordinary channel
    message, cache object first, then the REST delivery path, never raising."""

    def _ix(self, channel):
        ix = MagicMock()
        ix.channel = channel
        ix.channel_id = 55
        ix.followup.send = AsyncMock()
        return ix

    @pytest.mark.asyncio
    async def test_cached_channel_object_is_used_first(self):
        from bot_core.channel_delivery import post_outside_interaction
        chan = MagicMock()
        chan.id = 55
        chan.send = AsyncMock()
        ix = self._ix(chan)

        assert await post_outside_interaction(ix, "the recap", label="t") is True
        chan.send.assert_awaited_once_with("the recap", allowed_mentions=cd.DEFAULT_ALLOWED_MENTIONS)
        # the whole point: the answer no longer travels on the interaction token
        ix.followup.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_file_travels_with_the_message(self):
        """/image's PNG must be able to leave by the same path (the reason
        send_to_channel gained a file= parameter)."""
        from bot_core.channel_delivery import post_outside_interaction
        chan = MagicMock()
        chan.id = 55
        chan.send = AsyncMock()
        ix = self._ix(chan)
        f = MagicMock(name="png")

        assert await post_outside_interaction(ix, "🎨 prompt", label="/image", file=f) is True
        chan.send.assert_awaited_once_with("🎨 prompt", file=f, allowed_mentions=cd.DEFAULT_ALLOWED_MENTIONS)

    @pytest.mark.asyncio
    async def test_rest_path_used_when_the_cached_send_fails(self, monkeypatch):
        from bot_core.channel_delivery import post_outside_interaction
        chan = MagicMock()
        chan.id = 55
        chan.send = AsyncMock(side_effect=discord.NotFound(
            MagicMock(status=404, reason="Not Found"), {"code": 10003}))
        ix = self._ix(chan)
        rest = AsyncMock()
        monkeypatch.setattr("bot_core.channel_delivery.send_to_channel", rest)

        assert await post_outside_interaction(ix, "the recap", label="t") is True
        rest.assert_awaited_once()
        assert rest.await_args.args[1] == 55
        assert rest.await_args.args[2] == "the recap"

    @pytest.mark.asyncio
    async def test_a_bare_object_stub_still_reaches_the_rest_path(self, monkeypatch):
        """The cache knows the id but not the channel type: that is NOT a reason
        to give up before asking Discord."""
        from bot_core.channel_delivery import post_outside_interaction
        ix = self._ix(discord.Object(id=55))
        rest = AsyncMock()
        monkeypatch.setattr("bot_core.channel_delivery.send_to_channel", rest)
        assert await post_outside_interaction(ix, "the recap", label="t") is True
        rest.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_forum_parent_is_named_rather_than_crashed_on(self, monkeypatch):
        """A forum/media PARENT has no send() (only its posts, which are
        Threads, does) — and the REST path resolves the same unpostable id, so
        say the real problem instead of producing an AttributeError."""
        from bot_core.channel_delivery import post_outside_interaction

        class ForumLike(discord.abc.GuildChannel):
            def __init__(self):
                pass

            @property
            def id(self):
                return 55

        ix = self._ix(ForumLike())
        rest = AsyncMock()
        monkeypatch.setattr("bot_core.channel_delivery.send_to_channel", rest)

        assert await post_outside_interaction(ix, "the recap", label="t") is False
        rest.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_returns_false_instead_of_losing_the_caller(self, monkeypatch):
        """A delivery helper that itself blows up is how a finished answer gets
        lost twice: it must report failure, not raise through the handler."""
        from bot_core.channel_delivery import post_outside_interaction
        chan = MagicMock()
        chan.id = 55
        chan.send = AsyncMock(side_effect=RuntimeError("net down"))
        ix = self._ix(chan)
        monkeypatch.setattr("bot_core.channel_delivery.send_to_channel",
                            AsyncMock(side_effect=RuntimeError("REST net down")))
        assert await post_outside_interaction(ix, "the recap", label="t") is False


class TestUnmessageableChannelNamed:
    """A resolved channel object is not automatically a messageable one.
    discord.py (verified on the installed version): ForumChannel IS a
    discord.abc.GuildChannel subclass and has NO send() at all — only its
    posts, which are Thread, do. /end_session records the channel id the command
    ran in, so a session started from the forum LIST hands the PARENT id to
    every background sender. resolve_channel used to hand that object straight
    to the caller: the send blew up as a raw AttributeError out of a function
    whose contract is ChannelNotDeliverableError, so callers that catch that
    error logged "ran into a problem (AttributeError)" instead of the fixable
    answer."""

    class ForumLike(discord.abc.GuildChannel):
        def __init__(self):
            self.id = 55
            self.name = "session-posts"
            self.type = discord.ChannelType.forum
        guild = None

    def _bot_for(self, chan):
        bot = MagicMock()
        bot.get_channel.return_value = chan
        return bot

    @pytest.mark.asyncio
    async def test_forum_parent_raises_the_named_error_not_an_attribute_error(self):
        chan = self.ForumLike()
        with pytest.raises(ChannelNotDeliverableError) as ei:
            await send_to_channel(self._bot_for(chan), 55, "the recap")
        assert "ForumLike" in ei.value.reason
        assert "cannot hold messages" in ei.value.reason
        assert "post" in ei.value.reason, "the reason must say where to post instead"

    @pytest.mark.asyncio
    async def test_resolve_channel_names_it_too(self):
        # /botperms and session highlights both call resolve_channel directly.
        with pytest.raises(ChannelNotDeliverableError):
            await resolve_channel(self._bot_for(self.ForumLike()), 55)

    @pytest.mark.asyncio
    async def test_a_real_messageable_channel_still_resolves(self):
        chan = MagicMock()          # has .send() like DMChannel / TextChannel / Thread
        chan.send = AsyncMock()
        used = await send_to_channel(self._bot_for(chan), 55, "text")
        assert used is chan
        chan.send.assert_awaited_once_with("text", allowed_mentions=cd.DEFAULT_ALLOWED_MENTIONS)


class TestMessageParts:
    """The delivery surface carries answers nobody typed into a box (a session
    recap, a /reindex_kb report). It used to send the whole body as one message:
    Discord answered 400 Invalid Form Body and the finished answer was lost as a
    class. message_parts splits it, counting its own part counter inside the
    limit (the same rule split_long_message applies to a header)."""

    def test_short_text_stays_one_message(self):
        from bot_core.channel_delivery import DISCORD_MSG_LIMIT, message_parts
        assert message_parts("a recap") == ["a recap"]
        assert message_parts("x" * DISCORD_MSG_LIMIT) == ["x" * DISCORD_MSG_LIMIT]

    def test_oversized_text_is_split_inside_the_limit(self):
        from bot_core.channel_delivery import DISCORD_MSG_LIMIT, message_parts
        paras = [f"Paragraph {i:03d}:" + " content here." for i in range(300)]
        text = "\n\n".join(paras)
        assert len(text) > DISCORD_MSG_LIMIT
        parts = message_parts(text)
        assert len(parts) >= 2
        for i, p in enumerate(parts, 1):
            assert len(p) <= DISCORD_MSG_LIMIT, f"part {i} is {len(p)} chars — Discord would reject it"
            assert p.startswith(f"[{i}/{len(parts)}] ")
        joined = "".join(p.split("] ", 1)[1] for p in parts)
        for para in paras:
            assert para in joined, "the split lost part of the answer"

    @pytest.mark.asyncio
    async def test_post_outside_interaction_sends_the_parts(self):
        from bot_core.channel_delivery import DISCORD_MSG_LIMIT, post_outside_interaction
        ix = MagicMock()
        ix.channel_id = 55
        ix.channel.send = AsyncMock()
        text = "\n\n".join(f"Paragraph {i:03d}:" + " content here." for i in range(300))

        assert await post_outside_interaction(ix, text, label="/end_session") is True
        assert ix.channel.send.await_count >= 2
        for call in ix.channel.send.await_args_list:
            assert len(call.args[0]) <= DISCORD_MSG_LIMIT

    @pytest.mark.asyncio
    async def test_the_file_rides_on_the_first_part_only(self):
        from bot_core.channel_delivery import post_outside_interaction
        ix = MagicMock()
        ix.channel_id = 55
        ix.channel.send = AsyncMock()
        f = MagicMock(name="png")
        text = "\n\n".join(f"Paragraph {i:03d}:" + " content here." for i in range(300))

        assert await post_outside_interaction(ix, text, label="/image", file=f) is True
        with_file = [c for c in ix.channel.send.await_args_list if c.kwargs.get("file") is f]
        assert len(with_file) == 1, "an attachment must not be duplicated across parts"


class TestBotRegistration:
    """get_bot() used to FIND the client from outside, its last resort being
    `import main` — the only library→entry edge in the runtime, and the exact
    mechanism of the 2026-08-28 incident (a mid-process re-import of main.py
    re-ran its module level and returned a fresh, never-logged-in duplicate).
    main.py now declares the client with register_bot() and the library no
    longer imports the entry module."""

    def test_registered_logged_in_bot_is_found(self, monkeypatch):
        live = _bot()
        monkeypatch.setattr("bot_core.channel_delivery._registered", [live])
        assert get_bot() is live

    def test_registration_is_idempotent(self, monkeypatch):
        from bot_core.channel_delivery import register_bot
        registered: list = []
        monkeypatch.setattr("bot_core.channel_delivery._registered", registered)
        live = _bot()
        register_bot(live)
        register_bot(live)
        assert registered == [live]

    def test_a_registered_but_unlogged_client_is_not_handed_out(self, monkeypatch):
        """Returning it would turn a clean 'no bot' (which the reminder layer
        retries in-session) into a doomed REST call."""
        fresh = MagicMock()
        fresh.user = None
        monkeypatch.setattr("bot_core.channel_delivery._registered", [fresh])
        monkeypatch.delitem(sys.modules, "main", raising=True)
        monkeypatch.delitem(sys.modules, "__main__", raising=False)
        assert get_bot() is None

    def test_no_library_module_imports_the_entry_module(self):
        """Architecture guard, read off the AST: bot_core must never import main."""
        import ast
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        offenders = []
        for path in sorted((root / "bot_core").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(a.name == "main" for a in node.names):
                    offenders.append(f"{path.name}:{node.lineno} import main")
                elif isinstance(node, ast.ImportFrom) and node.module == "main":
                    offenders.append(f"{path.name}:{node.lineno} from main import")
        assert offenders == [], f"library→entry edges reintroduced: {offenders}"


# ── P8 §K/§M: the reply-surface budgets ────────────────────────────────────


class TestReplySurfaceBudgets:
    def test_the_caps_are_discords_own_numbers(self):
        # discord.py enforces only the component count client-side
        # (``View.add_item`` raises at the 26th child); the embed numbers arrive
        # as an HTTP 400, which is why they are written down here.
        import discord

        view = discord.ui.View(timeout=None)
        for i in range(MAX_COMPONENTS):
            view.add_item(discord.ui.Button(label=f"b{i}", custom_id=f"c{i}"))
        with pytest.raises(ValueError):
            view.add_item(discord.ui.Button(label="b26", custom_id="c26"))

    def test_fit_text_clamps_inside_the_limit_not_beyond_it(self):
        out = fit_text("x" * 5000)
        assert len(out) == 2000 and out.endswith("…")
        assert fit_text("short") == "short"

    def test_clamp_field_keeps_the_ellipsis_inside_the_cap(self):
        out = clamp_field("n" * (EMBED_FIELD_VALUE_CHARS + 500))
        assert len(out) == EMBED_FIELD_VALUE_CHARS and out.endswith("…")

    def test_clamp_with_tail_never_cuts_the_part_the_user_clicks(self):
        tail = "[Item page](https://example.com/item/1)"
        out = clamp_with_tail("note " * 4000, tail)
        assert len(out) <= EMBED_FIELD_VALUE_CHARS
        assert out.endswith(tail), out[-80:]

    def test_fit_fields_drops_whole_fields_and_reports_the_count(self):
        fields = [(f"name {i}", "v" * 900) for i in range(20)]
        kept, dropped = fit_fields(fields, title="t" * 100, footer_reserve=80)
        assert dropped == len(fields) - len(kept) > 0
        total = 100 + sum(len(n) + len(v) for n, v in kept) + 80
        assert total <= EMBED_TOTAL_CHARS
        # Never a half-shown field: everything kept is whole and from the head.
        assert [n for n, _ in kept] == [f"name {i}" for i in range(len(kept))]

    def test_fit_fields_also_enforces_the_field_count(self):
        fields = [(f"n{i}", "short") for i in range(EMBED_MAX_FIELDS + 9)]
        kept, dropped = fit_fields(fields)
        assert len(kept) == EMBED_MAX_FIELDS and dropped == 9

    @pytest.mark.parametrize(
        "raw",
        ["@everyone", "@here", "<@123456789>", "<@&123456789>", "<#123456789>"],
    )
    def test_every_mention_shape_discord_parses_is_made_inert(self, raw):
        out = safe_text(raw)
        assert raw not in out
        # Nothing was deleted: a zero-width space splits the token, so the
        # text a human reads is the text they wrote.
        assert out.replace("\u200b", "") == raw

    def test_safe_text_leaves_ordinary_text_alone(self):
        assert safe_text("Bag of Holding") == "Bag of Holding"
        assert safe_text(17) == "17"
