"""P1 #11 + #12: main.py application-command error handler + graceful shutdown.

P1 #11 — an unhandled exception in a slash command body used to surface as
        Discord's generic "Application command failed" popup with no log trail.
        ``bot.tree.on_error`` (``on_app_command_error``) now logs the traceback
        and sends a short, friendly, *ephemeral* message.
P1 #12 — no graceful-close hook existed; ``kb.retrievers.shutdown_vector_store``
        was defined but never called. ``on_shutdown`` now flushes the vector
        store, stops typing loops, and cancels tracked background tasks.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from discord import NotFound, app_commands
from bot_core import app_command_errors


class _FakeCommand:
    """Minimal stand-in for an app_commands.Command (only needs .name)."""
    def __init__(self, name="explode"):
        self.name = name


def _ix(done: bool):
    ix = MagicMock()
    ix.response.is_done = MagicMock(return_value=done)
    ix.response.send_message = AsyncMock()
    ix.followup.send = AsyncMock()
    return ix


class TestOnAppCommandError:

    @pytest.mark.asyncio
    async def test_unhandled_exception_is_friendly_and_ephemeral(self):
        """A body exception becomes a friendly ephemeral message.

        The exception type and message stay in the log. They are not repeated
        to the user, and neither is a traceback.
        """
        err = app_commands.CommandInvokeError(_FakeCommand("explode"), ValueError("boom"))

        ix = _ix(done=True)  # already responded -> use followup
        await app_command_errors.on_app_command_error(ix, err)

        ix.followup.send.assert_awaited_once()
        text = ix.followup.send.call_args.args[0]
        assert ix.followup.send.call_args.kwargs.get("ephemeral") is True
        assert "failed" in text.lower()
        assert "ValueError" not in text and "boom" not in text
        assert "Traceback" not in text

    @pytest.mark.asyncio
    async def test_check_failure_is_permission_message(self):
        ix = _ix(done=True)
        await app_command_errors.on_app_command_error(ix, app_commands.CheckFailure())
        text = ix.followup.send.call_args.args[0]
        assert "permission" in text.lower()

    @pytest.mark.asyncio
    async def test_signature_mismatch_is_generic(self):
        ix = _ix(done=True)
        await app_command_errors.on_app_command_error(ix, app_commands.CommandSignatureMismatch(_FakeCommand("foo")))
        text = ix.followup.send.call_args.args[0]
        assert "internal error" in text

    @pytest.mark.asyncio
    async def test_primary_response_used_when_not_done(self):
        """If the interaction hasn't been answered yet, use the primary
        (ephemeral) response instead of a follow-up."""
        ix = _ix(done=False)
        await app_command_errors.on_app_command_error(ix, app_commands.CheckFailure())
        ix.response.send_message.assert_awaited_once()
        ix.followup.send.assert_not_awaited()
        assert ix.response.send_message.call_args.kwargs.get("ephemeral") is True

    @pytest.mark.asyncio
    async def test_falls_back_to_followup_if_primary_send_fails(self):
        ix = _ix(done=False)
        ix.response.send_message = AsyncMock(side_effect=RuntimeError("4011: unknown interaction"))
        await app_command_errors.on_app_command_error(ix, app_commands.CheckFailure())
        ix.followup.send.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_falls_back_to_channel_when_webhook_gone(self):
        """If the follow-up webhook is unknown (10015), post to the channel.

        Regression: a /sync dispatched >3 s late during startup had no usable
        response *or* follow-up webhook; the error used to vanish into the log.
        """
        ix = _ix(done=True)

        async def _gone(*args, **kwargs):
            raise NotFound(MagicMock(), "10015: Unknown Webhook")

        ix.followup.send = _gone
        ix.channel = MagicMock()
        ix.channel.send = AsyncMock()

        err = app_commands.CommandInvokeError(_FakeCommand("explode"), ValueError("boom"))
        await app_command_errors.on_app_command_error(ix, err)

        ix.channel.send.assert_awaited_once()
        assert "failed" in ix.channel.send.call_args.args[0].lower()

    @pytest.mark.asyncio
    async def test_falls_back_to_channel_when_followup_token_expired(self):
        """401 / 50027 Invalid Webhook Token must reach the channel too.

        Regression (SESSION_12, 2026-11-24): /end_session answered 21 minutes
        after its defer — Discord invalidates the interaction's webhook token 15
        minutes after the interaction is CREATED — and the fallback only listened
        for NotFound (10015), so the 401 fell into the defensive branch and the
        user got nothing at all.
        """
        from types import SimpleNamespace
        import discord
        ix = _ix(done=True)
        ix.channel = MagicMock()
        ix.channel.send = AsyncMock()
        ix.command = _FakeCommand("end_session")
        ix.user = MagicMock()
        ix.user.display_name = "Humbel"
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))

        err = app_commands.CommandInvokeError(_FakeCommand("end_session"), ValueError("boom"))
        await app_command_errors.on_app_command_error(ix, err)

        ix.channel.send.assert_awaited_once()
        text = ix.channel.send.call_args.args[0]
        assert "failed" in text.lower()
        assert "/end_session" in text and "Humbel" in text   # public post must say who/what
        assert "ValueError" not in text and "boom" not in text

    @pytest.mark.asyncio
    async def test_no_channel_fallback_for_permission_or_ratelimit(self):
        """A refused SEND is not a dead webhook: 403/429 must not add a second
        failing send to the same channel."""
        from types import SimpleNamespace
        import discord

        for exc in (
            discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"),
                              {"code": 50013, "message": "Missing Permissions"}),
            discord.HTTPException(SimpleNamespace(status=429, reason="Too Many Requests"),
                                  {"code": 0, "message": "rate limited"}),
        ):
            ix = _ix(done=True)
            ix.channel = MagicMock()
            ix.channel.send = AsyncMock()
            ix.followup.send = AsyncMock(side_effect=exc)
            await app_command_errors.on_app_command_error(ix, app_commands.CheckFailure())
            ix.channel.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_fallback_when_channel_cannot_hold_messages(self):
        """A forum / media parent has no send() in discord.py at all; the REST
        path resolves the same unpostable id, so the handler must report it and
        stop rather than crash or hammer a second failing send."""
        from types import SimpleNamespace
        import discord

        forum = discord.ForumChannel.__new__(discord.ForumChannel)   # has no send()
        forum.id = 55
        ix = _ix(done=True)
        ix.channel = forum
        ix.channel_id = 55
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))
        rest = AsyncMock()
        with patch("bot_core.channel_delivery.send_to_channel", rest):
            await app_command_errors.on_app_command_error(ix, app_commands.CheckFailure())
        rest.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_channel_stub_falls_through_to_rest_delivery(self):
        """A discord.Object stub has no send() either, but it is not a guild
        channel — the REST lookup can still resolve it, so it must be tried."""
        from types import SimpleNamespace
        import discord
        ix = _ix(done=True)
        ix.channel = discord.Object(id=55)
        ix.channel_id = 55
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))
        rest = AsyncMock()
        with patch("bot_core.channel_delivery.send_to_channel", rest):
            await app_command_errors.on_app_command_error(ix, app_commands.CheckFailure())
        rest.assert_awaited_once()
        assert rest.await_args.args[1] == 55

    @pytest.mark.asyncio
    async def test_channel_fallback_uses_rest_delivery_when_channel_unusable(self):
        """Cached channel missing/unpostable → the REST delivery path is tried."""
        from types import SimpleNamespace
        import discord
        ix = _ix(done=True)
        ix.channel = None
        ix.channel_id = 869602082552954973
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(SimpleNamespace(status=401, reason="Unauthorized"),
                                              {"code": 50027, "message": "Invalid Webhook Token"}))
        sent = AsyncMock()
        err = app_commands.CommandInvokeError(_FakeCommand("explode"), ValueError("boom"))
        with patch("bot_core.channel_delivery.send_to_channel", sent):
            await app_command_errors.on_app_command_error(ix, err)
        sent.assert_awaited_once()
        assert sent.await_args.args[1] == 869602082552954973
        assert "failed" in sent.await_args.args[2].lower()


class TestOnShutdown:

    @pytest.mark.asyncio
    async def test_on_shutdown_flushes_vector_store(self, monkeypatch):
        """The TODO's case: on_shutdown awaits the vector store shutdown
        (which was previously dead code, never called).

        The drain bound is lowered because on_shutdown also waits for background
        tasks an earlier test left in the registry, which at the production 5 s
        default made this test 5 s of waiting for a flush it is not measuring
        (P12 §C5). "The bound is a named setting" is asserted in
        tests/test_p10_main_lifecycle.py."""
        import main
        monkeypatch.setattr(main, "BOT_SHUTDOWN_DRAIN_S", 0.3)
        with patch("kb.retrievers.shutdown_vector_store", new=AsyncMock()) as shut:
            await main.on_shutdown()
        shut.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_on_shutdown_cancels_tracked_tasks(self, monkeypatch):
        import main
        import utils.background_tasks as bt

        bg_task = MagicMock()
        bg_task.done = MagicMock(return_value=False)
        bg_task.cancel = MagicMock()
        monkeypatch.setattr(bt, "_ACTIVE_BACKGROUND_TASKS", {bg_task})

        typing_task = MagicMock()
        typing_task.done = MagicMock(return_value=False)
        typing_task.cancel = MagicMock()
        monkeypatch.setattr(main.bot, "typing_tasks", [typing_task])

        with patch("kb.retrievers.shutdown_vector_store", new=AsyncMock()):
            await main.on_shutdown()

        bg_task.cancel.assert_called_once()
        typing_task.cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_shutdown_skips_done_tasks(self, monkeypatch):
        import main
        import utils.background_tasks as bt

        done_task = MagicMock()
        done_task.done = MagicMock(return_value=True)
        done_task.cancel = MagicMock()
        monkeypatch.setattr(bt, "_ACTIVE_BACKGROUND_TASKS", {done_task})
        monkeypatch.setattr(main.bot, "typing_tasks", [])

        with patch("kb.retrievers.shutdown_vector_store", new=AsyncMock()):
            await main.on_shutdown()

        done_task.cancel.assert_not_called()
