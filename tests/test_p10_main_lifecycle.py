"""P10 — the main lifecycle package (main.py + bot_core/{__init__,command_sync,health}).

Every test here was written against the shipped tree first and shown RED on it;
the findings and the measurements are in docs/internal/quality/P10_main.md.

§A  the bot declares no mention policy at all, so every send that does not go
    through bot_core.channel_delivery (the prefix path, a reply, a webhook
    follow-up) carries no `allowed_mentions` in its payload.
§B  the startup command fingerprint hashes name + description only, so a changed
    OPTION set looks "unchanged" and Discord keeps the old menu.
§C  the command-sync lock file is never reclaimed: a start killed mid-sync
    leaves it behind and every later start skips syncing.
§D  a command registered on Discord's side but no longer in the code arrives at
    the global error handler as CommandNotFound and is answered with the generic
    "That command failed." — the one case where the actionable sentence is known.
§E  on_shutdown cancels background tasks and returns without waiting for any of
    them, so shutdown is not observable: work may still be running when the
    loop closes.
§F  bot_core/__init__.py keeps a `_chat_history` dict that does NOT mirror
    bot_core.history's registry — a second copy of live state that is always empty.
§G  importing main wipes stored conversation history when CHAT_HISTORY_RESET is
    set, and reads/adopts the live session store — a test import touches prod state.
§H  the last-resort error post relays the invoking user's Discord display name
    verbatim; display names are user-controlled text.
§I  an invalid BOT_DISCORD_LOG_LEVEL is silently replaced by INFO.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
from discord import app_commands
from discord.http import handle_message_parameters

REPO = pathlib.Path(__file__).resolve().parent.parent


def _ix(*, done: bool = True) -> MagicMock:
    ix = MagicMock()
    ix.response.is_done = MagicMock(return_value=done)
    ix.response.send_message = AsyncMock()
    ix.followup.send = AsyncMock()
    ix.channel = MagicMock()
    ix.channel.send = AsyncMock()
    ix.command = None
    ix.user = MagicMock()
    ix.user.display_name = "Humbel"
    return ix


def _payload(*, prev, content: str, allowed=None) -> dict:
    """The body discord.py would POST — the same helper every send path builds."""
    with handle_message_parameters(content=content, allowed_mentions=allowed,
                                  previous_allowed_mentions=prev) as params:
        return params.payload


# ════════════════════════════════════════════════════════════════════════
#  §A  one mention policy, declared where the bot object is created
# ════════════════════════════════════════════════════════════════════════

class TestBotMentionPolicy:

    def test_the_bot_declares_a_policy(self):
        """P9 declared DEFAULT_ALLOWED_MENTIONS for the paths the delivery layer
        owns. The Bot object itself — what every OTHER send in the process
        inherits — still declares nothing."""
        import main
        import bot_core.channel_delivery as cd

        am = main.bot.allowed_mentions
        assert am is not None, "commands.Bot(...) declares no allowed_mentions"
        assert (am.everyone, am.roles, am.users, am.replied_user) == (False, False, False, False)
        assert am is cd.DEFAULT_ALLOWED_MENTIONS, (
            "the bot-wide policy must be the SAME object the delivery layer uses, "
            "not a second copy that can drift")

    def test_the_policy_reaches_the_state_every_send_reads(self):
        """discord.py reads `state.allowed_mentions`, not the bot attribute."""
        import main
        assert main.bot._connection.allowed_mentions is main.bot.allowed_mentions

    def test_a_bare_channel_send_now_carries_the_policy(self):
        """The prefix path's `message.channel.send(...)` passes no policy of its
        own, so it inherits the bot's. Measured against the installed discord.py:
        with no policy the payload carries no allowed_mentions key at all, which
        is Discord's 'everything may ping' default."""
        import main
        payload = _payload(prev=main.bot.allowed_mentions, content="@everyone <@123> hi")
        assert "allowed_mentions" in payload, payload
        assert payload["allowed_mentions"]["parse"] == []

    def test_an_explicit_opt_in_still_wins(self):
        """A bot-wide deny must not make a deliberate per-send mention impossible:
        discord.py merges previous ⊕ explicit and the explicit value wins."""
        import main
        payload = _payload(prev=main.bot.allowed_mentions, content="hi",
                           allowed=discord.AllowedMentions(users=True))
        assert payload["allowed_mentions"]["parse"] == ["users"]

    def test_the_prefix_handler_has_no_local_mention_defusing_left(self):
        """The `@` -> zero-width-space replace that /end_session carried was the
        ad-hoc version of this rule; the bot-wide policy replaces it."""
        src = (REPO / "main.py").read_text(encoding="utf-8")
        assert 'replace("@", "@")' not in src


# ════════════════════════════════════════════════════════════════════════
#  §B  the command fingerprint must see what Discord actually registers
# ════════════════════════════════════════════════════════════════════════

