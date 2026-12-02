"""Shared doubles for discord-ai-bot tests: ONE interaction, with Discord's rules inside it.

WHY THIS FILE EXISTS

Nine test files had grown their own private interaction factory — `make_ix`,
`_make_ix`, `_ix`, `make_interaction`, `_build_ix`, `fake_interaction`,
`Interaction()` — each a MagicMock with a couple of async methods bolted on, or
the plain `Interaction` class below. They had drifted apart in exactly the places
that decide what a test can see at all:

* **Only one of them enforced Discord's 2000-character ceiling on a reply body**
  (tests/test_p9_reply_surface.py). Everywhere else a command that built a
  2023-character message was recorded happily and the test went green; in
  production the same command gets `400 Invalid Form Body`.
* **`ix.response.is_done()` on the conftest double returned a MagicMock** — truthy
  — so every test built on it was exercising the "token already used, fall back
  to followup" branch whether or not that was the branch under test, and the
  "not yet responded" branch went unmeasured.
* **`ix.response.send_message` after a `defer()` was accepted**, and a test could
  answer the same interaction twice. Discord answers an interaction once; the
  commands that get this wrong (`response.send_message` on a deferred
  interaction) were being praised by the doubles that let them through.
* None of them recorded `allowed_mentions`, so "this reply cannot ping @everyone"
  was assertable only in the one file that had bothered to wire it.
* The one limit-checking double raised `discord.HTTPException("…")` with ONE
  argument; discord.py 2.7 takes `(response, message)` — so its check would have
  raised TypeError instead of reporting, and no green run had ever reached it.

Both shapes are kept because tests genuinely need both — some assert with the
Mock API (`ix.response.defer.assert_awaited()`), some want a plain object — but
there is now ONE fidelity core (`Response`, `Followup`, the limit checks) behind
both.

`conftest._build_ix` / the `ix` fixture delegate to `mock_interaction` here.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord

from bot_core import channel_delivery as cd

#: Discord's own numbers, read from the delivery layer that already declares them.
TEXT_CHARS = cd.MESSAGE_TEXT_CHARS
EMBED_TITLE_CHARS = 256
EMBED_FIELD_VALUE_CHARS = 1024
EMBED_MAX_FIELDS = 25
EMBEDS_PER_MESSAGE = 10

#: RFC 5737 TEST-NET-3: a documentation address that is never a real host.
TEST_NET_IP = "203.0.113.7"


class LimitViolation(AssertionError):
    """The double refused a body: Discord would have answered 400."""


def _http_401() -> Any:
    resp = MagicMock(name="http-response")
    resp.status = 401
    resp.reason = "Unauthorized"
    return resp


def discord_error(message: str) -> discord.HTTPException:
    """A HTTPException built the way discord.py 2.7 builds one: (response, message)."""
    resp = MagicMock(name="http-response")
    resp.status = 400
    resp.reason = "Bad Request"
    return discord.HTTPException(resp, message)


def check_text(where: str, content: Any, violations: list[str]) -> None:
    if isinstance(content, str) and len(content) > TEXT_CHARS:
        violations.append(f"{where}: {len(content)} chars")
        raise discord_error(
            f"{where}: a {len(content)}-character body exceeds Discord's "
            f"{TEXT_CHARS}-character limit")


def check_embeds(where: str, embeds: Any, violations: list[str]) -> None:
    if not embeds:
        return
    if not isinstance(embeds, (list, tuple)):
        embeds = [embeds]
    if len(embeds) > EMBEDS_PER_MESSAGE:
        violations.append(f"{where}: {len(embeds)} embeds")
        raise discord_error(
            f"{where}: {len(embeds)} embeds exceeds Discord's "
            f"{EMBEDS_PER_MESSAGE} per message")
    for i, embed in enumerate(embeds):
        title = getattr(embed, "title", None)
        if isinstance(title, str) and len(title) > EMBED_TITLE_CHARS:
            violations.append(f"{where} embed[{i}].title: {len(title)} chars")
            raise discord_error(
                f"{where} embed[{i}].title is {len(title)} characters; "
                f"Discord allows {EMBED_TITLE_CHARS}")
        fields = getattr(embed, "fields", None)
        if isinstance(fields, (list, tuple)):
            if len(fields) > EMBED_MAX_FIELDS:
                violations.append(f"{where} embed[{i}]: {len(fields)} fields")
                raise discord_error(
                    f"{where} embed[{i}] carries {len(fields)} fields; "
                    f"Discord allows {EMBED_MAX_FIELDS}")
            for j, field in enumerate(fields):
                value = getattr(field, "value", None)
                if isinstance(value, str) and len(value) > EMBED_FIELD_VALUE_CHARS:
                    violations.append(
                        f"{where} embed[{i}].fields[{j}].value: {len(value)} chars")
                    raise discord_error(
                        f"{where} embed[{i}].fields[{j}].value is {len(value)} "
                        f"characters; Discord allows {EMBED_FIELD_VALUE_CHARS}")


class MockMessage:
    """Stand-in for a sent discord.Message: awaitable edit/delete + records.

    Progress-message patterns (e.g. #70 /reindex_kb, /generate_image) do
    ``msg = await interaction.followup.send(...)`` and later
    ``await msg.edit(content=...)`` / ``await msg.delete()``.
    """

    def __init__(self, content: Any):
        self.content = str(content)
        self.edits: list[str] = []
        self.deleted = False

    async def edit(self, content: Any = None, **kwargs: Any) -> None:
        if content is not None:
            self.content = str(content)
            self.edits.append(str(content))

    async def delete(self) -> None:
        self.deleted = True


class _Delivery:
    """What "sending" means here: record, and refuse what Discord would refuse."""

    def __init__(self, sent: list[str], violations: list[str],
                 mentions: list[Any]) -> None:
        self._sent = sent
        self._violations = violations
        self._mentions = mentions
        #: Every send with its kwargs — `ephemeral`, `view`, `allowed_mentions`.
        self._calls: list[dict[str, Any]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._calls

    def _record(self, where: str, content: Any, kwargs: dict[str, Any]) -> None:
        check_text(where, content, self._violations)
        check_embeds(where, kwargs.get("embeds"), self._violations)
        if "allowed_mentions" in kwargs:
            self._mentions.append(kwargs["allowed_mentions"])
        self._sent.append(str(content))
        self._calls.append({"content": content, **kwargs})


class Followup(_Delivery):
    """A follow-up sender: `send` returns a message with awaitable edit/delete.

    Reaching for `followup` is what a command MUST do after `response.defer()`
    or once the interaction is answered — that is the whole point of the
    `already answered` guard on `Response` below.
    """

    def __init__(self, sent: list[str], violations: list[str],
                 mentions: list[Any], *, response: Response | None = None) -> None:
        super().__init__(sent, violations, mentions)
        self.messages: list[MockMessage] = []
        self._response = response

    def _expired(self) -> bool:
        return bool(self._response is not None and self._response.expired)

    def _dead_reason(self) -> str:
        return getattr(self._response, "_dead_reason", "Invalid Webhook Token")

    async def send(self, content: Any = "", **kwargs: Any) -> MockMessage:
        if self._expired():
            raise discord.NotFound(_http_401(), self._dead_reason())
        self._record("interaction.followup.send", content, kwargs)
        msg = MockMessage(content)
        self.messages.append(msg)
        return msg

    async def edit(self, message_id: Any = None, *, content: Any = "",
                   **kwargs: Any) -> MockMessage:
        self._record("interaction.followup.edit", content, kwargs)
        msg = MockMessage(content)
        self.messages.append(msg)
        return msg


class Response(_Delivery):
    """`interaction.response` with a real notion of "already answered".

    `responded=True`  — a message has already been sent on this interaction.
    `deferred=True`   — the interaction was deferred; `send_message` from here
                        on is a Discord error, output must go through `followup`.
    `expired=True`    — the 15-minute token window has closed; delivery must
                        fall back to the channel.

    Before this, every test built on the conftest double answered the
    "already answered" branch by accident, because `is_done()` on a MagicMock is
    truthy.
    """

    def __init__(self, sent: list[str], violations: list[str], mentions: list[Any],
                 *, responded: bool = False, deferred: bool = False,
                 expired: bool = False) -> None:
        super().__init__(sent, violations, mentions)
        self.responded = responded
        self.deferred = deferred
        self.expired = expired
        self.deferred_called = False

    def is_done(self) -> bool:
        return self.responded or self.deferred

    def is_expired(self) -> bool:
        return self.expired

    def mark_done(self) -> None:
        self.responded = True

    def kill_token(self, reason: str = "Invalid Webhook Token") -> None:
        """Close the 15-minute window: every interaction-path send now 404s.

        The honest way to model "the command outlived its token" (a long /image
        paint, a recap that took 20 minutes) instead of the shortcut the old
        doubles used, which was to mark the interaction answered up front and
        then let the command call `defer()` on it anyway.
        """
        self.expired = True
        self._dead_reason = reason

    async def defer(self, **kwargs: Any) -> None:
        """Discord.py: show a typing indicator, then answer via `followup`."""
        if self.responded:
            raise discord_error(
                "interaction.response.defer: a message was already sent on this "
                "interaction; only a follow-up can carry anything now")
        if self.expired:
            raise discord.NotFound(_http_401(), self._dead_reason)
        # Re-deferring an already-deferred interaction is tolerated here. discord.py
        # would raise 400 "Interaction has already been acknowledged"; the guard
        # kept is the one that matters for this suite — you cannot defer after
        # ANSWERING, and that is the mistake that loses a command its reply.
        self.deferred_called = True
        self.deferred = True

    async def send_message(self, content: Any = "", **kwargs: Any) -> None:
        """Direct (non-deferred) response — one per interaction, like Discord."""
        if self.expired:
            raise discord.NotFound(_http_401(), self._dead_reason)
        if self.is_done():
            raise discord_error(
                "interaction.response.send_message: this interaction was already "
                "answered; output must go through interaction.followup")
        self._record("interaction.response.send_message", content, kwargs)
        self.responded = True


class MockChannel(_Delivery):
    """A text channel with a limit-checked `send` (the outside-the-token path)."""

    def __init__(self, sent: list[str], violations: list[str], mentions: list[Any],
                 *, send_error: Exception | None = None,
                 id: int = 869602082552954973, name: str = "session-log") -> None:
        super().__init__(sent, violations, mentions)
        self.id = id
        self.name = name
        self._send_error = send_error
        self.send = AsyncMock(name="channel.send", side_effect=self._send)
        self.edit = AsyncMock(name="channel.edit")
        self.fetch_message = AsyncMock(name="channel.fetch_message",
                                       return_value=None)

    async def _send(self, content: Any = "", **kwargs: Any) -> MagicMock:
        self._record("channel.send", content, kwargs)
        if self._send_error is not None:
            raise self._send_error
        return MagicMock()


class Interaction:
    """A mock interaction whose response/followup/channel behave like Discord's.

    The Response and Followup share the SAME `_sent` list, so whichever API path
    a command takes, its output lands in `ix._sent` for assertions. Also
    recorded: `_violations` (Discord rules the command attempted to break) and
    `_mentions` (the `allowed_mentions` objects it was handed).

    Usage::

        ix = Interaction(guild_id=123456, channel_id=789012)
        await ix.response.send_message("hello", ephemeral=True)
        assert "hello" in ix._sent

    A test that runs the same handler twice is describing TWO interactions —
    Discord never hands one interaction to a handler twice — so call
    `ix._fresh_response()` between the calls.
    """

    def __init__(self, *, responded: bool = False, deferred: bool = False,
                 expired: bool = False, channel: Any = ...,
                 channel_send_error: Exception | None = None, **attrs: Any) -> None:
        self._sent: list[str] = []
        self._violations: list[str] = []
        self._mentions: list[Any] = []
        self.id = 1
        self.command = MagicMock(name="command")
        self.command.name = "probe"
        self.user = MagicMock(name="user")
        self.user.id = 7
        self.user.display_name = "Tester"
        self.guild = MagicMock(name="guild")
        self.guild.id = 11
        self.guild.name = "Humblewood"
        self.channel_id = 55
        self._channel_send_error = channel_send_error
        self.channel = (self._new_channel() if channel is ... else channel)
        self._fresh_response(responded=responded, deferred=deferred, expired=expired)
        for k, v in attrs.items():
            setattr(self, k, v)

    def _new_channel(self) -> MockChannel:
        return MockChannel(self._sent, self._violations, self._mentions,
                           send_error=self._channel_send_error)

    def _fresh_response(self, *, responded: bool = False, deferred: bool = False,
                        expired: bool = False) -> None:
        """Re-arm the response state: the same handler, a NEW interaction."""
        self.response = Response(self._sent, self._violations, self._mentions,
                                 responded=responded, deferred=deferred,
                                 expired=expired)
        self.followup = Followup(self._sent, self._violations, self._mentions,
                                 response=self.response)

    def __await__(self):  # a few call sites await the interaction itself
        async def _self() -> "Interaction":
            return self
        return _self().__await__()


def make_interaction(**attrs: Any) -> Interaction:
    """Convenience constructor for the plain-object double."""
    return Interaction(**attrs)


def mock_interaction(**attrs: Any) -> MagicMock:
    """The same double inside a MagicMock shell, for tests that assert with the
    Mock API (`ix.response.defer.assert_awaited()`).

    The behaviour is the shared `Response` / `Followup` / `MockChannel` above —
    only the attribute surface is mockable, so a `getattr(ix, "whatever")` in
    command code still returns a Mock instead of AttributeError. Anything else a
    command reaches for stays an auto-created Mock child.
    """
    ix = Interaction(**attrs)
    shell = MagicMock(name="interaction")

    def _wire() -> None:
        for name in ("id", "command", "user", "guild", "channel", "channel_id",
                     "_sent", "_violations", "_mentions"):
            setattr(shell, name, getattr(ix, name))
        shell.response = ix.response
        shell.followup = ix.followup
        # Mock-API surface on the pieces tests assert against, still running the
        # real logic.
        shell.response.defer = AsyncMock(name="defer", side_effect=ix.response.defer)
        shell.response.send_message = AsyncMock(name="send_message",
                                                side_effect=ix.response.send_message)
        shell.response.is_done = ix.response.is_done
        shell.response.is_expired = ix.response.is_expired
        shell.followup.send = AsyncMock(name="followup.send", side_effect=ix.followup.send)
        shell.followup.edit = AsyncMock(name="followup.edit", side_effect=ix.followup.edit)
        # Names the command tests assert on: the per-sender call logs.
        shell._response = ix.response
        shell._followup = ix.followup
        shell.response_calls = ix.response.calls
        shell.followup_calls = ix.followup.calls
        shell.violations = ix._violations
        shell._kill_token = ix.response.kill_token

    def _fresh(**kw: Any) -> None:
        """Re-arm BOTH the inner double and the shell that mirrors it."""
        ix._fresh_response(**kw)
        _wire()

    _wire()
    # A stand-in bot object, NOT registered with channel_delivery: a test that
    # needs a "logged in" bot for a fallback path registers it itself and puts
    # the slot back afterwards.
    shell._bot = MagicMock(name="bot")
    shell._bot.user = MagicMock(name="bot.user")
    for extra in ("guild_id", "application_id", "locale", "app_permissions",
                  "permissions"):
        setattr(shell, extra, 0)
    shell._fresh_response = _fresh
    return shell
