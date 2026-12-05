"""The last-resort answer when a slash command fails (P1 #11, P10 §D/§H).

Extracted from main.py by the P10 restructure. Nothing here is bot-specific except
the one thing that has to be said in words — main.py calls :func:`install` with the
live bot, which is what registers :func:`on_app_command_error` as
``bot.tree.on_error``.

The rule this module exists to enforce: a command failure is logged in full and
answered in public with the least revealing sentence that is still actionable —
and when the interaction can no longer be answered at all, the same sentence
arrives as an ordinary channel post instead of vanishing.
"""
from __future__ import annotations

import logging

import discord
import discord.app_commands as app_commands

from bot_core import channel_delivery

# The entry point's logger, deliberately: main.py configures this logger's handlers
# and sets propagate=False, so a child name here would swallow the reports.
log = logging.getLogger("bot")

#: Discord error codes that mean "this interaction can never be answered any
# more", as opposed to "this particular send was refused": 10015 Unknown
# Webhook (the dispatch was >3 s late during startup, so no webhook was ever
# handed out) and 50027 Invalid Webhook Token (the follow-up token expired —
# Discord invalidates it 15 minutes after the interaction is CREATED, not 15
# minutes after the last send, which is what a slow command runs into).
_WEBHOOK_DEAD_CODES = {10015, 50027}


def _webhook_is_dead(exc: discord.HTTPException) -> bool:
    """Can this interaction still be answered at all?

    ``True`` for the shapes that mean the interaction's webhook is gone or
    expired: :class:`discord.NotFound` (10015) and 401 / 50027.  ``False`` for
    a 403 (the bot may not post in this channel — a channel message would fail
    for the same reason) or a 429 (rate limited — the webhook is fine), so the
    fallback never buys a second failure log line.
    """
    if isinstance(exc, discord.NotFound):
        return True
    if getattr(exc, "code", None) in _WEBHOOK_DEAD_CODES:
        return True
    return getattr(exc, "status", None) in (401, 404)


async def _post_error_to_channel(interaction: discord.Interaction, user_msg: str) -> None:
    """Last-resort delivery: an ordinary channel message, which has no
    interaction-token window at all.

    Ephemeral is not possible on this path, so the command and the invoking
    user are named in the text — in a shared channel a bare "⚠️ That command
    failed." says nothing about who or what it is about.  Resolution mirrors
    :mod:`bot_core.channel_delivery`: cached channel object first, REST lookup
    second (a channel missing from the local cache is still postable).
    """
    text = user_msg
    cmd = getattr(interaction, "command", None)
    name = getattr(cmd, "name", None)
    if isinstance(name, str) and name:
        # cd.echo, not the raw value: this is an ordinary public channel post, so
        # anything interpolated into it travels with no ephemeral protection.
        text += f" (`/{channel_delivery.echo(name, 60)}`)"
    user = getattr(interaction, "user", None)
    display = getattr(user, "display_name", None)
    if isinstance(display, str) and display:
        # A display name is USER text. It used to be interpolated verbatim, so a
        # name of '<@123456789> Humbel' made this last-resort post ping that
        # account in the open channel (P10 §H).
        text += f" — for {channel_delivery.echo(display)}"

    # Same delivery path as /end_session's recap: cached channel object, then the
    # REST fallback, forum parents named rather than crashed on, and never raises
    # (this handler is the last resort — a raise here would swallow the report).
    await channel_delivery.post_outside_interaction(interaction, text,
                                                    label="on_app_command_error")


async def on_app_command_error(
    interaction: discord.Interaction,
    error: app_commands.AppCommandError,
) -> None:
    """P1 #11: global error handler for application (slash) commands.

    Without this, any unhandled exception in a command body surfaces in
    Discord as the generic "Application command failed" popup with no log
    trail. ``bot.tree.on_error`` is invoked for every top-level command
    failure (``_from_interaction`` catches it, wrapping non-``AppCommandError``
    exceptions into ``CommandInvokeError``) — see ``discord.app_commands.tree``.
    We log the full traceback and send a short, friendly *ephemeral* follow-up
    so only the invoking user sees it — or, when that interaction can no longer
    be answered at all (its webhook is unknown or its token expired), the same
    message as an ordinary channel post: see :func:`_webhook_is_dead` and
    :func:`_post_error_to_channel`.
    """
    cmd = getattr(interaction, "command", None)
    log.error(
        "Application command %r failed with %s: %s", getattr(cmd, "name", "?"),
        type(error).__name__, error,
        exc_info=error,
    )

    # Derive a user-facing message. ``CommandInvokeError`` carries the *real*
    # exception in ``.original`` (and as ``__cause__``), so we can name the
    # original cause without leaking a raw traceback.
    original = getattr(error, "original", None) or error
    if isinstance(error, app_commands.CommandSignatureMismatch):
        user_msg = "⚠️ The bot ran into an internal error on that command. Please try again — and let the owner know if it keeps happening."
    elif isinstance(error, app_commands.CommandNotFound):
        # The one failure here whose cause is actually known (P10 §D). Discord can
        # still offer a slash command this code no longer defines — a command that
        # was renamed or removed, a menu left over from another build — and the
        # installed path (Tree._call raises CommandNotFound at tree.py:1174/1189/1219,
        # Tree._dispatch_error calls tree.on_error) delivered it with the generic
        # "That command failed. Please try again.", which sends the user to retry a
        # thing that can never work. `name`/`parents` come from Discord's payload,
        # so they go through echo().
        wanted = getattr(error, "name", None) or "?"
        parents = [p for p in (getattr(error, "parents", None) or []) if isinstance(p, str)]
        path = " ".join(parents + [wanted])
        user_msg = (
            f"⚠️ `/{channel_delivery.echo(path, 80)}` is not a command this bot has "
            "any more — its entry in the menu is stale. An owner can run /sync to "
            "rebuild the menu."
        )
    elif isinstance(error, app_commands.CheckFailure):
        user_msg = "⚠️ You don't have permission to use this command."
    elif isinstance(error, app_commands.CommandInvokeError):
        log.error("Command failed: %s", original, exc_info=original)
        user_msg = "⚠️ That command failed. Please try again."
    else:
        log.error("Unhandled command error: %s", error, exc_info=error)
        user_msg = "⚠️ That command failed. Please try again."

    # Best-effort: this handler may run after the interaction already responded
    # (deferred → followed up) or not.  Try the primary response first, then a
    # follow-up, then a plain channel message when the interaction webhook can
    # no longer answer at all, so the user still sees *something*.
    try:
        if not interaction.response.is_done():
            await interaction.response.send_message(user_msg, ephemeral=True)
            return
    except Exception as exc:
        # The primary (deferred-response) path refused; fall through to the
        # follow-up/channel ladder below. Debug: this is also how an interaction
        # that was already answered looks.
        log.debug("app_command_errors: primary response unavailable: %r", exc)
    webhook_dead = False
    try:
        await interaction.followup.send(user_msg, ephemeral=True)
    except discord.HTTPException as e:
        if not _webhook_is_dead(e):
            log.warning("on_app_command_error: follow-up send failed: %s", e)
            return
        webhook_dead = True
        log.warning("on_app_command_error: interaction webhook can no longer answer (code %s); falling back to a channel message",
                    getattr(e, "code", None))
    except Exception as e:  # pragma: no cover - purely defensive
        log.warning("on_app_command_error: follow-up send failed: %s", e)
        return
    if webhook_dead:
        await _post_error_to_channel(interaction, user_msg)


def install(bot: object) -> None:
    """Register :func:`on_app_command_error` as this bot's tree error handler.

    ``bot.tree.error`` is the decorator the entry point used to apply in place; said
    as a call it is visible from the module that owns the handler.
    """
    bot.tree.error(on_app_command_error)  # type: ignore[attr-defined]
