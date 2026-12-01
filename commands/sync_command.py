"""Slash command handler for /sync — purges stale commands and re-syncs.

The real work lives in :mod:`bot_core.command_sync`. The key insight (the reason
``/sync`` used to appear to do nothing): ``Tree.sync()`` only *upserts* and
``Tree.clear_commands()`` only clears the *local* cache — neither can remove a
registration from Discord. This handler instead deletes the stale registrations
(directly answering "are they registered two times?" → yes, and here's the fix).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import discord

from bot_core import channel_delivery as cd
from bot_core import command_sync

if TYPE_CHECKING:  # pragma: no cover - typing only
    from discord.ext.commands import Bot

log = logging.getLogger("bot.commands.sync_command")


async def _notify_channel(interaction: discord.Interaction, message: str) -> None:
    """Best-effort channel fallback for when the interaction webhook is gone."""
    if await cd.post_outside_interaction(interaction, message, label="/sync"):
        return
    log.warning("/sync: no usable delivery path for expired interaction")


async def handle_sync_command(interaction: discord.Interaction) -> None:
    """Purge stale/duplicate command registrations and re-register the current set.

    - Deletes every **guild-scoped** command (this bot is global-only, so any
      per-guild registration is a stale leftover that causes duplicate listings).
    - Re-syncs (upserts) the current **global** command set.
    - Deletes any stale **global** command no longer present in the code.
    """
    try:
        await interaction.response.defer()
    except discord.NotFound:
        # The interaction webhook expired before we could defer (dispatch was
        # >3 s late — e.g. the event loop was busy during startup). A deferred
        # response is impossible now; tell the user in the channel and bail out.
        log.warning("/sync: interaction expired before defer — falling back to channel message")
        await _notify_channel(
            interaction,
            "⚠️ That `/sync` timed out while the bot was busy. Please try again.",
        )
        return
    # interaction.client is the live bot (a commands.Bot at runtime); the stubs
    # only expose .tree on Bot, so narrow it for the call.
    client = cast("Bot", interaction.client)

    try:
        report = await command_sync.sync_commands(client)
    except Exception as e:  # noqa: BLE001 - report any failure to the user
        log.exception("Command sync failed")
        # §D: this is the operator's diagnostic command, so the channel does need
        # more than a class name — but not the transport's full body, which for a
        # discord.py HTTP failure quotes the request payload it rejected. The
        # traceback is above; the reply gets the class plus a clamped first line.
        await cd.reply_to_interaction(
            interaction,
            f"❌ **Sync failed:** {cd.error_phrase(e)} — the full reason is in the bot log.",
            label="/sync",
        )
        return

    # A failed global upload (invalid payload — e.g. a description over 100
    # characters) means NOTHING was registered; never report that as success.
    if report.get("error"):
        # The offending text here is Discord's own complaint about THIS bot's
        # command definitions — the operator needs it to fix them — so it is shown
        # rather than reduced to a class name. Escaped, clamped, and logged whole:
        # it arrives as a Discord HTTPException body and §C applies to it too.
        log.error("/sync: command sync failed: %s", report["error"])
        await cd.reply_to_interaction(
            interaction,
            "❌ **Command sync FAILED — commands were NOT updated.**\n\n"
            f"{cd.echo(report['error'], 800)}\n\n"
            "Fix the offending command in the code (check names/descriptions "
            "against Discord's limits), then restart the bot or run `/sync` again.",
            label="/sync",
        )
        return

    removed = [
        f"  • `{cd.echo(n, 120)}`"
        for _, names in report.get("guild_names", [])
        for n in names
    ]
    stale_global = list(report.get("global_deleted", []))

    lines: list[str] = []
    if removed:
        lines.append(f"🧹 Removed {len(removed)} stale guild-scoped command(s):")
        lines.extend(removed)
    if stale_global:
        lines.append(f"🧹 Removed {len(stale_global)} stale global command(s): "
                     + ", ".join(f"`{n}`" for n in stale_global))
    if not removed and not stale_global:
        lines.append("No stale or duplicate commands found — registrations already clean.")

    body = (
        "✅ **Commands synced.**\n\n"
        "Stale/duplicate registrations were removed from Discord and the current "
        "command set was re-registered globally:\n"
        + "\n".join(lines)
        + "\n\n"
        "If a command still looks duplicated in the `/` menu, Discord's client-side "
        "cache can take a few minutes to refresh. Run `/sync` again if needed."
    )
    log.info("Command sync by %s (ID: %s): removed guild=%s global=%s",
             interaction.user, interaction.user.id,
             report.get("guild_names"), stale_global)
    # §A/§C: a purge of many stale registrations builds a list longer than one
    # message. This used to be one unbounded followup.send — Discord 400s it, and
    # the /sync that had just cleaned the registrations reported nothing.
    await cd.reply_to_interaction(interaction, body, label="/sync")
