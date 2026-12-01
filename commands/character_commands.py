"""Character management slash commands."""
from __future__ import annotations

import discord
# NOTE: read the registry through accessors — importing ``_CHARACTERS``
# directly binds the pre-load list (the same trap main.py's _CHAR_CHOICES
# used to hit).
from config.characters import all_characters, get_character, default_character
from bot_core import channel_delivery as cd
from bot_core.history import get_active_char_key, set_active_char_key


async def handle_character_command(
    interaction: discord.Interaction,
    action: str = "list",
    name: str | None = None,
) -> None:
    """Handle the /character slash command.

    P9 §B: every reply here is built from text the caller typed — `action`, `name`
    — and each one used to be interpolated straight into a channel message. The
    probe measured `<@123456789>` typed into `name` coming back as a live ping of
    that user, and `@everyone` typed into `action` pinging the server. The names
    now go through :func:`channel_delivery.echo` (escaped, then clamped) and every
    reply through the shared surface.
    """
    await interaction.response.defer()

    # get_active_char_key already returns the default key when nothing is
    # set per-channel, so no separate lookup loop is needed.
    active_key = get_active_char_key(interaction.guild_id, interaction.channel_id)
    current_char = get_character(active_key)

    if action == "list":
        lines = ["**Available characters:**\n"]
        for char in all_characters():
            marker = " ← current" if char.key == active_key else ""
            lines.append(f"  • `{char.key}` — display: `{char.display or char.key}`{marker}")
        await cd.reply_to_interaction(interaction, "\n".join(lines), label="/character")

    elif action == "set":
        if name is None:
            await cd.reply_to_interaction(
                interaction, "Please provide a character key: `/character set <name>`",
                label="/character",
            )
            return
        # get_character() matches by key OR display name — no second loop.
        char_obj = get_character(name)
        if char_obj is None:
            avail = ", ".join(f"`{c.key}`" for c in all_characters())
            await cd.reply_to_interaction(
                interaction,
                f"Unknown character ``{cd.echo(name, 120)}``. Available: {avail}",
                label="/character",
            )
            return
        if interaction.guild_id is None or interaction.channel_id is None:
            await cd.reply_to_interaction(
                interaction,
                "⚠️ Character selection is stored per server channel, so it can't be saved in a DM.",
                label="/character",
            )
            return
        set_active_char_key(interaction.guild_id, interaction.channel_id, char_obj.key)
        await cd.reply_to_interaction(
            interaction,
            f"Switched to **{cd.echo(char_obj.display, 120)}** "
            f"(model: ``{cd.echo(char_obj.model or '(none set)', 120)}``)",
            label="/character",
        )

    elif action == "show":
        display = current_char.display if current_char else "Default"
        model = current_char.model if current_char else "(not set)"
        await cd.reply_to_interaction(
            interaction,
            f"**Current character:** `{cd.echo(display, 120)}`\n"
            f"**Model:** ``{cd.echo(model, 120)}``",
            label="/character",
        )

    elif action == "reset":
        if interaction.guild_id is None or interaction.channel_id is None:
            await cd.reply_to_interaction(
                interaction,
                "⚠️ Character selection is stored per server channel, so it can't be saved in a DM.",
                label="/character",
            )
            return
        set_active_char_key(interaction.guild_id, interaction.channel_id, default_character().key)
        default_name = default_character().display or "Default"
        await cd.reply_to_interaction(
            interaction,
            f"Reverted to default character: **{cd.echo(default_name, 120)}**",
            label="/character",
        )

    else:
        await cd.reply_to_interaction(
            interaction,
            f"Unknown action ``{cd.echo(action, 120)}``. Use: list, set, show, reset.",
            label="/character",
        )
