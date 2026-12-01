"""The slash-command surface, wired explicitly (P10 restructure).

main.py used to define all 28 ``@bot.tree.command`` wrappers and import each
command module INSIDE the handler body, justified in a comment as lazy imports that
avoid a circular import. Checked against the installed tree: nothing under
commands/, bot_core/, kb/, utils/ or config/ imports main at all
(bot_core/channel_delivery.py states that it deliberately does not), so there was
no cycle to avoid. What the pattern actually bought was: the command a user invoked
was the first time the process loaded its handler module (so an import error showed
up as a command failure rather than as a startup failure), and the entry point
carried 350 lines of pure delegation between the Bot object and the command layer.

The handlers live here now, with their command modules imported at module level.
main.py calls :func:`register_slash_commands` once, immediately after the Bot object
exists — the same moment the decorators used to run.
"""
from __future__ import annotations

import discord
from discord import app_commands
from discord.ext import commands

from config.characters import get_character_choices

from commands.ai_command import handle_ai_command
from commands.ai_stop_command import handle_ai_stop_command
from commands.character_commands import handle_character_command
from commands.clear_history_command import handle_clear_history_command
from commands.generate_image_command import handle_generate_image_command
from commands.help_command import handle_help_command
from commands.item_commands import (
    handle_item_exclude_command,
    handle_item_include_command,
    handle_item_reset_rolls_command,
    handle_item_search_command,
    handle_item_stats_command,
)
from commands.kb_commands import (
    handle_list_kb_docs,
    handle_reindex_kb,
    handle_sync_kb,
    handle_upload_kb,
)
from commands.perms_command import handle_botperms_command
from commands.roll_items_command import handle_roll_items_command
from commands.session_commands import (
    handle_end_session,
    handle_remind_next_session,
    handle_session_file,
    handle_session_info,
    handle_session_notes,
    handle_start_session,
)
from commands.sync_command import handle_sync_command
from commands.utility_commands import (
    handle_ocr_command,
    handle_remind_command,
    handle_summarize_command,
    handle_translate_command,
)


def register_slash_commands(bot: commands.Bot) -> None:
    """Attach this bot's slash commands to ``bot.tree``.

    Called once, from main.py, right after the Bot object is constructed. The
    character choices are built HERE rather than at module import: main.py loads
    the character registry before it calls this, and ``load_characters()`` rebinds
    its module global instead of mutating a list, so the choices have to be read
    through get_character_choices() at the moment the commands are wired (the bug
    this once fixed is what test_bot_startup.py still checks).
    """
    character_choices: list[app_commands.Choice[str]] = [
        app_commands.Choice(name=c["name"], value=c["value"])
        for c in get_character_choices()
    ]

    @bot.tree.command(name="ai", description="Send a prompt to the AI and get a reply.")
    @app_commands.choices(character=character_choices)
    async def ai_command(
        interaction: discord.Interaction,
        message: str,
        character: app_commands.Choice[str] | None = None,
    ) -> None:
        """AI chat command — delegated to commands/ai_command.py."""
        char_name = character.value if character else None
        await handle_ai_command(interaction, message, char_name)


    @bot.tree.command(
        name="ai_stop",
        description="Cancel the in-flight /ai reply in this channel (P3 #25).",
    )
    async def ai_stop_command(interaction: discord.Interaction) -> None:
        """Stop an in-flight /ai — delegated to commands/ai_stop_command.py."""
        await handle_ai_stop_command(interaction)


    @bot.tree.command(name="character", description="Manage AI character/persona settings.")
    @app_commands.describe(action="list / set / show / reset", name="Character key (e.g. System)")
    async def character_command(
        interaction: discord.Interaction,
        action: str = "list",
        name: str | None = None,
    ) -> None:
        """Switch or list characters — delegated to commands/character_commands.py."""
        await handle_character_command(interaction, action=action, name=name)


    @bot.tree.command(name="clear_history", description="Clear conversation history for this channel.")
    async def clear_history_command(interaction: discord.Interaction) -> None:
        """Clear history — delegated to commands/clear_history_command.py."""
        await handle_clear_history_command(interaction)


    @bot.tree.command(name="remind", description="Schedule a reminder for yourself.")
    @app_commands.describe(
        time_value="Amount of time (number)",
        time_unit="Unit of time (seconds, minutes, hours)",
        message="What you want to be reminded about",
    )
    async def remind_command(
        interaction: discord.Interaction,
        time_value: int,
        time_unit: str,
        message: str,
    ) -> None:
        """Schedule a reminder — delegated to commands/utility_commands.py."""
        await handle_remind_command(interaction, time_value, time_unit, message)


    @bot.tree.command(name="roll_items", description="Roll random items from an item table (with item page links).")
    @app_commands.describe(
        table="Optional table name (a CSV file in data/items/); omit to use the default table (magic_items)",
        count="How many items to roll (ignored when cr is given)",
        cr="Optional monster Challenge Rating (e.g. 4 or 1/2) — scales item count and rarities",
        rarity="Optional rarity filter for plain rolls (e.g. rare); ignored when cr is given",
        consume="When on, rolled items are marked as used and won't come up again until /reset_rolls (default: off)",
    )
    async def roll_items_command(
        interaction: discord.Interaction,
        table: str | None = None,
        count: app_commands.Range[int, 1, 25] = 3,
        cr: str | None = None,
        rarity: str | None = None,
        consume: bool = False,
    ) -> None:
        """Random item table roll — delegated to commands/roll_items_command.py."""
        await handle_roll_items_command(
            interaction, table=table, count=count, cr=cr,
            rarity=rarity, consume=consume,
        )


    @bot.tree.command(name="item_search", description="Fuzzy-search the item tables for a specific item.")
    @app_commands.describe(
        query="Item name or part of it (e.g. 'bag of holding')",
        table="Optional table to search in; omit to search all tables",
        limit="Maximum number of matches (1-25, default 10)",
    )
    async def item_search_command(
        interaction: discord.Interaction,
        query: str,
        table: str | None = None,
        limit: app_commands.Range[int, 1, 25] = 10,
    ) -> None:
        """Item lookup — delegated to commands/item_commands.py."""
        await handle_item_search_command(interaction, query=query, table=table, limit=limit)


    @bot.tree.command(name="item_stats", description="Show item counts per rarity and remaining pool size.")
    @app_commands.describe(
        table="Optional table name; omit to show all tables",
    )
    async def item_stats_command(
        interaction: discord.Interaction,
        table: str | None = None,
    ) -> None:
        """Pool stats — delegated to commands/item_commands.py."""
        await handle_item_stats_command(interaction, table=table)


    @bot.tree.command(name="reset_rolls", description="Return rolled items to the pool (one table or all).")
    @app_commands.describe(
        table="Optional table name; omit to reset every table",
    )
    async def reset_rolls_command(
        interaction: discord.Interaction,
        table: str | None = None,
    ) -> None:
        """Pool reset — delegated to commands/item_commands.py."""
        await handle_item_reset_rolls_command(interaction, table=table)


    @bot.tree.command(name="item_exclude",
                     description="Mark an item as used so it no longer comes up in consume rolls from its table.")
    @app_commands.describe(
        name="Item name (fuzzy match; emote prefixes ignored)",
        table="Optional table name; omit to search all tables",
    )
    async def item_exclude_command(
        interaction: discord.Interaction,
        name: str,
        table: str | None = None,
    ) -> None:
        """Manual pool mark — delegated to commands/item_commands.py."""
        await handle_item_exclude_command(interaction, name=name, table=table)


    @bot.tree.command(name="item_include",
                      description="Put a marked/rolled item back into the pool without resetting the whole table.")
    @app_commands.describe(
        name="Item name (fuzzy match; emote prefixes ignored)",
        table="Optional table name; omit to search all tables",
    )
    async def item_include_command(
        interaction: discord.Interaction,
        name: str,
        table: str | None = None,
    ) -> None:
        """Manual pool release — delegated to commands/item_commands.py."""
        await handle_item_include_command(interaction, name=name, table=table)


    @bot.tree.command(name="ocr", description="Extract text from an image (OCR).")
    async def ocr_command(interaction: discord.Interaction, image: discord.Attachment | None = None) -> None:
        """Vision-based OCR — delegated to commands/utility_commands.py."""
        await handle_ocr_command(interaction, image=image)


    @bot.tree.command(name="summarize", description="Summarize recent chat history or a file from a URL.")
    @app_commands.describe(file_url="Optional URL to fetch text content")
    async def summarize_command(interaction: discord.Interaction, file_url: str | None = None) -> None:
        """Summarize — delegated to commands/utility_commands.py."""
        await handle_summarize_command(interaction, file_url=file_url)


    @bot.tree.command(name="translate", description="Translate text into a target language.")
    @app_commands.describe(
        target_language="Target language (optionally with source: 'Spanish: Hello')",
        source_language="Optional source language (default: auto-detect)",
    )
    async def translate_command(
        interaction: discord.Interaction,
        target_language: str,
        source_language: str | None = None,
    ) -> None:
        """Translate — delegated to commands/utility_commands.py."""
        await handle_translate_command(interaction, target_language, source_language)


    @bot.tree.command(name="generate_image", description="Paint an image from a short prompt (whimsical storybook style).")
    @app_commands.describe(
        prompt="What to paint (short is fine — it gets expanded into a rich prompt)",
        raw="Skip the AI prompt rewrite and use your text verbatim",
        size="Optional square edge length in pixels (default 1024, max 2048)",
        dry="Dry run: do the prompt work and show the final prompt without generating",
    )
    async def generate_image_command(
        interaction: discord.Interaction,
        prompt: str,
        raw: bool = False,
        size: str | None = None,
        dry: bool = False,
    ) -> None:
        """Image generation — delegated to commands/generate_image_command.py."""
        await handle_generate_image_command(interaction, prompt=prompt, raw=raw, size=size, dry_run=dry)


    @bot.tree.command(name="upload_kb", description="Upload a file or URL into the knowledge base.")
    @app_commands.describe(
        file="File attachment to upload",
        url="URL to download and upload as a KB document",
        subfolder="Optional subfolder inside the KB directory",
    )
    async def upload_kb_command(
        interaction: discord.Interaction,
        file: discord.Attachment | None = None,
        url: str | None = None,
        subfolder: str | None = None,
    ) -> None:
        """Upload a document to the knowledge base — delegated to commands/kb_commands.py."""
        await handle_upload_kb(interaction, attachment=file, url=url, subfolder=subfolder)


    @bot.tree.command(name="list_kb_docs", description="List all documents in the knowledge base.")
    @app_commands.describe(path="Optional subfolder path to list (omit for root-level overview).")
    async def list_kb_docs_command(interaction: discord.Interaction, path: str | None = None) -> None:
        """List KB documents — delegated to commands/kb_commands.py."""
        await handle_list_kb_docs(interaction, subfolder_path=path)


    @bot.tree.command(name="reindex_kb", description="Re-index all files in the knowledge base for semantic search.")
    async def reindex_kb_command(interaction: discord.Interaction) -> None:
        """Re-index KB files — delegated to commands/kb_commands.py."""
        await handle_reindex_kb(interaction)


    @bot.tree.command(name="sync_kb", description="Re-index only new, renamed, edited or deleted KB files — unchanged files are skipped.")
    async def sync_kb_command(interaction: discord.Interaction) -> None:
        """Fast diff-based KB sync — delegated to commands/kb_commands.py."""
        await handle_sync_kb(interaction)


    @bot.tree.command(
        name="sync",
        description="Re-sync all slash commands with Discord (fixes duplicated command listings).",
    )
    async def sync_command(interaction: discord.Interaction) -> None:
        """Re-sync commands — delegated to commands/sync_command.py."""
        await handle_sync_command(interaction)


    @bot.tree.command(
        name="botperms",
        description="Diagnose channel permissions: why background posts (highlights, reminders) fail.",
    )
    @app_commands.describe(
        channel="Channel id, <#mention> or name — defaults to the channel this ran in"
    )
    async def botperms_command(
        interaction: discord.Interaction,
        channel: str | None = None,
    ) -> None:
        """Permission diagnostic — delegated to commands/perms_command.py."""
        await handle_botperms_command(interaction, channel=channel)


    @bot.tree.command(name="help", description="Show all available commands, or details for one command.")
    @app_commands.describe(command="Optional command name to show detailed usage for")
    async def help_command(interaction: discord.Interaction, command: str | None = None) -> None:
        """List commands (or one command's detail view) — delegated to commands/help_command.py."""
        await handle_help_command(interaction, command)


    @bot.tree.command(name="start_session", description="Start a new work session.")
    @app_commands.describe(name="Optional custom name for the session")
    async def start_session_command(interaction: discord.Interaction, name: str | None = None) -> None:
        """Start session — delegated to commands/session_commands.py."""
        await handle_start_session(interaction, name=name)


    @bot.tree.command(name="end_session", description="End the current session and write its recap (what happened + next steps).")
    @app_commands.describe(name="Optional new name for the session (renames it in the notes file)")
    async def end_session_command(interaction: discord.Interaction, name: str | None = None) -> None:
        """End session — delegated to commands/session_commands.py."""
        await handle_end_session(interaction, name=name)


    @bot.tree.command(
        name="remind_next_session",
        description="Queue a reminder that is delivered when the next session starts.",
    )
    @app_commands.describe(message="What you want to be reminded about at the next session start")
    async def remind_next_session_command(interaction: discord.Interaction, message: str) -> None:
        """Next-session reminder — delegated to commands/session_commands.py."""
        await handle_remind_next_session(interaction, message)


    @bot.tree.command(
        name="session_notes",
        description="Add a note or .txt/.md document to the current session.",
    )
    @app_commands.describe(note="The note text (free text)")
    @app_commands.describe(file="A .txt or .md file to add as a whole document")
    async def session_notes_command(
        interaction: discord.Interaction,
        note: str | None = None,
        file: discord.Attachment | None = None,
    ) -> None:
        """Session notes — delegated to commands/session_commands.py."""
        await handle_session_notes(interaction, note=note, file=file)


    @bot.tree.command(
        name="session_info",
        description="Show the current session's notes, uploads and transcripts.",
    )
    async def session_info_command(interaction: discord.Interaction) -> None:
        """Session info — delegated to commands/session_commands.py."""
        await handle_session_info(interaction)


    @bot.tree.command(
        name="session_file",
        description="Get an old session's full notes as a downloadable file.",
    )
    @app_commands.describe(
        session="Session number (e.g. 3) or part of its name; omit to list all sessions"
    )
    async def session_file_command(
        interaction: discord.Interaction,
        session: str | None = None,
    ) -> None:
        """Old session file — delegated to commands/session_commands.py."""
        await handle_session_file(interaction, session=session)
