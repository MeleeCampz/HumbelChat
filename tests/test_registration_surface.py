"""`commands/registration.py`, named by a test.

P10 extracted this module out of `main.py`; the sweep's own coverage note is that
**no test imported it by name** — it was only ever exercised transitively, through
`import main` (which builds the real Bot and, on the shipped tree, boots a lot of
module state). These tests import the module directly and call
`register_slash_commands()` on a real `commands.Bot` tree, so the wiring is
measured where it lives.
"""
from __future__ import annotations

import discord
import pytest
from discord.ext import commands

from commands.registration import register_slash_commands


#: The whole user-facing surface, by name. Pinned deliberately: a dropped or
#: renamed wrapper is a failure here instead of a surprise in the Discord client
#: (where it looks like "the command is missing" and costs a re-registration to
#: diagnose). `botperms` is the Discord-facing name of `/perms`.
EXPECTED_COMMANDS = {
    "ai", "ai_stop", "botperms", "character", "clear_history", "end_session",
    "generate_image", "help", "item_exclude", "item_include", "item_search",
    "item_stats", "list_kb_docs", "ocr", "reindex_kb", "remind",
    "remind_next_session", "reset_rolls", "roll_items", "session_file",
    "session_info", "session_notes", "start_session", "summarize", "sync",
    "sync_kb", "translate", "upload_kb",
}


def _fresh_bot() -> commands.Bot:
    """A real Bot with a real command tree — no network, no gateway connection."""
    return commands.Bot(command_prefix="!", intents=discord.Intents.none())


def test_register_wires_the_whole_command_surface():
    bot = _fresh_bot()
    register_slash_commands(bot)
    names = {c.name for c in bot.tree.get_commands()}
    assert names == EXPECTED_COMMANDS


def test_the_character_choices_are_read_at_registration_time(monkeypatch):
    """The bug this module's docstring records: the choices must be read through
    `get_character_choices()` when the commands are wired, not captured at import
    — `load_characters()` rebinds its module global rather than mutating a list, so
    a captured value would be a stale list."""
    import commands.registration as reg

    captured: list[str] = []

    def fake_choices() -> list[dict[str, str]]:
        captured.append("called")
        return [{"name": "Sentinel", "value": "sentinel"}]

    monkeypatch.setattr(reg, "get_character_choices", fake_choices)
    bot = _fresh_bot()
    reg.register_slash_commands(bot)

    assert captured, "the choices were not read when the commands were wired"
    ai = next(c for c in bot.tree.get_commands() if c.name == "ai")
    param = next(p for p in ai.parameters if p.name == "character")
    assert [(c.name, c.value) for c in (param.choices or [])] == [("Sentinel", "sentinel")]


def test_registering_twice_is_refused_not_silently_stacked():
    """The call is once-per-process (main.py wires the tree right after the Bot is
    built). A second call must fail loudly rather than leave two handlers under one
    name — discord.py raises `CommandAlreadyRegistered`, and this pins that so a
    future re-entrant caller is caught here."""
    bot = _fresh_bot()
    register_slash_commands(bot)
    with pytest.raises(discord.app_commands.CommandAlreadyRegistered):
        register_slash_commands(bot)
    names = [c.name for c in bot.tree.get_commands()]
    assert len(names) == len(set(names)) == len(EXPECTED_COMMANDS)
