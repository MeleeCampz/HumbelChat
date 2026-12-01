"""Main entry point for the Discord AI bot.

Wires everything together: bot setup, event handlers, slash command
registrations, character loading, and startup logic.
"""
from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import Any
from dotenv import load_dotenv

load_dotenv()

import discord
from discord.ext import commands
import discord.app_commands as app_commands

from config.settings import (
    BOT_PREFIX,
    CONTEXTUAL_BACKGROUND_FILL,
    CONTEXTUAL_FILL_BATCH_PAUSE_S,
    CONTEXTUAL_FILL_INITIAL_DELAY_S,
    CONTEXTUAL_FILL_MAX_ROUNDS,
    CONTEXTUAL_FILL_RECHECK_S,
    CONTEXTUAL_FILL_RETRY_S,
    KB_PATH,
    CHARACTERS_FILE,
    INFER_URL,
    DEFAULT_MODEL,
    DISCORD_TOKEN,
    CHAT_HISTORY_RESET,
    BOT_SHUTDOWN_DRAIN_S,
)
from config.characters import load_characters, default_character, get_character_choices
from bot_core.ai_runs import clear_run
from bot_core import channel_delivery
from commands.ai_command import (
    notify_if_queued,
    resolve_turn_character,
    run_ai_turn,
    start_typing,
)
from bot_core.health import start_backend_health_probe
from bot_core.reminders import rearm_pending_reminders
from utils.background_tasks import spawn_tracked_task
from utils.kb_utils import log_top_kb_files

# ── Logging setup ───────────────────────────────────────────────────────
# Handlers are attached to the "bot" logger (not root) and the bot hierarchy
# does not propagate, so every record is emitted exactly once. This fixes the
# duplicate-line symptom where the console handler and discord's own logging
# both bubbled records up to the root logger (see code review §2.6).
_NO_FILE_LOGS = os.environ.get("BOT_NO_LOG_FILES") == "1"

log = logging.getLogger("bot")
log.propagate = False


def _configure_discord_logger(dev_handler: logging.Handler | None = None) -> None:
    """Configure the discord.py logger (P3 #34).

    The discord logger is kept console-only and stop-propagating. Its level is
    driven by ``BOT_DISCORD_LOG_LEVEL`` **in both** file and console-only modes
    — previously the level (and the whole config) lived inside the file-logging
    branch, so ``BOT_DISCORD_LOG_LEVEL`` was silently ignored when
    ``BOT_NO_LOG_FILES=1``. A ``dev_handler`` (dev.log) is attached only when a
    file logger is present.
    """
    _discord_logger = logging.getLogger("discord")
    _discord_logger.handlers.clear()
    _discord_logger.addHandler(logging.StreamHandler(sys.stdout))
    _discord_console_level = os.environ.get("BOT_DISCORD_LOG_LEVEL", "INFO")
    _resolved = getattr(logging, str(_discord_console_level).strip().upper(), None)
    if not isinstance(_resolved, int):
        # P10 §I: 'BOT_DISCORD_LOG_LEVEL=infd' used to fall back to INFO with no
        # word said, so an operator who set DEBUG and saw nothing had no clue the
        # name was misspelled. A rejected knob is a loud knob.
        log.warning(
            "BOT_DISCORD_LOG_LEVEL=%r is not a logging level (DEBUG/INFO/WARNING/...); "
            "using INFO for the discord.py logger.",
            _discord_console_level,
        )
        _resolved = logging.INFO
    _discord_logger.setLevel(_resolved)
    if dev_handler is not None:
        _discord_logger.addHandler(dev_handler)
    _discord_logger.propagate = False


if _NO_FILE_LOGS:
    # Tests / minimal environments: console-only output, no log files.
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.INFO)
    # P3 #34: still honour BOT_DISCORD_LOG_LEVEL in console-only mode.
    _configure_discord_logger()
else:
    LOG_DIR = pathlib.Path(__file__).resolve().parent / "logs"
    LOG_DIR.mkdir(exist_ok=True)

    log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_formatter)

    bot_log = RotatingFileHandler(
        LOG_DIR / "bot.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    bot_log.setLevel(logging.INFO)
    bot_log.setFormatter(log_formatter)

    dev_log = RotatingFileHandler(
        LOG_DIR / "dev.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    dev_log.setLevel(logging.DEBUG)
    dev_log.setFormatter(log_formatter)

    log.addHandler(console_handler)
    log.addHandler(bot_log)
    log.addHandler(dev_log)
    # Logger level DEBUG (not INFO): the logger gates records BEFORE handler
    # levels, so an INFO logger silently dropped every DEBUG record and
    # dev.log's DEBUG handler level was dead config (#66 shipped this way —
    # zero [DEBUG] lines in a full day of logs). console_handler + bot_log
    # stay at their own INFO level; only dev.log receives DEBUG.
    log.setLevel(logging.DEBUG)

    _configure_discord_logger(dev_handler=dev_log)

    # The knowledge-base modules log under their own top-level "kb" namespace
    # (kb.index, kb.embedder, kb.retrievers, ...). Attach the same handlers so
    # index-build / embedding failures land in bot.log and dev.log instead of
    # only flashing past on the console via Python's last-resort handler.
    _kb_logger = logging.getLogger("kb")
    _kb_logger.handlers.clear()
    _kb_logger.addHandler(console_handler)
    _kb_logger.addHandler(bot_log)
    _kb_logger.addHandler(dev_log)
    _kb_logger.setLevel(logging.DEBUG)

    # bot_core modules log under their own top-level "bot_core" namespace
    # (e.g. bot_core.roll_buttons) — same treatment as "kb". Without this,
    # roll-button rehydrate failures were invisible in every log.
    _bot_core_logger = logging.getLogger("bot_core")
    _bot_core_logger.handlers.clear()
    _bot_core_logger.addHandler(console_handler)
    _bot_core_logger.addHandler(bot_log)
    _bot_core_logger.addHandler(dev_log)
    _bot_core_logger.setLevel(logging.DEBUG)


# ── Intents ─────────────────────────────────────────────────────────────
# P3 #33: the bot only serves *guild* prefix commands and slash commands — it
# never handles DM (non-guild) messages — so the deprecated ``messages`` intent
# is not set. ``guild_messages`` + ``message_content`` are enough for the
# prefix path; ``guilds`` for command state. (Discord has deprecated the
# legacy non-guild ``messages`` intent, and it only matters if you add DM
# support later.)
INTENTS = discord.Intents.default()
INTENTS.guilds = True
INTENTS.guild_messages = True
INTENTS.message_content = True

# ── Character loading ───────────────────────────────────────────────────
load_characters(CHARACTERS_FILE)

def bootstrap_state() -> None:
    """Restore persisted state — conversation history, then session state (P10 §G).

    This used to run at import time, which made `import main` a state-mutating act.
    CHAT_HISTORY_RESET is an operator's one-shot switch, but any import of the
    module consumed it, and tests/conftest.py imports main from an autouse fixture:
    measured, `python -c 'import main'` with the flag set rewrote data/history.json
    from two stored turns down to an empty history. Importing main now reads nothing
    and writes nothing; the restore runs when the operator starts the bot, before the
    gateway connects, so no command can ever run against un-restored state.
    """
    # Restore conversation history + active-character selections from disk.
    # §debt: CHAT_HISTORY_RESET ("clear"/1/true/yes) is now actually consumed —
    # it used to be parsed in settings but never read anywhere.
    from bot_core.history import load_persisted, reset_all_history
    load_persisted()
    if CHAT_HISTORY_RESET:
        log.info("CHAT_HISTORY_RESET set — wiping all stored conversation history.")
        reset_all_history()

    # Restore session state (active session + queued next-session reminders).
    # Nothing to re-arm — reminders fire from the /start_session handler.  A
    # session that was active when the bot last stopped is resumed here (crash
    # recovery, #28); its RAG re-index runs later in on_ready.
    from bot_core.sessions import load_persisted as load_sessions
    load_sessions()

# Built *after* load_characters() so the choices reflect the actual registry.
# Reading via get_character_choices() also avoids the import-by-value trap
# (``load_characters`` rebinds the module global instead of mutating the
# originally-imported list in place).
_CHAR_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name=c["name"], value=c["value"])
    for c in get_character_choices()
]

# ── Bot setup ───────────────────────────────────────────────────────────
bot = commands.Bot(
    command_prefix=BOT_PREFIX,
    intents=INTENTS,
    # The Bot object carries the PROCESS-WIDE mention policy. Every send that does
    # not go through bot_core.channel_delivery — a Messageable.send, a Message.reply,
    # an interaction response or follow-up, the prefix handler's bare channel.send —
    # takes `previous_allowed_mentions` from `state.allowed_mentions`, and None here
    # is Discord's default: everything in the text pings. P9 §A declared the policy
    # for the paths the delivery layer owns; this is the other half, declared once
    # where the object every send reads is created. A deliberate exception still
    # works: the installed merge (previous ⊕ explicit) gives the explicit value
    # precedence, so an allow-listed command can ask for a ping explicitly.
    allowed_mentions=channel_delivery.DEFAULT_ALLOWED_MENTIONS,
)
# Every background sender (reminders, session highlights, saved roll views,
# the dead-webhook fallback) resolves the client through
# bot_core.channel_delivery.get_bot().  Declaring it HERE, at the moment the
# object exists, is what lets that resolver stop importing main to find it:
# that import was the one library→entry edge in the runtime and the mechanism
# of the 2026-08-28 duplicate-bot incident (see register_bot's docstring).
channel_delivery.register_bot(bot)
# §4.4: Strong references to background tasks live in utils/background_tasks.
# This list exists only for diagnostics and direct cancellation if needed.
# Dynamic attribute on the live bot (list[asyncio.Task[Any]]); commands.Bot
# has no such field, so mypy cannot see the declaration.
bot.typing_tasks = []  # type: ignore[attr-defined]

# ── One-time command sync on first startup ──────────────────────────────
# Track whether we've synced commands to avoid duplicate registrations.
# Use a marker file in the project root; if it exists, we skip auto-sync.
SYNC_MARKER = pathlib.Path(__file__).parent / ".commands_synced"


_commands_sync_ran = False


def _command_signature(command: app_commands.Command) -> str:
    """One command as Discord actually registers it: name, description, EVERY option.

    The fingerprint used to be ``name:description``, which cannot see an option at
    all. Measured on the live tree: renaming /roll_items' ``consume`` option left
    the fingerprint byte-identical, so the next startup logged 'Command set
    unchanged' and Discord kept the option set it already had. Options are the half
    of a slash command a user actually touches, and /ai's ``character`` choices are
    built from the character registry — adding a character was invisible to it too.

    Read with getattr defaults on purpose: a fingerprint must never be the reason
    startup raises.
    """
    bits = [f"{command.name}:{getattr(command, 'description', '') or ''}"]
    for p in getattr(command, "parameters", None) or []:
        choices = ",".join(f"{c.name}={c.value}" for c in (getattr(p, "choices", None) or []))
        bits.append("|".join([
            p.name,
            str(getattr(p, "type", "")),
            str(bool(getattr(p, "required", False))),
            str(getattr(p, "description", "") or ""),
            choices,
            str(getattr(p, "min_value", None)),
            str(getattr(p, "max_value", None)),
            str(len(getattr(p, "channel_types", None) or [])),
        ]))
    return ";".join(bits)


def _command_fingerprint() -> str:
    """Stable hash of the locally defined slash commands, options included."""
    import hashlib
    try:
        signatures = sorted(_command_signature(cmd) for cmd in bot.tree.get_commands())
    except Exception:  # never let a fingerprinting bug take down startup
        log.exception("Command fingerprinting failed; forcing a full sync")
        return ""
    return hashlib.sha256("\n".join(signatures).encode("utf-8")).hexdigest()


def _sync_lock_owner(lock_path: pathlib.Path) -> tuple[bool, str]:
    """Is the process that took the command-sync lock still alive? (P10 §C)

    Returns ``(alive, detail)``. An empty or unparseable lock counts as DEAD: the
    content is written by this same code, so a lock we cannot read is not evidence
    of a live sync — treating it as one was a permanent 'already in progress'.
    """
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return False, f"unreadable ({exc})"
    if not raw:
        return False, "empty"
    try:
        pid = int(raw)
    except ValueError:
        return False, f"unparseable content {raw!r}"
    if pid == os.getpid():
        return False, f"owned by this very process ({pid})"
    if _pid_is_alive(pid):
        return True, f"PID {pid} is alive"
    return False, f"PID {pid} is not a running process"


async def _ensure_commands_synced() -> None:
    """Sync when the command set changed, and always drop stale guild commands.

    ``on_ready`` runs on every gateway reconnect, so the work itself runs at
    most once per process. An exclusive lock file keeps two starts from both
    deciding they are the first run, and a lock whose PID is gone is reclaimed the
    same way the PID lock has always reclaimed a dead instance. After the marker
    matches the current command set, later startups still purge guild-scoped
    leftovers — those are never part of this bot's registrations, and a global
    re-upload is skipped so reconnects do not duplicate the menu.
    """
    global _commands_sync_ran
    if _commands_sync_ran:
        return

    lock_path = SYNC_MARKER.with_name(".commands_sync.lock")
    fd = -1
    for attempt in (0, 1):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            alive, detail = _sync_lock_owner(lock_path)
            if alive:
                log.info("Command sync already in progress (%s); skipping this pass.", detail)
                return
            if attempt:
                return
            # A start killed mid-sync (SIGKILL, OOM, a container restart) leaves
            # this file behind holding a PID that no longer exists. Measured on the
            # shipped tree: three consecutive starts all logged 'already in
            # progress' against a lock holding PID 999999, the marker was never
            # written, and the bot's commands were never registered again — no
            # retry, and no way out short of deleting the file by hand.
            log.warning(
                "Reclaiming the command-sync lock left behind by a dead process (%s).",
                detail,
            )
            lock_path.unlink(missing_ok=True)
        except OSError as exc:
            log.error("Command sync lock failed: %s", exc)
            return

    if fd < 0:
        return
    try:
        os.write(fd, str(os.getpid()).encode())
        from bot_core import command_sync
        current = _command_fingerprint()
        previous = ""
        if SYNC_MARKER.exists():
            previous = SYNC_MARKER.read_text(encoding="utf-8").strip()
        if previous != current:
            log.info("Syncing slash commands (and purging stale registrations)...")
            try:
                report = await command_sync.sync_commands(bot)
            except Exception as e:
                log.error("Initial command sync failed (will retry on next restart): %s", e,
                          exc_info=True)
                return
            if report.get("error"):
                log.error(
                    "Initial command sync FAILED — commands not registered, marker NOT "
                    "written (will retry on next restart): %s", report["error"],
                )
                return
            SYNC_MARKER.write_text(current, encoding="utf-8")
            log.info(
                "Commands synced and marker written. Removed stale: guilds=%s global=%s",
                [n for n, _ in report["guild_names"]], report["global_deleted"],
            )
        else:
            log.info("Command set unchanged; purging stale guild commands only.")
            await command_sync.purge_guild_commands(bot)
        _commands_sync_ran = True
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


# ════════════════════════════════════════════════════════════════════════
#  Slash commands — delegate to command modules
# ════════════════════════════════════════════════════════════════════════

@bot.tree.command(name="ai", description="Send a prompt to the AI and get a reply.")
@app_commands.choices(character=_CHAR_CHOICES)
async def ai_command(
    interaction: discord.Interaction,
    message: str,
    character: app_commands.Choice[str] | None = None,
) -> None:
    """AI chat command — delegated to commands/ai_command.py."""
    from commands.ai_command import handle_ai_command
    char_name = character.value if character else None
    await handle_ai_command(interaction, message, char_name)


@bot.tree.command(
    name="ai_stop",
    description="Cancel the in-flight /ai reply in this channel (P3 #25).",
)
async def ai_stop_command(interaction: discord.Interaction) -> None:
    """Stop an in-flight /ai — delegated to commands/ai_stop_command.py."""
    from commands.ai_stop_command import handle_ai_stop_command
    await handle_ai_stop_command(interaction)


@bot.tree.command(name="character", description="Manage AI character/persona settings.")
@app_commands.describe(action="list / set / show / reset", name="Character key (e.g. System)")
async def character_command(
    interaction: discord.Interaction,
    action: str = "list",
    name: str | None = None,
) -> None:
    """Switch or list characters — delegated to commands/character_commands.py."""
    from commands.character_commands import handle_character_command
    await handle_character_command(interaction, action=action, name=name)


@bot.tree.command(name="clear_history", description="Clear conversation history for this channel.")
async def clear_history_command(interaction: discord.Interaction) -> None:
    """Clear history — delegated to commands/clear_history_command.py."""
    from commands.clear_history_command import handle_clear_history_command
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
    from commands.utility_commands import handle_remind_command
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
    from commands.roll_items_command import handle_roll_items_command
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
    from commands.item_commands import handle_item_search_command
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
    from commands.item_commands import handle_item_stats_command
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
    from commands.item_commands import handle_item_reset_rolls_command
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
    from commands.item_commands import handle_item_exclude_command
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
    from commands.item_commands import handle_item_include_command
    await handle_item_include_command(interaction, name=name, table=table)


@bot.tree.command(name="ocr", description="Extract text from an image (OCR).")
async def ocr_command(interaction: discord.Interaction, image: discord.Attachment | None = None) -> None:
    """Vision-based OCR — delegated to commands/utility_commands.py."""
    from commands.utility_commands import handle_ocr_command
    await handle_ocr_command(interaction, image=image)


@bot.tree.command(name="summarize", description="Summarize recent chat history or a file from a URL.")
@app_commands.describe(file_url="Optional URL to fetch text content")
async def summarize_command(interaction: discord.Interaction, file_url: str | None = None) -> None:
    """Summarize — delegated to commands/utility_commands.py."""
    from commands.utility_commands import handle_summarize_command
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
    from commands.utility_commands import handle_translate_command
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
    from commands.generate_image_command import handle_generate_image_command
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
    from commands.kb_commands import handle_upload_kb
    await handle_upload_kb(interaction, attachment=file, url=url, subfolder=subfolder)


@bot.tree.command(name="list_kb_docs", description="List all documents in the knowledge base.")
@app_commands.describe(path="Optional subfolder path to list (omit for root-level overview).")
async def list_kb_docs_command(interaction: discord.Interaction, path: str | None = None) -> None:
    """List KB documents — delegated to commands/kb_commands.py."""
    from commands.kb_commands import handle_list_kb_docs
    await handle_list_kb_docs(interaction, subfolder_path=path)


@bot.tree.command(name="reindex_kb", description="Re-index all files in the knowledge base for semantic search.")
async def reindex_kb_command(interaction: discord.Interaction) -> None:
    """Re-index KB files — delegated to commands/kb_commands.py."""
    from commands.kb_commands import handle_reindex_kb
    await handle_reindex_kb(interaction)


@bot.tree.command(name="sync_kb", description="Re-index only new, renamed, edited or deleted KB files — unchanged files are skipped.")
async def sync_kb_command(interaction: discord.Interaction) -> None:
    """Fast diff-based KB sync — delegated to commands/kb_commands.py."""
    from commands.kb_commands import handle_sync_kb
    await handle_sync_kb(interaction)


@bot.tree.command(
    name="sync",
    description="Re-sync all slash commands with Discord (fixes duplicated command listings).",
)
async def sync_command(interaction: discord.Interaction) -> None:
    """Re-sync commands — delegated to commands/sync_command.py."""
    from commands.sync_command import handle_sync_command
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
    from commands.perms_command import handle_botperms_command
    await handle_botperms_command(interaction, channel=channel)


@bot.tree.command(name="help", description="Show all available commands, or details for one command.")
@app_commands.describe(command="Optional command name to show detailed usage for")
async def help_command(interaction: discord.Interaction, command: str | None = None) -> None:
    """List commands (or one command's detail view) — delegated to commands/help_command.py."""
    from commands.help_command import handle_help_command
    await handle_help_command(interaction, command)


@bot.tree.command(name="start_session", description="Start a new work session.")
@app_commands.describe(name="Optional custom name for the session")
async def start_session_command(interaction: discord.Interaction, name: str | None = None) -> None:
    """Start session — delegated to commands/session_commands.py."""
    from commands.session_commands import handle_start_session
    await handle_start_session(interaction, name=name)


@bot.tree.command(name="end_session", description="End the current session and write its recap (what happened + next steps).")
@app_commands.describe(name="Optional new name for the session (renames it in the notes file)")
async def end_session_command(interaction: discord.Interaction, name: str | None = None) -> None:
    """End session — delegated to commands/session_commands.py."""
    from commands.session_commands import handle_end_session
    await handle_end_session(interaction, name=name)


@bot.tree.command(
    name="remind_next_session",
    description="Queue a reminder that is delivered when the next session starts.",
)
@app_commands.describe(message="What you want to be reminded about at the next session start")
async def remind_next_session_command(interaction: discord.Interaction, message: str) -> None:
    """Next-session reminder — delegated to commands/session_commands.py."""
    from commands.session_commands import handle_remind_next_session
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
    from commands.session_commands import handle_session_notes
    await handle_session_notes(interaction, note=note, file=file)


@bot.tree.command(
    name="session_info",
    description="Show the current session's notes, uploads and transcripts.",
)
async def session_info_command(interaction: discord.Interaction) -> None:
    """Session info — delegated to commands/session_commands.py."""
    from commands.session_commands import handle_session_info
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
    from commands.session_commands import handle_session_file
    await handle_session_file(interaction, session=session)


# ════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════
#  #52: contextual-sidecar coverage watch + optional background fill
# ════════════════════════════════════════════════════════════════════

def _fill_heartbeat_path(persist_dir=None) -> pathlib.Path:
    """The sidecar-lock heartbeat shared with scripts/contextual_reindex.py (#80).

    The offline script refreshes it while it is writing the cache; the fill loop
    defers while it is fresh. Without it a script run and the loop overwrite
    each other's rows, which is how a "the script said it re-embedded 5 944
    chunks" cache ends up holding pre-context vectors again.
    """
    if persist_dir is None:
        from kb.index import DEFAULT_PERSIST_DIR
        persist_dir = DEFAULT_PERSIST_DIR
    return pathlib.Path(persist_dir) / "fill_heartbeat"


def _offline_fill_active(persist_dir=None, *, max_age_s: float = 120.0) -> bool:
    """True when an offline contextual_reindex run claims to be writing the cache now.

    Freshness comes from the timestamp the script WROTE, not the file's mtime —
    a heartbeat left behind by a killed script has a recent mtime and would
    otherwise hold the fill hostage for 20 minutes.

    * claimed fresh            → defer the round (the script is mid-write).
    * claimed very old         → ignore it: either the script died mid-run or it
      was never cleaned up. Say so, once per occurrence.
    * unreadable               → ignore it, but loudly.
    """
    path = _fill_heartbeat_path(persist_dir)
    try:
        claimed = float(path.read_text(encoding="utf-8").split()[0])
    except FileNotFoundError:
        return False
    except (OSError, ValueError, IndexError) as exc:
        log.info(
            "Contextual fill: heartbeat '%s' is unreadable (%s: %s) — ignoring it "
            "and proceeding.", path.name, type(exc).__name__, exc,
        )
        return False  # a heartbeat we cannot parse is not a reason to freeze the fill
    age = time.time() - claimed
    if 0.0 <= age < max_age_s:
        log.info(
            "Contextual fill: deferring this round — scripts/contextual_reindex.py "
            "beat %.0fs ago (%s).", age, path.name,
        )
        return True
    log.info(
        "Contextual fill: heartbeat %s claims a beat %.0f min ago — stale (the "
        "script exited without clearing it, or died mid-run); proceeding.",
        path.name, age / 60.0,
    )
    return False


async def _fill_round_readiness(store) -> tuple[bool, int, int]:
    """Can a fill round actually RUN right now? → (go, chunks_without_line, vector_lag).

    Three gates, each one a real failure mode seen in production:

    1. **Embedder down** (GPU in ``image`` mode, or the container stopped).
       Generating lines without re-embedding them is exactly the half-done state
       #77 was opened to remove, so the whole round defers — cheaply, with a
       visible reason — instead of churning chat calls + a cache mutation every
       interval that the next round will undo.
    2. **Chat model not hosted** by the backend (``MODEL_NAME`` ≠ what the backend
       serves). Without this check every batch dies on an opaque 400. Only asked
       when lines must be GENERATED — a vector-refresh round needs no chat call.
    3. Nothing to do → ``(False, 0, 0)``, silently. A healthy index costs one
       index read per interval.
    """
    from kb import contextual_gen as gen
    from kb.embedder import probe_remote

    inner = getattr(store, "_index", None)
    if inner is None:
        return False, 0, 0
    covered, total = store.contextual_coverage()
    lag = store.contextual_vector_lag()
    pending = max(0, total - covered)
    if not pending and not lag:
        return False, 0, 0
    if not await probe_remote():
        # Throttled by gen._defer_log: a GPU that is busy painting (or a stopped
        # embedder container) is a steady state, not an incident, and must not
        # become a WARNING every recheck interval for a whole weekend.
        gen._defer_log(
            "Contextual fill: round deferred — embedding backend unreachable "
            "(%d chunk(s) still uncontextualized, %d waiting on a vector refresh). "
            "No lines are generated without a re-embed: half-contextualized chunks "
            "are the state this fill exists to remove.", pending, lag,
        )
        return False, pending, lag
    if pending:
        client = gen.make_fill_client()
        ok, _model = await gen.resolve_fill_model(client)
        if not ok:
            return False, pending, lag
    return True, pending, lag


async def _contextual_sidecar_worker(bot: discord.Client) -> None:
    """Standing Contextual Retrieval maintenance loop.

    Every ``CONTEXTUAL_FILL_RECHECK_S`` seconds it reads sidecar coverage and the
    re-embed stamp and repairs what is missing: generate the missing lines, then
    re-embed exactly those chunks so their dense vectors carry the framing too
    (#77). A complete index exits the round after one index read — no LLM call,
    no embedding, no log line — so the loop is free to run forever.

    Deliberate properties (all of them were failure modes in production):

    * **Never half-fills**: a round only starts when the embedding backend is
      reachable and the chat model it will use is actually hosted.
    * **Every HTTP call is bounded** (``CONTEXTUAL_FILL_LLM_TIMEOUT_S``) — the
      shared OpenAI client has no timeout of its own, and an unbounded first
      batch is indistinguishable in the logs from a fill that never started.
    * **Yields to the offline script** via the ``fill_heartbeat`` file.
    * **Idempotent**: re-embeds are stamp-tracked, so a repair pass touches only
      chunks whose vector really still describes the raw chunk.
    * Data problems are logged, never fatal to the bot.
    """
    # discord.py 2.x (verified on 2.7.1) exposes is_closed as a plain METHOD;
    # test fakes and type stubs use it as a property. Reading the attribute
    # without calling it yields a bound method — always truthy — which made
    # the worker treat a LIVE bot as closed and exit silently after its first
    # nap (production regression 2026-11-10). Call it when callable.
    def _closed() -> bool:
        value = getattr(bot, "is_closed", False)
        return bool(value() if callable(value) else value)

    def _wait(prev: float) -> float:
        # prev<=0 means "nothing left to do": wait a full recheck interval.
        # CONTEXTUAL_FILL_RECHECK_S=0 runs rounds back to back (tests, or a
        # watched fill) — useful, but never below 1 s for a real retry path.
        return float(prev) if prev > 0 else max(1.0, CONTEXTUAL_FILL_RECHECK_S or 0.0)

    def _nap(next_wait: float) -> float:
        # A nap is only ever scheduled with an explicit retry value; clamp negatives
        # (a mis-set CONTEXTUAL_FILL_RETRY_S must not spin the loop).
        return max(0.0, next_wait)

    await asyncio.sleep(CONTEXTUAL_FILL_INITIAL_DELAY_S)
    warned = 0
    # Bounded rather than `while not closed`, so a bad interval setting can never
    # become a hot loop. At the default 1800 s the cap is ~17 days of uptime.
    for _round in range(CONTEXTUAL_FILL_MAX_ROUNDS or 1 << 30):
        if _closed():
            return
        try:
            from kb.retrievers import _ensure_index_store
            store = await _ensure_index_store(KB_PATH)
            if store is None:
                await asyncio.sleep(_nap(CONTEXTUAL_FILL_RETRY_S))
                continue
            covered, total = store.contextual_coverage()
            if total and covered < total and warned == 0:
                # Once per run: the operator-facing "new data is retrieving
                # uncontextualized" warning. The loop will fix it; this says so.
                log.warning(
                    "Contextual sidecar covers %d/%d indexed chunks — new data is "
                    "retrieving uncontextualized. Background fill is %s; it re-embeds "
                    "what it generates. Repair lagging vectors with "
                    "scripts/contextual_reindex.py --reembed-contextualized.",
                    covered, total,
                    "on" if CONTEXTUAL_BACKGROUND_FILL else "OFF",
                )
                warned += 1
            if not CONTEXTUAL_BACKGROUND_FILL:
                return
            if _offline_fill_active():
                await asyncio.sleep(_nap(CONTEXTUAL_FILL_RETRY_S))
                continue
            go, pending, lag = await _fill_round_readiness(store)
            if not go:
                warned = 0  # coverage may have changed since the last warning
                # Work is waiting on a backend, not on us: retry soon-ish.
                await asyncio.sleep(_nap(CONTEXTUAL_FILL_RETRY_S if (pending or lag) else 0.0))
                continue
            from kb.contextual_gen import generate_missing_context_lines
            repaired = 0
            if pending:
                n = await generate_missing_context_lines(
                    store,
                    should_stop=_closed,
                    batch_pause=CONTEXTUAL_FILL_BATCH_PAUSE_S,
                    reembed=True,
                )
            else:
                # Vector-lag-only round (e.g. a file was re-synced: its chunks got
                # lines from the sidecar but fresh raw-content vectors). No chat
                # call needed — re-embed every un-stamped chunk. Stamps make this
                # idempotent: a repaired chunk is never re-embedded again.
                n = 0
                repaired = await store.reembed_contextualized(None, should_stop=_closed)
                if not repaired:
                    log.warning(
                        "Contextual fill: vector repair refreshed nothing this round "
                        "(%d chunk(s) still lag) — retrying on the next check.", lag,
                    )
            covered, total = store.contextual_coverage()
            lag_left = store.contextual_vector_lag()
            if n:
                log.info(
                    "Contextual fill round: %d line(s) generated, %d chunk(s) "
                    "vector-repaired; %d lagging left; coverage now %d/%d.",
                    n, repaired, lag_left, covered, total,
                )
            else:
                log.info(
                    "Contextual fill round: %d chunk(s) vector-repaired, no lines "
                    "needed; %d lagging left; coverage %d/%d.",
                    repaired, lag_left, covered, total,
                )
            warned = 0
            remaining = max(0, total - covered) + lag_left
            # Fast retry only when this round actually moved something forward AND
            # work is left. A round that produced nothing while work remains is a
            # backend problem, not a queue problem — hammering it every RETRY_S
            # would spend chat completions and embedder calls on a dead backend
            # (and, mid image-GPU window, fight the switch).
            progress = bool(n or repaired)
            if remaining and progress:
                await asyncio.sleep(_nap(CONTEXTUAL_FILL_RETRY_S))
            elif remaining:
                log.info(
                    "Contextual fill: %d chunk(s) still outstanding but this round "
                    "made no progress — backing off to the next recheck instead of "
                    "retrying fast.", remaining,
                )
                await asyncio.sleep(_wait(0.0))
            else:
                await asyncio.sleep(_wait(0.0))
        except Exception as exc:  # noqa: BLE001 — data problems must not kill the loop
            log.warning("Contextual sidecar worker failed: %s: %r", type(exc).__name__, exc)
            await asyncio.sleep(_nap(CONTEXTUAL_FILL_RETRY_S * 5))


#  Event handlers
# ════════════════════════════════════════════════════════════════════════

@bot.event
async def on_ready() -> None:
    assert bot.user is not None  # on_ready only fires after login
    log.info("Logged in as %s (ID: %s)", bot.user, bot.user.id)

    # One-time sync on first run only — avoids command duplication from
    # repeated syncs on every reconnect.
    await _ensure_commands_synced()

    # NOTE: We no longer auto-sync on every on_ready.
    # Auto-syncing on every reconnect causes command duplication in Discord's cache.
    # Commands are registered once when the bot starts; if they need re-syncing,
    # use the /sync command (which is always available since it's registered at startup).

    # §3.9: fail fast if the AI backend is unreachable; optionally start the
    # periodic liveness probe (AI_HEALTH_CHECK_INTERVAL).
    start_backend_health_probe(bot)

    # GPU-split startup heal: if the 4070 was left in image mode by a crash
    # between switch and restore, put it back to rag mode (reranker/embedder
    # up) — idempotent no-op when already rag. Tracked background task so a
    # slow helper/docker start never delays the gateway.
    from bot_core.images import heal_gpu_mode_on_start
    spawn_tracked_task(heal_gpu_mode_on_start(), name="gpu-mode-heal")

    # #19: Obsidian vault sync — clone/pull (and for the campaign vault,
    # commit+push session notes) on a periodic background loop. No-op when
    # OBSIDIAN_VAULTS is empty; tracked task, cancelled on shutdown.
    from bot_core.vault_sync import start_vault_sync
    start_vault_sync()

    log_top_kb_files(KB_PATH)

    # Warm in-process CPU models (embedding + optional reranker) if enabled, so the
    # first /ai RAG request isn't cold. No-ops when EMBED_BACKEND != "local" or when
    # reranking is disabled; idempotent on gateway reconnects (singletons).
    # Runs in a worker thread: importing sentence-transformers + loading the model
    # are CPU-bound and take tens of seconds — doing that on the event loop stalls
    # every Discord interaction (e.g. /sync) past its 3 s response window.
    async def _warmup_local_models() -> None:
        from kb.embedder import preload_local_embedder
        from kb.reranker import preload_reranker

        await asyncio.to_thread(preload_local_embedder)
        await asyncio.to_thread(preload_reranker)

    spawn_tracked_task(_warmup_local_models(), name="model-warmup")

    # #52: contextual-sidecar coverage watch + optional background fill.
    spawn_tracked_task(_contextual_sidecar_worker(bot), name="contextual-fill")

    char_names = [c.name for c in _CHAR_CHOICES]
    log.info("Characters loaded: %s", ", ".join(char_names) or "(none)")

    # Re-arm any persisted reminders that haven't fired yet (survives restarts).
    # on_ready also fires on full gateway reconnects; rearm_pending_reminders()
    # cancels existing live tasks before replacing them (no double-fires).
    n_rearmed = rearm_pending_reminders()
    if n_rearmed:
        log.info("Re-armed %d pending reminder(s)", n_rearmed)

    # Re-register per-item toggle buttons on roll messages from before this
    # restart (persistent views; no-op when there are no recorded rolls).
    from bot_core import roll_buttons
    spawn_tracked_task(roll_buttons.rehydrate(bot), name="roll-button-rehydrate")

    # Session crash recovery (#28): load_sessions() already resumed any session
    # that was active before the shutdown (at import time) — now that an event
    # loop exists, re-index its notes so RAG serves content edited while the
    # bot was down. No-op when no session is active.
    from bot_core.sessions import get_current_session, index_current_session
    if get_current_session() is not None:
        spawn_tracked_task(index_current_session(), name="session-reindex")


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


@bot.tree.error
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
    except Exception:
        pass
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


@bot.event
async def on_shutdown() -> None:
    """P1 #12: graceful-close hook.

    Runs on ``SIGTERM``/``SIGINT`` (the only signals discord.py lets the event
    loop handle cleanly).  Stops in-flight work, cancels any tracked background
    tasks so they don't leak, and flushes the vector index store to disk (this
    was previously dead code — :func:`kb.retrievers.shutdown_vector_store` was
    defined but never called).  All state in this bot is already persisted
    immediately, so nothing more is needed beyond flushing the in-memory index.
    """
    log.info("Bot shutting down — cleaning up background tasks + vector store")
    from bot_core.reminders import cancel_pending_tasks
    cancel_pending_tasks()
    cancelled: list[asyncio.Task[Any]] = []

    def _cancel(t: Any) -> None:
        """Request the stop, and remember real tasks so the drain can wait for them."""
        try:
            if not t.done():
                t.cancel()
        except Exception:
            pass
        if isinstance(t, asyncio.Task) and not t.done():
            cancelled.append(t)

    # 1. Stop any per-channel typing indicator loops (tracked as
    #    bot.typing_tasks in the /ai and prefix handlers).
    for t in list(getattr(bot, "typing_tasks", []) or []):
        _cancel(t)
    # 2. Cancel any other tracked background tasks (spawned via
    #    utils.background_tasks.spawn_tracked_task — strong refs are kept in
    #    _ACTIVE_BACKGROUND_TASKS so they aren't GC'd before we can cancel).
    from utils.background_tasks import _ACTIVE_BACKGROUND_TASKS
    for t in list(_ACTIVE_BACKGROUND_TASKS):
        _cancel(t)
    # 2b. Wait for those cancellations to actually land (P10 §E).
    #
    # `task.cancel()` is a request, not a stop: the task only unwinds at its next
    # await. Measured on the shipped tree, right after `await on_shutdown()` the
    # task was done()=False cancelled=False and still in the registry — it reached
    # `cancelled` one loop iteration later, which is after discord.py had already
    # closed the event loop under it. A shutdown that cannot be observed cannot be
    # trusted: a half-written highlight or a half-flushed index looks identical to
    # a finished one in the logs.
    #
    # The wait is BOUNDED (BOT_SHUTDOWN_DRAIN_S) and a straggler is NAMED rather
    # than waited for forever or dropped silently: a task that swallows
    # CancelledError must not be able to hold the process open, and the operator
    # reading the log has to be able to see which one it was.
    if cancelled:
        try:
            _, stranded = await asyncio.wait(cancelled, timeout=BOT_SHUTDOWN_DRAIN_S)
        except Exception:  # pragma: no cover - purely defensive
            log.exception("Waiting for background tasks during shutdown failed")
            stranded = ()
        if stranded:
            names = ", ".join(sorted(t.get_name() for t in stranded))
            log.warning(
                "Bot shutdown: %d background task(s) still running after %.1fs of drain "
                "(%s) — the loop is closing now, so their work is unfinished.",
                len(stranded), BOT_SHUTDOWN_DRAIN_S, names,
            )
    # 3. Flush + close the vector index store (the one resource that would
    #    otherwise be left to the OS).
    from kb.retrievers import shutdown_vector_store
    try:
        await shutdown_vector_store()
    except Exception as e:
        log.warning("Vector store shutdown failed: %s", e)
    # 4. Close the shared embeddings HTTP client (P2 #21) so the connection
    #    pool is torn down cleanly instead of lingering until process exit.
    from kb.embedder import close_client
    try:
        await close_client()
    except Exception as e:
        log.warning("Embeddings client shutdown failed: %s", e)
    # 5. Close the shared rerank HTTP client (RERANK_MODE=http) the same way.
    from kb.reranker import close_client as close_rerank_client
    try:
        await close_rerank_client()
    except Exception as e:
        log.warning("Rerank client shutdown failed: %s", e)
    log.info("Bot shutdown complete")


@bot.event
async def on_message(message: discord.Message) -> None:
    if message.author == bot.user:
        return

    content = message.content.strip()
    if not content.startswith(BOT_PREFIX):
        # #60: a plain message carrying file attachment(s) is treated like a
        # regular /upload_kb upload (validate → store → auto-index).
        if message.attachments:
            from commands.kb_commands import handle_message_uploads
            try:
                await handle_message_uploads(message)
            except Exception as exc:  # noqa: BLE001 — never break on_message over an upload
                log.warning("Message upload failed for %s: %s", message.author, exc)
        return

    prompt = content[len(BOT_PREFIX):].strip()
    if not prompt:
        await message.channel.send(f"Usage: {BOT_PREFIX} <your question>")
        return

    # NOTE: discord.Message has no .guild_id attribute (only Interaction does);
    # the old code crashed every prefix command with AttributeError.
    guild_id = message.guild.id if message.guild else 0
    log.info(
        "%s (%s) in #%s: %s",
        message.author,
        message.author.id,
        getattr(message.channel, "name", "?"),
        prompt[:80],
    )

    # Same persona resolution as /ai: the channel's active character, with a
    # warning when that persisted key no longer exists.
    sys_char, char_warning = resolve_turn_character(guild_id, message.channel.id, None)
    if char_warning:
        await message.channel.send(char_warning)
    sys_model = sys_char.model if sys_char else DEFAULT_MODEL

    # P3 #26: let the user know if other AI requests are already ahead.
    await notify_if_queued(message)

    # P3 #24: typing runs for the whole turn (queue + generation + delivery);
    # the shared runner does the request + delivery with the same streaming /
    # embed behaviour as /ai. The run is registered so /ai stop can cancel it.
    channel_key = message.channel.id
    typing_task = start_typing(message, channel_key)
    run_task = spawn_tracked_task(
        run_ai_turn(
            message,
            user_message=prompt,
            model_slug=sys_model or "",
            guild_id=guild_id,
            channel_id=message.channel.id,
            username=message.author.display_name or "",
            user_id=message.author.id,
            # Implicit resolution (character_name=None) always falls back to
            # the default character, so sys_char is never None here.
            char_name=str(sys_char.display) if sys_char else "Default",
            char_key=sys_char.key if sys_char else None,
        ),
        name=f"ai-run-{channel_key}",
    )
    try:
        await run_task
    except asyncio.CancelledError:
        # /ai stop sent its own acknowledgement; nothing more to deliver here.
        log.info("prefix: in-flight run for channel %s cancelled (/ai stop)", channel_key)
    finally:
        clear_run(channel_key, run_task)
        if typing_task is not None:
            typing_task.cancel()


# ── Single-instance lock ────────────────────────────────────────────────

PIDFILE = pathlib.Path(__file__).parent / ".bot.pid"

def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _enforce_single_instance() -> None:
    """Exit immediately if another instance of this bot is already running.

    The lock file is created with ``O_EXCL`` so two processes cannot both
    pass a check-then-write race. A live PID exits with status 1.
    """
    import atexit as _atexit

    for _ in range(3):
        try:
            fd = os.open(str(PIDFILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                old_pid = int(PIDFILE.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                PIDFILE.unlink(missing_ok=True)
                continue
            if old_pid == os.getpid():
                # Stale file from a previous life of THIS process identity —
                # only possible in a container where the bot runs as PID 1
                # and the writable layer (with .bot.pid) survives a
                # `docker compose restart`: os.kill(1, 0) would always
                # "succeed" against ourselves and loop forever.
                log.info("PID file holds our own PID (%d) — treating as stale.", old_pid)
                PIDFILE.unlink(missing_ok=True)
                continue
            if _pid_is_alive(old_pid):
                log.error("Another bot instance (PID %d) is already running. Exiting.", old_pid)
                sys.exit(1)
            PIDFILE.unlink(missing_ok=True)
            continue
        else:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)

            @_atexit.register
            def _cleanup_lock() -> None:
                try:
                    if PIDFILE.exists() and PIDFILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                        PIDFILE.unlink(missing_ok=True)
                except OSError:
                    pass
            return
    log.error("Could not acquire the single-instance lock.")
    sys.exit(1)


# ── Startup ────────────────────────────────────────────────────────────

def run_bot() -> None:
    """Entry point for ``python main.py`` / ``python -m main``.

    Extracted from the module-level ``__main__`` block so the startup sequence
    lives in one place. Behaviour: guard on the token, enforce the single
    instance lock, log the connection target, then run the bot. Local dev can
    also reach this via ``./botctl.sh start``; production runs it in Docker.
    """
    if not DISCORD_TOKEN:
        log.error("Please set the DISCORD_BOT_TOKEN environment variable.")
        raise SystemExit(1)

    # The restore used to happen at import time; it belongs to the start of the
    # process, and it must finish before the gateway connects (P10 §G).
    bootstrap_state()
    _enforce_single_instance()

    # Build stamp (Dockerfile ARG GIT_SHA → /app/.build_sha): makes "is the
    # running bot on the repo tip?" a one-liner instead of log archaeology —
    # a stale cached image once served pre-fix code while looking healthy.
    try:
        _sha = open("/app/.build_sha").read().strip()
        if _sha and _sha != "unknown":
            log.info("Bot build sha: %s", _sha)
        else:
            # Derived by the Dockerfile from the build context's .git metadata.
            # "unknown" means that derivation found nothing (context had no .git,
            # or an empty GIT_SHA override) — say so loudly instead of staying
            # silent, so an unverifiable deploy is never mistaken for a verified one.
            log.warning(
                "Bot build sha: UNKNOWN — the image carries no commit stamp, so this "
                "container's code cannot be matched to a repo commit."
            )
    except OSError:
        pass  # local dev (no stamp file) — nothing to verify

    log.info("Connecting to AI backend at: %s", INFER_URL)
    log.info(
        "Bot prefix: `%s` — Default character: %s",
        BOT_PREFIX,
        default_character().display or "Default",
    )

    bot.run(DISCORD_TOKEN)


if __name__ == "__main__":
    run_bot()
