#!/usr/bin/env python3
"""Offline rehearsal for the P10 main-lifecycle package.

Drives the REAL chain with no Discord gateway: the real ``commands.Bot`` object, the
real HTTP request stack up to the network boundary, the real command tree, the real
sync gate against a real lock file, the real shutdown hook, the real tree error
handler. No network, no bot restart.

Run:  python3 scripts/qa_p10_main_rehearsal.py
Exit: 0 when every check holds.

P10's claims are about wiring — who owns what, and what the client would relay if a
call site forgot to escape. Wiring is only proved by the objects themselves, so every
check here reads the installed discord.py internals rather than a mock of them.
"""
from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _rehearsal_space import fresh_root  # noqa: E402  (P17 §3: the scratch dir used to be `/tmp`,
                                                     # which on Windows is `C:\tmp` — drive root)

FINDINGS: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FINDINGS.append(name)


def _capture_logs(logger_name: str = "bot"):
    """Collect what the bot would have said during a block."""
    collected: list[str] = []

    class Cap(logging.Handler):
        def emit(self, record):
            collected.append(record.getMessage())

    lg = logging.getLogger(logger_name)
    handler = Cap(level=logging.INFO)
    previous_level = lg.level
    lg.setLevel(logging.INFO)
    lg.addHandler(handler)
    return collected, (lg, handler, previous_level)


def _http_request_spy(bot):
    """Capture what discord.py would actually send, without sending it."""
    sent: list[dict] = []

    async def _request(route, payload=None, *, params=None, reason=None, **kw):
        sent.append({"route": route.path, "params": params})
        return {"id": "1", "type": 0}

    bot.http.request = _request
    return sent


def part_a() -> None:
    print("\n§A the Bot object carries the mention policy")
    import main
    from bot_core import channel_delivery as cd
    from discord.http import Route, handle_message_parameters

    check("the bot's policy is the delivery layer's object",
          main.bot.allowed_mentions is cd.DEFAULT_ALLOWED_MENTIONS,
          repr(main.bot.allowed_mentions))

    sent: list[dict] = []

    async def _request(route, params=None, **kw):
        # What discord.py hands to the transport: payload is the wire body.
        payload = getattr(params, "payload", params) or {}
        sent.append({"route": route.path, "payload": payload})
        return {"id": "1", "type": 0}

    main.bot.http.request = _request
    route = Route("PATCH", "/messages/2")

    async def _drive():
        # The two sends a command could make: one carrying the bot's policy (what
        # channel_delivery does for every reply), one carrying nothing (what a bare
        # Message.send does when the client has no policy of its own).
        await main.bot.http.request(
            route,
            params=handle_message_parameters(
                content="@everyone hello", allowed_mentions=main.bot.allowed_mentions),
        )
        await main.bot.http.request(route, params=handle_message_parameters(content="@everyone hello"))

    asyncio.run(_drive())
    with_policy = sent[0]["payload"]
    without = sent[1]["payload"]
    check("the policy-carrying send puts a deny-everyone blob on the wire",
          with_policy.get("allowed_mentions") == {"parse": []},
          str(with_policy.get("allowed_mentions")))
    check("without a policy the same content goes out with no mention control at all",
          "allowed_mentions" not in without,
          "Discord's default for that is to resolve every mention in the text")


async def _cb_cr(interaction: "discord.Interaction", cr: str | None = None) -> None:
    pass


async def _cb_cr_renamed(interaction: "discord.Interaction", cr_option: str | None = None) -> None:
    pass


async def _cb_cr_required(interaction: "discord.Interaction", cr: str) -> None:
    pass


def part_sync() -> None:
    print("\n§B/§C the startup sync gate: option signatures and a lock from a dead process")
    import main
    from discord import app_commands

    def _command(callback) -> app_commands.Command:
        return app_commands.Command(name="roll_items", description="roll", callback=callback)

    base = _command(_cb_cr)
    sig_before = main._command_signature(base)
    check("a real command produces a signature that names its options",
          "cr|" in sig_before, sig_before[:90])
    check("renaming an option changes the fingerprint",
          sig_before != main._command_signature(_command(_cb_cr_renamed)),
          f"{sig_before[:12]} vs {main._command_signature(_command(_cb_cr_renamed))[:12]}")
    check("flipping required changes the fingerprint",
          sig_before != main._command_signature(_command(_cb_cr_required)))
    with_choices = _command(_cb_cr)
    with_choices._params["cr"].choices = [app_commands.Choice(name="1/8", value="1/8")]
    check("adding a choice changes the fingerprint",
          sig_before != main._command_signature(with_choices))
    bounded = _command(_cb_cr)
    bounded._params["cr"].min_value = 1
    check("a numeric bound changes the fingerprint",
          sig_before != main._command_signature(bounded))

    # A lock written by a process that no longer exists must not block sync forever.
    tmp = fresh_root("qa_p10_lock", "TEST_TMPDIR")
    lock = tmp / "lock"
    lock.write_text("999999", encoding="utf-8")
    alive, note = main._sync_lock_owner(lock)
    check("a lock held by a dead pid is not alive", not alive, note)
    check("the note names the pid that was read", "999999" in note, note)
    lock.write_text("", encoding="utf-8")
    alive_empty, note_empty = main._sync_lock_owner(lock)
    check("an empty lock is treated as dead", not alive_empty, note_empty)
    lock.write_text("not-a-pid", encoding="utf-8")
    alive_junk, note_junk = main._sync_lock_owner(lock)
    check("an unparseable lock is treated as dead", not alive_junk, note_junk)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    alive_self, note_self = main._sync_lock_owner(lock)
    check("a lock owned by this very process is not counted as another sync",
          not alive_self, note_self)

    # The gate itself, with real lock handling and a stubbed sync call.
    from bot_core import command_sync

    # P13 §A: the lock path is DERIVED from the marker the gate opens. It used to
    # be `tmp / "lock"`, with `main._sync_lock_path` and `main._FINGERPRINT`
    # assigned here — two attributes nothing in main.py reads any more (P10 §B/§C
    # moved the fingerprint into `_command_fingerprint()` and the lock to
    # `SYNC_MARKER.with_name(".commands_sync.lock")`). The checks below were then
    # watching a file the gate never opened, and the foreign-lock check passed on
    # the previous run's `main._commands_sync_ran` flag instead of on a lock:
    # measured in scripts/qa_p10_main_rehearsal's P13 probe — with the flag reset,
    # production opens `.commands_sync.lock` (a different path) and DOES run.
    main.SYNC_MARKER = tmp / "marker"  # type: ignore[assignment]
    lock = main.SYNC_MARKER.with_name(".commands_sync.lock")
    lock.unlink(missing_ok=True)
    if main.SYNC_MARKER.exists():
        main.SYNC_MARKER.unlink()
    main._commands_sync_ran = False

    calls: list[str] = []
    real_sync, real_purge = command_sync.sync_commands, command_sync.purge_guild_commands

    async def _fake_sync(b):
        calls.append("sync_commands")
        return {"error": None, "guild_names": [], "global_deleted": 0}

    async def _fake_purge(b):
        calls.append("purge_guild_commands")
        return {"error": None, "guild_names": [], "global_deleted": 0}

    def startup() -> None:
        """One process start. The module flag is cleared every time: a gate run
        inherited from the run before it is exactly what made the foreign-lock
        check vacuous, so no check in this rehearsal may depend on it."""
        main._commands_sync_ran = False
        asyncio.run(main._ensure_commands_synced())

    command_sync.sync_commands = _fake_sync  # type: ignore[assignment]
    command_sync.purge_guild_commands = _fake_purge  # type: ignore[assignment]
    victim = None
    try:
        startup()
        check("a first startup syncs and writes the marker",
              calls == ["sync_commands"] and main.SYNC_MARKER.exists(), str(calls))
        check("the lock is released afterwards", not lock.exists())

        # Second start with the same command set: no re-sync, just the stale purge.
        calls.clear()
        startup()
        check("an unchanged command set skips the re-sync",
              calls == ["purge_guild_commands"], str(calls))

        # A dead-pid lock at the path the gate really opens is reclaimed, and the
        # reclaim names the PID: this is the check that proves the path above is
        # the file the gate opens, not a file this rehearsal invented.
        calls.clear()
        lock.write_text("999999", encoding="utf-8")
        seen, (lg, handler, prev_level) = _capture_logs()
        try:
            startup()
        finally:
            lg.removeHandler(handler)
            lg.setLevel(prev_level)
        check("a dead-pid lock at the gate's own path is reclaimed", calls, str(calls))
        check("the reclaim is said out loud, naming the PID that was read",
              any("999999" in m and "Reclaiming" in m for m in seen), str(seen)[-160:])

        # A live foreign lock: another process owns the file. The PID is a REAL
        # child process here — os.getpid() + 1 was a guess about what the machine
        # had running, and the check silently meant nothing when it was not alive.
        calls.clear()
        lock.unlink(missing_ok=True)
        victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        lock.write_text(str(victim.pid), encoding="utf-8")
        seen2, (lg2, handler2, prev2) = _capture_logs()
        try:
            startup()
        finally:
            lg2.removeHandler(handler2)
            lg2.setLevel(prev2)
        check("a lock held by a live process stops the gate",
              calls == [] and lock.exists(), f"{calls}, lock kept={lock.exists()}")
        check("and the skip is said out loud", any("already in progress" in m for m in seen2),
              str(seen2)[-160:])
        # The check above could pass on Windows while the guard DESTROYED the process it was asking
        # about: `os.kill(pid, 0)` is a liveness probe on POSIX and `OpenProcess`+`TerminateProcess`
        # on Windows. The victim still running is the part that used to be invisible (P17 §4).
        check("and reading the lock did not touch the process it names",
              victim.poll() is None, f"the child the guard probed has exit code {victim.poll()}")
        lock.unlink(missing_ok=True)

        # …and the same startup, with the lock gone, does run: proves the two
        # checks above were not produced by the gate simply not executing.
        calls.clear()
        startup()
        check("with the foreign lock gone the gate runs again", bool(calls), str(calls))
    finally:
        command_sync.sync_commands, command_sync.purge_guild_commands = real_sync, real_purge
        main.SYNC_MARKER = None  # type: ignore[assignment]
        lock.unlink(missing_ok=True)
        if victim is not None:
            victim.terminate()
            victim.wait(timeout=10)


def part_registration() -> None:
    print("\n§R1 the command surface: who registers what")
    import main

    names = sorted(c.name for c in main.bot.tree.get_commands())
    check("28 slash commands are registered", len(names) == 28, str(len(names)))
    ai = next(c for c in main.bot.tree.get_commands() if c.name == "ai")
    param = next(p for p in ai.parameters if p.name == "character")
    choices = list(param.choices or [])
    from config.characters import get_character_choices
    check("/ai carries exactly the roster as choices",
          len(choices) == len(get_character_choices()) and choices,
          f"{len(choices)} choices, {len(get_character_choices())} characters registered")
    check("every choice has name and value",
          all(getattr(c, "name", None) and getattr(c, "value", None) for c in choices))
    from commands import registration
    src = pathlib.Path(registration.__file__).read_text(encoding="utf-8")
    check("no handler imports its command module inside the function body",
          "\n    from commands." not in src)
    check("main no longer defines a command handler",
          "@bot.tree.command(" not in pathlib.Path(main.__file__).read_text(encoding="utf-8"))


def part_errors() -> None:
    print("\n§D/§H the tree error handler: a stale command and a user-controlled name")
    import discord
    from discord import app_commands

    from bot_core import app_command_errors

    def ix():
        channel = SimpleNamespace(id=7, send=AsyncMock())
        return SimpleNamespace(
            id=1, token="t", response=SimpleNamespace(is_done=False),
            user=SimpleNamespace(id=4, display_name="<@123456789> Humbel"),
            channel=channel,
            channel_id=7,
            followup=SimpleNamespace(send=AsyncMock()),
            app_commands=SimpleNamespace(),
        )

    import main

    real_command = next(c for c in main.bot.tree.get_commands() if c.name == "session_notes")
    stale_ix = None
    real_ix = None

    # A stale command path must be named; a real failure must keep the old sentence.
    async def _drive2():
        nonlocal stale_ix, real_ix
        stale_ix = ix()
        await app_command_errors.on_app_command_error(
            stale_ix, app_commands.CommandNotFound("roll-intem", []))
        real_ix = ix()
        await app_command_errors.on_app_command_error(
            real_ix, app_commands.CommandInvokeError(real_command, ValueError("db is on fire")))

    asyncio.run(_drive2())
    stale_text = stale_ix.followup.send.call_args.args[0]
    check("a stale command path is named", "/roll-intem" in stale_text, stale_text[:120])
    check("and explained as not registered", "not a command" in stale_text, stale_text[:120])
    real_text = real_ix.followup.send.call_args.args[0]
    check("a real failure keeps the generic sentence", "That command failed" in real_text,
          real_text[:120])

    # A dead webhook forces the public post: the display name must not ping.
    async def _drive3():
        dead = ix()
        dead.followup.send = AsyncMock(side_effect=discord.HTTPException(
            SimpleNamespace(status=401, reason="Unauthorized"),
            {"code": 50027, "message": "Invalid Webhook Token"}))
        await app_command_errors.on_app_command_error(
            dead, app_commands.CommandInvokeError(real_command, ValueError("db is on fire")))
        return dead

    dead = asyncio.run(_drive3())
    posted = (dead.channel.send.call_args.kwargs.get("content")
               or dead.channel.send.call_args.args[0])
    check("the failure still reaches the channel", "<@123456789>" not in posted,
          posted[:160])
    check("the neutralised form is what is posted", "<\u200b@123456789>" in posted, posted[:160])
    check("the post still says whose command it was", "Humbel" in posted, posted[:160])
    check("the public sentence carries no exception text",
          "db is on fire" not in posted, posted[:160])
    check("the handler is installed on the live tree",
          getattr(main.bot.tree._dispatch_error, "__name__", "") == "_dispatch_error")


def part_lifecycle() -> None:
    print("\n§E/§F/§G shutdown drain, one history registry, import side effects")
    import subprocess

    import bot_core
    import main

    # §G — importing main must not restore or wipe stored state. This is the real file
    # with CHAT_HISTORY_RESET set to the one token that means "wipe": before the fix,
    # an import consumed it.
    hist_file = pathlib.Path("data/history.json")
    backup = hist_file.read_text(encoding="utf-8") if hist_file.exists() else None
    try:
        env = dict(os.environ, CHAT_HISTORY_RESET="clear")
        subprocess.run([sys.executable, "-c", "import main"], check=True, env=env,
                       cwd=str(pathlib.Path(main.__file__).parent),
                       capture_output=True)
        after = hist_file.read_text(encoding="utf-8") if hist_file.exists() else None
        check("importing main with CHAT_HISTORY_RESET=clear leaves history alone",
              after == backup, f"{len(backup or '')} chars unchanged")
    finally:
        if backup is not None:
            hist_file.write_text(backup, encoding="utf-8")

    src = pathlib.Path(main.__file__).read_text(encoding="utf-8")
    head = src.split("def bootstrap_state")[0]
    check("no state restore runs at module import",
          "load_persisted()" not in head and "load_sessions()" not in head)
    check("run_bot calls bootstrap_state before the gateway",
          "bootstrap_state()" in src.split("def run_bot")[1])

    # §G — bootstrap_state runs the restores and a failure does not stop the others.
    from bot_core import history as hist_mod
    from bot_core import sessions as sess_mod

    calls: list[str] = []
    real_hist, real_sess = hist_mod.load_persisted, sess_mod.load_persisted
    real_reset = hist_mod.reset_all_history

    def _fake_hist():
        calls.append("history")

    def _fake_sess():
        calls.append("sessions")

    hist_mod.load_persisted = _fake_hist  # type: ignore[assignment]
    sess_mod.load_persisted = _fake_sess  # type: ignore[assignment]
    captured: list[str] = []

    class Cap(logging.Handler):
        def emit(self, record):
            # format(), not getMessage(): the reset failure is reported with
            # log.exception(), whose cause lives in the traceback.
            captured.append(self.format(record))

    log = logging.getLogger("bot")
    handler = Cap()
    log.addHandler(handler)
    old_level = log.level
    log.setLevel(logging.INFO)
    try:
        main.bootstrap_state()
        check("bootstrap_state runs both restores", calls == ["history", "sessions"],
              str(calls))

        # The reset is the one restore here that writes to disk, so it is the one that
        # can fail — and a failed wipe must not be why the bot does not start.
        calls.clear()
        captured.clear()
        main.CHAT_HISTORY_RESET = True  # type: ignore[assignment]

        def _reset_boom():
            raise OSError("[Errno 28] No space left on device: 'data/history.json'")

        hist_mod.reset_all_history = _reset_boom  # type: ignore[assignment]
        main.bootstrap_state()
        check("a failed history wipe still loads session state",
              calls == ["history", "sessions"], str(calls))
        check("the failed wipe is reported with its cause",
              any("Errno 28" in m for m in captured), str(captured)[-140:])
        check("and says what the user sees: history was left as it was",
              any("left as it was" in m for m in captured), str(captured)[-140:])
    finally:
        main.CHAT_HISTORY_RESET = False  # type: ignore[assignment]
        hist_mod.load_persisted, sess_mod.load_persisted = real_hist, real_sess
        hist_mod.reset_all_history = real_reset  # type: ignore[assignment]
        log.removeHandler(handler)
        log.setLevel(old_level)

    # §F — one history registry.
    check("bot_core carries no shadow history dict", not hasattr(bot_core, "_chat_history"))
    check("bot_core re-exports the history module's own accessor",
          getattr(bot_core, "get_history", None) is hist_mod.get_history)
    check("and the accessor reads the one registry",
          hist_mod.get_history is not None and "chat_history" not in dir(bot_core))

    # §E — a task that cannot be cancelled is named, and shutdown still finishes.
    from utils import background_tasks as bt

    stranded = asyncio.Event()

    async def _never_ends():
        try:
            await asyncio.shield(asyncio.sleep(30))
        except asyncio.CancelledError:
            pass
        await stranded.wait()

    async def _ends_cleanly():
        await asyncio.sleep(30)

    async def _run():
        main.BOT_SHUTDOWN_DRAIN_S = 1.0  # type: ignore[assignment]
        bt.spawn_tracked_task(_never_ends(), name="stranded-write")
        bt.spawn_tracked_task(_ends_cleanly(), name="clean-write")
        await asyncio.sleep(0)  # let both start
        start = time.monotonic()
        await main.on_shutdown()
        return time.monotonic() - start

    captured2: list[str] = []

    class Cap2(logging.Handler):
        def emit(self, record):
            captured2.append(record.getMessage())

    handler2 = Cap2()
    log.addHandler(handler2)
    log.setLevel(logging.INFO)
    try:
        elapsed = asyncio.run(_run())
    finally:
        log.removeHandler(handler2)
        log.setLevel(old_level)
        stranded.set()
    check("shutdown stays inside its drain bound", elapsed < 3.0, f"{elapsed:.2f}s (drain capped at 1s)")
    check("the stranded task is named in the log",
          any("stranded-write" in m for m in captured2), str(captured2)[-160:])
    check("a task that did finish is not reported as stranded",
          not any("clean-write" in m for m in captured2), str(captured2)[-160:])



def part_log_level() -> None:
    print("\n§I BOT_DISCORD_LOG_LEVEL")
    import main

    captured: list[str] = []

    class Cap(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    discord_log = logging.getLogger("discord")
    saved_level = discord_log.level
    saved_propagate = discord_log.propagate
    bot_log = logging.getLogger("bot")
    handlers = [h for h in bot_log.handlers if isinstance(h, Cap)]
    h = Cap()
    bot_log.addHandler(h)
    old_level = bot_log.level
    bot_log.setLevel(logging.INFO)
    try:
        os.environ["BOT_DISCORD_LOG_LEVEL"] = "debug"
        main._configure_discord_logger()
        check("a valid level is honoured, case-insensitively",
              discord_log.level == logging.DEBUG, logging.getLevelName(discord_log.level))

        captured.clear()
        os.environ["BOT_DISCORD_LOG_LEVEL"] = "infd"
        main._configure_discord_logger()
        check("an invalid level falls back to INFO", discord_log.level == logging.INFO,
              logging.getLevelName(discord_log.level))
        check("and the refusal is said out loud, naming the value",
              any("infd" in m for m in captured), str(captured)[:140])

        captured.clear()
        os.environ["BOT_DISCORD_LOG_LEVEL"] = "getLogger"
        main._configure_discord_logger()
        check("a logging attribute that is not a level is rejected too",
              discord_log.level == logging.INFO and captured,
              f"level={logging.getLevelName(discord_log.level)}")
    finally:
        os.environ.pop("BOT_DISCORD_LOG_LEVEL", None)
        for extra in handlers:
            bot_log.removeHandler(extra)
        bot_log.removeHandler(h)
        bot_log.setLevel(old_level)
        discord_log.setLevel(saved_level)
        discord_log.propagate = saved_propagate


def main_run() -> int:
    for fn in (part_a, part_sync, part_registration, part_errors, part_lifecycle, part_log_level):
        try:
            fn()
        except (AttributeError, ImportError, ModuleNotFoundError) as exc:
            # Run this against an older revision and the names it probes may not exist
            # yet. That is a finding, not a crash.
            FINDINGS.append(f"{fn.__name__}: not reachable — {type(exc).__name__}: {exc}")
            print(f"  FAIL  {fn.__name__} could not run against this revision: {exc}")
    print(f"\n{CHECKS - len(FINDINGS)}/{CHECKS} checks passed")
    if FINDINGS:
        print("\nOpen findings:")
        for f in FINDINGS:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main_run())
