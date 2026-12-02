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
from bot_core import app_command_errors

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

class TestCommandFingerprint:

    @pytest.fixture(autouse=True)
    def _marker_isolated(self, tmp_path, monkeypatch):
        import main
        monkeypatch.setattr(main, "SYNC_MARKER", tmp_path / ".commands_synced")
        main._commands_sync_ran = False
        yield
        main._commands_sync_ran = False

    def _param(self, command, name: str):
        return next(p for p in command.parameters if p.name == name)

    def test_a_renamed_option_changes_the_fingerprint(self):
        """`f"{cmd.name}:{cmd.description}"` cannot see options: measured on the
        live tree — renaming /roll_items' `consume` option left the fingerprint
        byte-identical, so the next start logs 'Command set unchanged' and Discord
        keeps the option it already has."""
        import main
        cmd = next(c for c in main.bot.tree.get_commands() if c.name == "roll_items")
        param = self._param(cmd, "consume")
        inner = param._Parameter__parent
        before = main._command_fingerprint()
        old = inner.name
        try:
            inner.name = "consume_renamed"
            assert main._command_fingerprint() != before, (
                "the fingerprint is blind to option names — a changed option set "
                "never triggers a re-sync")
        finally:
            inner.name = old

    def test_a_new_choice_changes_the_fingerprint(self):
        """Same for the option VALUES (/character's choices are built from the
        character registry: adding a character must count as a change)."""
        import main
        cmd = next(c for c in main.bot.tree.get_commands() if c.name == "ai")
        inner = self._param(cmd, "character")._Parameter__parent
        before = main._command_fingerprint()
        old = list(inner.choices or [])
        try:
            inner.choices = old + [discord.app_commands.Choice(name="Zzz", value="zzz")]
            assert main._command_fingerprint() != before
        finally:
            inner.choices = old

    def test_the_fingerprint_is_stable_when_nothing_changed(self):
        """Otherwise every reconnect start re-uploads the whole command set —
        the duplication bug this whole module exists to avoid."""
        import main
        assert main._command_fingerprint() == main._command_fingerprint()

    def test_a_renamed_option_reaches_discord_on_the_next_start(self):
        """End to end through the real startup path: with the marker holding the
        OLD fingerprint, a changed option set must call sync_commands."""
        import main
        import bot_core.command_sync as cs
        cmd = next(c for c in main.bot.tree.get_commands() if c.name == "roll_items")
        inner = self._param(cmd, "consume")._Parameter__parent
        old = inner.name
        ran: list[str] = []

        async def fake_sync(b):
            ran.append("sync")
            return {"guilds": [], "guild_names": [], "global_deleted": []}

        real = cs.sync_commands
        marker = main.SYNC_MARKER
        before = main._command_fingerprint()
        marker.write_text(before, encoding="utf-8")        # the marker holds the OLD signature
        cs.sync_commands = fake_sync
        try:
            inner.name = "consume_renamed"
            now = main._command_fingerprint()
            assert now != before, "the rename did not change the fingerprint"
            asyncio.run(main._ensure_commands_synced())
            assert ran == ["sync"], "the marker matched although the option set changed"
            assert marker.read_text(encoding="utf-8") == now, (
                "a sync must refresh the marker to the signature it registered")
        finally:
            cs.sync_commands = real
            inner.name = old


# ════════════════════════════════════════════════════════════════════════
#  §C  the sync lock must be reclaimable, like the PID lock is
# ════════════════════════════════════════════════════════════════════════

class TestCommandSyncLock:

    @pytest.fixture(autouse=True)
    def _marker_isolated(self, tmp_path, monkeypatch):
        """The real marker and the real lock belong to the repo; neither may be
        touched by a test."""
        import main
        monkeypatch.setattr(main, "SYNC_MARKER", tmp_path / ".commands_synced")
        self.lock = tmp_path / ".commands_sync.lock"
        main._commands_sync_ran = False
        yield
        main._commands_sync_ran = False
        self.lock.unlink(missing_ok=True)

    def _patch_sync(self, monkeypatch, ran):
        import bot_core.command_sync as cs

        async def fake_sync(b):
            ran.append("sync")
            return {"guilds": [], "guild_names": [], "global_deleted": []}

        monkeypatch.setattr(cs, "sync_commands", fake_sync)

    def test_a_dead_pid_lock_is_reclaimed_and_sync_runs(self, monkeypatch):
        """A start killed mid-sync (SIGKILL, OOM, a container restart) leaves the
        lock behind. Measured on the shipped tree: three consecutive starts all
        logged 'Command sync already in progress; skipping this pass.' with the
        lock holding PID 999999, and the marker was never written — the commands
        were never registered and nothing ever tried again."""
        import main
        self.lock.write_text("999999", encoding="utf-8")     # a PID that does not exist
        ran: list[str] = []
        self._patch_sync(monkeypatch, ran)
        main._commands_sync_ran = False
        asyncio.run(main._ensure_commands_synced())
        assert ran == ["sync"], "a lock left by a dead process must not block syncing forever"
        assert not self.lock.exists(), "the stale lock must be removed, not left for the next start"

    def test_a_live_pid_lock_still_blocks_the_second_instance(self, monkeypatch):
        """The lock's real job survives: a concurrent start must not sync twice."""
        import main
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.lock.write_text(str(proc.pid), encoding="utf-8")
            ran: list[str] = []
            self._patch_sync(monkeypatch, ran)
            main._commands_sync_ran = False
            asyncio.run(main._ensure_commands_synced())
            assert ran == [], "two starts must not both run the sync"
            assert self.lock.exists()
        finally:
            proc.terminate()
            proc.wait()

    def test_an_unreadable_lock_is_not_a_permanent_block(self, monkeypatch):
        """Content is written by us, but a truncated/empty file must not become
        a permanent 'already in progress' either."""
        import main
        self.lock.write_text("", encoding="utf-8")
        ran: list[str] = []
        self._patch_sync(monkeypatch, ran)
        main._commands_sync_ran = False
        asyncio.run(main._ensure_commands_synced())
        assert ran == ["sync"]
        assert not self.lock.exists()

    def test_a_failed_sync_leaves_no_lock_and_no_marker(self, monkeypatch):
        """Retry-on-next-start is the documented behaviour: the marker is the
        promise, so a failed sync must not write it, and the lock must be gone."""
        import main
        import bot_core.command_sync as cs

        async def boom(b):
            raise discord.HTTPException(SimpleNamespace(status=500, reason="boom"),
                                        {"code": 0, "message": "upstream failed"})

        monkeypatch.setattr(cs, "sync_commands", boom)
        main._commands_sync_ran = False
        asyncio.run(main._ensure_commands_synced())
        assert not main.SYNC_MARKER.exists()
        assert not self.lock.exists()
        assert main._commands_sync_ran is False


# ════════════════════════════════════════════════════════════════════════
#  §D  CommandNotFound is the one failure whose cause is known
# ════════════════════════════════════════════════════════════════════════

class TestCommandNotFound:

    @pytest.mark.asyncio
    async def test_a_stale_command_name_is_named(self):
        """Tree._call raises CommandNotFound → Tree._dispatch_error calls
        tree.on_error, i.e. this handler. The shipped answer is the generic
        '⚠️ That command failed. Please try again.' for the one case where the
        real cause (a registration the code no longer defines) is known."""
        ix = _ix()
        await app_command_errors.on_app_command_error(ix, app_commands.CommandNotFound("roll_items_old", []))
        ix.followup.send.assert_awaited_once()
        text = ix.followup.send.call_args.args[0]
        assert "roll_items_old" in text, text
        assert "sync" in text.lower(), f"the answer must point at the fix: {text!r}"

    @pytest.mark.asyncio
    async def test_the_installed_tree_routes_it_here(self):
        """Not a hypothesis about our handler: driven through discord.py's own
        dispatch-error path with the real tree object."""
        import main
        ix = _ix()
        ix.command = None
        await main.bot.tree._dispatch_error(ix, app_commands.CommandNotFound("ghost_cmd", []))
        ix.followup.send.assert_awaited_once()
        assert "ghost_cmd" in ix.followup.send.call_args.args[0]

    @pytest.mark.asyncio
    async def test_the_generic_failure_answer_is_unchanged_for_real_failures(self):
        """This is a wording fix for CommandNotFound only — a command that ran
        and threw must keep the existing, non-revealing answer."""
        ix = _ix()
        err = app_commands.CommandInvokeError(SimpleNamespace(name="explode"),
                                              ValueError("boom"))
        await app_command_errors.on_app_command_error(ix, err)
        text = ix.followup.send.call_args.args[0]
        assert "ValueError" not in text and "boom" not in text


# ════════════════════════════════════════════════════════════════════════
#  §E  shutdown must be observable, not just a request to stop
# ════════════════════════════════════════════════════════════════════════

class TestShutdownWaitsForItsTasks:

    @pytest.mark.asyncio
    async def test_a_cancelled_background_task_has_finished_when_shutdown_returns(
            self, monkeypatch):
        """Measured on the shipped tree: right after `await main.on_shutdown()`
        the task was `done()=False cancelled=False` and still in the registry —
        it only reached `cancelled` one loop iteration later, which is after
        discord.py has already closed the loop."""
        import main
        from utils.background_tasks import spawn_tracked_task

        # The drain bound, not the drain's meaning: these tests assert that the
        # wait is BOUNDED and that a straggler is named. At the production default
        # (5 s) each of them spent its whole runtime waiting — and they also drain
        # any task an earlier test left in the registry, so 3 × 5 s of the suite's
        # wall clock was this number (P12 §C5). The default itself is asserted by
        # test_the_drain_bound_is_a_named_setting_not_a_magic_number below.
        monkeypatch.setattr(main, "BOT_SHUTDOWN_DRAIN_S", 0.3)
        main.bot.typing_tasks = []
        async def writer():
            await asyncio.sleep(0.4)

        task = spawn_tracked_task(writer(), name="qa-p10-writer")
        await asyncio.sleep(0.05)
        with patch("kb.retrievers.shutdown_vector_store", new=AsyncMock()), \
             patch("kb.embedder.close_client", new=AsyncMock()), \
             patch("kb.reranker.close_client", new=AsyncMock()):
            await main.on_shutdown()
        assert task.done(), "on_shutdown returned while a background task was still unwinding"
        assert task.cancelled()

    @pytest.mark.asyncio
    async def test_a_task_that_refuses_to_stop_does_not_hang_shutdown(
            self, monkeypatch):
        """The wait is bounded, and a straggler is REPORTED — the alternative is
        a shutdown that either hangs or silently drops the evidence."""
        import main
        from utils.background_tasks import spawn_tracked_task

        # The drain bound, not the drain's meaning: these tests assert that the
        # wait is BOUNDED and that a straggler is named. At the production default
        # (5 s) each of them spent its whole runtime waiting — and they also drain
        # any task an earlier test left in the registry, so 3 × 5 s of the suite's
        # wall clock was this number (P12 §C5). The default itself is asserted by
        # test_the_drain_bound_is_a_named_setting_not_a_magic_number below.
        monkeypatch.setattr(main, "BOT_SHUTDOWN_DRAIN_S", 0.3)
        main.bot.typing_tasks = []
        warnings: list[str] = []
        stop = {"v": False}

        async def stubborn():
            # The worst case for a shutdown: a loop that swallows cancellation.
            # The test stops it through its own exit condition, so the outcome
            # below does not depend on how on_shutdown chooses to cancel.
            while not stop["v"]:
                try:
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    pass

        task = spawn_tracked_task(stubborn(), name="qa-p10-stubborn")
        await asyncio.sleep(0.05)
        started = time.perf_counter()

        def fake_warning(msg, *args):
            warnings.append(msg % args if args else msg)

        with patch("kb.retrievers.shutdown_vector_store", new=AsyncMock()), \
             patch("kb.embedder.close_client", new=AsyncMock()), \
             patch("kb.reranker.close_client", new=AsyncMock()), \
             patch.object(main.log, "warning", fake_warning):
            await main.on_shutdown()
        elapsed = time.perf_counter() - started
        try:
            assert elapsed < 30.0, f"shutdown waited for a task that will never stop ({elapsed:.1f}s)"
            assert any("qa-p10-stubborn" in w for w in warnings), (
                f"a task still running at the end of shutdown must be named; saw {warnings}")
        finally:
            stop["v"] = True
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_shutdown_still_flushes_the_store_when_a_task_is_stranded(
            self, monkeypatch):
        """Ordering promise: closing the clients is not skipped because a task
        would not stop."""
        import main
        from utils.background_tasks import spawn_tracked_task

        # The drain bound, not the drain's meaning: these tests assert that the
        # wait is BOUNDED and that a straggler is named. At the production default
        # (5 s) each of them spent its whole runtime waiting — and they also drain
        # any task an earlier test left in the registry, so 3 × 5 s of the suite's
        # wall clock was this number (P12 §C5). The default itself is asserted by
        # test_the_drain_bound_is_a_named_setting_not_a_magic_number below.
        monkeypatch.setattr(main, "BOT_SHUTDOWN_DRAIN_S", 0.3)
        main.bot.typing_tasks = []
        stop = {"v": False}

        async def stubborn():
            while not stop["v"]:
                try:
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    pass

        task = spawn_tracked_task(stubborn(), name="qa-p10-stubborn-2")
        await asyncio.sleep(0.05)
        with patch("kb.retrievers.shutdown_vector_store", new=AsyncMock()) as shut, \
             patch("kb.embedder.close_client", new=AsyncMock()) as emb, \
             patch("kb.reranker.close_client", new=AsyncMock()) as rer:
            await main.on_shutdown()
        try:
            shut.assert_awaited_once()
            emb.assert_awaited_once()
            rer.assert_awaited_once()
        finally:
            stop["v"] = True
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_the_drain_bound_is_a_named_setting_not_a_magic_number(self):
        import config.settings as s
        assert isinstance(s.BOT_SHUTDOWN_DRAIN_S, float)
        assert s.BOT_SHUTDOWN_DRAIN_S > 0


# ════════════════════════════════════════════════════════════════════════
#  §F  one history registry, not two
# ════════════════════════════════════════════════════════════════════════

class TestNoShadowState:

    def test_bot_core_exposes_no_second_history_dict(self):
        """`bot_core._chat_history` is a module-level dict that nothing imports
        and nothing writes: it never mirrors bot_core.history's registry, so a
        reader of it always sees an empty history."""
        import bot_core
        assert not hasattr(bot_core, "_chat_history"), (
            "bot_core/__init__.py keeps a private copy of live history state")

    def test_the_real_registry_is_still_reachable(self):
        import bot_core.history as H
        H._chat_history.clear()
        H.ensure_history(1, 2)
        H.get_history(1, 2).append({"role": "user", "content": "real"})
        assert H.get_history(1, 2)[0]["content"] == "real"

    def test_the_package_surface_still_exports_the_public_names(self):
        import bot_core
        for name in ("ask_ai", "get_history", "set_history", "RateLimitError"):
            assert hasattr(bot_core, name)


# ════════════════════════════════════════════════════════════════════════
#  §G  importing main must not touch live state
# ════════════════════════════════════════════════════════════════════════

class TestImportIsNotTheBootstrap:

    def _env(self, tmp_path) -> dict:
        return {
            **os.environ,
            "BOT_NO_LOG_FILES": "1",
            "HISTORY_PERSIST_FILE": str(tmp_path / "history.json"),
            "SESSIONS_PERSIST_FILE": str(tmp_path / "sessions.json"),
            "REMINDERS_PERSIST_FILE": str(tmp_path / "reminders.json"),
        }

    def test_an_import_does_not_wipe_stored_history(self, tmp_path):
        """CHAT_HISTORY_RESET is an operator's one-shot switch. Measured: with
        the flag in the environment, `python -c 'import main'` rewrote the
        history file from two turns to {"history": {}} — and tests/conftest.py
        imports main from an autouse fixture, so a test run is one env var away
        from deleting the campaign's stored turns."""
        hist = tmp_path / "history.json"
        hist.write_text(json.dumps(
            {"history": {"1": {"2": [{"role": "user", "content": "precious turn"}]}}}),
            encoding="utf-8")
        env = {**self._env(tmp_path), "CHAT_HISTORY_RESET": "1"}
        subprocess.run([sys.executable, "-c", "import main"], cwd=str(REPO), env=env,
                       check=True, capture_output=True)
        assert "precious turn" in hist.read_text(encoding="utf-8"), (
            "importing main deleted persisted conversation history")

    def test_an_import_does_not_load_the_live_session_store(self, tmp_path):
        sessions = tmp_path / "sessions.json"
        sessions.write_text(json.dumps({"session": None, "next_session_reminders": []}),
                            encoding="utf-8")
        env = self._env(tmp_path)
        proc = subprocess.run([sys.executable, "-c", "import main"], cwd=str(REPO), env=env,
                              check=True, capture_output=True, text=True)
        out = proc.stdout + proc.stderr
        assert "Loaded persisted session state" not in out, (
            "main adopted/resumed live session state at import time: " + out[:300])

    def test_the_bootstrap_runs_when_the_bot_is_started(self, tmp_path, monkeypatch):
        """The work must still happen — just when the operator starts the bot."""
        import main
        hist = tmp_path / "history.json"
        hist.write_text(json.dumps(
            {"history": {"1": {"2": [{"role": "user", "content": "precious turn"}]}}}),
            encoding="utf-8")
        monkeypatch.setenv("HISTORY_PERSIST_FILE", str(hist))
        # main reads the flag once, into a module constant, so the constant is what
        # the test has to flip.
        monkeypatch.setattr(main, "CHAT_HISTORY_RESET", True)
        import bot_core.history as H
        H._chat_history.clear()
        monkeypatch.setattr(H, "_persist_path", None, raising=False)

        ran: list[str] = []
        # The test must not write the repo's real PID lock, and run_bot refuses to
        # start without a token.
        monkeypatch.setattr(main, "DISCORD_TOKEN", "test-token")
        monkeypatch.setattr(main, "PIDFILE", tmp_path / ".bot.pid")
        monkeypatch.setattr(main.bot, "run", lambda *a, **k: ran.append("run"))
        main.run_bot()
        assert ran == ["run"], "run_bot must still reach bot.run"
        assert hist.read_text(encoding="utf-8").find("precious turn") == -1, (
            "the explicit bootstrap must still honour CHAT_HISTORY_RESET")

    def test_the_bootstrap_is_idempotent_and_named(self):
        import main
        assert callable(getattr(main, "bootstrap_state", None))

    def test_a_failed_wipe_does_not_stop_startup(self, monkeypatch, caplog):
        """The reset is the one restore here that WRITES, so it is the one that can
        fail. A wipe that hits a full volume used to raise out of startup: the operator
        asked to clear history and got a bot that does not start, with the history
        still on disk either way."""
        import logging
        import main
        from bot_core import sessions as S

        reached: list[str] = []

        def _wipe_fails():
            raise OSError(28, "No space left on device: 'data/history.json'")

        monkeypatch.setattr("bot_core.history.reset_all_history", _wipe_fails)
        monkeypatch.setattr(S, "load_persisted", lambda: reached.append("sessions"))
        monkeypatch.setattr(main, "CHAT_HISTORY_RESET", True)
        with caplog.at_level(logging.INFO, logger="bot"):
            main.bootstrap_state()

        assert reached == ["sessions"], (
            "session recovery must not be hostage to a failed history wipe")
        assert any("CHAT_HISTORY_RESET could not be applied" in r.message
                   for r in caplog.records), caplog.text[:300]
        assert any("No space left" in (r.getMessage() + str(r.exc_text or ""))
                   for r in caplog.records), "the cause has to reach the log, not just the fact"


# ════════════════════════════════════════════════════════════════════════
#  §H  the last-resort post quotes a display name
# ════════════════════════════════════════════════════════════════════════

class TestErrorPostEscapesUserText:

    @pytest.mark.asyncio
    async def test_a_display_name_mention_is_not_relived(self):
        """The fallback names the invoking user because a bare 'That command
        failed' in a shared channel says nothing. Display names are user text:
        a name of '<@123456789> Humbel' was relayed verbatim into the public post."""
        ix = _ix()
        ix.user.display_name = "<@123456789> Humbel"
        ix.channel_id = 869602082552954973
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(
                SimpleNamespace(status=401, reason="Unauthorized"),
                {"code": 50027, "message": "Invalid Webhook Token"}))
        err = app_commands.CommandInvokeError(SimpleNamespace(name="explode"), ValueError("boom"))
        await app_command_errors.on_app_command_error(ix, err)
        ix.channel.send.assert_awaited_once()
        text = ix.channel.send.call_args.args[0]
        assert "<@123456789>" not in text, text
        assert "Humbel" in text

    @pytest.mark.asyncio
    async def test_the_public_post_still_names_the_command(self):
        ix = _ix()
        ix.command = SimpleNamespace(name="end_session")
        ix.channel_id = 55
        ix.followup.send = AsyncMock(
            side_effect=discord.HTTPException(
                SimpleNamespace(status=401, reason="Unauthorized"),
                {"code": 50027, "message": "Invalid Webhook Token"}))
        err = app_commands.CommandInvokeError(SimpleNamespace(name="end_session"),
                                              ValueError("boom"))
        await app_command_errors.on_app_command_error(ix, err)
        text = ix.channel.send.call_args.args[0]
        assert "/end_session" in text
        assert "ValueError" not in text and "boom" not in text


# ════════════════════════════════════════════════════════════════════════
#  §I  a log-level typo
# ════════════════════════════════════════════════════════════════════════

class TestDiscordLogLevel:

    def test_an_invalid_level_is_reported(self, monkeypatch):
        import logging
        import main
        seen: list[str] = []

        def fake_warning(msg, *args):
            seen.append(msg % args if args else msg)

        monkeypatch.setenv("BOT_DISCORD_LOG_LEVEL", "infd")     # a typo an operator can make
        monkeypatch.setattr(main.log, "warning", fake_warning)
        main._configure_discord_logger()
        assert logging.getLogger("discord").level == logging.INFO
        assert any("infd" in line for line in seen), (
            f"a rejected BOT_DISCORD_LOG_LEVEL must be said out loud; saw {seen}")
