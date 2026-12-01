"""Tests for the persistent reminder store (bot_core.reminders)."""
from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import patch

import pytest

from bot_core import reminders as R


@pytest.fixture
def store_path(tmp_path, monkeypatch):
    p = tmp_path / "reminders.json"
    monkeypatch.setenv("REMINDERS_PERSIST_FILE", str(p))
    monkeypatch.setattr(R, "_store_path", None, raising=False)
    R._reminders.clear()
    R._tasks.clear()
    R._retry_tasks.clear()
    for _name in ("_deliver_locks", "_deliver_lock_waiters"):
        _state = getattr(R, _name, None)
        if _state is not None:
            _state.clear()
    yield p
    R.cancel_pending_tasks()
    monkeypatch.setattr(R, "_store_path", None, raising=False)
    R._reminders.clear()
    R._tasks.clear()
    R._retry_tasks.clear()
    for _name in ("_deliver_locks", "_deliver_lock_waiters"):
        _state = getattr(R, _name, None)
        if _state is not None:
            _state.clear()


class TestReminderStore:

    def test_schedule_writes_file(self, store_path):
        rid = R.schedule_reminder(999, "hello", 300)
        assert store_path.exists()
        payload = json.loads(store_path.read_text())
        assert rid in payload
        assert payload[rid]["message"] == "hello"
        assert payload[rid]["delay_sec"] == 300
        assert payload[rid]["fired"] is False

    def test_schedule_returns_unique_ids(self, store_path):
        r1 = R.schedule_reminder(1, "a", 60)
        r2 = R.schedule_reminder(2, "b", 120)
        assert r1 != r2

    def test_cancel_reminder(self, store_path):
        rid = R.schedule_reminder(999, "hello", 300)
        assert R.cancel_reminder(rid) is True
        assert R.cancel_reminder(rid) is False
        payload = json.loads(store_path.read_text())
        assert rid not in payload

    def test_list_reminders(self, store_path):
        R.schedule_reminder(1, "a", 60)
        R.schedule_reminder(2, "b", 120)
        R._reminders[  # simulate a fired reminder
            "fired1"
        ] = {"channel_id": 1, "message": "x", "delay_sec": 60,
             "fires_at": time.time(), "created_at": time.time(), "fired": True}
        active = R.list_reminders()
        assert len(active) == 2
        assert all(not r["fired"] for r in active)

    def test_corrupt_file_does_not_raise(self, store_path):
        store_path.write_text("{{{not json")
        # rearm should not raise
        count = R.rearm_pending_reminders()
        assert count == 0

    def test_rearm_past_due_reminder(self, store_path):
        # Simulate a reminder that was set 200s ago and is due now
        R._reminders["past1"] = {
            "channel_id": 42,
            "message": "overdue",
            "delay_sec": 300,
            "fires_at": time.time() - 100,  # 100s ago
            "created_at": time.time() - 400,
            "fired": False,
        }
        count = R.rearm_pending_reminders()
        assert count == 1

    def test_rearm_future_reminder(self, store_path):
        R._reminders["future1"] = {
            "channel_id": 42,
            "message": "later",
            "delay_sec": 600,
            "fires_at": time.time() + 500,
            "created_at": time.time() - 100,
            "fired": False,
        }
        count = R.rearm_pending_reminders()
        assert count == 1

    def test_fired_reminder_not_rearmed(self, store_path):
        R._reminders["fired1"] = {
            "channel_id": 42,
            "message": "done",
            "delay_sec": 60,
            "fires_at": time.time() - 300,
            "created_at": time.time() - 400,
            "fired": True,
        }
        count = R.rearm_pending_reminders()
        assert count == 0

    def test_persistence_disabled_via_empty_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("REMINDERS_PERSIST_FILE", "")
        monkeypatch.setattr(R, "_store_path", None, raising=False)
        R._reminders.clear()
        rid = R.schedule_reminder(1, "no-persist", 60)
        # In-memory state should still work
        assert rid in R._reminders
        assert R._reminders[rid]["message"] == "no-persist"


class TestP1_15DelayCap:
    """P1 #15: /remind must cap absurd delays (e.g. 10^9 s) so a reminder —
    and its background task — doesn't live forever. Both the store and the
    user-facing command share the same 30-day cap.
    """

    def test_clamp_reminder_delay(self):
        assert R.clamp_reminder_delay(60) == 60                    # under cap unchanged
        assert R.clamp_reminder_delay(R.MAX_REMINDER_DELAY_SEC) == R.MAX_REMINDER_DELAY_SEC
        assert R.clamp_reminder_delay(10 ** 9) == R.MAX_REMINDER_DELAY_SEC
        assert R.clamp_reminder_delay(-5) == -5                    # negatives pass through (min enforced by cmd)

    def test_schedule_clamps_absurd_delay(self, store_path):
        """The TODO's verify case: a 40-day request is stored at <= 30 days."""
        forty_days = 40 * 24 * 3600
        rid = R.schedule_reminder(999, "hello", forty_days)
        stored = R._reminders[rid]
        assert stored["delay_sec"] == R.MAX_REMINDER_DELAY_SEC
        assert stored["delay_sec"] <= 30 * 24 * 3600
        # and fires_at reflects the clamped (not requested) delay
        assert stored["fires_at"] <= time.time() + R.MAX_REMINDER_DELAY_SEC + 1

    def test_schedule_preserves_normal_delay(self, store_path):
        rid = R.schedule_reminder(999, "hello", 3600)
        assert R._reminders[rid]["delay_sec"] == 3600

    @pytest.mark.asyncio
    async def test_remind_command_clamps_and_notifies(self, ix):
        """An over-cap /remind (1000 hours, ~41.6 days) is scheduled at the
        30-day cap with a 'max I can schedule' notice. (The command offers
        s/min/h units, so hours is used to exceed the 30-day cap.)"""
        from commands.utility_commands import handle_remind_command

        with patch("bot_core.reminders.schedule_reminder") as sched:
            await handle_remind_command(
                ix, time_value=1000, time_unit="hours", message="way in the future"
            )

        # Scheduled with the clamped delay, not the requested ~41.6 days.
        sched.assert_called_once()
        delay_arg = sched.call_args.args[2]
        assert delay_arg == R.MAX_REMINDER_DELAY_SEC
        assert delay_arg <= 30 * 24 * 3600

        joined = " ".join(ix._sent)
        assert "30 days" in joined
        assert "max I can schedule" in joined

    @pytest.mark.asyncio
    async def test_remind_command_normal_delay_no_cap_notice(self, ix):
        """Regression guard: a normal delay is unaffected by the cap logic."""
        from commands.utility_commands import handle_remind_command

        with patch("bot_core.reminders.schedule_reminder") as sched:
            await handle_remind_command(ix, time_value=2, time_unit="hours", message="standup")

        assert sched.call_args.args[2] == 2 * 3600
        joined = " ".join(ix._sent)
        assert "max I can schedule" not in joined
        assert "2 hour" in joined


class TestStoreEntryValidation:
    """The store is a hand-editable JSON file that also holds entries written by
    older builds, and nothing checked what came out of it. rearm_pending_reminders
    read ``int(info["fires_at"])`` straight from the file, so ONE legacy or
    mistyped entry raised out of on_ready and NO reminder was re-armed that
    boot — the valid ones included."""

    def _write(self, path, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    async def test_a_legacy_entry_does_not_abort_the_rearm(self, store_path):
        good = {
            "channel_id": 5, "message": "valid one", "delay_sec": 60,
            "fires_at": time.time() + 60, "created_at": time.time(), "fired": False,
        }
        legacy = {"channel_id": 5, "message": "written by an older build", "delay_sec": 60}
        self._write(store_path, {"legacy1": legacy, "good1": good})

        rearmed = R.rearm_pending_reminders()

        assert rearmed == 1, "the valid reminder must still be re-armed"
        assert "legacy1" not in R._reminders
        R.cancel_pending_tasks()

    async def test_malformed_entries_are_dropped_and_said_out_loud(self, store_path, caplog):
        self._write(store_path, {
            "not_a_dict": ["channel_id", 5],
            "no_channel": {"message": "hi", "fires_at": time.time() + 60},
            "bad_channel": {"channel_id": "not-a-snowflake", "message": "hi",
                            "fires_at": time.time() + 60},
            "no_message": {"channel_id": 5, "fires_at": time.time() + 60},
            "empty_message": {"channel_id": 5, "message": "   ", "fires_at": time.time() + 60},
            "no_fires_at": {"channel_id": 5, "message": "hi"},
        })
        with caplog.at_level("WARNING", logger="bot.reminders"):
            R._load()

        assert R._reminders == {}
        text = caplog.text
        for rid in ("not_a_dict", "no_channel", "bad_channel", "no_message",
                    "empty_message", "no_fires_at"):
            assert rid in text, f"{rid} was dropped silently"

    async def test_hand_edited_numbers_are_accepted_not_rejected(self, store_path):
        """The file is edited by hand: "1730000000.5" is a typo nobody should
        lose a reminder over, while "soon" is not a deadline."""
        self._write(store_path, {
            "hand": {"channel_id": "42", "message": "typed by hand",
                     "fires_at": str(time.time() + 60), "fired": False},
        })
        assert R.rearm_pending_reminders() == 1
        entry = R._reminders["hand"]
        assert entry["channel_id"] == 42 and isinstance(entry["fires_at"], float)
        R.cancel_pending_tasks()

    async def test_a_garbage_deadline_is_dropped(self, store_path, caplog):
        self._write(store_path, {"soon": {"channel_id": 5, "message": "hi", "fires_at": "soon"}})
        with caplog.at_level("WARNING", logger="bot.reminders"):
            assert R.rearm_pending_reminders() == 0
        assert "soon" in caplog.text


class TestDeliveryLockIsSharedState:
    """The per-reminder lock exists so one reminder cannot be delivered twice at
    once (a re-arm replacing a live task, a retry firing beside a re-arm).  Its
    prune checked only "my holder is gone", so a delivery that finished while
    another was QUEUED on the same lock deleted it, and the next caller built a
    fresh lock and started sending beside the one already in flight: two pings."""

    @staticmethod
    async def _spinUntil(len_gates: int, gates: list, needed: int, inflight: list | None = None):
        """Yield to the loop until *needed* deliveries are inside, or give up.

        Bounded on purpose: an unbounded ``while …: await asyncio.sleep(0)`` spins
        forever without ever letting the awaited task run, which is how this test
        hung the suite the first time it was written."""
        for _ in range(2000):
            await asyncio.sleep(0)
            if len(gates) >= needed:
                return
        raise AssertionError(f"only {len(gates)} of {needed} deliveries ever started")

    async def test_queued_deliveries_never_run_side_by_side(self, store_path, monkeypatch):
        rid = "dup123"
        R._reminders[rid] = {"channel_id": 5, "message": "ping", "delay_sec": 0,
                             "fires_at": time.time(), "fired": False}

        inflight = 0
        worst = 0
        gates: list[asyncio.Event] = []

        async def instrumented(rid_, channel_id, message):
            nonlocal inflight, worst
            gate = asyncio.Event()
            gates.append(gate)
            inflight += 1
            worst = max(worst, inflight)
            await gate.wait()
            inflight -= 1

        monkeypatch.setattr(R, "_deliver_reminder", instrumented)

        # A is delivered; B is queued on A's lock; A finishes and its finally
        # decides whether the lock survives (it must, because B is still on it).
        task_a = asyncio.create_task(R._fire(rid, 5, "ping", 0))
        await self._spinUntil(len(gates), gates, 1)
        task_b = asyncio.create_task(R._fire(rid, 5, "ping", 0))
        for _ in range(5):
            await asyncio.sleep(0)          # B registers as a waiter on the SAME lock
        gates[0].set()
        await task_a
        await self._spinUntil(len(gates), gates, 2)   # B is mid-delivery

        # C arrives while B is still sending: with a lock that was pruned early it
        # gets a brand-new lock and pings beside B.
        task_c = asyncio.create_task(R._fire(rid, 5, "ping", 0))
        for _ in range(5):
            await asyncio.sleep(0)
        assert worst == 1, f"{worst} deliveries for the same reminder ran at the same time"

        gates[1].set()
        await task_b
        await self._spinUntil(len(gates), gates, 3)   # C finally gets its turn
        gates[2].set()
        await task_c

        assert inflight == 0
        assert rid not in R._deliver_locks, "the lock must still be pruned once nobody holds it"
        assert rid not in R._deliver_lock_waiters


class TestRetryCancellationContract:
    """Every other background task in this repo logs a cancellation and then
    LETS it propagate (utils.background_tasks' typing loop). The retry loop used
    to swallow it, so a retry cancelled mid-delivery looked like a completed one."""

    async def test_a_retry_cancelled_mid_delivery_is_reported_cancelled(self, store_path, monkeypatch):
        rid = "retry1"
        R._reminders[rid] = {"channel_id": 5, "message": "ping", "delay_sec": 0,
                             "fires_at": time.time(), "fired": False}
        monkeypatch.setattr(R, "_RETRY_DELAYS", (0, 0))

        async def cancelled_delivery(*args, **kwargs):
            raise asyncio.CancelledError()

        monkeypatch.setattr(R, "_fire", cancelled_delivery)

        R._schedule_retry(rid, 0)
        task = R._retry_tasks[rid]
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled(), "a cancelled retry must report itself as cancelled, not as done"
