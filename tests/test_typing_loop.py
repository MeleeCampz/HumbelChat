"""utils.typing_loop — stop conditions (code review §2.6) and cancellation.

The docstring always promised "stops on Discord Forbidden / channel-gone
errors"; the old code swallowed every exception and kept retrying until the
duration lapsed. These tests pin the promised behaviour.

The P1 sweep added two more: the re-send interval has to stay inside Discord's
10-second typing-indicator expiry, and a cancelled loop must END cancelled
instead of swallowing the cancellation and looking like a clean finish.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import discord
import pytest

import utils.typing_loop as tl
from utils.typing_loop import typing_loop_task


class _BoomChannel:
    """Raises ``exc`` on every typing() call."""

    def __init__(self, exc: BaseException):
        self.calls = 0
        self.exc = exc

    async def typing(self):
        self.calls += 1
        raise self.exc


class _FlakyChannel:
    """1st call: a transient transport hiccup. Afterwards: success (and yield
    to the event loop so the caller can cancel us)."""

    def __init__(self) -> None:
        self.calls = 0

    async def typing(self):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("hub hiccup")
        await asyncio.sleep(0)


class _PatientChannel:
    """Always succeeds; yields so an outside cancel can land."""

    def __init__(self) -> None:
        self.calls = 0

    async def typing(self):
        self.calls += 1
        await asyncio.sleep(0)


class TestStopsOnDiscordErrors:
    # typing() raises before any sleep, so these need no sleep patching at all:
    # duration None would loop forever if the error were swallowed.

    async def test_forbidden_stops_after_one_attempt(self):
        ch = _BoomChannel(discord.Forbidden(MagicMock(), {}))
        await asyncio.wait_for(typing_loop_task(ch, None), timeout=2)
        assert ch.calls == 1

    async def test_not_found_stops_after_one_attempt(self):
        ch = _BoomChannel(discord.NotFound(MagicMock(), {}))
        await asyncio.wait_for(typing_loop_task(ch, None), timeout=2)
        assert ch.calls == 1


class TestRetryAndCancellation:

    async def test_transient_errors_are_retried(self, monkeypatch):
        """A transport hiccup must not end the loop; the next tick retries."""
        monkeypatch.setattr(tl, "_TYPING_INTERVAL_S", 0.01)
        ch = _FlakyChannel()
        task = asyncio.create_task(typing_loop_task(ch, None))
        for _ in range(30):
            await asyncio.sleep(0.01)
            if ch.calls >= 3:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ch.calls >= 3, "a transient error ended the typing loop"

    async def test_cancelling_the_loop_ends_it_cancelled(self, monkeypatch):
        """``task.cancel()`` must produce a cancelled task, not a clean return.

        The loop used to catch CancelledError from typing() and break, so the
        task finished "successfully" — the only way the old suite could stop an
        open-ended loop was a test double raising a fake CancelledError.
        """
        monkeypatch.setattr(tl, "_TYPING_INTERVAL_S", 0.01)
        ch = _PatientChannel()
        task = asyncio.create_task(typing_loop_task(ch, None))
        for _ in range(10):
            await asyncio.sleep(0.01)
            if ch.calls >= 2:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        assert ch.calls >= 2

    async def test_interval_stays_inside_discords_expiry_window(self):
        """Discord's indicator expires 10 s after a send; re-send before that.

        discord.py's own context-manager typing re-sends every 5 s for exactly
        this reason. At 10 s the indicator had already expired (plus HTTP
        latency) when the next send landed, so it flickered off between sends.
        """
        assert tl._TYPING_INTERVAL_S < 10.0

    async def test_positive_duration_still_bounds_the_loop(self, monkeypatch):
        """A duration still ends the loop on its own — no cancel needed."""
        monkeypatch.setattr(tl, "_TYPING_INTERVAL_S", 0.01)
        ch = _PatientChannel()
        await asyncio.wait_for(typing_loop_task(ch, 0.05), timeout=2)
        assert 1 <= ch.calls <= 10, ch.calls
