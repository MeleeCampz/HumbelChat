"""Tests for per-channel FIFO reply serialization (utils/channel_queue.py).

Regression context: Discord orders messages by send time, not request time.
Two concurrent /ai requests in one channel could interleave their replies
(e.g. the overflow part of a long first reply landed after the second
request's reply). channel_slot() must serialize delivery per channel, FIFO.
"""
from __future__ import annotations

import asyncio

import pytest

from utils.channel_queue import channel_slot, reset_channel_queue


@pytest.fixture(autouse=True)
def _fresh_queue():
    reset_channel_queue()
    yield
    reset_channel_queue()


@pytest.mark.asyncio
async def test_fifo_ordering():
    """Three concurrent requests are served strictly in arrival order."""
    order: list[int] = []
    started = asyncio.Event()

    async def worker(idx: int, hold: float):
        async with channel_slot(100, name=f"w{idx}"):
            order.append(idx)
            if idx == 0:
                started.set()
            await asyncio.sleep(hold)

    t0 = asyncio.create_task(worker(0, 0.05))
    await started.wait()          # worker 0 now holds the slot
    t1 = asyncio.create_task(worker(1, 0.02))
    await asyncio.sleep(0.01)     # let w1 register before w2 (arrival order)
    t2 = asyncio.create_task(worker(2, 0.01))

    await asyncio.gather(t0, t1, t2)
    assert order == [0, 1, 2]


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_break_queue():
    """A head waiter cancelled mid-wait drops out; the next waiter still gets served."""
    events: list[str] = []

    async def waiter(name: str):
        try:
            async with channel_slot(200):
                events.append(name)
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            events.append(f"{name}-cancelled")
            raise

    # Holder keeps the slot while w1 and w2 both queue up; w1 (the head
    # waiter) is cancelled before release. On release, the token must skip
    # past the cancelled w1 and land on w2.
    async with channel_slot(200):
        w1 = asyncio.create_task(waiter("w1"))
        await asyncio.sleep(0.02)   # w1 is now waiting (head of queue)
        w2 = asyncio.create_task(waiter("w2"))
        await asyncio.sleep(0.02)   # w2 is now waiting behind w1
        w1.cancel()
        await asyncio.gather(w1, return_exceptions=True)
    # outer block releases the slot here → should wake w2
    await asyncio.wait_for(w2, timeout=2.0)

    assert events == ["w1-cancelled", "w2"]


@pytest.mark.asyncio
async def test_different_channels_are_independent():
    """Holding channel A's slot does not block channel B."""
    async with channel_slot(300):
        # while 300 is busy, 301 must be immediately available
        got = []

        async def other_channel():
            async with channel_slot(301):
                got.append("b")

        t = asyncio.create_task(other_channel())
        await asyncio.wait_for(t, timeout=0.5)
        assert got == ["b"]


@pytest.mark.asyncio
async def test_slot_is_released_after_block():
    """Sequential acquisitions on the same channel all succeed."""
    for i in range(3):
        async with channel_slot(400):
            await asyncio.sleep(0.001)


def test_slot_survives_an_event_loop_change():
    """A contended slot must not strand the next request after the loop changes.

    A ``Queue`` binds to the loop that first makes it WAIT. The old bookkeeping
    kept one queue per channel for the process, so a channel whose slot had been
    contended in an earlier event loop handed that queue to the next request in a
    NEW loop — the token was in the queue, but the waiter blocked on a future
    owned by the finished loop. Measured on the pre-fix code as a HANG (the run
    had to be killed), which is why this test bounds itself: a test that hangs is
    a test that never reports anything.

    A bot loop restart reaches this; the suite reaches it today because
    pytest-asyncio builds a fresh loop per test — two tests contending the same
    channel id used to end in ``RuntimeError: <Queue …> is bound to a different
    event loop`` raised out of the request, not in the queue.
    """
    def cycle(tag: str) -> list[str]:
        done: list[str] = []

        async def holder() -> None:
            async with channel_slot(500, name=f"{tag}-holder"):
                done.append(f"{tag}-holder")
                await asyncio.sleep(0.05)

        async def waiter() -> None:
            async with channel_slot(500, name=f"{tag}-waiter"):
                done.append(f"{tag}-waiter")

        async def run() -> None:
            # Holder and waiter are SEPARATE tasks: the holder owns the slot so
            # the waiter genuinely waits, which is what binds the queue.
            h = asyncio.create_task(holder())
            await asyncio.sleep(0.01)
            w = asyncio.create_task(waiter())
            await asyncio.wait_for(asyncio.gather(h, w), timeout=3.0)

        asyncio.run(run())
        return done

    assert cycle("loop-A") == ["loop-A-holder", "loop-A-waiter"]
    # Pre-fix: RuntimeError("… is bound to a different event loop") — the queue
    # that loop A left behind cannot be waited on from loop B.
    assert cycle("loop-B") == ["loop-B-holder", "loop-B-waiter"]


@pytest.mark.asyncio
async def test_same_loop_reuses_the_same_queue():
    """Within one loop the slot is NOT rebuilt — FIFO and its waiters survive."""
    from utils.channel_queue import _queue_for

    first = _queue_for(600)
    async with channel_slot(600):
        assert _queue_for(600) is first
    assert _queue_for(600) is first
