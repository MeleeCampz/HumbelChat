"""Per-channel FIFO serialization for outbound AI replies.

Why this exists
---------------
Discord orders messages by *send time*, not by request time. When two /ai
requests run concurrently in the same channel, an older request's later
messages (e.g. the overflow chunks of a >2000-char reply) can land AFTER a
newer request's first message — so the user sees responses interleaved:

    [req 1 part 1]   [req 2 reply]   [req 1 part 2]     ← wrong order

Every AI reply path (slash and prefix) must therefore hold this channel's
slot for the *entire* duration of its request
+ delivery. Requests are served strictly FIFO: a new request never cuts in
front of an in-flight one.

Design notes
------------
- One ``asyncio.Queue(maxsize=1)`` per channel id, pre-loaded with a single
  token. Holding the slot == holding the token.
- Hand-off is strictly FIFO: ``asyncio.Queue`` wakes waiting ``get()``
  coroutines in arrival order (internal getter deque), and the token is
  handed to exactly one waiter at a time. Cancellation while waiting is
  handled inside ``asyncio.Queue.get`` — a cancelled waiter simply drops
  out of line without corrupting the queue.
- One tiny Queue object per channel, kept while its event loop is the running
  one, so a late ``put`` can never target a torn-down queue.
- A queue belongs to ONE event loop: ``asyncio.Queue`` binds itself to the loop
  that first makes it WAIT, and every later wait is tied to that loop. See
  :func:`_queue_for` for what a replaced loop does to a queue.
"""
from __future__ import annotations

import asyncio
import logging
import time
import weakref
from contextlib import asynccontextmanager
from typing import AsyncIterator

log = logging.getLogger("bot.channel_queue")


class _Slot:
    """A channel's token queue, plus the event loop that queue is bound to.

    The loop is held weakly on purpose: this bookkeeping must not be what keeps
    a dead loop alive, and a collected loop is exactly the signal that its queue
    can no longer be waited on.
    """

    __slots__ = ("loop_ref", "queue")

    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[None]) -> None:
        self.loop_ref = weakref.ref(loop)
        self.queue = queue


# channel_id -> its token queue + the loop that queue belongs to.
# Created on first use and NEVER evicted (audit L10, deliberate): each entry is
# one tiny Queue for a channel the bot has replied in at least once — bounded by
# active channels, negligible memory. Any eviction scheme would have to race new
# _queue_for() callers or hand over a queue with waiters on it; that risk is
# worse than the leak. The ONE exception is a loop change, where keeping the old
# queue is not a leak but a deadlock.
_slots: dict[int, _Slot] = {}


def _queue_for(channel_key: int) -> asyncio.Queue[None]:
    """Return this channel's token queue FOR THE RUNNING EVENT LOOP.

    A contended ``asyncio.Queue`` binds to the loop that first waited on it and
    refuses every later wait from another loop. A slot kept across an event-loop
    replacement (a bot loop that was restarted, or a test run that builds a loop
    per test) therefore strands the next requester: the token is sitting in the
    queue, but the waiter blocks on a future owned by the dead loop forever. Measured
    here as a HANG, not an error — the request acquires nothing and never replies.

    Same loop → the same queue, so FIFO order and its waiters are preserved.
    Different loop → a fresh free slot, because the old one cannot be waited on.
    """
    loop = asyncio.get_running_loop()
    entry = _slots.get(channel_key)
    if entry is not None:
        bound = entry.loop_ref()
        if bound is loop:
            return entry.queue
        log.info(
            "channel_slot: channel=%s slot re-bound to event loop %s (the queue "
            "belonged to %s and cannot be waited on from here)",
            channel_key, id(loop),
            id(bound) if bound is not None else "a finished loop",
        )
    q: asyncio.Queue[None] = asyncio.Queue(maxsize=1)
    q.put_nowait(None)  # the token — channel starts free
    _slots[channel_key] = _Slot(loop, q)
    return q


@asynccontextmanager
async def channel_slot(channel_id: int | None, *, name: str = "") -> AsyncIterator[None]:
    """Hold this channel's reply slot for the duration of the block.

    Grants are strictly FIFO in arrival order. ``channel_id=None`` falls
    back to a single shared global slot (defensive; DMs should still have a
    real channel id).

    Usage::

        async with channel_slot(channel_id, name="ai-command"):
            ... do the AI request AND deliver every message of the reply ...
    """
    key = channel_id if channel_id is not None else 0
    q = _queue_for(key)
    # Time the WAIT around q.get() itself — computing waited_s BEFORE the
    # await always logged ~0s, and deriving held_s from (started + waited_s)
    # measured queue+hold as "hold".
    wait_started = time.monotonic()
    await q.get()  # wait our turn (FIFO); we now own the channel slot
    waited_s = time.monotonic() - wait_started
    log.info(
        "channel_slot: channel=%s name=%r ACQUIRED after %.1fs wait (%d waiting behind)",
        key, name, waited_s, q.qsize(),
    )
    hold_started = time.monotonic()
    try:
        yield
    finally:
        held_s = time.monotonic() - hold_started
        log.info(
            "channel_slot: channel=%s name=%r RELEASED after %.1fs hold",
            key, name, held_s,
        )
        q.put_nowait(None)  # hand the slot to the next waiter (or leave free)


def reset_channel_queue() -> None:
    """Clear all bookkeeping (test helper)."""
    _slots.clear()
