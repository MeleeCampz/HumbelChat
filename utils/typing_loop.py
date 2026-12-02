"""Typing-indicator task for long-pending AI responses."""
from __future__ import annotations
import asyncio
import logging
from typing import Any

import discord

log = logging.getLogger(__name__)

# Discord's own "is typing…" indicator EXPIRES 10 s after a send_typing POST,
# which is why discord.py's context-manager form re-sends every 5 s. Sending at
# exactly 10 s lands on the expiry plus HTTP round-trip latency: the indicator
# dropped out between sends instead of holding steady for the whole wait.
_TYPING_INTERVAL_S: float = 8.0


async def typing_loop_task(channel: Any, duration_sec: float | None = 30) -> None:
    """Send typing indicators every ``_TYPING_INTERVAL_S`` seconds.

    Used while a deferred interaction is waiting on the AI backend.

    Args:
        channel: The Discord TextChannel to send typing indicators on.
        duration_sec: How long to keep sending typing. Defaults to 30 s.
            Pass ``None`` (or a non-positive value) to run *until the task is
            cancelled* — used by the streaming path where generation time is
            unbounded and the caller cancels the loop when the reply completes
            (P3 #24).

    The loop stops on Discord ``Forbidden``/channel-gone errors, on loop
    closure (shutting down), or when the duration elapses.
    """
    loop = asyncio.get_running_loop()
    if duration_sec is None or duration_sec <= 0:
        end_at = None
    else:
        end_at = loop.time() + duration_sec
    while end_at is None or loop.time() < end_at:
        try:
            await channel.typing()
        except asyncio.CancelledError:
            # A cancelled task must END cancelled. Swallowing it here made
            # `task.cancel(); await task` look like a clean finish, and left the
            # only way to stop this loop being a fake CancelledError raised by a
            # test double.
            raise
        except TypeError:
            # Event loop already closed (shutting down) — stop immediately
            break
        except discord.Forbidden:
            # Typing permission revoked (or channel deleted under us) —
            # retrying every 10 s until the duration lapses was the old
            # behaviour; the docstring always promised a stop (code review §2.6).
            break
        except discord.NotFound:
            # Channel gone — nothing to signal on.
            break
        except Exception as exc:  # noqa: BLE001 — retried at the next interval
            # P14 §B6: retrying is the documented behaviour (a transient transport
            # hiccup must not end the indicator before the reply lands), but a typing
            # indicator that never appears is invisible from Discord — the log is the
            # only place it exists. It used to say nothing at all, so "the bot never
            # shows typing" had no observable cause.
            log.debug(
                "typing indicator send failed (%s: %s) — retrying in %.1f s",
                type(exc).__name__, exc, _TYPING_INTERVAL_S,
            )
        await asyncio.sleep(_TYPING_INTERVAL_S)
