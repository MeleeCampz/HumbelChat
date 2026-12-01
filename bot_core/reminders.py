"""Persistent reminder store with re-arm on startup.

Reminders survive bot restarts via a JSON file (data/reminders.json).
Call ``rearm_pending_reminders()`` from ``on_ready`` to re-schedule
any that were pending before a crash/restart.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # only for the _resolve_bot return annotation
    import discord

log = logging.getLogger("bot.reminders")

# ── Disk layout ──────────────────────────────────────────────────────────
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_DEFAULT_PATH = _REPO_ROOT / "data" / "reminders.json"

_store_path: pathlib.Path | None = None
_lock = threading.Lock()

# rid -> reminder info dict  (in-memory cache of the file)
_reminders: dict[str, dict[str, Any]] = {}

# rid -> live asyncio.Task  (not persisted)
_tasks: dict[str, asyncio.Task[Any]] = {}


# How many failed delivery attempts are tolerated before a reminder is
# dropped.  Protects permanently-undeliverable reminders (e.g. a channel
# whose permissions were revoked after scheduling) from being retried on
# every restart/reconnect forever.
MAX_DELIVERY_ATTEMPTS = 3

# P1 #15: hard cap on a reminder's delay (seconds) — 30 days. Without it an
# absurd request (e.g. 10^9 s) is persisted and its background task + JSON
# entry live forever. Both the /remind command (user-facing clamp + notice) and
# schedule_reminder (the store's own guard) share this constant + clamp.
MAX_REMINDER_DELAY_SEC = 30 * 24 * 3600


def clamp_reminder_delay(delay_sec: int) -> int:
    """Clamp a requested reminder delay to [0, MAX_REMINDER_DELAY_SEC].

    P1 #15: arbitrary (even absurd) delays were accepted and persisted
    forever. Callers use this so a 40-day request becomes a 30-day reminder
    instead of an unbounded one. Negative/zero values are returned as-is (the
    <10 s minimum is enforced elsewhere, by the command)."""
    if delay_sec > MAX_REMINDER_DELAY_SEC:
        return MAX_REMINDER_DELAY_SEC
    return delay_sec

# Transient failures: the bot instance itself is momentarily unavailable
# (gateway hiccup / resume in progress).  These get an IN-SESSION backoff
# retry so a reminder does not sit until the next restart just because the
# websocket blipped at the wrong second.  Hard channel errors (forbidden,
# not-found) do NOT retry — they will keep failing identically.
_RETRY_DELAYS: tuple[int, ...] = (30, 120)
# A reminder re-armed this far (or more) past its deadline is stale — the
# user isn't sitting by the channel for it anymore.  Drop instead of dump.
STALE_GRACE_SEC: int = 5 * 60
_retry_tasks: dict[str, asyncio.Task[Any]] = {}
_deliver_locks: dict[str, asyncio.Lock] = {}
# How many ``_fire`` calls are currently on each lock.  A lock is shared state:
# whoever removes it must know nobody else is standing on it (see _fire).
_deliver_lock_waiters: dict[str, int] = {}


# ── Path resolution ──────────────────────────────────────────────────────

_persist_disabled_warned = False


def _resolve_path() -> pathlib.Path | None:
    global _store_path, _persist_disabled_warned
    if _store_path is not None:
        return _store_path if _store_path else None
    env = os.environ.get("REMINDERS_PERSIST_FILE")
    if env is not None:
        if not env and not _persist_disabled_warned:
            # An EMPTY value (as opposed to an unset variable) explicitly disables
            # persistence — queued reminders would be wiped on every restart.
            log.warning(
                "REMINDERS_PERSIST_FILE is set to an EMPTY value — reminder persistence is "
                "DISABLED: queued reminders are memory-only and will be LOST on every bot "
                "restart. Comment out the line in .env to use the default (%s).",
                _DEFAULT_PATH)
            _persist_disabled_warned = True
        _store_path = pathlib.Path(env) if env else None
        return _store_path if _store_path else None
    return _DEFAULT_PATH


# ── Persistence ──────────────────────────────────────────────────────────

def _save() -> None:
    path = _resolve_path()
    if path is None:
        return
    with _lock:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(_reminders, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError) as e:
            # The three ways a JSON file write can fail (disk, a value json.dumps
            # cannot serialise, an encoding problem).  Anything else is a bug in
            # this module and must raise, not be logged as a storage warning.
            log.warning("Failed to persist reminders: %s", e)


def _as_number(value: Any) -> float | None:
    """Coerce a stored number, accepting what a hand-edited JSON file produces.

    ``"1764000000.5"`` is a typo someone typed into the file by hand and is not a
    reason to lose a reminder; ``"soon"`` is not a deadline.  Booleans are
    rejected explicitly — ``True`` is an ``int`` in Python and would otherwise
    arm a reminder for 1970.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _validate_entry(rid: str, raw: Any) -> dict[str, Any] | None:
    """Normalise one stored reminder, or reject it (and say why).

    The store is a hand-editable JSON file (``data/reminders.json``) that also
    carries entries written by OLDER builds, and until now nothing checked what
    came out of it: ``rearm_pending_reminders`` did ``int(info["fires_at"])``
    straight from the file, so a single legacy or mistyped entry raised
    ``KeyError``/``TypeError`` out of ``on_ready`` and NO reminder was re-armed
    that boot — valid ones included.  The same raw entry reaches ``/reminders``
    formatting and the delete path.

    Rejecting is loud rather than silent: a reminder the bot refuses to arm is
    something the operator can only find in the log.
    """
    if not isinstance(raw, dict):
        log.warning("reminder %s: store entry is %s, not an object — dropped", rid, type(raw).__name__)
        return None

    out: dict[str, Any] = dict(raw)

    # A snowflake must NOT go through float(): Discord ids are ~1e18 and a
    # double is exact only to 2^53 (~9e15), so coercing one would silently
    # rewrite the channel.  int() on an int or a digit string is exact.
    raw_cid = raw.get("channel_id")
    if isinstance(raw_cid, bool) or not isinstance(raw_cid, (int, str)):
        log.warning("reminder %s: no usable channel_id (%r) — dropped", rid, raw_cid)
        return None
    try:
        channel_id = int(raw_cid)
    except ValueError:
        log.warning("reminder %s: no usable channel_id (%r) — dropped", rid, raw_cid)
        return None
    if channel_id <= 0:
        log.warning("reminder %s: channel_id %s is not a snowflake — dropped", rid, channel_id)
        return None
    out["channel_id"] = channel_id

    message = raw.get("message")
    if not isinstance(message, str) or not message.strip():
        log.warning("reminder %s: message is %s — dropped", rid, type(message).__name__)
        return None
    out["message"] = message

    fires_at = _as_number(raw.get("fires_at"))
    if fires_at is None:
        log.warning("reminder %s: no usable fires_at (%r) — dropped", rid, raw.get("fires_at"))
        return None
    out["fires_at"] = fires_at

    # The rest are optional bookkeeping: coerce what is there, default what is
    # missing, and never let a cosmetic field drop a real reminder.
    delay = _as_number(raw.get("delay_sec"))
    out["delay_sec"] = int(delay) if delay is not None else 0
    out["fired"] = bool(raw.get("fired", False))
    attempts = _as_number(raw.get("attempts"))
    out["attempts"] = int(attempts) if attempts is not None else 0
    return out


def _load() -> None:
    path = _resolve_path()
    if path is None or not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        # Unreadable file, truncated JSON, bad encoding (both JSONDecodeError and
        # UnicodeDecodeError are ValueError).  A store problem is logged and the
        # bot starts with an empty store; a bug is not swallowed.
        log.warning("Could not load reminders file: %s", e)
        return
    if not isinstance(raw, dict):
        log.warning("Could not load reminders file: expected an object, got %s",
                    type(raw).__name__)
        return

    valid: dict[str, dict[str, Any]] = {}
    for rid, entry in raw.items():
        ok = _validate_entry(str(rid), entry)
        if ok is not None:
            valid[str(rid)] = ok
    dropped = len(raw) - len(valid)
    _reminders.clear()
    _reminders.update(valid)
    if dropped:
        log.warning("Dropped %d malformed reminder entr(ies) while loading", dropped)
    log.info("Loaded %d persisted reminder(s)", len(_reminders))


def _resolve_bot() -> discord.Client | None:
    """The running logged-in bot, or None (see :func:`bot_core.channel_delivery.get_bot`).

    Delegates to the shared resolver so every delivery path uses ONE lookup
    with real diagnostics.  Kept as a separate function so tests can
    monkeypatch exactly one thing.
    """
    from bot_core.channel_delivery import get_bot
    return get_bot()


# ── Firing logic ─────────────────────────────────────────────────────────

async def _fire(rid: str, channel_id: int, message: str, delay: int) -> None:
    """Sleep then send the reminder message.

    Delivery uses :func:`bot_core.channel_delivery.send_to_channel` so a
    missing local cache entry (e.g. a private channel the bot cannot see)
    does not cause a silent skip — it falls back to a REST fetch and, on
    genuine failure, logs loudly and keeps the reminder un-fired (so a
    re-arm can retry it) instead of marking a delivery that never happened.
    """
    try:
        await asyncio.sleep(delay)
    except asyncio.CancelledError:
        log.info("Reminder %s cancelled", rid)
        return

    info = _reminders.get(rid)
    if info is None or info.get("fired"):
        return
    if "fires_at" in info and time.time() - info["fires_at"] > STALE_GRACE_SEC:
        # Re-armed far after the deadline (bot was down, or repeated delivery
        # failures).  The point of a timed reminder has passed — deliver it
        # anyway: users reported "it didn't work" when reminders silently
        # expired, and a late ping is strictly better than none.  Log loudly.
        log.warning(
            "Reminder %s is %.0f s overdue (fires_at=%d) — delivering late; "
            "channel: %s", rid, time.time() - info["fires_at"], int(info["fires_at"]),
            channel_id)

    lock = _deliver_locks.setdefault(rid, asyncio.Lock())
    _deliver_lock_waiters[rid] = _deliver_lock_waiters.get(rid, 0) + 1
    try:
        async with lock:
            await _deliver_reminder(rid, channel_id, message)
    finally:
        # Two things must be true before this lock leaves the dict: its holder is
        # gone AND nobody else is queued on it.  The first version checked only
        # the holder, which was a leak fix that opened a worse bug: while one
        # delivery was still in flight on lock L, a second ``_fire`` for the same
        # id finished and DELETED L, so the next ``_fire`` built a brand-new lock
        # and started sending beside the first — two pings for one reminder, the
        # exact duplicate the per-id lock exists to prevent.
        remaining = _deliver_lock_waiters.get(rid, 1) - 1
        if remaining > 0:
            _deliver_lock_waiters[rid] = remaining
        else:
            _deliver_lock_waiters.pop(rid, None)
            if _deliver_locks.get(rid) is lock:
                _deliver_locks.pop(rid, None)


async def _deliver_reminder(rid: str, channel_id: int, message: str) -> None:
    """Send one reminder. Caller holds the per-id lock and has checked ``fired``."""
    from bot_core.channel_delivery import (
        ChannelNotDeliverableError, send_to_channel,
    )

    info = _reminders.get(rid)
    if info is None or info.get("fired"):
        return

    bot = _resolve_bot()
    if bot is None:
        # get_bot() has already logged WHY nothing usable was found
        # (module state, login state, import error + traceback).  The miss is
        # transient (startup / teardown) — backoff-retry in-session.
        _record_delivery_failure(rid, reason="no logged-in bot instance available to deliver")
        return
    try:
        await send_to_channel(bot, channel_id, f"⏰ **Reminder:** {message}")
    except ChannelNotDeliverableError as e:
        _record_delivery_failure(rid, reason=f"{e.reason}")
        return
    except Exception as e:
        log.exception("Unexpected error delivering reminder %s", rid)
        _record_delivery_failure(rid, reason=f"{type(e).__name__}: {e}", exc=e)
        return

    if rid in _reminders:
        # Delivered: drop the entry entirely instead of keeping a `fired: true`
        # record forever. Fired reminders were never removed from _reminders or
        # the JSON file, so both grew unboundedly over the bot's lifetime and
        # every _save() rewrote the whole (ever-growing) payload.
        _reminders.pop(rid, None)
        _save()
    log.info("Reminder %s fired and delivered (channel %s)", rid, channel_id)


def _is_transient(reason: str) -> bool:
    """True for failures caused by the process/connection being momentarily
    unavailable (worth an in-session retry), as opposed to channel-level
    errors (forbidden / not-found) that will keep failing identically.

    Connection-layer failure names (aiohttp/dis/httpx transport errors seen
    while the gateway is down or mid-reconnect) are matched by substring so
    library-version differences don't silently disable the retry."""
    r = reason.lower()
    return (
        r.startswith("no bot")           # no bot object / no bot instance
        or "no ready bot instance" in r  # legacy pre-fix wording
        or "no logged-in bot" in r       # current _fire wording
        or any(k in r for k in (
            "disconnected", "connection closed", "cannot connect",
            "not connected", "closed", "handshake", "reconnect",
        ))
    )


def _record_delivery_failure(rid: str, reason: str, exc: BaseException | None = None) -> None:
    """Count a failed delivery for ``rid``.

    Hard failures (forbidden / not-found / lookup errors) leave the reminder
    queued so a restart/reconnect can still try again, and it is dropped
    after MAX_DELIVERY_ATTEMPTS.  Transient bot-availability failures also get
    an IN-SESSION backoff retry (30s, then 120s), because waiting for a
    restart over a gateway blip would make reminders feel broken.
    """
    if rid not in _reminders:
        return  # cancelled meanwhile
    info = _reminders[rid]
    attempts = int(info.get("attempts", 0)) + 1
    info["attempts"] = attempts
    if attempts >= MAX_DELIVERY_ATTEMPTS:
        log.error(
            "Reminder %s DROPPED after %d failed delivery attempts — channel: %s, "
            "last error: %s. The user should re-issue the reminder in a channel "
            "the bot can post to.", rid, attempts,
            info.get("channel_id"), reason)
        if exc is not None:
            log.exception("Delivery traceback for dropped reminder %s", rid)
        del _reminders[rid]
    else:
        retry_note = (f" — will auto-retry in {_RETRY_DELAYS[min(attempts - 1, len(_RETRY_DELAYS) - 1)]}s"
                      if _is_transient(reason) else "")
        log.error(
            "Reminder %s NOT DELIVERED (attempt %d/%d): %s — keeping it queued; "
            "it will be retried on the next restart/reconnect.%s Fix the channel "
            "permissions (View Channel / Send Messages) if this keeps happening.",
            rid, attempts, MAX_DELIVERY_ATTEMPTS, reason, retry_note)
        if exc is not None:
            log.exception("Delivery traceback for reminder %s", rid)
    _save()
    if _is_transient(reason):
        _schedule_retry(rid, min(attempts - 1, len(_RETRY_DELAYS) - 1))


def _schedule_retry(rid: str, delay_index: int) -> None:
    """Schedule an in-session re-fire for a transiently-failed reminder."""
    info = _reminders.get(rid)
    if info is None:
        return
    delay = _RETRY_DELAYS[min(delay_index, len(_RETRY_DELAYS) - 1)]
    existing = _retry_tasks.pop(rid, None)
    if existing is not None and not existing.done():
        existing.cancel()

    async def _run() -> None:
        try:
            await asyncio.sleep(delay)
            if rid in _reminders and not _reminders[rid].get("fired"):
                await _fire(rid, info["channel_id"], info["message"], 0)
        except asyncio.CancelledError:
            # Same contract as every other background task here (and as
            # utils.background_tasks' typing loop): log, then let the cancellation
            # propagate so the task is actually reported as cancelled.  Swallowing
            # it makes a cancelled retry look like a completed one.
            log.info("Reminder %s retry cancelled", rid)
            raise

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # no event loop — the restart/reconnect re-arm covers it
    task = loop.create_task(_run())
    _retry_tasks[rid] = task
    # No default-arg capture needed: rid is stable for this closure (not a loop).
    task.add_done_callback(
        lambda t: _retry_tasks.pop(rid, None) if _retry_tasks.get(rid) is t else None
    )


# ── Public API ───────────────────────────────────────────────────────────

def schedule_reminder(channel_id: int, message: str, delay_sec: int) -> str:
    """Create a persisted reminder and start its background task.

    Returns the reminder id.  Call from an async context.
    """
    # P1 #15: clamp absurd delays so nothing is persisted for years. The
    # /remind command already clamps + tells the user; this is the store's
    # own guard so the invariant holds no matter who calls schedule_reminder.
    delay_sec = clamp_reminder_delay(delay_sec)
    rid = uuid.uuid4().hex[:12]
    _reminders[rid] = {
        "channel_id": channel_id,
        "message": message,
        "delay_sec": delay_sec,
        "fires_at": time.time() + delay_sec,
        "created_at": time.time(),
        "fired": False,
    }
    _save()
    _start_task(rid, delay_sec, channel_id, message)
    return rid


def cancel_reminder(rid: str) -> bool:
    """Cancel and remove a reminder.  Returns True if it existed."""
    existed = rid in _reminders
    _reminders.pop(rid, None)
    task = _tasks.pop(rid, None)
    if task is not None:
        task.cancel()
    retry = _retry_tasks.pop(rid, None)
    if retry is not None:
        retry.cancel()
    if existed:
        _save()
    return existed


def list_reminders() -> list[dict[str, Any]]:
    """Return all non-fired reminders."""
    return [r for r in _reminders.values() if not r.get("fired")]


def _start_task(rid: str, delay: int, channel_id: int, message: str) -> None:
    """Spawn the asyncio task for a reminder (must be in a running loop)."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # no event loop — task won't start (tests, CLI, etc.)
    task = loop.create_task(_fire(rid, channel_id, message, delay))
    _tasks[rid] = task
    # No default-arg capture needed: rid is stable for this closure (not a loop).
    task.add_done_callback(lambda t: _tasks.pop(rid, None) if _tasks.get(rid) is t else None)


def cancel_pending_tasks() -> None:
    """Cancel in-process reminder fires and retries. Called on shutdown.

    These tasks are created with ``loop.create_task``, so they are not in the
    shared background-task set that shutdown already walks.
    """
    for mapping in (_tasks, _retry_tasks):
        for task in list(mapping.values()):
            if not task.done():
                task.cancel()


def rearm_pending_reminders() -> int:
    """Load persisted reminders and re-arm all non-fired ones.

    Call from ``on_ready`` (must be in a running event loop).
    Returns the number of reminders re-armed.

    ``on_ready`` fires again on full gateway reconnects, so this may run more
    than once: any existing live task for a reminder is cancelled before it is
    replaced, otherwise both tasks would fire and the user would be pinged twice.
    """
    _load()
    # Drop tombstones from older builds (which persisted fired reminders
    # forever) so an existing store file shrinks instead of growing.
    pruned = [rid for rid, info in list(_reminders.items()) if info.get("fired")]
    for rid in pruned:
        _reminders.pop(rid, None)
    if pruned:
        log.info("Pruned %d already-fired reminder(s) from the store", len(pruned))
        _save()
    now = time.time()
    count = 0
    for rid, info in list(_reminders.items()):
        if info.get("fired"):
            continue
        for live in (_tasks, _retry_tasks):
            existing = live.get(rid)
            if existing is not None and not existing.done():
                existing.cancel()
        delay = max(int(info["fires_at"] - now), 0)
        _start_task(rid, delay, info["channel_id"], info["message"])
        count += 1
    log.info("Re-armed %d pending reminder(s)", count)
    return count
