"""The Contextual Retrieval sidecar maintenance loop (#52, #77, #80).

Moved out of main.py by the P10 restructure: ~240 lines of standing background
work — the heartbeat file that keeps the loop and scripts/contextual_reindex.py
from overwriting each other, the three readiness gates a round must pass, and the
round loop itself — sat between the bot's event handlers and its command
registrations, where nobody looking for the fill logic would think to look.

Behaviour is unchanged, including the four properties each of which was a
production failure mode (see the worker's docstring). Logging stays on the "bot"
logger: main.py configures that logger's handlers and sets propagate=False, so a
child name here would silently swallow every fill message (the tests capture
logger="bot" for the same reason).
"""
from __future__ import annotations

import asyncio
import logging
import pathlib
import time
from typing import TYPE_CHECKING

import discord

if TYPE_CHECKING:
    from kb.index import KBIndexStore

from config.settings import (
    CONTEXTUAL_BACKGROUND_FILL,
    CONTEXTUAL_FILL_ATTEMPTS,
    CONTEXTUAL_FILL_BATCH_PAUSE_S,
    CONTEXTUAL_FILL_INITIAL_DELAY_S,
    CONTEXTUAL_FILL_MAX_ROUNDS,
    CONTEXTUAL_FILL_RECHECK_S,
    CONTEXTUAL_FILL_RETRY_S,
    KB_PATH,
)

# The entry point's logger, deliberately: see the module docstring.
log = logging.getLogger("bot")


def fill_heartbeat_path(persist_dir: pathlib.Path | str | None = None) -> pathlib.Path:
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


def offline_fill_active(persist_dir: pathlib.Path | str | None = None,
                      *, max_age_s: float = 120.0) -> bool:
    """True when an offline contextual_reindex run claims to be writing the cache now.

    Freshness comes from the timestamp the script WROTE, not the file's mtime —
    a heartbeat left behind by a killed script has a recent mtime and would
    otherwise hold the fill hostage for 20 minutes.

    * claimed fresh            → defer the round (the script is mid-write).
    * claimed very old         → ignore it: either the script died mid-run or it
      was never cleaned up. Say so, once per occurrence.
    * unreadable               → ignore it, but loudly.
    """
    path = fill_heartbeat_path(persist_dir)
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


async def fill_round_readiness(store: KBIndexStore) -> tuple[bool, int, int]:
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


async def contextual_sidecar_worker(bot: discord.Client) -> None:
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
            if offline_fill_active():
                await asyncio.sleep(_nap(CONTEXTUAL_FILL_RETRY_S))
                continue
            go, pending, lag = await fill_round_readiness(store)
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
                    attempts=CONTEXTUAL_FILL_ATTEMPTS,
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
