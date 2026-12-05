"""Provider-agnostic AI client + RAG orchestration.

P2 additions:
  - Input length cap (MAX_INPUT_CHARS)
  - Per-user sliding-window rate limiting
  - RAG context injected into user message (not system prompt)

P3 additions:
  - Streaming completions (:func:`ask_ai_stream`) for live progress display
  - Live queue-depth tracking on the global AI slot (:func:`ai_queue_depth`)

P5 additions:
  - Streaming is the default delivery path for /ai (``AI_STREAM=1``)
  - A single timeout knob ``AI_TIMEOUT_S`` bounds how long the backend may
    stay silent: total-wait bound for normal responses, per-read idle
    watchdog for streams (any chunk resets it; no total wall-clock cap)
  - The shared client is created with ``max_retries=0`` so the bot's own
    policy (exactly ONE retry on transient failure) is the only retry layer

P4 additions (quality sweep):
  - ``RateLimitError`` is defined in ``bot_core.errors`` and re-exported here:
    the taxonomy used to import this module back (twice, one of those imports
    unguarded), which made the cycle a runtime dependency and let a function
    documented "never raises" raise ``ImportError``
  - ONE reasoning-param 4xx fallback (``_create_with_reasoning_fallback``) and
    ONE transient-retry policy (``_call_completion_with_retry``); the /ai path
    used to keep a second inline copy of the first that also retried 401/403
  - a 429 retry defers to the backend's own ``Retry-After`` instead of firing
    a fixed 1.5 s later
  - ``AI_CALL_DEADLINE_S`` adds the total wall-clock ceiling ``AI_TIMEOUT_S``
    deliberately never was: it bounds the NON-interactive summary calls
    (``complete_text``), while the interactive /ai paths keep idle semantics
    and cancellation as the escape hatch
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

from openai import AsyncOpenAI, APIStatusError
from openai.types.chat import ChatCompletionMessageParam

if TYPE_CHECKING:  # pragma: no cover - typing only
    from config.characters import Character

from bot_core.agent_loop import AgentTurnMeta, run_agent_loop
# P4: RateLimitError is OWNED by the error taxonomy and re-exported here, so
# ``from bot_core.ai_client import RateLimitError`` keeps working while
# bot_core.errors no longer imports this module (it used to, twice, from
# inside classify_ai_error). The ``X as X`` form is the explicit re-export:
# a bare import makes this name private to the module for type checkers.
#
# Everything else this module needs from the taxonomy is imported HERE. Those
# six imports used to sit in function bodies because errors.py was reachable
# only through a cycle; with the cycle broken they are ordinary imports, and
# hoisting them is what makes the layering visible instead of scattered.
from bot_core.errors import (
    AIBackendError,
    AIResponseTruncatedError,
    DeadlineExceededError,
    RateLimitError as RateLimitError,
    _extract_retry_after,
    _parse_retry_after,
    classify_ai_error,
    extract_reply_text,
)
from bot_core.history import ensure_history, get_history, set_history
from config.settings import (
    INFER_URL,
    INFER_API_KEY,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    STAT_BLOCK_FORMAT_RULES,
    SESSION_LOG_CHRONOLOGY_RULES,
    AI_TIMEOUT_S,
    AI_CALL_DEADLINE_S,
    CONTEXT_WINDOW,
    KB_PATH,
    RAG_MAX_DOCS,
    RAG_MAX_CHARS,
    RAG_HONESTY_RULES,
    RAG_WINDOW_LINES,
    LAST_SESSION_CONTEXT_ENABLED,
    LAST_SESSION_MAX_CHARS,
    WORLD_CONTEXT_FILE,
    RAG_RETRIEVAL_METHOD,
    MAX_INPUT_CHARS,
    AI_RATE_LIMIT_MAX,
    AI_RATE_LIMIT_WINDOW,
    PROMPT_BUDGET_CHARS,
    AI_REASONING_EFFORT,
)

log = logging.getLogger("bot.bot_core")

# ── Shared client (singleton) ─────────────────────────────────────────
_shared_client: AsyncOpenAI | None = None


def _make_client() -> AsyncOpenAI:
    global _shared_client
    if _shared_client is None:
        # max_retries=0: the bot owns its retry policy —
        # ``_call_completion_with_retry`` does exactly ONE bounded retry.
        # With the SDK default (3 retries) every timed-out request was
        # actually 3×145s of SDK-level retries inside a single "attempt",
        # tripling the worst-case latency before the bot's own retry logic
        # was even asked to step in.
        _shared_client = AsyncOpenAI(
            api_key=INFER_API_KEY, base_url=INFER_URL, max_retries=0
        )
    return _shared_client


# ─────────────────────────────────────────────────────────────────────────
#  P2-2: Per-user sliding-window rate limiter
# ─────────────────────────────────────────────────────────────────────────

class _SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by user identifier."""

    def __init__(self, max_requests: int, window_sec: int) -> None:
        self._max = max_requests
        self._window = window_sec
        self._hits: dict[str, list[float]] = {}

    def check(self, key: str) -> None:
        """Raise RateLimitError if the key has exceeded the limit."""
        now = time.monotonic()
        cutoff = now - self._window
        timestamps = [t for t in self._hits.get(key, []) if t > cutoff]
        if self._max <= 0:
            # AI_RATE_LIMIT_MAX=0 is not "unlimited": ``len(timestamps) >= 0``
            # is always true, so the rule below ran on an EMPTY window and died
            # in min() with "iterable argument is empty" — a misconfigured knob
            # became an unhandled crash on every user's first request. 0 means
            # "nothing", so refuse it the way a limit is refused. (P4; the
            # knob itself is now also reported at startup by _loud_zero.)
            raise RateLimitError(key, max(1, self._window))
        if len(timestamps) >= self._max:
            earliest = min(timestamps)
            retry_after = max(1, int(earliest + self._window - now))
            # still prune and store
            self._hits[key] = timestamps
            raise RateLimitError(key, retry_after)
        timestamps.append(now)
        self._hits[key] = timestamps
        # Opportunistic GC of stale keys
        if len(self._hits) > 500:
            self._hits = {k: v for k, v in self._hits.items() if any(t > cutoff for t in v)}


_rate_limiter = _SlidingWindowRateLimiter(AI_RATE_LIMIT_MAX, AI_RATE_LIMIT_WINDOW)


def check_rate_limit(user_id: str) -> None:
    """Public helper — raises RateLimitError if the user is over limit."""
    _rate_limiter.check(user_id)


# ─────────────────────────────────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────────────────────────────────

# Cache of the backend's model list. _validate_model used to call
# ``models.list()`` on *every single request* — one extra round-trip per
# message. The list is cached for a short TTL instead; backends rarely add or
# remove models mid-session, and a stale cache entry only costs one fallback.
_MODEL_LIST_TTL_SEC = 300.0
_model_list_cache: dict[str, tuple[float, set[str]]] = {}


def _clear_model_list_cache() -> None:
    """Drop cached model lists (used by tests)."""
    _model_list_cache.clear()


async def _backend_model_ids(client: AsyncOpenAI) -> set[str] | None:
    """Model ids the inference backend hosts, cache-backed (#80).

    Returns ``None`` when the list could not be fetched — "unknown" and "empty"
    are different answers: a caller must not defer work because a listing call
    failed, and must not pretend a model is hosted when it never checked.
    """
    now = time.monotonic()
    cached = _model_list_cache.get(INFER_URL)
    if cached is not None and now - cached[0] < _MODEL_LIST_TTL_SEC:
        return cached[1]
    try:
        models_resp = await client.models.list()
        available = {m.id for m in models_resp.data if isinstance(m.id, str)}
        _model_list_cache[INFER_URL] = (now, available)
        return available
    except Exception as e:
        log.warning("Could not list backend models at %s: %s", INFER_URL, e)
        return None


async def _validate_model(client: AsyncOpenAI, effective_model: str) -> str:
    """Guard against stale character models: fall back to the .env default.

    The backend's model list is cached for ``_MODEL_LIST_TTL_SEC`` seconds so
    each request doesn't pay an extra ``models.list()`` round-trip.
    """
    if not effective_model:
        return DEFAULT_MODEL or ""
    available = await _backend_model_ids(client)
    if available and effective_model not in available and effective_model != DEFAULT_MODEL:
        log.warning("Model '%s' not found on backend; falling back to '%s'", effective_model, DEFAULT_MODEL)
        return DEFAULT_MODEL or ""
    return effective_model


def _build_rag_context(kb_docs: list[tuple[str, str]]) -> tuple[str, list[str]]:
    """Build the RAG context string from retrieved docs.

    Returns (rag_context_str, list_of_doc_names_included).

    The "Attaching" line is logged AFTER the per-document char filter, so it
    lists the documents that really went into the prompt — it used to list the
    retrieved ones, including the ones the very next loop skipped for budget
    (a log that contradicted the prompt it described).
    """
    if not kb_docs:
        return "", []

    limit = RAG_MAX_DOCS

    max_chars = RAG_MAX_CHARS
    parts = ["=== Knowledge Base ===\n"]
    chars_used = len(parts[-1])
    docs_added = 0
    included_names: list[str] = []

    for display_name, content in kb_docs[:limit]:
        doc_block = f"\n--- {display_name} ---\n{content}"
        if chars_used + len(doc_block) > max_chars:
            log.info("RAG: skipped doc '%s' (%d chars) — remaining budget %d chars",
                     display_name, len(doc_block), max_chars - chars_used)
            continue
        parts.append(doc_block)
        chars_used += len(doc_block)
        docs_added += 1
        included_names.append(display_name)

    rag_context = "\n".join(parts) if docs_added else ""
    log.info("RAG: Attaching %d KB document(s) to context: [%s]",
             len(included_names), ", ".join(f'"{n}"' for n in included_names))
    if docs_added < len(kb_docs):
        log.info("RAG: included %d/%d documents (~%.0fK chars) — budget cap reached",
                 docs_added, len(kb_docs), chars_used / 1024)
    return rag_context, included_names



# ─────────────────────────────────────────────────────────────────────────
#  Phase 3: prompt budget (decision Q3a, 2026-09-23)
# ─────────────────────────────────────────────────────────────────────────
# Keeps the *estimated* prompt size (chars/4 ≈ tokens) under
# PROMPT_BUDGET_CHARS so large RAG contexts can't push the whole prompt past
# the model's context window. Trim policy (in order):
#   1. Drop oldest history messages first (from the front of the history;
#      the last user turn + RAG context are NEVER trimmed).
#   2. Only if history is exhausted: drop lowest-ranked RAG docs from the
#      END of the list (keep the highest-ranked ones — answer quality beats
#      history).
# RAG context is therefore always preserved over history (the answer
# quality target). Logs one line when any trimming actually happens so the
# budget can be tuned from real traffic.


def _apply_prompt_budget(
    recent_history: list[ChatCompletionMessageParam],
    kb_docs: list[tuple[str, str]],
    rag_context: str,
    included_names: list[str],
    system_p: str,
    username: str,
    user_message: str,
    session_context: str = "",
) -> tuple[list[ChatCompletionMessageParam], list[tuple[str, str]], str, list[str]]:
    """Trim *recent_history* / *kb_docs* until the estimated prompt fits.

    The estimate is the SUM OF WHAT IS ACTUALLY SENT: it runs the same two
    assemblers ``_build_ai_request`` uses — :func:`_render_history_block` (the
    ``<history_context>`` wrapper, its "background only" instruction line and
    the per-turn ``<turn>/<user>`` tags) and :func:`_append_user_message` with
    the previous-session block included — so nothing the model receives is
    under-counted.

    Before P4 it summed the RAW stored history contents and passed only the
    RAG block to the user-message builder, so two real parts of the prompt
    were invisible to the budget: the history block's wrapper/tag overhead,
    and ``[Previous session context]`` (up to ``LAST_SESSION_MAX_CHARS``,
    4000 chars by default). The budget exists to keep the prompt under the
    model's context window, so an under-count is the one way it can miss.

    Returns the possibly-reduced ``(history, kb_docs, rag_context,
    included_names)``. The last user turn + RAG context are never trimmed;
    history is dropped oldest-first, then lowest-ranked RAG docs (see the
    policy note above).
    """
    history = list(recent_history)
    docs = list(kb_docs)
    context = rag_context
    names = list(included_names)

    def _est(hist: list[ChatCompletionMessageParam], ctx: str) -> int:
        total = (len(system_p) if system_p else 0)
        # History content is always a plain str at runtime (see _persist_turn);
        # the openai TypedDict union also allows part-lists, which we never store.
        if hist:
            total += len(_render_history_block(hist))
        total += len(_append_user_message(username, user_message, ctx,
                                          session_context))
        return total

    if _est(history, context) <= PROMPT_BUDGET_CHARS:
        return history, docs, context, names  # fits — no trimming

    # Step 1: drop oldest history messages (from the front) until it fits.
    over = _est(history, context) - PROMPT_BUDGET_CHARS
    trimmed = 0
    while over > 0 and history:
        history = history[1:]
        trimmed += 1
        over = _est(history, context) - PROMPT_BUDGET_CHARS
    if trimmed:
        log.info(
            "Prompt budget: trimmed %d oldest history message(s) (history now %d msg(s)).",
            trimmed, len(history),
        )
    if over <= 0:
        return history, docs, context, names  # fits now

    # Step 2: still over (history exhausted or empty) — drop lowest-ranked
    # RAG docs from the END of the ranked list, rebuilding the context.
    if not docs:
        log.warning(
            "Prompt budget: prompt is %.1fK chars over the %d-char budget with no "
            "history or RAG docs left to trim — sending as-is.",
            _est(history, context) / 1024, PROMPT_BUDGET_CHARS,
        )
        return history, docs, context, names

    dropped = 0
    while over > 0 and docs:
        docs = docs[:-1]
        dropped += 1
        # names comes from the REBUILD, not from popping the old list: dropping
        # a doc frees budget, so a doc the first build skipped for size can come
        # back IN. Popping the old list (the old code) left names describing a
        # set of documents the rebuilt context no longer contained — and the
        # citation list / turn record is what the answer's "Sources" line and
        # every later prompt audit are read from.
        context, names = _build_rag_context(docs)
        over = _est(history, context) - PROMPT_BUDGET_CHARS
    log.info(
        "Prompt budget: dropped %d lowest-ranked RAG doc(s); %d doc(s) remain "
        "(~%.1fK chars total, budget %d chars).",
        dropped, len(docs), _est(history, context) / 1024, PROMPT_BUDGET_CHARS,
    )
    if over > 0:
        # Even with no docs the base prompt alone exceeds the budget.
        log.warning(
            "Prompt budget: base prompt alone is %.1fK chars over the %d-char budget.",
            over / 1024, PROMPT_BUDGET_CHARS,
        )
    return history, docs, context, names


# ─────────────────────────────────────────────────────────────────────────
#  P1 #7: bounded retry of the *completion* call on transient failures
# ─────────────────────────────────────────────────────────────────────────
# Total attempts = 2 (one retry) to keep worst-case latency bounded; the
# backoff delay is overridable so tests don't actually sleep.
_COMPLETION_MAX_ATTEMPTS = 2
_COMPLETION_RETRY_BACKOFF_S = 1.5
# A 429's Retry-After is honoured up to this much waiting; beyond it the retry
# is skipped rather than paid (see _retry_wait_before_retry).
_COMPLETION_RETRY_429_MAX_WAIT_S = 20.0


def _is_transient_api_failure(exc: BaseException) -> bool:
    """True for failures a retry is worth: 5xx, 429, timeouts, connections.

    Never retries 4xx auth/validation/model-not-found (400/401/403/404 etc.).
    429 is included: the backend said "slow down" — one retry after a short
    backoff is worth trying (the retry-then-raise path still surfaces the
    backend's Retry-After message if it fails again).
    """
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    name = type(exc).__name__
    return name in (
        "APIConnectionError", "APITimeoutError",
        "ConnectError", "ConnectTimeout", "ReadTimeout", "PoolTimeout",
        "ConnectionError", "RemoteProtocolError",
        "TimeoutError",
    ) or "timed out" in str(exc).lower()


def _retry_wait_before_retry(exc: BaseException, attempt: int) -> float | None:
    """Seconds to wait before the ONE allowed retry, or ``None`` to skip it.

    Two rules, one implementation:

    * **429 defers to the backend.** ``bot_core.errors`` already parses
      ``Retry-After`` to write the user-facing message, but the retry itself
      slept a fixed 1.5 s (P1 #7 pre-dated P1 #6's parser), i.e. the bot made
      exactly the request the backend had just asked it not to make, then
      reported the backend's "slow down" as its own failure.
    * **…but the AI slot is process-wide.** Waiting the full clamped
      Retry-After (up to 120 s) inside ``_call_completion_with_retry`` stalls
      every other channel's turn, so a backend asking for more than
      ``_COMPLETION_RETRY_429_MAX_WAIT_S`` is answered by surfacing its
      retry-after message NOW — an honest "try again in 60 s" beats a doomed
      request 1.5 s later.

    Any other transient failure keeps the plain exponential backoff.
    """
    # annotated because _COMPLETION_RETRY_BACKOFF_S arrives from a settings
    # helper typed as Any, and this function promises `float | None` (P14 §E)
    base: float = float(_COMPLETION_RETRY_BACKOFF_S) * (2 ** attempt)
    if getattr(exc, "status_code", None) != 429:
        return base
    # float(): _parse_retry_after answers Any (it parses a header that may be a
    # number, a seconds-string or nothing at all); this function promises float | None
    # and the retry sleep reads the value as seconds (P14 §E).
    wait = float(_parse_retry_after(_extract_retry_after(exc), fallback=int(base)))
    if wait > _COMPLETION_RETRY_429_MAX_WAIT_S:
        return None
    return float(max(base, wait))


def _reasoning_extra_body(effort: str | None) -> dict[str, Any] | None:
    """Map a resolved reasoning-effort setting to the backend's extra_body (#20).

    ``None`` → omit the param entirely (model default). ``"off"`` → send both
    known off-switches: ``reasoning_effort="none"`` (llama.cpp / unsloth
    studio; ignores enable_thinking) and ``enable_thinking=False`` (LM
    Studio / vLLM-style servers; ignores reasoning_effort). Each backend
    picks the one it understands; a 4xx rejection falls back via
    :func:`_create_with_reasoning_fallback`.
    """
    if effort is None:
        return None
    if effort == "off":
        return {"reasoning_effort": "none", "enable_thinking": False}
    return {"reasoning_effort": effort}


async def _create_with_reasoning_fallback(
    client: AsyncOpenAI, reasoning_effort: str | None, **kwargs: Any
) -> Any:
    """``chat.completions.create`` with a 4xx fallback for the reasoning param (#20).

    Sends the resolved reasoning control via ``extra_body`` (see
    :func:`_reasoning_extra_body`). If the backend rejects the REQUEST with
    400/422 (older LM Studio builds don't know the param), one plain retry
    WITHOUT ``extra_body`` follows. Every other failure propagates unchanged:
    timeouts / 5xx / connection errors (retrying them would only double the
    silence before surfacing — same rule as
    :func:`_call_completion_with_retry`), 401/403 (auth: dropping a parameter
    cannot fix a rejected key) and 429 (rate limit: that is the transient
    layer's business, not this one's).
    """
    body = _reasoning_extra_body(reasoning_effort)
    if body is not None:
        kwargs["extra_body"] = body
    try:
        return await client.chat.completions.create(**kwargs)
    except APIStatusError as e:
        sc = e.status_code
        # Only a request-validation rejection could plausibly be the param.
        # 401/403 are auth errors, which dropping the param cannot fix
        # (observed live: Studio 'Invalid token payload' 401); 429 is the
        # backend saying "slow down", not "bad parameter" — treating it as one
        # burned a second request AND hid the rate limit from
        # _call_completion_with_retry, which is the layer that knows what to
        # do with a 429 (P4).
        if body is None or sc is None or sc >= 500 or sc not in (400, 422):
            raise
        log.warning(
            "Backend rejected reasoning control %s (HTTP %d); retrying once without it.",
            body, sc,
        )
        kwargs.pop("extra_body", None)
        return await client.chat.completions.create(**kwargs)


async def _call_completion_with_retry(
    client: AsyncOpenAI,
    *,
    reasoning_effort: str | None = None,
    **kwargs: Any,
) -> Any:
    """Invoke ``chat.completions.create`` with one retry on transient errors.

    P1 #7: a transient 5xx / timeout / connection blip used to fail the whole
    turn on the first attempt. Retried once after a short backoff (429 → the
    backend's own ``Retry-After``, see :func:`_retry_wait_before_retry`);
    anything non-transient (4xx, malformed request) re-raises immediately.

    Pass ``reasoning_effort`` to send the reasoning control through
    :func:`_create_with_reasoning_fallback`, i.e. to get BOTH layers in one
    call: the transient retry outside, the param-rejection fallback inside.
    P4 removed the /ai path's inline copy of that fallback — it retried every
    status < 500, including 401/403, so a rejected API key got a second full
    request (the shared helper excludes auth codes because dropping the param
    cannot fix them; observed live as Studio "Invalid token payload" 401).

    NOTE: this wraps ONLY the completion call — the RAG query rewrite sub-call
    in ``kb.retrievers`` keeps its own budget and is never retried here.
    """
    last_exc: BaseException | None = None
    for attempt in range(_COMPLETION_MAX_ATTEMPTS):
        try:
            if reasoning_effort is not None:
                return await _create_with_reasoning_fallback(
                    client, reasoning_effort, **kwargs)
            return await client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001 — classified by the caller
            if attempt + 1 >= _COMPLETION_MAX_ATTEMPTS or not _is_transient_api_failure(e):
                raise
            last_exc = e
            delay = _retry_wait_before_retry(e, attempt)
            if delay is None:
                log.warning(
                    "Transient AI failure (%s: %s); the backend asked to wait longer "
                    "than %.0fs, so the retry is skipped and its rate-limit answer is "
                    "surfaced instead.",
                    type(e).__name__, e, _COMPLETION_RETRY_429_MAX_WAIT_S,
                )
                raise
            log.warning(
                "Transient AI failure (%s: %s); retrying completion call in %.1fs (attempt %d/%d)",
                type(e).__name__, e, delay, attempt + 1, _COMPLETION_MAX_ATTEMPTS,
            )
            await asyncio.sleep(delay)
    # Unreachable: the loop above always returns or raises on every attempt.
    raise last_exc  # type: ignore[misc]  # pragma: no cover


def _resolve_request_params(char_obj: Character | None) -> tuple[int | None, float]:
    """Resolve max_tokens and temperature from character config.

    No global output cap: when the character does not set an explicit
    ``max_tokens`` this returns ``None`` so callers OMIT the parameter and
    the backend (LM Studio) lets the model use its maximum output length.
    """
    _request_max_tokens: int | None = \
        char_obj.max_tokens if (char_obj and char_obj.max_tokens) else None

    _char_temp = getattr(char_obj, "temperature", None)
    _request_temp: float = float(_char_temp) if isinstance(_char_temp, (int, float)) else 0.7

    return _request_max_tokens, _request_temp


# ─────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────

# ── Global AI serialization (single local backend) ────────────────────────
# The bot runs against one local inference backend that serves a single model.
# Two concurrent /ai requests from *different* channels would issue parallel
# LLM calls, which a single-model local server cannot serve within the time
# budget.  Requests are already serialized per channel (utils.channel_queue)
# for message ordering; this process-wide slot extends that so at most ONE AI
# request (RAG retrieval + completion) is in flight at any time.  asyncio.Lock
# wakes waiters FIFO, matching the per-channel queue's fairness.
_global_ai_lock: asyncio.Lock | None = None


def _get_global_ai_lock() -> asyncio.Lock:
    global _global_ai_lock
    if _global_ai_lock is None:
        _global_ai_lock = asyncio.Lock()
    return _global_ai_lock


# Live queue state (P3 #26). asyncio.Lock doesn't expose how many coroutines
# are waiting, so we track it by hand to be able to (a) tell a user how many
# requests are ahead of them and (b) log long waits. These are mutated only on
# the event-loop thread, so no extra locking is needed.
_ai_active: bool = False    # True while some request holds the slot
_ai_waiters: int = 0        # requests queued behind the active one


@asynccontextmanager
async def _ai_slot() -> AsyncIterator[None]:
    """Hold the process-wide AI slot for the duration of one request.

    P3 #26: maintains the live queue counters so callers can surface
    "queued behind N requests" feedback instead of waiting silently.
    """
    global _ai_active, _ai_waiters
    _ai_waiters += 1
    got_slot = False
    try:
        async with _get_global_ai_lock():
            got_slot = True
            _ai_waiters -= 1
            _ai_active = True
            try:
                yield
            finally:
                _ai_active = False
    finally:
        # We never acquired the slot (e.g. cancelled while waiting) — drop our
        # waiter count so the queue depth stays accurate.
        if not got_slot:
            _ai_waiters = max(0, _ai_waiters - 1)


def ai_slot_busy() -> bool:
    """True if an AI request is currently in flight (holding the slot)."""
    return _ai_active


def ai_queue_depth() -> int:
    """Number of AI requests queued behind the one currently in flight."""
    return _ai_waiters


def _reset_ai_slot_state() -> None:
    """Test helper: clear the queue counters + the lock (fresh event loop)."""
    global _ai_active, _ai_waiters, _global_ai_lock
    _ai_active = False
    _ai_waiters = 0
    _global_ai_lock = None


class _AIRequestContext:
    """Everything one AI turn needs, computed once (P3 #24/#26).

    Built a single place (:func:`_build_ai_request`) and shared between the
    non-streaming :func:`ask_ai` and the streaming :func:`ask_ai_stream`, so
    the two paths can never diverge in how they resolve the model, RAG
    context, messages, and timeout.
    """

    def __init__(
        self,
        *,
        effective_model: str,
        client: AsyncOpenAI,
        messages: list[ChatCompletionMessageParam],
        user_message: str,
        guild_id: int,
        channel_id: int | None,
        username: str,
        system_p: str,
        rag_context: str,
        included_names: list[str],
        recent_history: list[ChatCompletionMessageParam],
        total_chars: int,
        max_tokens: int | None,
        temperature: float,
        timeout_sec: float,
        rerank_top: float | None = None,
        turn_record: dict[str, Any] | None = None,
    ) -> None:
        self.effective_model = effective_model
        self.client = client
        self.messages = messages
        self.user_message = user_message
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.username = username
        self.system_p = system_p
        self.rag_context = rag_context
        self.included_names = included_names
        self.recent_history = recent_history
        self.total_chars = total_chars
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        # #39 agent-mode trigger (CRAG gate): top Qwen rerank score for this
        # query, or None when the reranker never scored (backend down → the
        # fast path always wins; a missing signal must not activate agents).
        self.rerank_top = rerank_top
        # Per-turn debugging record (bot_core/turn_logger); None when disabled.
        self.turn_record = turn_record


def _load_world_context() -> str:
    """Read the campaign world-info file for this turn (backlog #25).

    Re-read on every call so in-place edits apply without a restart. A
    missing or unreadable file simply disables the block (``""``); errors
    are logged, never raised — world context must not break a turn.
    """
    try:
        path = Path(WORLD_CONTEXT_FILE)
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8-sig").strip()
    except OSError as e:
        log.warning("world context file %s unreadable: %s", WORLD_CONTEXT_FILE, e)
        return ""


def _compose_system_prompt(char_obj: Character | None) -> str:
    """Persona + campaign world info + the global response-format appendix.

    The world block (backlog #25) comes from ``WORLD_CONTEXT_FILE`` — free-form
    campaign facts (setting, party names, …) sent with EVERY prompt. The
    stat-block appendix lives in settings (env-overridable via
    ``STAT_BLOCK_FORMAT_RULES``) so characters.json stays pure persona; every
    character gets the same formatting rules. Order: persona, world, format
    rules — rules last so they stay closest to the reply. With no world file
    the output is byte-identical to the old persona+rules concatenation.
    """
    base = getattr(char_obj, "system_prompt", None) or DEFAULT_SYSTEM_PROMPT \
        or "You are a helpful AI assistant."
    world = _load_world_context()
    if world:
        base = f"{base}\n\n[Campaign world]\n{world}"
    # Session-chronology rules before the format appendix: both are global rules
    # appended to every persona, formatting last so it stays closest to the reply.
    return base + SESSION_LOG_CHRONOLOGY_RULES + STAT_BLOCK_FORMAT_RULES


def _session_field(session: object, key: str, default: Any = None) -> Any:
    """Read *key* from a session that may be a dict (live) or an object (tests)."""
    if isinstance(session, dict):
        return session.get(key, default)
    return getattr(session, key, default)


def _build_last_session_context(session: object) -> str:
    """Format the previous session as a BRIEF, size-capped context block.

    Overview only — deliberately NO notes / merged log: detailed session
    content is retrieved on demand by RAG from the indexed ``notes.md``
    (one file per session), so the proactive block only orients the model.
    The block is a pure function of the session data: no per-turn timestamps,
    no randomness — the same ended session renders to BYTE-IDENTICAL output
    on every turn ("smart context": stable across the conversation, unlike
    query-dependent RAG chunks).  If the overview alone exceeds
    ``LAST_SESSION_MAX_CHARS`` it is truncated from the tail.

    Returns "" when there is no stored overview or the feature is disabled.
    Never raises — continuity must never break a turn.
    """
    if not LAST_SESSION_CONTEXT_ENABLED:
        return ""
    try:
        if session is None:
            return ""
        name = _session_field(session, "name") or "the previous session"
        started = _session_field(session, "started_at")
        ended = _session_field(session, "ended_at")

        def _fmt_ts(ts: Any) -> str:
            from utils.timefmt import fmt_local
            try:
                return fmt_local(float(ts))
            except (TypeError, ValueError, OSError):
                return ""

        when = " → ".join(t for t in (_fmt_ts(started), _fmt_ts(ended)) if t)
        header = f"[Previous session — {name}" + (f" ({when})" if when else "") + "]"

        overview = str(_session_field(session, "overview") or "").strip()
        if not overview:
            return ""

        block = f"{header}\nOverview:\n{overview}"
        max_chars = LAST_SESSION_MAX_CHARS
        if len(block) <= max_chars:
            return block
        suffix = " …(truncated)"
        # +1: the newline that joins the header and the Overview part.
        take = max_chars - len(header) - 1 - len("Overview:\n") - len(suffix)
        if take <= 0:
            return header[:max_chars]  # pathological: name alone fills budget
        return f"{header}\nOverview:\n{overview[:take].rstrip()}{suffix}"
    except Exception as e:
        log.warning("last-session context build failed: %s", e)
        return ""


def _render_history_block(history_msgs: Sequence[Mapping[str, Any]]) -> str:
    """Render stored chat history as ONE XML-tagged context block.

    The block travels as a single ``user``-role message ahead of the current
    turn, so weaker models see it as labelled background instead of loose
    role messages whose open questions they may re-answer.  Each turn keeps
    the Discord username (stored by :func:`_persist_turn`) and a header
    instruction that these turns must NOT be re-answered.

    Pure function — never raises on malformed entries (bad roles, missing
    keys, non-str content); anything odd degrades to an escaped text node.
    """
    from xml.sax.saxutils import escape

    def _esc(text: str) -> str:
        return escape(str(text), {'"': "&quot;"})

    turns: list[str] = []
    i = 0
    while i < len(history_msgs):
        m = history_msgs[i] if isinstance(history_msgs[i], dict) else {}
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        if role != "assistant":
            name = str(m.get("username", "") or "")
            name_attr = f' name="{_esc(name)}"' if name else ""
            assistant = ""
            if i + 1 < len(history_msgs):
                nxt = history_msgs[i + 1]
                if isinstance(nxt, dict) and str(nxt.get("role", "")) == "assistant":
                    assistant = f"\n<assistant>{_esc(nxt.get('content', ''))}</assistant>"
                    i += 1
            turns.append(f"<turn>\n<user{name_attr}>{_esc(content)}</user>{assistant}\n</turn>")
            i += 1
        else:
            # Orphan assistant message (no preceding user turn) — keep it, unpaired.
            turns.append(f"<turn>\n<assistant>{_esc(content)}</assistant>\n</turn>")
            i += 1

    body = "\n".join(turns)
    return (
        "<history_context>\n"
        "Earlier conversation in this channel, provided as background only. "
        "Do NOT re-answer, repeat, or continue these turns — answer only the new "
        "question that follows this block.\n"
        f"{body}\n"
        "</history_context>"
    )


def _append_user_message(username: str, user_message: str, rag_context: str,
                         session_context: str = "") -> str:
    """Build the *final* user-turn content: username decoration + optional
    previous-session + RAG context blocks.

    P3 #37: the username is stripped of Discord markdown emphasis characters
    so a display name like ``**bold**`` can't break the ``**{username}:**``
    prompt-prefix formatting (it would otherwise swallow a following token).
    """
    safe_username = (username or "").replace("*", "")
    base = f"**{safe_username}:** {user_message}" if safe_username else user_message
    blocks: list[str] = []
    if session_context:
        blocks.append(f"[Previous session context]\n{session_context}")
    if rag_context:
        blocks.append(f"[Relevant knowledge-base context]\n{rag_context}")
        # Tier 0 item 2 (#39 plan): honesty + citation rules travel with the
        # context they constrain — appended AFTER it so they sit closest to
        # the question. Skipped entirely (and for free) on non-RAG turns.
        if RAG_HONESTY_RULES:
            blocks.append(RAG_HONESTY_RULES)
    if blocks:
        base = "---\n\n".join(blocks) + "\n\n---\n\n" + base
    return base


async def _build_ai_request(
    user_message: str,
    model_slug: str,
    guild_id: int,
    channel_id: int | None,
    username: str = "",
    user_id: str | int | None = None,
    char_key: str | None = None,
) -> _AIRequestContext:
    """Resolve model + RAG + messages for one turn, with validation.

    Raises :class:`RateLimitError` (re-raised as-is) or ``ValueError`` (input
    too long / no model) before any completion work. All shared state (history
    read, RAG retrieval, model validation) lives here so both delivery paths
    behave identically.
    """
    # ── P2-1: Input length cap ──────────────────────────────────────────
    if len(user_message) > MAX_INPUT_CHARS:
        raise ValueError(
            f"Input too long: {len(user_message)} chars exceeds the "
            f"{MAX_INPUT_CHARS}-character limit. Please shorten your message."
        )

    # ── P2-2: Rate limiting ─────────────────────────────────────────────
    if user_id is not None:
        check_rate_limit(str(user_id))

    effective_model = (model_slug or "").strip() or DEFAULT_MODEL
    if not effective_model:
        raise ValueError(
            f"No model configured for this request. Character model='{model_slug}' is empty "
            f"and DEFAULT_MODEL is not set. Set MODEL_NAME in .env or add a model to the character."
        )
    log.debug("Using model '%s' for this request.", effective_model)

    client = _make_client()
    effective_model = await _validate_model(client, effective_model)

    ensure_history(guild_id, channel_id)
    history = get_history(guild_id, channel_id)
    max_messages = CONTEXT_WINDOW

    from config.characters import get_character, default_character
    from bot_core.history import get_active_char_key

    # An explicit /ai character (or the prefix path's resolved active key)
    # must drive the persona, not only the model slug. Fall back to the
    # channel's active character when the caller did not pass one.
    lookup_key = char_key or get_active_char_key(guild_id, channel_id)
    char_obj = get_character(lookup_key) or default_character()
    system_p = _compose_system_prompt(char_obj)

    # ── RAG context ──────────────────────────────────────────────────
    rag_context = ""
    included_names: list[str] = []
    from kb.retrievers import retrieve_kb_documents
    _retr_meta: dict[str, Any] = {}
    kb_docs = await retrieve_kb_documents(
        query=user_message,
        kb_path=KB_PATH,
        strategy=RAG_RETRIEVAL_METHOD,
        top_n=RAG_MAX_DOCS,
        window_lines=RAG_WINDOW_LINES,
        rewrite_model=effective_model,  # same model as the completion call
        meta=_retr_meta,
    )
    if kb_docs:
        rag_context, included_names = _build_rag_context(kb_docs)

    # ── Last-session context (continuity) ────────────────────────────────
    session_ctx = ""
    if LAST_SESSION_CONTEXT_ENABLED:
        from bot_core import sessions as _sessions
        try:
            last = _sessions.get_last_session()
            # Only attach a genuinely *previous* (ended) session; get_last_session
            # returns the still-active one when it exists (already in history) → skip.
            if last is not None and _session_field(last, "ended_at") is not None:
                session_ctx = _build_last_session_context(last)
        except Exception as e:
            log.warning("last-session context lookup failed: %s", e)

    # ── Build messages ─────────────────────────────────────────────────
    # Stored chat history is plain {"role", "content"} dicts — exactly the
    # openai user/assistant message shape (cast at the storage boundary).
    recent_history: list[ChatCompletionMessageParam] = \
        cast(list[ChatCompletionMessageParam],
             history[-(2 * max_messages):] if max_messages else [])

    # ── Phase 3: prompt budget (decision Q3a) ────────────────────────────
    # If the estimated prompt exceeds PROMPT_BUDGET_CHARS, trim oldest
    # history first, then lowest-ranked RAG docs (see _apply_prompt_budget).
    if kb_docs or recent_history:
        recent_history, _kept_docs, rag_context, included_names = _apply_prompt_budget(
            recent_history, kb_docs, rag_context, included_names,
            system_p, username, user_message,
            session_context=session_ctx,
        )

    messages: list[ChatCompletionMessageParam] = []
    # P2-3: system prompt is persona-only (no RAG)
    if system_p:
        messages.append({"role": "system", "content": system_p})
    # History travels as ONE XML-tagged background block (single user-role
    # message), not loose role messages — see _render_history_block.
    if recent_history:
        messages.append({"role": "user", "content": _render_history_block(recent_history)})

    # P2-3: RAG context injected into the user message, right before the question
    messages.append({"role": "user", "content": _append_user_message(username, user_message, rag_context, session_ctx)})

    _total_chars = sum(len(cast(str, m.get("content", ""))) for m in messages)
    _approx_tokens = int(_total_chars / 4)
    log.info(
        "ask_ai → model=%s messages_in_prompt=%d KB_files=%d system_chars=%d rag_chars=%d history_msgs=%d total_chars=%.1fK estimated_tokens=%d",
        effective_model, len(messages), len(included_names),
        len(system_p), len(rag_context) if rag_context else 0,
        len(recent_history), _total_chars / 1024, _approx_tokens,
    )
    if included_names:
        for display_name in included_names:
            log.debug("RAG doc included: %s", display_name)

    _request_max_tokens, _request_temp = _resolve_request_params(char_obj)

    # Idle-based timeout: AI_TIMEOUT_S bounds how long the backend may stay
    # SILENT (single knob — see config/settings.py). No total wall-clock cap.
    timeout_sec = AI_TIMEOUT_S

    # ── Per-turn debugging record (bot_core/turn_logger) ─────────────
    # Capture the COMPLETE final prompt here — the single place both delivery
    # paths converge — so a turn file shows exactly what the model saw.
    from bot_core import turn_logger

    _turn_record = turn_logger.new_turn(
        channel_id=channel_id, username=username, char_key=char_key,
        model=effective_model, user_message=user_message,
    )
    if _turn_record is not None:
        turn_logger.set_retrieval(
            _turn_record,
            attached_files=included_names,
            rag_chars=len(rag_context) if rag_context else 0,
            retrieval_meta=_retr_meta,
        )
        turn_logger.set_prompt(
            _turn_record, messages=messages, total_chars=_total_chars,
        )

    return _AIRequestContext(
        effective_model=effective_model,
        client=client,
        messages=messages,
        user_message=user_message,
        guild_id=guild_id,
        channel_id=channel_id,
        username=username,
        system_p=system_p,
        rag_context=rag_context,
        included_names=included_names,
        recent_history=recent_history,
        total_chars=_total_chars,
        max_tokens=_request_max_tokens,
        temperature=_request_temp,
        timeout_sec=timeout_sec,
        rerank_top=_retr_meta.get("rerank_top"),
        turn_record=_turn_record,
    )


# ── Agent mode (#39, research doc §3.4): trigger, don't default ─────────

_ENUMERATION_RE = re.compile(
    r"\b(list|enumerate)\s+(all|every)\b|"
    r"\bwhich\s+\w+(\s+\w+)?\s+(are|exist)\b|"
    r"\bwhat\s+\w+(\s+\w+)?\s+(are|exist)\s+there\b|"
    r"\bnenne\s+(alle|mich)\b|\bwelche\s+\w+(\s+\w+)?\s+gibt\s+es\b|"
    r"\bliste\s+.{1,60}?\bauf\b|\bz\u00e4hle\s+.{1,60}?\bauf\b",
    re.IGNORECASE | re.DOTALL,
)


def _looks_like_enumeration(text: str) -> bool:
    """Cheap query-shape heuristic (§3.4): 'which X exist / list all Y'.

    Deliberately conservative — a false positive only costs one agent turn;
    the CRAG score gate is the primary trigger.
    """
    return bool(_ENUMERATION_RE.search(text or ""))


# Multi-clause questions ('… and which …?') structurally need ≥2 pieces of
# information, so ONE retrieval pass is often incomplete even when its top
# chunk scores high — the confidence gate cannot see incompleteness (observed
# live: the DE Auran background→species chain scores 0.86 on Wind-touched.md
# yet misses every bird-species file). Compound shape is the trigger.
_COMPOUND_QUESTION_RE = re.compile(
    r"\b(?:und|and)\s+(?:welche|welcher|welches|wer|was|weitere|"
    r"which|what|who|where|when|how)\b",
    re.IGNORECASE,
)


def _looks_like_compound_question(text: str) -> bool:
    """'… and which/what/who …?' in EN or DE — see _COMPOUND_QUESTION_RE."""
    return bool(_COMPOUND_QUESTION_RE.search(text or ""))


def agent_trigger_reason(user_message: str, rerank_top: float | None) -> str | None:
    """Why agent mode should run for this turn (None = fast path).

    ``RAG_AGENT_MODE``: off → never; always → every turn; auto → low top
    rerank score (retrieval itself is unsure) or enumeration shape.
    """
    from config.settings import RAG_AGENT_MODE, RAG_AGENT_SCORE_GATE

    mode = (RAG_AGENT_MODE or "off").strip().lower()
    if mode == "off":
        return None
    if mode == "always":
        return "always"
    if mode != "auto":
        log.warning("unknown RAG_AGENT_MODE %r — treating as off", RAG_AGENT_MODE)
        return None
    if _looks_like_enumeration(user_message):
        return "enumeration-shape"
    if _looks_like_compound_question(user_message):
        return "compound-question"
    if rerank_top is not None and rerank_top < RAG_AGENT_SCORE_GATE:
        return f"low-rerank {rerank_top:.2f} < {RAG_AGENT_SCORE_GATE:.2f}"
    return None


async def _run_agent_turn(
    ctx: _AIRequestContext, reason: str,
) -> tuple[str, "AgentTurnMeta"]:
    """One agent-mode turn over the fast path's already-built prompt.

    The completion adapter reuses the ctx's client/model/timeout/max_tokens;
    decision turns run with reasoning OFF (fast, no FM6 leak), the final
    answer with the normal AI_REASONING_EFFORT. The loop NEVER raises —
    every failure degrades to a single-turn answer over the tool transcript.
    """
    async def _agent_complete(
        messages: list[dict[str, Any]],
        model: str,
        *,
        thinking: bool,
    ) -> str:
        effort = AI_REASONING_EFFORT if thinking else "off"
        kwargs: dict[str, Any] = dict(
            model=model, messages=list(messages), stream=False,
            timeout=ctx.timeout_sec,
            # The persona's temperature, on EVERY turn of the loop. P4 added it:
            # the fast path sends ctx.temperature, the agent path sent none, so
            # the same character sampled differently depending on whether the
            # question tripped the agent trigger (and a character configured
            # for 1.0 ran at the backend default on agent turns).
            temperature=ctx.temperature,
        )
        if ctx.max_tokens is not None:
            kwargs["max_tokens"] = ctx.max_tokens
        resp = await _create_with_reasoning_fallback(ctx.client, effort, **kwargs)
        return extract_reply_text(resp)

    text, meta = await run_agent_loop(
        complete=_agent_complete,
        model=ctx.effective_model,
        initial_messages=cast("list[dict[str, Any]]", list(ctx.messages)),
    )
    log.info(
        "agent mode (%s): %d iteration(s), tools=%s fallback=%s%s",
        reason, meta.iterations, ",".join(meta.tool_calls) or "-",
        meta.fallback, f" ({meta.fallback_reason})" if meta.fallback else "",
    )
    return text, meta


def _persist_turn(guild_id: int, channel_id: int | None, user_message: str,
                  reply_text: str, username: str = "") -> None:
    """Append a (user, assistant) pair to history and persist it (P0 #2).

    Store the *clean* user message (not the RAG-inflated ``user_content``),
    plus the Discord display name so rendered history can attribute turns.
    Then write the trimmed tail to disk so a restart can't lose recent turns.
    """
    safe_username = (username or "").replace("*", "")
    history = get_history(guild_id, channel_id)
    history.append({"role": "user", "content": user_message, "username": safe_username})
    history.append({"role": "assistant", "content": reply_text})
    max_entries = 2 * CONTEXT_WINDOW if CONTEXT_WINDOW else 50
    set_history(guild_id, channel_id, history[-max_entries:])


def _friendly_ai_error(e: BaseException, *, model: str, backend_url: str) -> None:
    """Raise the right, user-facing exception for a failed completion (P1 #7/#8).

    §3.7: surface a user-friendly message instead of a raw SDK traceback. A
    classified ``RateLimitError`` is re-raised as-is (handlers show the
    retry-after message); known categories become a ``ValueError`` carrying the
    friendly message; anything else propagates.
    """
    classified = classify_ai_error(e, model=model, backend_url=backend_url)
    log.error("AI request failed (%s): %s", getattr(classified, "category", "unknown"), e,
              exc_info=True)
    if isinstance(classified, RateLimitError):
        raise classified from e
    if isinstance(classified, ValueError) or getattr(classified, "category", "") in (
        "timeout", "model_not_found", "backend_down", "backend_error",
        "truncated_response", "deadline",
    ):
        raise ValueError(classified.user_message) from e
    raise e


async def complete_text(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int | None = None,
    timeout: float | None = None,
    disable_thinking: bool = False,
    reasoning_effort: str | None = None,
    deadline_s: float | None = None,
) -> str:
    """Single-shot completion returning the visible reply text.

    Shared by the summary-type call sites (/summarize, /end_session recap
    and merged log):

    * ``max_tokens=None`` (default) → the parameter is OMITTED so the backend
      (LM Studio) lets the model use its maximum output length.
    * ``timeout`` defaults to ``AI_TIMEOUT_S``. The call runs STREAMED
      internally (the full text is collected and returned), so the timeout is
      a true idle watchdog: httpx applies it per read and every arriving chunk
      resets it. A slow-but-alive generation — including a long hidden
      thinking phase followed by a long answer — may run indefinitely, while
      a stalled or dead backend fails within ``AI_TIMEOUT_S`` of silence.
      (A non-streamed request would deliver no bytes until the WHOLE
      generation is done, turning the knob into a total-time cap — which is
      exactly how the Sep-30 merged-log timeout happened.)
    * ``disable_thinking=True`` / ``reasoning_effort=...`` control the hidden
      reasoning phase (#20): ``disable_thinking=True`` wins and sends
      ``extra_body={"enable_thinking": False}`` (Qwen3-style hybrid-thinking
      models); otherwise ``reasoning_effort`` maps via
      :func:`_reasoning_extra_body`. If the backend rejects the param with a
      4xx, one plain retry without it follows.
    * A response cut off at the model's output limit with NO visible content
      raises ``AIResponseTruncatedError``; a PARTIAL answer is returned with a
      warning log. Callers keep their own fallback logic.
    * **Total wall-clock ceiling** (P4): ``deadline_s`` — defaulting to
      ``AI_CALL_DEADLINE_S`` (1200 s; 0 = no ceiling) — bounds how long this
      call may take IN TOTAL, checked before each chunk is awaited. The idle
      watchdog above deliberately does not: a backend that keeps producing
      tokens never trips it, which is what let the SESSION_12 merged log run
      15m26s (and a failed one run until the process gave up). Exceeding the
      ceiling raises ``DeadlineExceededError``, which ``_friendly_ai_error``
      turns into the usual friendly ``ValueError``; callers already fall back
      on a failed summary. The hard stop lands at *deadline + one idle window*
      at worst, because a chunk already being awaited is bounded by
      ``AI_TIMEOUT_S``, not by this clock.

    The interactive paths (``ask_ai`` / ``ask_ai_stream``) are NOT bounded this
    way: there is a person watching a Discord message and /ai stop cancels
    them.
    """
    _timeout = timeout if timeout is not None else AI_TIMEOUT_S
    _effort = "off" if disable_thinking else reasoning_effort

    # Total-time ceiling (P4). Checked before each chunk is awaited, so it
    # bounds the whole call without touching the idle semantics above.
    _deadline = AI_CALL_DEADLINE_S if deadline_s is None else max(0.0, deadline_s)
    _started = time.monotonic()
    _deadline_at = _started + _deadline if _deadline > 0 else None

    def _check_deadline() -> None:
        if _deadline_at is None or _deadline_at > time.monotonic():
            return
        elapsed = time.monotonic() - _started
        log.warning(
            "complete_text(%s): stopped after %.1fs — the call exceeded its "
            "%gs total ceiling (%s; set that knob to 0 to disable the ceiling).",
            model, elapsed, _deadline,
            "AI_CALL_DEADLINE_S" if deadline_s is None else "deadline_s",
        )
        raise DeadlineExceededError(_deadline, model=model, elapsed_s=elapsed)

    base_kwargs: dict[str, Any] = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
        timeout=_timeout,
    )
    if max_tokens is not None:
        base_kwargs["max_tokens"] = max_tokens

    try:
        # Reasoning control + its 4xx retry-without-param fallback live in the
        # shared helper (#20); it re-implements the old inline enable_thinking
        # retry for ``disable_thinking=True``.
        stream = await _create_with_reasoning_fallback(
            client, _effort, **base_kwargs
        )

        parts: list[str] = []
        finish_reason: str | None = None
        got_chunk = False
        try:
            while True:
                _check_deadline()
                try:
                    chunk = await stream.__anext__()
                except StopAsyncIteration:
                    break
                got_chunk = True
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                fr = getattr(choices[0], "finish_reason", None)
                if fr:
                    finish_reason = fr
                try:
                    delta = choices[0].delta.content
                except (IndexError, AttributeError, KeyError, TypeError):
                    continue
                if delta:
                    parts.append(delta)
        finally:
            # Release the HTTP connection when the loop ends for any reason
            # (success, timeout, cancellation); idempotent in the openai SDK.
            try:
                await stream.close()
            except Exception as exc:  # noqa: BLE001 — cleanup must not mask the error
                log.debug("stream close failed (already ending the loop): %r", exc)
        text = "".join(parts)
    except Exception as e:  # noqa: BLE001 — classified below
        _friendly_ai_error(e, model=model, backend_url=INFER_URL)

    if not got_chunk:
        # A stream that produced nothing ≈ the non-streamed "no choices"
        # case (P1 #8) — a real backend anomaly, not an empty answer.
        _friendly_ai_error(
            AIBackendError("The AI backend returned no response."),
            model=model, backend_url=INFER_URL,
        )

    if not text.strip():
        if finish_reason == "length":
            # The model's entire output budget was spent on reasoning (P4/#9).
            _friendly_ai_error(
                AIResponseTruncatedError(),
                model=model, backend_url=INFER_URL,
            )
        return ""  # ordinary empty answer — callers keep their fallbacks

    if finish_reason == "length":
        log.warning(
            "complete_text(%s): response hit the model's output limit "
            "(finish_reason='length'); the answer may be cut off (%d chars)",
            model, len(text),
        )
    return text


async def ask_ai(
    user_message: str,
    model_slug: str,
    guild_id: int,
    channel_id: int | None,
    username: str = "",
    user_id: str | int | None = None,
    char_key: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """AI request with RAG, rate limiting, and input validation.

    Returns (reply_text, extra_info_dict).
    """
    async with _ai_slot():
        ctx = await _build_ai_request(
            user_message, model_slug, guild_id, channel_id,
            username=username, user_id=user_id, char_key=char_key,
        )

        # ── Per-turn record (bot_core/turn_logger): the `finally` below
        # guarantees EVERY exit — success, agent fallback, classified error —
        # lands on disk; a logging failure can never affect the turn.
        from bot_core import turn_logger

        rec = ctx.turn_record
        turn_started = time.monotonic()
        _turn_out: dict[str, Any] = {"status": "ok", "error": "", "text": ""}
        agent_reason: str | None = None
        agent_meta: AgentTurnMeta | None = None
        try:
            # ── Agent mode (#39 §3.4): trigger, don't default ───────────────
            agent_reason = agent_trigger_reason(user_message, ctx.rerank_top)
            if agent_reason is not None:
                try:
                    reply_text, agent_meta = await _run_agent_turn(ctx, agent_reason)
                except Exception as e:  # noqa: BLE001 — classified below
                    log.warning("agent turn failed (%s); surfacing", e)
                    _friendly_ai_error(e, model=ctx.effective_model,
                                       backend_url=INFER_URL)
            else:
                # Omit max_tokens when unset so the backend (LM Studio) lets the
                # model use its maximum output length.
                create_kwargs: dict[str, Any] = dict(
                    model=ctx.effective_model,
                    messages=ctx.messages,
                    temperature=ctx.temperature,
                    stream=False,
                    timeout=ctx.timeout_sec,
                )
                if ctx.max_tokens is not None:
                    create_kwargs["max_tokens"] = ctx.max_tokens

                try:
                    # P1 #7 + #20 in ONE call: the transient retry lives here, the
                    # reasoning-param 4xx fallback inside _create_with_reasoning_fallback
                    # (P4 deleted this path's inline copy of that fallback, which also
                    # retried 401/403 — auth failures the param cannot be blamed for).
                    resp = await _call_completion_with_retry(
                        ctx.client,
                        reasoning_effort=AI_REASONING_EFFORT,
                        **create_kwargs,
                    )
                    # P1 #8: extract the reply safely — an empty `choices` array is a
                    # malformed backend response (AIBackendError), and a response cut
                    # off at the model's output limit with no visible answer raises
                    # AIResponseTruncatedError. Both fall through to _friendly_ai_error
                    # below as real errors — there is no bigger budget to retry with
                    # when max_tokens is omitted (model max).
                    reply_text = extract_reply_text(resp)
                except Exception as e:  # noqa: BLE001 — classified below
                    _friendly_ai_error(e, model=ctx.effective_model, backend_url=INFER_URL)

            log.debug("RAW_AI_RESPONSE_START\n%s\nRAW_AI_RESPONSE_END", reply_text)

            # ── Update history (P0 #2) ──────────────────────────────────────
            _persist_turn(guild_id, channel_id, user_message, reply_text, username=username)

            approx_tokens = max(1, len(reply_text) // 4)  # §4.3: char-based estimate, not word count
            extra: dict[str, Any] = {
                "model_used": ctx.effective_model, "tokens_approx": approx_tokens,
            }
            if agent_meta is not None:  # §5.3: per-query agentic telemetry
                extra.update(
                    agent_mode=True,
                    agent_iterations=agent_meta.iterations,
                    agent_tool_calls=list(agent_meta.tool_calls),
                    agent_fallback=agent_meta.fallback,
                )

            _turn_out["text"] = reply_text
            return reply_text, extra
        except Exception as e:  # noqa: BLE001 — record the failed turn, then re-raise
            _turn_out["status"] = "error"
            _turn_out["error"] = repr(e)
            raise
        finally:
            if rec is not None:
                turn_logger.set_agent(rec, trigger=agent_reason, meta=agent_meta)
                turn_logger.finish_turn(
                    rec,
                    response_text=_turn_out["text"],
                    status=_turn_out["status"],
                    error=_turn_out["error"],
                    started_monotonic=turn_started,
                )


async def ask_ai_stream(
    user_message: str,
    model_slug: str,
    guild_id: int,
    channel_id: int | None,
    username: str = "",
    user_id: str | int | None = None,
    char_key: str | None = None,
) -> AsyncIterator[str]:
    """Streaming variant of :func:`ask_ai` (P3 #24).

    An ``async generator`` that yields progressively-grown text as the
    completion is produced, and yields the *final* full reply as its last
    value. It holds the same process-wide AI slot for the whole turn and
    persists history exactly once, at the end, so a mid-stream failure (or a
    cancelled consumer) leaves no partial turn in the history.

    Timeout (single knob, ``AI_TIMEOUT_S``, overridable in .env): maximum
    SILENCE from the backend. The SDK passes it to httpx as a per-read
    timeout, which on a stream is an idle watchdog — any arriving chunk
    resets it, so a slow-but-alive generation may run indefinitely while a
    stalled/dead backend fails within ``AI_TIMEOUT_S`` of silence. There is
    deliberately no total wall-clock cap; /ai stop (cancellation) is the
    escape hatch.

    Yields
    ------
    str
        Each yield is the reply text so far (monotonically growing). The
        final yield is the complete reply.

    Raises
    ------
    asyncio.CancelledError
        Propagates cleanly so a consumer can abandon the turn (P3 #25).
    RateLimitError
        Re-raised as-is (see :func:`_friendly_ai_error`).
    ValueError
        Input-too-long / no-model / classified friendly error (P1 #7/#8).
    """
    async with _ai_slot():
        ctx = await _build_ai_request(
            user_message, model_slug, guild_id, channel_id,
            username=username, user_id=user_id, char_key=char_key,
        )

        # ── Per-turn record (bot_core/turn_logger): same guarantee as ask_ai;
        # a cancelled stream (/ai stop) is recorded with status "cancelled".
        from bot_core import turn_logger

        rec = ctx.turn_record
        turn_started = time.monotonic()
        _turn_out: dict[str, Any] = {"status": "ok", "error": "", "text": ""}
        agent_reason: str | None = None
        agent_meta: AgentTurnMeta | None = None
        try:
            collected: list[str] = []
            # Initialized up front (audit L5): the empty-stream diagnostics below
            # getattr() this name; unreachable today only because
            # _friendly_ai_error always raises, and that must stay a coincidence
            # of the classifier, not of control flow.
            stream: Any = None

            # ── Agent mode (#39 §3.4): v1 runs the bounded loop NON-streaming
            # and yields the final answer as one chunk (stream interleaving is a
            # documented follow-up). Same trigger + same graceful degradation as
            # ask_ai — the loop never raises.
            agent_reason = agent_trigger_reason(user_message, ctx.rerank_top)
            if agent_reason is not None:
                try:
                    reply_text, agent_meta = await _run_agent_turn(ctx, agent_reason)
                except Exception as e:  # noqa: BLE001 — classified below
                    _friendly_ai_error(e, model=ctx.effective_model,
                                       backend_url=INFER_URL)
                collected.append(reply_text)
                yield reply_text
                _persist_turn(guild_id, channel_id, user_message, reply_text,
                             username=username)
                _turn_out["text"] = reply_text
                return

            try:
                # The streaming call is NOT retried: a mid-stream transient
                # failure is ambiguous (we may have already emitted tokens), so
                # we surface it immediately rather than risk a duplicated partial
                # reply. The non-streaming path keeps its one bounded retry.
                #
                # Timeout: AI_TIMEOUT_S is an idle watchdog — httpx applies the
                # SDK timeout per read, so a stalled stream (no chunk within
                # AI_TIMEOUT_S) raises ReadTimeout while an active generation may
                # run indefinitely. No total wall-clock cap; /ai stop is the
                # escape hatch.
                from openai import AsyncStream
                from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

                create_kwargs: dict[str, Any] = dict(
                    model=ctx.effective_model,
                    messages=ctx.messages,
                    temperature=ctx.temperature,
                    stream=True,
                    timeout=AI_TIMEOUT_S,
                )
                if ctx.max_tokens is not None:
                    create_kwargs["max_tokens"] = ctx.max_tokens

                # #20: per-task reasoning control for the /ai chat path (the 4xx
                # retry-without-param fallback lives in the helper; mid-stream
                # failures below it still are NOT retried).
                stream = cast("AsyncStream[ChatCompletionChunk]",
                             await _create_with_reasoning_fallback(
                                 ctx.client, AI_REASONING_EFFORT, **create_kwargs,
                             ))
                try:
                    while True:
                        try:
                            chunk = await stream.__anext__()
                        except StopAsyncIteration:
                            break

                        # Track the server-side finish reason (set on the final
                        # chunk) so a truncated-but-silent stream can be told
                        # apart from an ordinary empty answer (P4).
                        if getattr(chunk, "choices", None):
                            fr = getattr(chunk.choices[0], "finish_reason", None)
                            if fr:
                                setattr(stream, "_final_finish_reason", fr)
                        try:
                            delta = chunk.choices[0].delta.content
                        except (IndexError, AttributeError, KeyError, TypeError):
                            continue
                        if delta:
                            collected.append(delta)
                            yield "".join(collected)
                finally:
                    # Release the HTTP connection when the loop ends for any
                    # reason (success, timeout, cancellation); idempotent in the
                    # openai SDK.
                    try:
                        # openai's AsyncStream.close() is async — awaiting it is
                        # what actually releases the HTTP connection (P3 #3 fix).
                        await stream.close()
                    except Exception as exc:
                        log.debug("stream close failed after cancellation: %r", exc)
            except asyncio.CancelledError:
                # Abandoned (e.g. /ai stop, P3 #25). Do not persist a partial turn.
                log.info(
                    "ask_ai_stream: cancelled — %d chars accumulated, not persisted",
                    len("".join(collected)),
                )
                raise
            except Exception as e:  # noqa: BLE001 — classified below
                _friendly_ai_error(e, model=ctx.effective_model, backend_url=INFER_URL)

            reply_text = "".join(collected).strip()
            if not reply_text:
                # P4: an empty stream whose final chunk reported
                # finish_reason "length" means the thinking model spent its whole
                # max_tokens budget with nothing left for the answer — report that
                # honestly instead of the generic empty-response message.
                if getattr(stream, "_final_finish_reason", None) == "length":
                    limit_desc = (
                        f"max_tokens={ctx.max_tokens}"
                        if ctx.max_tokens is not None
                        else "the model's maximum output length"
                    )
                    _friendly_ai_error(
                        AIResponseTruncatedError(
                            f"Streamed response truncated at {limit_desc} "
                            f"with no visible answer.",
                            max_tokens=ctx.max_tokens,
                        ),
                        model=ctx.effective_model, backend_url=INFER_URL,
                    )
                _friendly_ai_error(
                    AIBackendError("The AI backend returned an empty response."),
                    model=ctx.effective_model, backend_url=INFER_URL,
                )

            log.debug("RAW_AI_RESPONSE_START\n%s\nRAW_AI_RESPONSE_END", reply_text)
            _persist_turn(guild_id, channel_id, user_message, reply_text, username=username)

            _turn_out["text"] = reply_text
        except asyncio.CancelledError:
            # /ai stop mid-stream: record the partial turn, then propagate.
            _turn_out["status"] = "cancelled"
            _turn_out["text"] = "".join(collected)
            raise
        except Exception as e:  # noqa: BLE001 — record the failed turn, then re-raise
            _turn_out["status"] = "error"
            _turn_out["error"] = repr(e)
            raise
        finally:
            if rec is not None:
                turn_logger.set_agent(rec, trigger=agent_reason, meta=agent_meta)
                turn_logger.finish_turn(
                    rec,
                    response_text=_turn_out["text"],
                    status=_turn_out["status"],
                    error=_turn_out["error"],
                    started_monotonic=turn_started,
                )

        # Final value: the complete reply (also the last delta).
        yield reply_text
