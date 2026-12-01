"""Structured AI error taxonomy (code review §3.7).

Distinguishes the error categories that matter for user-facing messages and
retry logic:

- ``TimeoutError``  — backend did not answer in time
- ``ModelNotFoundError`` — model slug does not exist on the backend
- ``BackendDownError`` — backend unreachable / connection error
- ``RateLimitError`` — per-user limiter trip or backend 429 (defined HERE;
  ``bot_core.ai_client`` re-exports it — see the class docstring)

``classify_ai_error()`` inspects an arbitrary exception (from the ``openai``
SDK, ``httpx``, or any other source) and returns a concrete subclass of
:class:`AIError` with a user-friendly ``user_message``.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any
from email.utils import parsedate_to_datetime

log = logging.getLogger("bot.errors")


class AIError(Exception):
    """Base class for classified AI errors. Carries a user-friendly message."""

    #: Short category name, useful for logs/metrics.
    category: str = "unknown"

    def __init__(self, message: str, *, user_message: str | None = None, cause: BaseException | None = None):
        super().__init__(message)
        self.user_message = user_message or message
        self.cause = cause


class TimeoutError(AIError):
    category = "timeout"

    def __init__(self, message: str = "The AI backend took too long to respond.", **kw: Any):
        kw.setdefault("user_message", "⏱️ The AI backend took too long to respond. Please try again.")
        super().__init__(message, **kw)


class ModelNotFoundError(AIError):
    category = "model_not_found"

    def __init__(self, model: str, backend_url: str = "", **kw: Any):
        self.model = model
        self.backend_url = backend_url
        msg = f"Model '{model}' not found on the AI backend."
        kw.setdefault("user_message", f"❌ Model `{model}` is not available on the backend. Ask the bot admin to check the configuration.")
        super().__init__(msg, **kw)


class BadRequestError(AIError):
    """The backend rejected the request itself (HTTP 400) for a non-model reason.

    Previously EVERY HTTP 400 was reported as ``ModelNotFoundError``, which
    sent users debugging the wrong thing — the most common real 400 from local
    backends is ``context_length_exceeded`` (conversation too long), plus
    unsupported-parameter and malformed-payload errors.
    """

    category = "bad_request"

    def __init__(self, message: str = "The AI backend rejected the request.", **kw: Any):
        kw.setdefault(
            "user_message",
            "⚠️ The AI backend rejected the request. This usually means the "
            "conversation is too long for the model's context window — try "
            "`/clear_history` or a shorter question.",
        )
        super().__init__(message, **kw)


class BackendDownError(AIError):
    category = "backend_down"

    def __init__(self, message: str = "The AI backend is unreachable.", **kw: Any):
        kw.setdefault("user_message", "🔌 The AI backend is unreachable right now. Please try again in a minute.")
        super().__init__(message, **kw)


class RateLimitError(AIError):
    """Raised when a user exceeds the per-user AI request limit (or the
    backend answers 429).

    P4 moved this here from ``bot_core.ai_client`` (which re-exports it, so
    every existing ``from bot_core.ai_client import RateLimitError`` keeps
    working). Two reasons:

    * **The cycle.** ``ai_client`` is the only caller of this taxonomy and the
      taxonomy imported the caller — twice, in function bodies. At the 429
      branch the import was UNGUARDED, so a function whose own docstring says
      it is a pure classifier could raise ``ImportError`` instead.
    * **The taxonomy was incomplete.** Every other category in this module is
      an ``AIError`` subclass with a ``user_message``; the rate-limit case was
      a bare ``Exception`` with no category, so ``classify_ai_error`` had to
      exempt it from its own ``isinstance(exc, AIError)`` rule.

    The message text and the ``(user_id, retry_after)`` signature are
    unchanged: handlers show ``str(e)``.
    """

    category = "rate_limit"

    def __init__(self, user_id: str, retry_after: int) -> None:
        self.user_id = user_id
        self.retry_after = retry_after
        super().__init__(f"Rate limit exceeded. Try again in {retry_after}s.")
        self.user_message = f"⏳ You're sending messages too quickly. Try again in {retry_after}s."


class DeadlineExceededError(AIError):
    """A request WE cancelled because it ran past its total wall-clock ceiling.

    Not :class:`TimeoutError` ("the backend went silent for AI_TIMEOUT_S").
    This is the other failure shape: the backend kept producing tokens and the
    call still outstayed its budget — what the SESSION_12 post-mortem recorded
    (recap 4m53s, merged-log call 15m26s, neither bounded; the merge outlived
    the interaction token that was waiting for it). ``complete_text`` enforces
    it via ``AI_CALL_DEADLINE_S``.
    """

    category = "deadline"

    def __init__(self, limit_s: float, *, model: str = "", elapsed_s: float = 0.0,
                 user_message: str | None = None) -> None:
        self.limit_s = limit_s
        self.model = model
        self.elapsed_s = elapsed_s
        super().__init__(
            f"AI call exceeded its {limit_s:g}s total deadline "
            f"(model={model}, ran {elapsed_s:.0f}s)",
            user_message=(user_message or
                          f"⏱️ That request ran past its {limit_s:g}-second limit "
                          "and I stopped it. Try a shorter question or split it up."),
        )


class AIBackendError(AIError):
    """Backend was reached but returned a malformed/empty response.

    Distinct from :class:`BackendDownError` (network unreachable): here the
    request completed, but ``choices`` was empty or the response object was
    missing — which used to crash ``resp.choices[0]`` with an unhelpful
    ``IndexError`` (P1 #8).
    """

    category = "backend_error"

    def __init__(self, message: str = "The AI backend returned an empty response.", **kw: Any):
        kw.setdefault("user_message", "🤖 The AI backend returned an empty response. Please try again.")
        super().__init__(message, **kw)


class AIResponseTruncatedError(AIError):
    """The model's response was cut off at its output limit before any answer.

    Thinking models (e.g. Qwen3) spend part of the output budget on internal
    reasoning (returned in ``reasoning_content``) *before* the visible
    ``content``. When the budget is exhausted mid-reasoning the API still
    completes "successfully" — but with ``content == ""`` and
    ``finish_reason == "length"``. Treating that as an empty *answer*
    (a ``(empty response)`` placeholder) hid the real failure and polluted
    channel history with the placeholder. This error lets callers surface a
    real message instead. With model-max output (#9), the limit in question
    is the model's own maximum output length — there is no bigger budget to
    retry with.
    """

    category = "truncated_response"

    def __init__(
        self,
        message: str = "The model used its full output budget on reasoning and produced no answer.",
        max_tokens: int | None = None,
        **kw: Any,
    ) -> None:
        kw.setdefault(
            "user_message",
            "⚠️ The model ran out of response budget before answering "
            "(it reached its maximum output length). "
            "Please ask a narrower question or try again.",
        )
        super().__init__(message, **kw)
        self.max_tokens = max_tokens


def _is_truncated_empty_response(resp: object, content: str) -> bool:
    """True when *resp* is a max-tokens truncation with an empty answer.

    ``finish_reason == "length"`` means the backend cut the generation off at
    the token budget. If no visible content was produced, the whole budget
    went into reasoning (or a partial/empty answer) — that is a truncation
    failure, not a normal empty reply.
    """
    if content and content.strip():
        return False
    choices = getattr(resp, "choices", None)
    if not choices:
        return False
    finish = getattr(choices[0], "finish_reason", None)
    return finish == "length"


def extract_reply_text(resp: object, *, default: str = "(empty response)") -> str:
    """Safely return the first choice's message content from a completion.

    P1 #8: some backends return an empty ``choices`` array (or a ``None``
    response); ``resp.choices[0].message.content`` would raise an unhelpful
    ``IndexError``. This returns *default* when the message content is empty,
    and raises a friendly :class:`AIBackendError` when there is no choice at
    all so callers can surface a real error (and, for multi-model callers, try
    the next model).

    Budget-exhausted truncations are distinguished: when the response was cut
    off at its output limit (``finish_reason == "length"``) and no visible
    content was produced, :class:`AIResponseTruncatedError` is raised instead
    of silently returning *default*. Callers surface a real friendly error
    message (never an empty placeholder). With model-max output (#9), this
    means the model's own maximum output length was exhausted.
    """
    if resp is None:
        raise AIBackendError("The AI backend returned no response.")
    choices = getattr(resp, "choices", None)
    if not choices:
        raise AIBackendError("The AI backend returned no choices.")
    message = getattr(choices[0], "message", None)
    content: str | None = getattr(message, "content", None)
    if not content or not content.strip():
        if _is_truncated_empty_response(resp, content or ""):
            max_tokens = getattr(choices[0], "max_tokens", None)
            raise AIResponseTruncatedError(max_tokens=max_tokens)
        return default
    return content


def classify_ai_error(exc: BaseException, *, model: str = "", backend_url: str = "") -> AIError:
    """Inspect *exc* and return a concrete :class:`AIError` subclass.

    Heuristics (checked in order):
      1. Already an ``AIError`` (``RateLimitError`` included) → return as-is.
      2. HTTP 429 → :class:`RateLimitError` carrying the backend's
         ``Retry-After`` (parsed + clamped; see :func:`_parse_retry_after`)
      3. openai ``APITimeoutError`` / ``openai.APIConnectionError`` / message
         contains "timed out" → :class:`TimeoutError`
      4. HTTP 404, or a 400 whose message mentions the model,
         → :class:`ModelNotFoundError`; any other HTTP 400
         → :class:`BadRequestError` (e.g. context-length overflow)
      5. ``httpx.ConnectError`` / message contains "connection" → :class:`BackendDownError`
      6. Anything else → generic :class:`AIError`

    The 429 check sits ABOVE the type-name/prose rules (P4): a saturated
    llama.cpp answers 429 with body prose that says "timed out", and the prose
    rule used to win — the turn was filed as a timeout, the retry helper
    backed off 1.5 s instead of the ``Retry-After`` the backend had just given
    (see ``ai_client._call_completion_with_retry``), and the user was told the
    backend was slow when it had said "slow down" in words.
    """
    # 1. Already classified — every category in this taxonomy is an AIError,
    # including RateLimitError since P4 moved it here.
    # The classifier is a *pure* function: it never raises — callers decide
    # how to handle a returned RateLimitError.
    if isinstance(exc, AIError):
        return exc

    error_msg = str(exc).lower()
    status_code = (
        getattr(getattr(exc, "response", None), "status_code", None)
        or getattr(exc, "status_code", None)
    )

    # 2. Rate limit (429) — returned, never raised (see docstring).
    if status_code == 429:
        from config.settings import AI_RETRY_AFTER_FALLBACK_S
        raw = _extract_retry_after(exc)
        retry_after = _parse_retry_after(raw, fallback=AI_RETRY_AFTER_FALLBACK_S)
        if raw:
            log.info("429 retry-after: header=%r -> %ds", raw, retry_after)
        return RateLimitError("ai", retry_after=retry_after)

    # 3. Timeouts
    _exc_type_name = type(exc).__name__
    if (
        _exc_type_name in ("APITimeoutError", "ReadTimeout", "ConnectTimeout", "Timeout")
        or "timed out" in error_msg
        or "timeout" in error_msg
    ):
        return TimeoutError(str(exc), cause=exc)

    # 4. Model-not-found. A bare 400 is NOT enough: context-length and other
    # request-validation failures also arrive as 400 and must not be blamed on
    # the model slug (see BadRequestError). Prose like "this model's maximum
    # context length" mentions *model* without being a model error, so match
    # explicit model-missing phrases only — and let context-length signals
    # win first.
    _ctx_signals = (
        "context_length", "context length", "maximum context",
        "too many tokens", "prompt is too long", "input is too long",
    )
    if status_code == 400 and any(s in error_msg for s in _ctx_signals):
        return BadRequestError(str(exc), cause=exc)
    _model_missing_phrases = (
        "model not found", "does not exist", "invalid model", "unknown model",
        "no such model", "model is not available", "model_not_found",
    )
    if (
        status_code == 404
        or any(s in error_msg for s in _model_missing_phrases)
    ):
        return ModelNotFoundError(model or "?", backend_url=backend_url, cause=exc)
    if status_code == 400:
        return BadRequestError(str(exc), cause=exc)

    # 5. Backend down / connection
    if (
        _exc_type_name in ("APIConnectionError", "ConnectError", "ConnectionError", "RemoteProtocolError")
        or "connection" in error_msg
        or "unreachable" in error_msg
        or "refused" in error_msg
    ):
        return BackendDownError(str(exc), cause=exc)

    # 5b. HTTP 5xx — the backend answered, but its side failed. Surfaces a
    # friendly "try again" instead of a raw SDK exception (P1 #7).
    if isinstance(status_code, int) and 500 <= status_code < 600:
        return BackendDownError(
            f"AI backend returned HTTP {status_code}.",
            user_message="🔌 The AI backend had a problem processing your request. Please try again in a moment.",
            cause=exc,
        )

    # 6. Fallback
    return AIError(str(exc), cause=exc)


# P1 #6: sane bounds for a backend-supplied 429 Retry-After value.
_RETRY_AFTER_MIN_S = 5
_RETRY_AFTER_MAX_S = 120


def _extract_retry_after(exc: BaseException) -> str | None:
    """Pull the raw ``Retry-After`` header value out of a raised exception.

    Looks at ``exc.response.headers`` (openai SDK: ``APIStatusError.response``
    is an ``httpx.Response``) and falls back to an explicit ``retry_after``
    attribute. Returns ``None`` when the header is absent or not a string.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            val = headers.get("Retry-After")
        except Exception:
            val = None
        if isinstance(val, (str, bytes)):
            if isinstance(val, bytes):
                val = val.decode("latin-1")
            val = val.strip()
            if val:
                return val
    val = getattr(exc, "retry_after", None)
    if isinstance(val, str):
        return val.strip() or None
    return None


def _parse_retry_after(raw: str | None, *, fallback: int = 30) -> int:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP-date) → seconds.

    P1 #6: the backend's value is honoured, clamped to
    ``[_RETRY_AFTER_MIN_S, _RETRY_AFTER_MAX_S]`` so a hostile/broken header
    can neither stall the bot (huge value) nor spam it (zero/negative).
    Malformed or missing values fall back to *fallback* (default 30 s).
    """
    if raw is None or not str(raw).strip():
        return int(fallback)
    val = str(raw).strip()
    try:
        seconds = float(val)  # delta-seconds form (also covers "5.0")
    except ValueError:
        seconds = None
    if seconds is None:
        # HTTP-date form, e.g. "Wed, 21 Oct 2026 07:28:00 GMT"
        try:
            when = parsedate_to_datetime(val)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            seconds = None
    if seconds is None or seconds != seconds:  # NaN guard
        return int(fallback)
    return max(_RETRY_AFTER_MIN_S, min(_RETRY_AFTER_MAX_S, int(seconds)))


__all__ = [
    "AIError",
    "TimeoutError",
    "ModelNotFoundError",
    "BadRequestError",
    "BackendDownError",
    "AIBackendError",
    "AIResponseTruncatedError",
    "RateLimitError",
    "DeadlineExceededError",
    "extract_reply_text",
    "classify_ai_error",
]
