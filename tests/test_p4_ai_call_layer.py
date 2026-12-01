"""P4 regression tests — the AI call layer (bot_core/errors.py, ai_client.py,
agent_loop.py).

Six findings, each pinned by a test that fails without the fix:

1. **The taxonomy imported its own caller.** ``classify_ai_error`` pulled
   ``RateLimitError`` out of ``bot_core.ai_client`` twice — the second time
   UNGUARDED, inside the 429 branch, in a function documented "never raises".
   ``RateLimitError`` now lives in ``bot_core.errors`` (an ``AIError`` with a
   category and a user_message) and ``ai_client`` re-exports it.
2. **A 429 was classified as a timeout.** The 429 rule sat BELOW the
   type-name/prose rules, and llama.cpp's queue-saturation 429 says "timed
   out" in its body. The user was told the backend was slow, and the retry
   helper then ignored the ``Retry-After`` the same package had parsed.
3. **Two reasoning-param fallbacks with different rules.** ``ask_ai`` carried
   an inline copy that retried every status < 500 — including 401/403, which
   the shared helper deliberately excludes because dropping a parameter cannot
   fix a rejected key (live: Studio "Invalid token payload" 401).
4. **The prompt budget under-counted the prompt** (see test_prompt_budget.py
   for the estimator tests) and the citation list could desync from the
   context it described.
5. **Agent mode ignored the persona's temperature** and the agent loop could
   ask a failed fallback of the backend a second time.
6. **No total wall-clock ceiling on ``complete_text``** — the confirmed
   SESSION_12 defect (recap 4m53s, merged log 15m26s, neither bounded).
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import pathlib
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

import bot_core.errors as errors
from bot_core import ai_client as ac
from bot_core.agent_loop import run_agent_loop
from tests.ai_mocks import FakeStream, chunk

REPO = pathlib.Path(__file__).resolve().parent.parent


# ─────────────────────────── helpers ───────────────────────────


def _http_response(status_code: int, retry_after: str | None = None) -> httpx.Response:
    req = httpx.Request("POST", "http://backend.invalid/v1/chat/completions")
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return httpx.Response(status_code, request=req, headers=headers)


def _status_error(status_code: int, message: str = "error",
                  retry_after: str | None = None) -> openai.APIStatusError:
    cls = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        403: openai.PermissionDeniedError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
        500: openai.InternalServerError,
        504: openai.APITimeoutError,
    }.get(status_code, openai.InternalServerError)
    if cls is openai.APITimeoutError:
        # APITimeoutError takes a request, not a response.
        return cls(httpx.Request("POST", "http://backend.invalid/v1"))
    return cls(message, response=_http_response(status_code, retry_after), body=None)


def _resp(content: str) -> MagicMock:
    """A NON-streaming completion shaped the way extract_reply_text reads it."""
    return MagicMock(choices=[MagicMock(message=MagicMock(content=content),
                                        finish_reason="stop")])


def _stub_client(monkeypatch, create_side_effect) -> MagicMock:
    """A stub AsyncOpenAI + empty KB, for one ask_ai() turn."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=create_side_effect)
    client.models.list = AsyncMock(return_value=MagicMock(data=[]))
    monkeypatch.setattr(ac, "_make_client", lambda: client)
    monkeypatch.setattr(ac, "_validate_model", AsyncMock(return_value="test-model"))
    from kb import retrievers
    monkeypatch.setattr(retrievers, "retrieve_kb_documents", AsyncMock(return_value=[]))
    monkeypatch.setattr(ac, "AI_REASONING_EFFORT", "low")
    return client


async def _ask(client: MagicMock, *, guild: int = 1) -> tuple[str, dict]:
    return await ac.ask_ai(
        user_message="ping", model_slug="test-model",
        guild_id=guild, channel_id=guild + 1, username="Alice", user_id=None,
    )


# ─────────────── 1. the taxonomy owns its own error classes ───────────────


class TestTaxonomyOwnsRateLimitError:
    def test_errors_module_never_imports_ai_client(self):
        """The cycle guard: bot_core/errors.py must not import the module that
        imports it. ``classify_ai_error`` did, twice, from inside the function
        body — invisible to a module-level import audit and one ``ImportError``
        away from breaking a pure classifier."""
        tree = ast.parse((REPO / "bot_core" / "errors.py").read_text(encoding="utf-8"))
        pulled: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                pulled.append(node.module)
            elif isinstance(node, ast.Import):
                pulled.extend(a.name for a in node.names)
        offenders = [m for m in pulled if m == "bot_core.ai_client"
                     or m.startswith("bot_core.ai_client.")]
        assert not offenders, f"bot_core/errors.py imports its own caller: {offenders}"

    def test_ai_client_reexports_the_one_class(self):
        """Not a copy: every existing ``from bot_core.ai_client import
        RateLimitError`` and every ``except RateLimitError`` must keep catching
        the same object the taxonomy raises."""
        assert ac.RateLimitError is errors.RateLimitError
        import bot_core
        assert bot_core.RateLimitError is errors.RateLimitError

    def test_it_is_now_a_proper_taxonomy_member(self):
        """Every other category here is an AIError with a category name and a
        user_message; the rate-limit case used to be a bare Exception, which is
        why classify had to exempt it from its own ``isinstance(AIError)`` rule."""
        exc = errors.RateLimitError("user-9", retry_after=12)
        assert isinstance(exc, errors.AIError)
        assert exc.category == "rate_limit"
        assert exc.user_id == "user-9" and exc.retry_after == 12
        # The user-facing text handlers show is unchanged by the move.
        assert str(exc) == "Rate limit exceeded. Try again in 12s."
        assert "12" in exc.user_message

    def test_our_own_trip_is_returned_not_reclassified(self):
        """Rule 1: the limiter's own exception passes through unchanged."""
        exc = errors.RateLimitError("user-1", retry_after=44)
        classified = errors.classify_ai_error(exc, model="m")
        assert classified is exc

    def test_friendly_error_still_raises_it_as_is(self):
        """Handlers show the retry-after message; the classifier must not turn
        it into a generic ValueError."""
        exc = _status_error(429, "slow down", retry_after="9")
        with pytest.raises(errors.RateLimitError) as ei:
            ac._friendly_ai_error(exc, model="m", backend_url="http://x")
        assert ei.value.retry_after == 9


# ───────────── 2. a 429 is a rate limit, whatever its body says ─────────────


class Test429IsClassifiedBeforeTheProseRules:
    def test_a_429_that_says_timed_out_is_still_a_rate_limit(self):
        """The live shape: llama.cpp's slot queue answers 429 with body prose
        that mentions a timeout. Pre-P4 the prose rule ran first and the turn
        was filed as a timeout."""
        exc = _status_error(429, "timed out waiting for a slot", retry_after="12")
        classified = errors.classify_ai_error(exc, model="m")
        assert isinstance(classified, errors.RateLimitError)
        assert classified.category == "rate_limit"
        assert classified.retry_after == 12

    def test_429_without_a_header_still_uses_the_configured_fallback(self):
        import config.settings as settings
        classified = errors.classify_ai_error(_status_error(429, "too many requests"))
        assert isinstance(classified, errors.RateLimitError)
        assert classified.retry_after == settings.AI_RETRY_AFTER_FALLBACK_S

    def test_a_504_saying_timeout_is_still_a_timeout(self):
        """The ordering fix is bounded to 429: a genuine gateway timeout must
        not become a rate limit."""
        exc = openai.InternalServerError(
            "Gateway timed out after 60s", response=_http_response(504), body=None)
        classified = errors.classify_ai_error(exc, model="m")
        assert classified.category == "timeout"

    def test_retry_helper_and_classifier_agree_on_what_a_429_is(self):
        exc = _status_error(429, "timed out waiting for a slot")
        assert ac._is_transient_api_failure(exc)
        assert isinstance(errors.classify_ai_error(exc), errors.RateLimitError)


def _ctx(**over) -> ac._AIRequestContext:
    kw: dict = dict(
        effective_model="test-model",
        client=MagicMock(),
        messages=[{"role": "system", "content": "persona"},
                  {"role": "user", "content": "question"}],
        user_message="question",
        guild_id=1,
        channel_id=2,
        username="Alice",
        system_p="persona",
        rag_context="",
        included_names=[],
        recent_history=[],
        total_chars=10,
        max_tokens=None,
        temperature=0.95,
        timeout_sec=120.0,
    )
    kw.update(over)
    return ac._AIRequestContext(**kw)


class _SlowStream:
    """A stream that keeps producing: the failure shape idle timeouts miss."""

    def __init__(self, n: int, delay: float):
        self._n = n
        self._delay = delay
        self._i = 0
        self.closed = False

    async def __anext__(self):
        if self._i >= self._n:
            raise StopAsyncIteration
        self._i += 1
        await asyncio.sleep(self._delay)
        return chunk(f"w{self._i} ", None)

    async def close(self):
        self.closed = True


def _client_with_stream(monkeypatch, stream) -> tuple[MagicMock, _SlowStream]:
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=stream)
    return client, stream


