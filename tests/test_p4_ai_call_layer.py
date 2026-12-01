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


class Test429RetryPaysTheBackend_sWait:
    def test_unit_arms_of_the_single_delay_rule(self):
        ok = openai.InternalServerError("boom", response=_http_response(500), body=None)
        # Non-429 keeps the plain exponential backoff.
        assert ac._retry_wait_before_retry(ok, 0) == 1.5
        assert ac._retry_wait_before_retry(ok, 1) == 3.0
        # A 429 defers to Retry-After…
        assert ac._retry_wait_before_retry(
            _status_error(429, "slow down", retry_after="8"), 0) == 8.0
        # …with no header there is nothing to honour, so the plain backoff
        # stands (the parser's fallback is deliberately not clamped upward).
        assert ac._retry_wait_before_retry(_status_error(429, "slow down"), 0) == 1.5
        # …and a wait beyond the bound is DECLINED, not paid.
        assert ac._retry_wait_before_retry(
            _status_error(429, "slow down", retry_after="60"), 0) is None

    @pytest.mark.asyncio
    async def test_long_retry_after_skips_the_doomed_request(self, monkeypatch):
        """A backend asking for 60 s is answered with its own message NOW.
        Sleeping 60 s inside the completion call would stall every other
        channel (the AI slot is process-wide); sleeping 1.5 s would fire the
        request the backend just asked us not to fire."""
        exc = _status_error(429, "queue saturated", retry_after="60")
        client = _stub_client(monkeypatch, exc)
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        with patch.object(ac, "asyncio") as mock_asyncio:
            mock_asyncio.sleep = fake_sleep
            with pytest.raises(errors.RateLimitError) as ei:
                await _ask(client)
        assert ei.value.retry_after == 60
        assert sleeps == []                                     # no doomed retry
        assert client.chat.completions.create.await_count == 1  # no second request

    @pytest.mark.asyncio
    async def test_short_retry_after_is_paid_exactly(self, monkeypatch):
        exc = _status_error(429, "queue saturated", retry_after="4")
        client = _stub_client(monkeypatch, exc)
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        with patch.object(ac, "asyncio") as mock_asyncio:
            mock_asyncio.sleep = fake_sleep
            with pytest.raises(errors.RateLimitError):
                await _ask(client)
        # 4 s is below the clamp floor _parse_retry_after enforces, so the
        # bot waits its floor (5 s) rather than less than the backend asked.
        assert sleeps == [5.0]
        assert client.chat.completions.create.await_count == 2

    @pytest.mark.asyncio
    async def test_a_429_is_never_mistaken_for_a_param_rejection(self):
        """_create_with_reasoning_fallback used to retry every status < 500
        without the reasoning param — a 429 included. That burned a request AND
        hid the rate limit from the layer that knows what a 429 means."""
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=_status_error(429, "queue saturated"))
        with pytest.raises(openai.RateLimitError):
            await ac._create_with_reasoning_fallback(
                client, "low", model="m",
                messages=[{"role": "user", "content": "q"}])
        assert client.chat.completions.create.await_count == 1

    def test_the_bound_is_documented_and_small(self):
        """The bound exists so a 429 cannot hold the process-wide AI slot."""
        assert ac._COMPLETION_RETRY_429_MAX_WAIT_S <= 30


# ─────────── 3. one reasoning-param fallback, used by every path ───────────


class TestOneReasoningFallbackImplementation:
    @pytest.mark.asyncio
    async def test_retry_helper_does_the_param_fallback_itself(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[_status_error(400, "unknown parameter enable_thinking"),
                         _resp("PONG")])
        resp = await ac._call_completion_with_retry(
            client, reasoning_effort="low",
            model="m", messages=[{"role": "user", "content": "q"}],
        )
        assert resp is not None
        calls = client.chat.completions.create.await_args_list
        assert len(calls) == 2
        assert "extra_body" in calls[0].kwargs       # the param was sent…
        assert "extra_body" not in calls[1].kwargs   # …and dropped on the retry

    @pytest.mark.asyncio
    async def test_ask_ai_does_not_retry_an_auth_rejection(self, monkeypatch):
        """The inline copy retried every status < 500. A 401 is not a rejected
        parameter: the second call is a second full request against a key the
        backend already refused."""
        client = _stub_client(monkeypatch, _status_error(401, "Invalid token payload"))
        with pytest.raises(Exception):
            await _ask(client)
        assert client.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_ask_ai_still_recovers_from_a_param_rejection(self, monkeypatch):
        """The behaviour the inline copy existed for must survive the merge."""
        client = _stub_client(
            monkeypatch,
            [_status_error(400, "unknown parameter enable_thinking"), _resp("PONG")],
        )
        reply, _ = await _ask(client)
        assert reply == "PONG"
        calls = client.chat.completions.create.await_args_list
        assert "extra_body" in calls[0].kwargs
        assert "extra_body" not in calls[1].kwargs

    def test_there_is_exactly_one_fallback_implementation(self):
        """Source guard: the inline copy is gone, not merely unused."""
        src = inspect.getsource(ac)
        assert src.count("retrying once without it") == 1
        assert "retrying once without it" not in inspect.getsource(ac.ask_ai)


# ───────────── 4. names that describe the prompt that was sent ─────────────


class TestRagContextLogTellsTheTruth:
    def test_attaching_line_lists_only_documents_that_were_attached(
        self, monkeypatch, caplog,
    ):
        """The log claimed it was attaching every retrieved document, then the
        very next loop skipped one for the char budget."""
        monkeypatch.setattr(ac, "RAG_MAX_CHARS", 120)
        docs = [("big.md", "x" * 300), ("small.md", "y" * 30)]
        with caplog.at_level(logging.INFO, logger="bot.bot_core"):
            ctx, names = ac._build_rag_context(docs)
        assert names == ["small.md"]
        assert "--- small.md ---" in ctx and "big.md" not in ctx
        attached = [r.getMessage() for r in caplog.records
                    if "Attaching" in r.getMessage()]
        assert len(attached) == 1
        assert "1 KB document" in attached[0]
        assert "small.md" in attached[0] and "big.md" not in attached[0]


# ───────────────── 5. the agent loop keeps its promises ─────────────────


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


class TestAgentTurnKeepsThePersona_sSampling:
    @pytest.mark.asyncio
    async def test_every_agent_turn_sends_the_persona_temperature(self, monkeypatch):
        """Fast path sent ctx.temperature; the agent path sent none, so the
        same character sampled differently depending on whether the question
        tripped the agent trigger."""
        seen: list[dict] = []

        async def fake_create(client, effort, **kwargs):
            seen.append(dict(effort=effort, **kwargs))
            return _resp("A" * 80)

        monkeypatch.setattr(ac, "_create_with_reasoning_fallback", fake_create)
        text, meta = await ac._run_agent_turn(_ctx(temperature=0.95), "test trigger")
        assert text.startswith("A" * 80)
        assert seen, "the agent adapter never reached the backend"
        assert all(c["temperature"] == 0.95 for c in seen)
        assert all(c["timeout"] == 120.0 for c in seen)
        assert seen[0]["effort"] == "off"  # decision turns run with reasoning off


class TestAgentLoopDoesNotReaskAFailedFallback:
    @pytest.mark.asyncio
    async def test_a_failed_fallback_is_not_asked_twice(self):
        """Pre-P4: decision turn raises → fallback runs → fallback raises →
        the last-resort net ran the SAME fallback completion a third time,
        spending another full backend round trip on a backend that just
        refused us."""
        calls: list[bool] = []

        async def complete(messages, model, *, thinking):
            calls.append(True)
            raise RuntimeError("backend down")

        answer, meta = await run_agent_loop(
            complete=complete, model="m", user_message="what is a gobelin?",
        )
        assert len(calls) == 2  # one decision turn + ONE fallback
        assert meta.fallback is True
        assert "unexpected error" in answer

    @pytest.mark.asyncio
    async def test_a_failed_decision_turn_still_degrades_to_the_fallback(self):
        """The degradation path itself must survive the guard."""
        calls = 0

        async def complete(messages, model, *, thinking):
            nonlocal calls
            calls += 1
            if not thinking:
                raise RuntimeError("backend down")
            return "the answer from the transcript"

        answer, meta = await run_agent_loop(
            complete=complete, model="m", user_message="q",
        )
        assert answer == "the answer from the transcript"
        assert meta.fallback is True
        assert calls == 2


# ───────────── 6. complete_text has a total wall-clock ceiling ─────────────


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


class TestRateLimitKnobZeroMeansWhatItDoes:
    """What the two rate-limit knobs actually do at 0 (pinned alongside the
    startup warning added in tests/test_config_settings.py)."""

    def test_zero_max_refuses_every_request_instead_of_crashing(self):
        """``len(timestamps) >= 0`` is always true, so the limiter ran its
        refusal branch on an EMPTY window and died in ``min()`` —
        ``ValueError: min() iterable argument is empty`` on the first request
        of every user. A knob set to 0 was a crash, not a limit."""
        limiter = ac._SlidingWindowRateLimiter(0, 60)
        with pytest.raises(errors.RateLimitError) as ei:
            limiter.check("user-1")
        assert ei.value.retry_after == 60

    def test_zero_window_lets_every_request_through(self):
        """No hit survives a zero window, so the limiter never trips."""
        limiter = ac._SlidingWindowRateLimiter(2, 0)
        for _ in range(5):
            limiter.check("user-1")  # no RateLimitError

    def test_a_normal_pair_still_limits(self):
        limiter = ac._SlidingWindowRateLimiter(2, 60)
        limiter.check("user-1")
        limiter.check("user-1")
        with pytest.raises(errors.RateLimitError) as ei:
            limiter.check("user-1")
        assert 1 <= ei.value.retry_after <= 60

    def test_another_user_is_not_punished_for_the_first(self):
        limiter = ac._SlidingWindowRateLimiter(1, 60)
        limiter.check("user-1")
        with pytest.raises(errors.RateLimitError):
            limiter.check("user-1")
        limiter.check("user-2")  # independent key


class TestCompleteTextTotalDeadline:
    @pytest.mark.asyncio
    async def test_a_stream_that_keeps_producing_is_stopped(self, monkeypatch):
        """The SESSION_12 shape: a live stream, no silence, 15+ minutes."""
        stream = _SlowStream(n=60, delay=0.03)  # ~1.8 s of continuous output
        client, stream = _client_with_stream(monkeypatch, stream)
        started = time.monotonic()
        with pytest.raises(ValueError) as ei:
            await ac.complete_text(
                client, model="m", messages=[{"role": "user", "content": "q"}],
                temperature=0.3, deadline_s=0.2,
            )
        elapsed = time.monotonic() - started
        assert "ran past its 0.2-second limit" in str(ei.value)
        assert elapsed < 1.0, f"the ceiling did not cut the call ({elapsed:.1f}s)"
        assert stream.closed is True  # the connection is released on the way out

    @pytest.mark.asyncio
    async def test_the_settings_default_applies_when_the_caller_is_silent(
        self, monkeypatch,
    ):
        monkeypatch.setattr(ac, "AI_CALL_DEADLINE_S", 0.2)
        client, stream = _client_with_stream(monkeypatch, _SlowStream(60, 0.03))
        with pytest.raises(ValueError):
            await ac.complete_text(
                client, model="m", messages=[{"role": "user", "content": "q"}],
                temperature=0.3,
            )

    @pytest.mark.asyncio
    async def test_zero_means_no_ceiling(self, monkeypatch):
        """0 = the pre-P4 behaviour, kept as the documented opt-out."""
        monkeypatch.setattr(ac, "AI_CALL_DEADLINE_S", 1200.0)
        client, stream = _client_with_stream(monkeypatch, _SlowStream(20, 0.02))
        text = await ac.complete_text(
            client, model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.3, deadline_s=0,
        )
        assert text.split() and len(text.split()) == 20

    @pytest.mark.asyncio
    async def test_a_normal_call_under_the_ceiling_is_untouched(self, monkeypatch):
        client, stream = _client_with_stream(
            monkeypatch, FakeStream([chunk("the ", None), chunk("summary", "stop")]))
        text = await ac.complete_text(
            client, model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.3, deadline_s=30,
        )
        assert text == "the summary"
        assert stream.closed is True

    def test_the_ceiling_is_a_documented_knob(self):
        import config.settings as settings
        assert settings.AI_CALL_DEADLINE_S == 1200.0
        # It is NOT derived from the idle knob: two clocks (AGENTS.md).
        assert settings.AI_CALL_DEADLINE_S != settings.AI_TIMEOUT_S

    def test_the_ceiling_error_becomes_a_friendly_valueerror(self):
        """Callers already fall back on a failed summary; they catch that."""
        exc = errors.DeadlineExceededError(1200, model="m", elapsed_s=1201)
        assert exc.category == "deadline"
        with pytest.raises(ValueError) as ei:
            ac._friendly_ai_error(exc, model="m", backend_url="http://x")
        assert "1200-second limit" in str(ei.value)

class TestRunRegistryStaysHonest:
    """bot_core/ai_runs.py is the whole implementation behind ``/ai stop``.
    Its register/get path was exercised through test_ai_command.py; the CANCEL
    path — the one /ai stop actually calls — and the stale-clear guard were the
    two uncovered blocks (lines 41-46 and 60)."""

    @pytest.fixture(autouse=True)
    def _clean_registry(self):
        """The registry is process-global; tests must not read each other's runs."""
        from bot_core.ai_runs import _reset
        _reset()
        yield
        _reset()
    @pytest.mark.asyncio
    async def test_cancel_run_cancels_the_registered_child_and_says_so(self):
        from bot_core.ai_runs import cancel_run, get_run, register_run
        cancelled = False

        async def child() -> None:
            nonlocal cancelled
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled = True
                raise

        task = asyncio.create_task(child())
        await asyncio.sleep(0)                      # let it start
        register_run(101, task)
        assert cancel_run(101) is True
        await asyncio.gather(task, return_exceptions=True)   # let the cancel land
        assert cancelled is True
        assert get_run(101) is None                 # forgotten, not just cancelled

    @pytest.mark.asyncio
    async def test_cancel_run_reports_nothing_to_cancel_when_nothing_runs(self):
        """``/ai stop`` answers differently when the channel is idle — that
        answer comes from this return value."""
        from bot_core.ai_runs import cancel_run
        assert cancel_run(202) is False

    @pytest.mark.asyncio
    async def test_a_finished_run_is_not_reported_as_cancellable(self):
        from bot_core.ai_runs import cancel_run, register_run
        task = asyncio.create_task(asyncio.sleep(0))
        await task
        register_run(203, task)
        assert cancel_run(203) is False

    @pytest.mark.asyncio
    async def test_cancelling_one_channel_does_not_touch_another(self):
        from bot_core.ai_runs import cancel_run, get_run, register_run
        cancelled: dict[str, bool] = {}

        async def child(name: str) -> None:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled[name] = True
                raise

        a = asyncio.create_task(child("a"))
        b = asyncio.create_task(child("b"))
        await asyncio.sleep(0)
        register_run(301, a)
        register_run(302, b)
        assert cancel_run(301) is True
        await asyncio.gather(a, return_exceptions=True)
        assert cancelled == {"a": True}          # b was never touched
        assert get_run(302) is b
        b.cancel()
        await asyncio.gather(b, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_a_stale_clear_does_not_evict_a_newer_run(self):
        """The rapid stop→restart case: the old turn's ``finally`` runs after
        the new turn already registered, and must not unregister it — otherwise
        the next /ai stop finds nothing to cancel."""
        from bot_core.ai_runs import clear_run, get_run, register_run
        old = asyncio.create_task(asyncio.sleep(0))
        new = asyncio.create_task(asyncio.sleep(30))
        await asyncio.sleep(0)
        register_run(401, old)
        register_run(401, new)          # stop → restart
        clear_run(401, old)             # the old turn's finally, running late
        assert get_run(401) is new
        new.cancel()
        await asyncio.gather(old, new, return_exceptions=True)

    def test_clear_run_cannot_be_called_without_the_task_it_means(self):
        """The no-task overload popped whatever was registered — the exact
        accident the guard above exists to prevent, and no production call
        site ever used it (ai_command, main, and the tests all pass a task)."""
        import inspect
        from bot_core.ai_runs import clear_run
        sig = inspect.signature(clear_run)
        assert sig.parameters["task"].default is inspect.Parameter.empty, \
            "clear_run(key) with no task is the footgun; it must be required"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
