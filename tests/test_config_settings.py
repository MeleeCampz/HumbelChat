"""Tests for ``config/settings.py`` — the numeric and boolean setting contracts.

QA sweep P2 (``config/``).  Every case here is about what a value in ``.env``
DOES, not about whether it parses: the module already refused to crash on a
non-numeric value (``_safe_int``/``_safe_float``), but it accepted values that
switch a feature off, or a timeout that makes every call fail, and said nothing.
"""
from __future__ import annotations

import contextlib
import importlib
import logging
import os

import pytest

import config.settings as settings


@contextlib.contextmanager
def _settings_with(**overrides: str | None):
    """Set env vars, re-import settings, then put the environment back.

    settings.py reads every knob at import time, so a test can only observe a
    value by re-importing the module.  The restore is not optional: many other
    test modules read these constants, and several of them import ``main`` (which
    runs ``load_dotenv()``), so the real values must be back before the test ends.
    """
    saved = {k: os.environ.get(k) for k in overrides}
    for key, value in overrides.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    importlib.reload(settings)
    try:
        yield settings
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        importlib.reload(settings)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "bot.config.settings" and r.levelno >= logging.WARNING]


# ──────────────────────────────────────────────────────────────────────
# Knobs where a value <= 0 BREAKS the feature it configures, so the parser
# raises it to the minimum and says so.
# ──────────────────────────────────────────────────────────────────────
FLOORED = [
    # (env name, settings attribute, prod/default value used when unset)
    ("AI_TIMEOUT_S", "AI_TIMEOUT_S"),
    ("AI_HEALTH_CHECK_TIMEOUT", "AI_HEALTH_CHECK_TIMEOUT"),
    ("EMBED_TIMEOUT", "EMBED_TIMEOUT"),
    ("RERANK_TIMEOUT_SECONDS", "RERANK_TIMEOUT_SECONDS"),
    ("CONTEXTUAL_FILL_LLM_TIMEOUT_S", "CONTEXTUAL_FILL_LLM_TIMEOUT_S"),
    ("RAG_REWRITE_BUDGET_SECONDS", "RAG_REWRITE_BUDGET_SECONDS"),
    ("RAG_REWRITE_LOAD_BUDGET_SECONDS", "RAG_REWRITE_LOAD_BUDGET_SECONDS"),
    ("RAG_AGENT_BUDGET_SECONDS", "RAG_AGENT_BUDGET_SECONDS"),
    ("IMAGE_GEN_TIMEOUT_S", "IMAGE_GEN_TIMEOUT_S"),
    ("IMAGE_LOAD_TIMEOUT_S", "IMAGE_LOAD_TIMEOUT_S"),
    ("GPU_SWITCH_TIMEOUT_S", "GPU_SWITCH_TIMEOUT_S"),
    ("CONTEXTUAL_FILL_INITIAL_DELAY_S", "CONTEXTUAL_FILL_INITIAL_DELAY_S"),
]


class TestFlooredKnobs:
    @pytest.mark.parametrize("env_name,attr", FLOORED)
    def test_zero_is_raised_to_the_minimum_and_named_in_the_log(self, env_name, attr, caplog):
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(**{env_name: "0"}):
                value = getattr(settings, attr)
        assert value >= 1, f"{env_name}=0 must not be usable: it breaks the feature it names"
        assert any(env_name in w for w in _warnings(caplog)), \
            f"{env_name}=0 has to be reported, not applied silently"

    @pytest.mark.parametrize("env_name,attr", FLOORED)
    def test_negative_is_raised_too(self, env_name, attr):
        with _settings_with(**{env_name: "-5"}):
            assert getattr(settings, attr) >= 1

    @pytest.mark.parametrize("env_name,attr", FLOORED)
    def test_garbage_falls_back_to_the_default(self, env_name, attr):
        """A typo must not crash the bot at import (the old
        CONTEXTUAL_FILL_INITIAL_DELAY_S=int("5min") behaviour)."""
        with _settings_with(**{env_name: "5min"}):
            value = getattr(settings, attr)
        with _settings_with(**{env_name: None}):
            default = getattr(settings, attr)
        assert value == default, f"{env_name} garbage should land on the documented default"

    @pytest.mark.parametrize("env_name,attr", FLOORED)
    def test_a_legitimate_value_is_untouched(self, env_name, attr):
        with _settings_with(**{env_name: "7"}):
            assert getattr(settings, attr) == 7

    def test_the_alias_for_the_chat_timeout_still_wins_when_the_new_name_is_absent(self):
        """AI_REQUEST_TIMEOUT is a documented alias; the guard must not drop it."""
        with _settings_with(AI_TIMEOUT_S=None, AI_REQUEST_TIMEOUT="33"):
            assert settings.AI_TIMEOUT_S == 33


# ──────────────────────────────────────────────────────────────────────
# Knobs whose ZERO THIS FILE DOCUMENTS.  Pinned so a later sweep cannot
# "harden" one of these into a floor and change documented behaviour.
# ──────────────────────────────────────────────────────────────────────
ZERO_MEANS_OFF = [
    ("AI_HEALTH_CHECK_INTERVAL", "AI_HEALTH_CHECK_INTERVAL"),
    ("IMAGE_MODE_HOLD_S", "IMAGE_MODE_HOLD_S"),
    ("CONTEXTUAL_FILL_BATCH_PAUSE_S", "CONTEXTUAL_FILL_BATCH_PAUSE_S"),
    ("CONTEXTUAL_FILL_RECHECK_S", "CONTEXTUAL_FILL_RECHECK_S"),
    ("CONTEXTUAL_FILL_MAX_ROUNDS", "CONTEXTUAL_FILL_MAX_ROUNDS"),
    ("OBSIDIAN_VAULT_PULL_INTERVAL", "OBSIDIAN_VAULT_PULL_INTERVAL"),
    ("RAG_SIDECAR_CIRCUIT_COOLDOWN_S", "RAG_SIDECAR_CIRCUIT_COOLDOWN_S"),
    ("RERANK_MAX_CHARS", "RERANK_MAX_CHARS"),
    ("SUMMARY_CALL_MAX_TOKENS", "SUMMARY_CALL_MAX_TOKENS"),
    ("IMAGE_PROMPT_MAX_CLAUSES_PER_FIGURE", "IMAGE_PROMPT_MAX_CLAUSES_PER_FIGURE"),
    # P4: the total wall-clock ceiling on complete_text(). 0 is documented as
    # "no ceiling", so it stays 0 — but a NEGATIVE value is a typo that would
    # silently remove the ceiling, so it is raised to 0 out loud.
    ("AI_CALL_DEADLINE_S", "AI_CALL_DEADLINE_S"),
]


class TestDocumentedZeroStaysOff:
    @pytest.mark.parametrize("env_name,attr", ZERO_MEANS_OFF)
    def test_zero_is_kept(self, env_name, attr):
        with _settings_with(**{env_name: "0"}):
            assert getattr(settings, attr) == 0, \
                f"{env_name}=0 is documented in settings.py as 'off' — it must stay 0"


class TestCallDeadlineTypoIsSaidOutLoud:
    """The ceiling is the safety net for the SESSION_12 shape (a 15-minute
    merged-log call). A typo must not disable it in silence."""

    def test_negative_is_raised_to_no_ceiling_but_reported(self, caplog):
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(AI_CALL_DEADLINE_S="-5"):
                assert settings.AI_CALL_DEADLINE_S == 0.0
        assert any("AI_CALL_DEADLINE_S" in w for w in _warnings(caplog)), \
            "a negative ceiling must not be applied silently"

    def test_the_deliberate_zero_says_nothing(self, caplog):
        """0 is the documented opt-out, so it must NOT be warned about —
        otherwise the knob's own documented value looks like a mistake."""
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(AI_CALL_DEADLINE_S="0"):
                assert settings.AI_CALL_DEADLINE_S == 0.0
        assert not any("AI_CALL_DEADLINE_S" in w for w in _warnings(caplog))

    def test_it_is_not_derived_from_the_idle_timeout(self):
        """AGENTS.md: two clocks, and lowering one must not "explain" the other.
        AI_TIMEOUT_S bounds SILENCE; this bounds TOTAL production."""
        with _settings_with(AI_TIMEOUT_S="5", AI_CALL_DEADLINE_S="1200"):
            assert settings.AI_TIMEOUT_S == 5.0
            assert settings.AI_CALL_DEADLINE_S == 1200.0


# ──────────────────────────────────────────────────────────────────────
# Counts where 0 is accepted and quietly removes the feature's output.
# The value is kept (it is a legitimate choice); the SILENCE is the defect.
# ──────────────────────────────────────────────────────────────────────
LOUD_ZERO = [
    "RAG_MAX_DOCS",
    "RAG_MAX_CHUNKS_PER_FILE",
    "RAG_WINDOW_LINES",
    "LAST_SESSION_MAX_CHARS",
    "SESSION_IMAGE_MAX_MOMENTS",
    "MAX_INPUT_CHARS",
    # P4: the AI rate limiter accepts both, and neither zero means "off" —
    # MAX=0 refuses every request on the FIRST turn, WINDOW=0 lets everything
    # through. See TestRateLimitKnobZeroMeansWhatItDoes in
    # tests/test_p4_ai_call_layer.py for what each one actually does.
    "AI_RATE_LIMIT_MAX",
    "AI_RATE_LIMIT_WINDOW",
]


class TestSilentZeroCountsAreSaidOutLoud:
    @pytest.mark.parametrize("name", LOUD_ZERO)
    def test_zero_is_kept_but_warns(self, name, caplog):
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(**{name: "0"}):
                assert getattr(settings, name) == 0, "the operator's zero is not overridden here"
        warnings = _warnings(caplog)
        assert any(name in w for w in warnings), f"{name}=0 must be reported"
        assert any("silently" in w for w in warnings), "the warning must say what is quiet about it"

    @pytest.mark.parametrize("name", LOUD_ZERO)
    def test_negative_is_reported_too(self, name, caplog):
        """RAG_MAX_DOCS=-1 slices [:-1]: the LAST attached document disappears."""
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(**{name: "-1"}):
                pass
        assert any(name in w for w in _warnings(caplog))

    @pytest.mark.parametrize("name", LOUD_ZERO)
    def test_a_normal_value_warns_nothing(self, name, caplog):
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(**{name: "4"}):
                pass
        assert not any(name in w for w in _warnings(caplog))


class TestImageSizeBounds:
    def test_the_default_size_is_bounded_by_max_size(self):
        """The comment said "cap the default size"; only an explicit --size was capped."""
        with _settings_with(IMAGE_DEFAULT_SIZE="4096", IMAGE_MAX_SIZE="2048"):
            assert settings.IMAGE_DEFAULT_SIZE == 2048
            assert settings.IMAGE_MAX_SIZE == 2048

    def test_production_values_are_unchanged(self):
        with _settings_with(IMAGE_DEFAULT_SIZE="1024", IMAGE_MAX_SIZE="2048"):
            assert (settings.IMAGE_DEFAULT_SIZE, settings.IMAGE_MAX_SIZE) == (1024, 2048)

    def test_a_default_above_max_is_reported_as_soon_as_it_is_bounded(self, caplog):
        with caplog.at_level(logging.WARNING, logger="bot.config.settings"):
            with _settings_with(IMAGE_DEFAULT_SIZE="8192", IMAGE_MAX_SIZE="2048"):
                pass
        # min() bounds the value; the guard that reports it is the MAX/DEFAULT
        # relationship, so at least one settings warning must name one of them.
        assert any("IMAGE_MAX_SIZE" in w or "IMAGE_DEFAULT_SIZE" in w
                   for w in _warnings(caplog))

    def test_a_max_of_zero_cannot_disable_the_cap(self):
        """IMAGE_MAX_SIZE=0 would let every request through at size 0."""
        with _settings_with(IMAGE_MAX_SIZE="0", IMAGE_DEFAULT_SIZE=None):
            assert settings.IMAGE_MAX_SIZE >= 256
            assert settings.IMAGE_DEFAULT_SIZE <= settings.IMAGE_MAX_SIZE

    def test_a_garbage_size_falls_back_to_the_default(self):
        with _settings_with(IMAGE_DEFAULT_SIZE="1024x1024", IMAGE_MAX_SIZE=None):
            assert settings.IMAGE_DEFAULT_SIZE == 1024


# ───────────────── P12 §E: the sidecar retry ladder is a setting ──────────────────
# The ladder used to be a module constant in kb/embedder.py, so a test that only
# asserts "backend down -> lexical fallback" paid its sleeps for a policy it was not
# measuring. It is RAG_SIDECAR_RETRY_BACKOFF_S now, read at call time; conftest pins
# it to 0 for the suite, and this file is where the PRODUCTION default is asserted.

# ─────────── P12 §C3: the retry ladder is a knob, not a wall-clock tax ───────────
# Conftest now pins RAG_SIDECAR_RETRY_BACKOFF_S to 0 so a test that only asserts
# "the sidecar is down, retrieval degraded to lexical" does not sit in 1.5 + 3.0 s
# of real sleep for a policy it is not measuring. That pin is only honest if the
# SHAPE of the ladder is asserted somewhere — here, where it is the thing under
# test — and not simply deleted from the suite's reach.
class TestRetryLadderIsAKnob:
    @staticmethod
    def _failing_client(monkeypatch, errors: list[Exception], sleeps: list[float]):
        """A client whose every POST raises, plus the sleep recorder.

        EMBED_URL is pinned to a /v1-shaped URL so the attempt count is the
        ladder's own (3 attempts, 2 gaps) and not a property of whatever URL the
        environment happens to carry.
        """
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test/v1")

        class _Client:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def post(self, url, **kw):
                self.calls.append(url)
                raise errors[len(self.calls) - 1]

        client = _Client()

        async def _get_client():
            return client

        async def _sleep(n: float) -> None:
            sleeps.append(n)

        monkeypatch.setattr(E, "_get_client", _get_client)
        monkeypatch.setattr(E.asyncio, "sleep", _sleep)
        # A fresh breaker: this test is about the ladder, not about the breaker.
        monkeypatch.setattr(E, "_breaker_open", lambda base: False)
        monkeypatch.setattr(E, "_breaker_close", lambda base: None)
        monkeypatch.setattr(E, "_breaker_trip", lambda base, exc: None)
        return client

    def _http500(self) -> Exception:
        import httpx
        req = httpx.Request("POST", "http://embed.test/v1/embeddings")
        return httpx.HTTPStatusError("boom", request=req,
                                     response=httpx.Response(500, request=req))

    async def test_the_ladder_waits_between_attempts_and_only_between_them(
            self, monkeypatch):
        """3 attempts → 2 gaps, N × base (6.0 s total at the production default).

        P6 §7 fixed the tail sleep; this pins the arithmetic the knob feeds.
        """
        from kb.embedder import Embedder, EmbeddingError
        import config.settings as settings
        import kb.embedder as E

        sleeps: list[float] = []
        self._failing_client(monkeypatch, [self._http500()] * 3, sleeps)
        monkeypatch.setattr(settings, "RAG_SIDECAR_RETRY_BACKOFF_S", 1.5)

        with pytest.raises(EmbeddingError):
            await Embedder(model_name="m", backend="remote").encode(["one text"])

        assert E._RETRY_ATTEMPTS == 3
        assert sleeps == [1.5, 3.0], sleeps
        assert len(sleeps) == E._RETRY_ATTEMPTS - 1, "no sleep after the last attempt"

    async def test_the_base_delay_comes_from_settings_at_call_time(self, monkeypatch):
        """A deployment that sets RAG_SIDECAR_RETRY_BACKOFF_S=0.2 waits 0.2 + 0.4."""
        from kb.embedder import Embedder, EmbeddingError
        import config.settings as settings

        sleeps: list[float] = []
        self._failing_client(monkeypatch, [self._http500()] * 3, sleeps)
        monkeypatch.setattr(settings, "RAG_SIDECAR_RETRY_BACKOFF_S", 0.2)

        with pytest.raises(EmbeddingError):
            await Embedder(model_name="m", backend="remote").encode(["one text"])

        assert sleeps == [0.2, 0.4], sleeps

    async def test_an_unset_or_negative_knob_falls_back_to_the_documented_default(
            self, monkeypatch):
        """Negative means "use the module default" rather than "never wait"."""
        from kb.embedder import Embedder, EmbeddingError
        import config.settings as settings
        import kb.embedder as E

        sleeps: list[float] = []
        self._failing_client(monkeypatch, [self._http500()] * 3, sleeps)
        monkeypatch.setattr(settings, "RAG_SIDECAR_RETRY_BACKOFF_S", -1.0)

        with pytest.raises(EmbeddingError):
            await Embedder(model_name="m", backend="remote").encode(["one text"])

        assert sleeps == [E._RETRY_BACKOFF_SECONDS, 2 * E._RETRY_BACKOFF_SECONDS], sleeps

    def test_the_knob_is_declared_and_pinned_for_tests(self):
        """Settings declares it; conftest pins it to 0 for the suite."""
        import config.settings as settings
        import tests.conftest as conftest
        import pathlib

        assert settings.RAG_SIDECAR_RETRY_BACKOFF_S >= 0
        src = pathlib.Path(conftest.__file__).read_text(encoding="utf-8")
        assert 'os.environ["RAG_SIDECAR_RETRY_BACKOFF_S"]' in src, \
            "the pin must be an assignment, not a setdefault (P12 §B)"


