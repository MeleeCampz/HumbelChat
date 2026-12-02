"""kb/embedder.py::probe_remote — the cheap "is the sidecar up?" the fill loop asks.

Written in the P12 pass because the coverage ratchet named it: the function and its
two documented rules (ANY HTTP answer means up AND clears the breaker; only a
connect/DNS failure opens it) had no visitor in the suite, so P6's floor was recorded
on a file whose cheapest guard was unasserted.
"""
from __future__ import annotations

import time
from typing import Any

import pytest

# ─────────────── P12 coverage: the reachability probe nobody visited ───────────────
# `probe_remote` is what the contextual-fill loop asks every 30 minutes instead of
# costing a real /embeddings call (which would force the diffusion/embed model into
# VRAM). Its two documented rules — ANY HTTP answer means up, and only a
# connect/DNS failure opens the breaker — had no test, so the P6 floor was recorded
# on a file whose cheapest guard was unasserted.
class TestReachabilityProbe:
    @pytest.fixture(autouse=True)
    def _clean_breaker(self):
        from kb import embedder as E
        saved = dict(E._circuit_open_until)
        E._circuit_open_until.clear()
        yield
        E._circuit_open_until.clear()
        E._circuit_open_until.update(saved)

    @staticmethod
    def _client(monkeypatch, replies: list[Any], calls: list[str]):
        from kb import embedder as E

        class _Resp:
            def __init__(self, status: int) -> None:
                self.status_code = status

            def json(self):
                return {"data": []}

        class _Client:
            async def get(self, url, **kw):
                calls.append(url)
                item = replies[len(calls) - 1]
                if isinstance(item, Exception):
                    raise item
                return _Resp(item)

        async def _get_client():
            return _Client()

        monkeypatch.setattr(E, "_get_client", _get_client)
        return _Client

    async def test_any_http_answer_means_up_and_clears_the_breaker(self, monkeypatch):
        """A 404 is a live container that does not implement /models."""
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test/v1")
        monkeypatch.setattr(settings, "RAG_SIDECAR_CIRCUIT_COOLDOWN_S", 60.0)
        calls: list[str] = []
        self._client(monkeypatch, [404], calls)
        E._circuit_open_until["http://embed.test/v1"] = time.monotonic() + 60

        assert await E.probe_remote() is True
        assert calls == ["http://embed.test/v1/models"], calls
        assert E.remote_circuit_open() is False, "an answer of any kind closes it"

    async def test_a_bare_host_is_probed_on_both_conventions(self, monkeypatch):
        """EMBED_URL without /v1: try /v1/models, then /models."""
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test")
        calls: list[str] = []
        self._client(monkeypatch, [404, 200], calls)

        assert await E.probe_remote() is True
        assert calls == ["http://embed.test/v1/models"], "the first answer wins"

    async def test_a_connect_failure_opens_the_breaker(self, monkeypatch):
        """Stopped compose service: DNS/connect refuses on BOTH candidates."""
        import httpx
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test")
        monkeypatch.setattr(settings, "RAG_SIDECAR_CIRCUIT_COOLDOWN_S", 60.0)
        calls: list[str] = []
        boom = httpx.ConnectError("no such host")
        self._client(monkeypatch, [boom, boom], calls)

        assert await E.probe_remote() is False
        assert len(calls) == 2, calls
        assert E.remote_circuit_open() is True

        # …and the encode path then costs nothing at all.
        from kb.embedder import Embedder, EmbeddingError
        posted: list[str] = []

        class _NoPost:
            async def post(self, url, **kw):
                posted.append(url)
                raise AssertionError("must not even try")

        async def _get_client():
            return _NoPost()

        monkeypatch.setattr(E, "_get_client", _get_client)
        with pytest.raises(EmbeddingError, match="circuit-breaker"):
            await Embedder(model_name="m", backend="remote").encode(["one text"])
        assert posted == []

    async def test_a_non_connect_failure_does_not_open_the_breaker(self, monkeypatch):
        """A 500-shaped error means the service is up and wrong, not down."""
        import config.settings as settings
        from kb import embedder as E

        monkeypatch.setattr(settings, "EMBED_URL", "http://embed.test/v1")
        monkeypatch.setattr(settings, "RAG_SIDECAR_CIRCUIT_COOLDOWN_S", 60.0)
        calls: list[str] = []
        self._client(monkeypatch, [RuntimeError("boom")], calls)

        assert await E.probe_remote() is False
        assert E.remote_circuit_open() is False, "wrong is not unreachable"
