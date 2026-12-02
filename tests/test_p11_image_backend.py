"""P11 — the 4070 plumbing (bot_core/image_backend.py).

Every test drives the REAL functions against a fake Studio + fake gpu-switch
helper: no GPU, no Studio, no network, no Docker. The prompt pipeline is not
tested here (tests/test_images.py owns it), and nothing in this file touches a
prompt shape, a budget, a finding code or a switch window.

The fake client models the one httpx behaviour the module has to live with:
a closed AsyncClient REFUSES every request (RuntimeError: "Cannot send a
request, as the client has been closed.") — verified against httpx 0.28.1.
"""
from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

import bot_core.image_backend as B
import kb.retrievers as R

_PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"
_REQ = httpx.Request("POST", "http://studio.test/v1/images/generations")


class Resp:
    def __init__(self, status: int, payload: Any, text: str | None = None):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload) if text is None else text

    def json(self) -> Any:
        return json.loads(self.text)


class FakeServer:
    """Studio's management API + the gpu-switch helper, behind one fake client."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.open_clients = 0
        # scenario knobs
        self.loaded = False
        self.load_status = 409
        self.load_error = "A diffusion load is already in progress"
        self.mode = "image"
        self.mode_reply: dict[str, Any] = {"ok": True, "mode": "image",
                                           "detail": "ok"}
        self.mode_status = 200
        self.raw_body: str | None = None      # set => every reply is this non-JSON body
        self.helper_down = False

    def paths(self, needle: str) -> list[str]:
        return [p for m, p in self.requests if needle in p]

    def count(self, needle: str) -> int:
        return len(self.paths(needle))

    # ── the httpx contract ─────────────────────────────────────────────
    def reply(self, method: str, url: str) -> Resp:
        path = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
        self.requests.append((method, path))
        if self.raw_body is not None:
            return Resp(200, None, self.raw_body)
        if self.helper_down:
            raise httpx.ConnectError("connection refused")
        if path == "status":
            return Resp(200, {"loaded": self.loaded, "resident_mib": 12456})
        if path == "load":
            if self.load_status >= 400:
                return Resp(self.load_status, {"error": self.load_error}, self.load_error)
            return Resp(200, {"ok": True})
        if path == "unload":
            return Resp(200, {"ok": True})
        if path == "mode" and method == "GET":
            return Resp(200, {"mode": self.mode, "docker_ok": True})
        if path == "mode":
            return Resp(self.mode_status, self.mode_reply)
        return Resp(404, {"error": f"unknown path {path}"})


class FakeClient:
    def __init__(self, server: FakeServer, **kw: Any) -> None:
        self.server = server

    async def __aenter__(self) -> "FakeClient":
        self.server.open_clients += 1
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        self.server.open_clients -= 1
        return False

    async def request(self, method: str, url: str, **kw: Any) -> Resp:
        if self.server.open_clients <= 0:
            # httpx 0.28.1, verified live in this sandbox.
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        return self.server.reply(method, url)


class FakeTime:
    def __init__(self, clock: list[float]) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock[0]


@pytest.fixture()
def card(monkeypatch) -> dict[str, Any]:
    """The real plumbing functions against a fake card."""
    server = FakeServer()
    clock = [1000.0]
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(n: float = 0) -> None:
        sleeps.append(n)
        clock[0] += n
        await real_sleep(0)

    monkeypatch.setattr(B.httpx, "AsyncClient", lambda **kw: FakeClient(server, **kw))
    monkeypatch.setattr(B.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(B, "time", FakeTime(clock))
    monkeypatch.setattr(B, "IMAGE_LOAD_TIMEOUT_S", 30.0)
    monkeypatch.setattr(B, "GPU_SWITCH_URL", "http://gpu-switch:8080")
    monkeypatch.setattr(B, "IMAGE_MODEL", "unsloth/Qwen-Image-2.1-Turbo-GGUF")
    # module state is card-global: every test starts from a clean window
    B._gen_lock = type(B._gen_lock)()
    B._bot_switched = False
    B._mode_switched_at = 0.0
    B._last_bot_switch_at = 0.0
    B._hold_started_at = 0.0
    B._background_tasks.clear()
    yield {"server": server, "sleeps": sleeps}
    B._background_tasks.clear()


@pytest.fixture()
def logs():
    """Records straight off the module logger — main.py turns 'bot' propagation
    off, so caplog is not dependable for a bot.* logger in a full run."""
    recs: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            recs.append(record)

    handler = _Capture()
    previous = B.log.level
    B.log.addHandler(handler)
    B.log.setLevel(logging.DEBUG)
    yield recs
    B.log.removeHandler(handler)
    B.log.setLevel(previous)


@pytest.fixture()
def modes(monkeypatch) -> list[str]:
    """What kb.retrievers is told about the card after each switch."""
    seen: list[str] = []
    monkeypatch.setattr(R, "set_gpu_mode", lambda mode: seen.append(mode))
    return seen


# ── §A the stuck-state clear never reaches Studio ────────────────────────
# _ensure_image_loaded documents its own recovery: "stalled attempt → unload to
# clear the stuck state and retry once". The unload was issued on the client the
# `async with` had just closed, so it raised before touching the network.
class TestStuckStateClear:
    async def test_a_stalled_load_actually_unloads_on_the_backend(self, card, logs):
        card["server"].loaded = False          # never becomes ready
        card["server"].load_status = 409       # a load is already in progress
        with pytest.raises(B.ImageGenError):
            await B._ensure_image_loaded()
        assert card["server"].count("unload") == 2, (
            "both attempts must clear the stuck state on the backend; the unload "
            f"requests seen: {card['server'].requests}")
        assert not [r for r in logs if "stuck-state unload failed" in r.getMessage()], \
            [r.getMessage() for r in logs]

    async def test_the_clear_is_a_real_request_not_a_swallowed_error(self, card, logs):
        """Pre-fix this logged 'stuck-state unload failed (retrying anyway)' every
        time — the documented recovery existed only in the log line."""
        card["server"].loaded = False
        with pytest.raises(B.ImageGenError):
            await B._ensure_image_loaded()
        assert card["server"].paths("unload"), "no unload ever reached the backend"


# ── §B the retry sleep is paid after the LAST attempt too ────────────────
class TestLoadRetryTiming:
    async def test_the_gap_between_attempts_is_paid(self, card):
        card["server"].loaded = False
        with pytest.raises(B.ImageGenError):
            await B._ensure_image_loaded()
        pauses = [s for s in card["sleeps"] if s == 15.0]
        assert len(pauses) == 1, "one wait between attempt 1 and attempt 2"

    async def test_nothing_is_sleeped_after_the_final_failure(self, card):
        """The window is held for the whole failed load: the last 15 s buys
        nothing (the poll already ran twice) and delays the rag restore."""
        card["server"].loaded = False
        with pytest.raises(B.ImageGenError):
            await B._ensure_image_loaded()
        assert card["sleeps"][-1] != 15.0, (
            f"the failure path ends in a 15 s sleep: {card['sleeps'][-3:]}")


# ── §C the helper's verdict is read as a substring of its prose ──────────
class TestSwitchVerdictContract:
    async def test_a_detail_that_only_mentions_a_refusal_is_not_a_refusal(
            self, card, modes):
        card["server"].mode_reply = {
            "ok": True, "mode": "rag",
            "detail": "rag mode restored (the earlier image switch was refused; "
                      "reranker+embedder healthy on GPU 0)"}
        await B._switch_gpu_mode("rag")           # must NOT raise
        assert modes == ["rag"], "retrieval must be told the card is back in rag mode"

    async def test_the_documented_refusal_shape_is_still_a_refusal(self, card, modes):
        card["server"].mode_reply = {
            "ok": True, "mode": "rag",
            "detail": "refused: image backend unreachable — staying in rag mode"}
        with pytest.raises(B.ImageGenError, match="refused the switch to image"):
            await B._switch_gpu_mode("image")
        assert modes == [], "a refused switch must not change what retrieval believes"

    async def test_a_restore_whose_health_check_failed_is_a_warning(self, card, logs):
        """The helper says the sidecars did not come back. 'gpu mode -> rag' at
        INFO is the same line a healthy restore writes — the degradation is the
        point of the message."""
        card["server"].mode_reply = {
            "ok": True, "mode": "rag",
            "detail": "rag mode restored BUT health check failed (check docker logs)"}
        await B._switch_gpu_mode("rag")
        rec = [r for r in logs if "gpu mode -> rag" in r.getMessage()]
        assert rec, [r.getMessage() for r in logs]
        assert rec[0].levelno >= logging.WARNING, (
            f"an unhealthy rag restore was logged at {rec[0].levelname}")

    async def test_a_healthy_restore_stays_an_info_line(self, card, logs):
        card["server"].mode_reply = {"ok": True, "mode": "rag",
                                     "detail": "reranker+embedder healthy on GPU 0"}
        await B._switch_gpu_mode("rag")
        rec = [r for r in logs if "gpu mode -> rag" in r.getMessage()]
        assert rec and rec[0].levelname == "INFO", [r.getMessage() for r in logs]


# ── §D a proxy answering 200 with HTML escapes as a raw JSON error ───────
class TestNonJsonResponses:
    async def test_studio_behind_a_proxy_is_the_user_safe_error(self, card):
        card["server"].raw_body = "<html><body>502 Bad Gateway</body></html>"
        async with httpx.AsyncClient(timeout=5.0) as client:
            with pytest.raises(B.ImageGenError) as got:
                await B._image_status(client)
        msg = str(got.value)
        assert "status" in msg and "502 Bad Gateway" in msg, msg

    async def test_the_load_poll_survives_it_as_an_image_error(self, card):
        card["server"].raw_body = "<html><body>502 Bad Gateway</body></html>"
        with pytest.raises(B.ImageGenError):
            await B._ensure_image_loaded()

    async def test_the_gpu_switch_helper_answering_html_is_the_same(self, card, modes):
        card["server"].raw_body = "<html><body>502 Bad Gateway</body></html>"
        with pytest.raises(B.ImageGenError) as got:
            await B._switch_gpu_mode("rag")
        assert "gpu-switch" in str(got.value)
        assert modes == []


# ── §E one bad moment must not abort the batch (the documented promise) ──
class TestTransportFailureIsPerImage:
    class Client:
        """An image client whose generate() fails in a chosen way, per call."""

        def __init__(self, errors: list[Exception | None]) -> None:
            self.errors = errors
            self.calls = 0
            outer = self

            class _Images:
                async def generate(self, **kw: Any):
                    err = (outer.errors[outer.calls]
                           if outer.calls < len(outer.errors) else None)
                    outer.calls += 1
                    if err is not None:
                        raise err
                    return SimpleNamespace(
                        data=[SimpleNamespace(b64_json="Zm9v")])  # "foo"

            self.images = _Images()

    async def test_a_connection_failure_kills_one_image_not_the_batch(self, card,
                                                                       monkeypatch):
        card["server"].loaded = True   # model already resident: no load to pay
        monkeypatch.setattr(B, "_image_client", lambda: self.Client(
            [openai.APIConnectionError(request=_REQ), None]))
        results = await B.generate_images(["first moment", "second moment"])
        assert len(results) == 2, (
            f"the batch aborted after one transport failure: {[type(r).__name__ for r in results]}")
        assert isinstance(results[0], Exception) and results[1] == b"foo"

    async def test_a_hung_generation_is_reported_as_an_image_error(self, card,
                                                                    monkeypatch):
        async def hang(**kw: Any):
            # never returns — wait_for must be the thing that ends it (the card
            # fixture patches asyncio.sleep, so a sleep here would not hang)
            await asyncio.Event().wait()

        monkeypatch.setattr(B, "IMAGE_GEN_TIMEOUT_S", 0.05)
        client = self.Client([])
        client.images.generate = hang                      # type: ignore[method-assign]
        with pytest.raises(B.ImageGenError) as got:
            await B._generate_one(client, "p", 1024)
        assert "timed out" in str(got.value), str(got.value)

    async def test_the_sdk_timeout_reaches_the_batch_as_a_failure_line(self, card,
                                                                       monkeypatch):
        card["server"].loaded = True
        err = openai.APITimeoutError(request=_REQ)
        monkeypatch.setattr(B, "_image_client", lambda: self.Client([err, None]))
        results = await B.generate_images(["moment one", "moment two"])
        assert len(results) == 2
        assert isinstance(results[0], B.ImageGenError), type(results[0]).__name__

    def test_the_batch_promises_one_entry_per_prompt(self):
        """The documented contract, in the annotation too: a per-image failure is
        reported per image, and it is not always an ImageGenError."""
        import typing
        hints = typing.get_type_hints(B.generate_images)
        returned = hints["return"]
        assert getattr(returned, "__args__", ()) == (bytes | Exception,), (
            f"generate_images is annotated {returned} but returns whatever the "
            "backend raised")


class TestNoSilentHalfSwitch:
    async def test_a_helper_that_cannot_be_reached_is_an_image_error(self, card):
        card["server"].helper_down = True
        with pytest.raises(B.ImageGenError, match="gpu-switch helper unreachable"):
            await B._switch_gpu_mode("rag")

    async def test_heal_on_start_survives_an_unreachable_helper(self, card, logs):
        card["server"].helper_down = True
        await B.heal_gpu_mode_on_start()       # must not raise out of startup
        assert any("startup GPU heal failed" in r.getMessage() for r in logs), \
            [r.getMessage() for r in logs]


