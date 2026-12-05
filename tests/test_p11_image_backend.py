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
        self.headers: dict[str, str] = {"content-type": "application/json"}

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
        # scenario knobs added when the coverage ratchet named the guards below
        self.status_calls = 0                 # how many status reads so far
        self.ready_after = 0                  # >0: status turns loaded at this count
        self.unload_fails = False             # the stuck-state unload answers 500
        self.mode_get_fails = False           # the helper does not answer GET /mode
        self.docker_ok = True                 # False: the helper could not read its own docker.sock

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
            self.status_calls += 1
            ready = self.loaded or (self.ready_after > 0
                                    and self.status_calls >= self.ready_after)
            return Resp(200, {"loaded": ready, "resident_mib": 12456})
        if path == "load":
            if self.load_status >= 400:
                return Resp(self.load_status, {"error": self.load_error}, self.load_error)
            return Resp(200, {"ok": True})
        if path == "unload":
            if self.unload_fails:
                return Resp(500, {"error": "unload failed"}, "unload failed")
            return Resp(200, {"ok": True})
        if path == "mode" and method == "GET":
            if self.mode_get_fails:
                raise httpx.ConnectError("gpu-switch helper is not answering")
            return Resp(200, {"mode": self.mode, "docker_ok": self.docker_ok})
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


class FakeImageClient:
    """The openai image client, answering with a chosen error per call.

    `b64` is the payload a successful call returns; set it to "" to model a
    backend that ran the job and produced nothing.
    """

    def __init__(self, errors: list[Exception | None]) -> None:
        self.errors = errors
        self.calls = 0
        self.b64 = "Zm9v"                      # "foo"
        # `data_is_none = True` models the SDK's declared `list[Image] | None` — a 200
        # whose payload is missing entirely (P14 §E).
        self.data_is_none = False
        outer = self

        class _Images:
            async def generate(self, **kw: Any):
                err = (outer.errors[outer.calls]
                       if outer.calls < len(outer.errors) else None)
                outer.calls += 1
                if err is not None:
                    raise err
                if outer.data_is_none:
                    return SimpleNamespace(data=None)
                return SimpleNamespace(data=[SimpleNamespace(b64_json=outer.b64)])

        self.images = _Images()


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
    B.CARD.bot_switched = False
    B.CARD.mode_switched_at = 0.0
    B.CARD.last_bot_switch_at = 0.0
    B.CARD.hold_started_at = 0.0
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
    Client = FakeImageClient  # the module-level double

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




# ─── P12 §I coverage: the guards this package fixed and then never drove ─────
# The coverage ratchet (scripts/coverage_floors.py) named these: every one of them
# is a `except Exception` that logs and continues, or an early return, and a floor
# recorded on a module whose error paths are unvisited is a floor that says nothing
# about them. No new production behaviour here — each test drives a path that was
# already written and already documented in this file's own docstrings.
class TestTheLoggedAndContinuedPaths:
    async def test_a_non_object_json_body_is_still_the_user_safe_error(self, card):
        """`_json_reply`'s second guard: a management endpoint answering 200 with
        valid JSON that is not an object (a bare string, a list)."""
        card["server"].raw_body = '["loaded", "soon"]'
        async with httpx.AsyncClient(timeout=5.0) as client:
            with pytest.raises(B.ImageGenError) as got:
                await B._image_status(client)
        assert "non-object JSON body" in str(got.value), str(got.value)

    async def test_a_load_failure_that_is_not_409_is_not_swallowed(self, card):
        """409 means "already loading, poll for it". A 502 from the load endpoint
        is a different fact, and polling past it burns the whole painting window."""
        card["server"].load_status = 502
        card["server"].load_error = "upstream studio refused"
        with pytest.raises(B.ImageGenError, match="upstream studio refused"):
            await B._ensure_image_loaded()
        assert card["server"].count("load") == 1, (
            "a non-409 load failure must not fall through to the second attempt")

    async def test_a_model_that_becomes_ready_during_the_poll_returns(self, card, logs):
        """The 409 path's promise: the model WILL become ready; the poll is what
        notices, and noticing must end the load rather than fall into the unload."""
        card["server"].ready_after = 2          # first poll says no, second says yes
        await B._ensure_image_loaded()           # must return, not raise
        rec = [r for r in logs if "image model loaded" in r.getMessage()]
        assert rec, [r.getMessage() for r in logs]
        assert "12456" in rec[0].getMessage(), \
            "the resident size is the number the operator reads off this line"
        assert card["server"].count("unload") == 0, \
            "a successful poll must not trigger the stuck-state clear"

    async def test_a_failed_stuck_state_clear_says_so_and_still_retries(self, card, logs):
        """The clear is best-effort BY DESIGN: its failure is a log line, not a
        reason to abandon the retry (and not silence, which is what this reads as
        when nothing is asserted)."""
        card["server"].loaded = False
        card["server"].unload_fails = True
        with pytest.raises(B.ImageGenError):
            await B._ensure_image_loaded()
        rec = [r for r in logs if "stuck-state unload failed" in r.getMessage()]
        assert rec and rec[0].levelno >= logging.WARNING, [r.getMessage() for r in logs]
        assert card["server"].requests.count(("POST", "unload")) == 2, \
            "both attempts tried to clear"
        assert card["server"].requests.count(("POST", "load")) == 2, \
            f"the retry still ran: {card['server'].requests}"

    async def test_a_still_resident_model_needs_no_second_load_before_a_retry(self, card):
        """`_reensure_before_retry` is a status read first: a 500 that came from
        something else must not reload a 12.5 GiB model that is sitting right there."""
        card["server"].loaded = True
        await B._reensure_before_retry()
        assert card["server"].requests.count(("POST", "load")) == 0, \
            f"a resident model was reloaded: {card['server'].requests}"

    async def test_a_re_ensure_that_fails_does_not_replace_the_real_error(self, card, logs):
        """Documented promise: 'Never raises — a failure here must not mask the
        original error'. The original error is raised by _generate_one's retry
        loop, which is where a caller can act on it."""
        card["server"].loaded = False
        card["server"].load_status = 503
        await B._reensure_before_retry()          # must NOT raise
        rec = [r for r in logs if "re-ensure before retry failed" in r.getMessage()]
        assert rec, [r.getMessage() for r in logs]

    async def test_a_backend_that_produced_no_bytes_is_an_error_not_an_empty_image(
            self, card):
        """b64_json is empty: Studio ran the job and returned nothing. Delivering
        b"" would post a corrupt attachment and report success."""
        client = FakeImageClient([])
        client.b64 = ""
        with pytest.raises(B.ImageGenError, match="no image data"):
            await B._generate_one(client, "a moment", 1024)

    async def test_retrieval_is_told_even_when_the_notification_itself_breaks(
            self, card, monkeypatch, logs):
        """`_notify_retrievers_gpu_mode` is best-effort: kb.retrievers failing to
        import, or refusing the mode, must not abort a GPU switch that already
        stopped the sidecars — but it must be visible at debug level."""
        def boom(mode: str) -> None:
            raise RuntimeError("retrievers are mid-import")

        monkeypatch.setattr(R, "set_gpu_mode", boom)
        B._notify_retrievers_gpu_mode("image")    # must not raise
        rec = [r for r in logs if "could not notify retrievers" in r.getMessage()]
        assert rec, [r.getMessage() for r in logs]

    async def test_a_deferred_restore_that_raises_is_logged_as_a_possible_outage(
            self, card, monkeypatch, logs):
        """`_spawn_restore_after_hold` is fire-and-forget, so the only thing that
        can tell an operator the 4070 never came back is this log line."""
        async def broken_restore() -> None:
            raise RuntimeError("gpu-switch helper refused")

        monkeypatch.setattr(B, "ensure_image_still_needed_or_restore", broken_restore)
        monkeypatch.setattr(B, "IMAGE_MODE_HOLD_S", 0.0)
        B._spawn_restore_after_hold()
        tasks = list(B._background_tasks)
        assert tasks, "the deferred restore task is not tracked"
        await asyncio.gather(*tasks)              # must complete, not raise
        rec = [r for r in logs if "deferred rag restore failed" in r.getMessage()]
        assert rec and rec[0].levelno >= logging.ERROR, [r.getMessage() for r in logs]
        assert "gpu_switch.sh rag" in rec[0].getMessage(), \
            "the message must carry the remedy, not just the failure"

    async def test_without_a_switcher_a_rag_restore_is_a_no_op(self, card, monkeypatch):
        """Manual mode (scripts/gpu_switch.sh on the host): the card is not ours to
        switch, so 'restore rag mode' has nothing to do and must not raise. Only
        asking for IMAGE mode is an error in that configuration."""
        monkeypatch.setattr(B, "GPU_SWITCH_URL", "")
        await B._switch_gpu_mode("rag")           # silent
        assert card["server"].requests == [], "nothing should have been asked"
        with pytest.raises(B.ImageGenError, match="scripts/gpu_switch.sh image"):
            await B._switch_gpu_mode("image")


class TestHelperStateUnknown:
    async def test_an_unanswered_mode_query_still_asks_for_the_switch(self, card):
        """`ensure_image_mode`'s comment: 'helper state unknown — ask for the
        switch anyway'. Treating an unreachable GET /mode as 'already in image
        mode' would paint on a card still holding the reranker."""
        card["server"].mode_get_fails = True
        card["server"].loaded = True              # model resident: no load to pay
        await B.ensure_image_mode()
        assert ("POST", "mode") in card["server"].requests, \
            f"no switch was asked for: {card['server'].requests}"


class TestHelperStateHonesty:
    """P13 §B6: `docker_ok` has been in the helper's GET /mode payload since the
    2026-11-05 docker.sock incident and nothing in the bot read it. The helper
    derives its mode from `_docker_running` reads that each swallow their own
    failure as False, so with an unreachable daemon it answers mode="image" with
    both sidecars "stopped" — and `ensure_image_mode` believed it: it skipped its
    own switch and told the retrievers the card was image-side."""

    async def test_a_mode_claim_built_on_failed_reads_is_said_out_loud(self, card, caplog):
        card["server"].mode = "image"
        card["server"].docker_ok = False
        card["server"].loaded = True
        await B.ensure_image_mode()
        assert any("docker_ok=false" in m for m in caplog.messages), caplog.messages
        assert any("not a measurement" in m for m in caplog.messages), caplog.messages

    async def test_reading_it_changes_nothing_about_the_window(self, card):
        """Observability only, deliberately: a manual image window still works with
        a broken mount, and the rag restore at the end of the window is where a
        broken mount has to fail. Refusing the paint here would break a window the
        operator opened by hand."""
        card["server"].mode = "image"
        card["server"].docker_ok = False
        card["server"].loaded = True
        await B.ensure_image_mode()
        assert ("POST", "mode") not in card["server"].requests, \
            "already-image mode must not pay for a switch"

    async def test_a_healthy_helper_is_not_warned_about(self, card, caplog):
        card["server"].mode = "image"
        card["server"].loaded = True
        await B.ensure_image_mode()
        assert not any("docker_ok" in m for m in caplog.messages), caplog.messages

class TestA200WithNoPayload:
    """P14 §E: the SDK types `ChatCompletion.images.generate(...).data` as
    `list[Image] | None`. The code indexed `resp.data[0]` straight away, so a 200 whose
    payload is missing raised `TypeError: 'NoneType' object is not subscriptable` — a type
    that is NOT in this function's except list, so it escaped `_generate_one` as a crash
    instead of the `ImageGenError` every caller catches. A backend that answers
    successfully-but-with-nothing is exactly the case a user sees as "the bot broke", not
    "the paint failed".
    """

    @pytest.mark.asyncio
    async def test_empty_payload_is_an_image_error_not_a_typeerror(self, card):
        client = FakeImageClient([None])
        client.data_is_none = True
        with pytest.raises(B.ImageGenError, match=r"no image data \(empty response\)"):
            await B._generate_one(client, "a lantern on the table", 1024)

    @pytest.mark.asyncio
    async def test_an_empty_list_is_the_same_answer(self, card):
        client = FakeImageClient([None])
        client.b64 = ""                        # data == [Image(b64_json="")]
        with pytest.raises(B.ImageGenError, match="no image data"):
            await B._generate_one(client, "a lantern on the table", 1024)

    @pytest.mark.asyncio
    async def test_a_normal_payload_still_comes_through(self, card):
        client = FakeImageClient([None])
        png = await B._generate_one(client, "a lantern on the table", 1024)
        assert png == b"foo", png


# ─────────────────── the retry rule, said once (2026-12-05) ───────────────────

class TestWhatIsWorthASecondCall:
    """`_generate_one` retried EVERY ImageGenError and refused to retry a timeout or a
    connection failure — the same class, two opposite rules, in one function. On the host that
    meant a 200 that arrived with an EMPTY payload was asked again (the backend had already
    answered "nothing"), while a hung job was not."""

    def test_a_5xx_is_the_one_transient_failure(self):
        err = openai.APIStatusError("boom", response=httpx.Response(500, request=_REQ), body=None)
        assert B._retryable(err) is True

    def test_a_4xx_is_a_rejection_not_a_hiccup(self):
        err = openai.APIStatusError("bad prompt", response=httpx.Response(400, request=_REQ),
                                    body=None)
        assert B._retryable(err) is False

    def test_a_timeout_or_an_empty_payload_is_not_retryable(self):
        assert B._retryable(TimeoutError()) is False
        assert B._retryable(B.ImageGenError("backend returned no image data")) is False
        assert B._retryable(B.ImageGenError("image backend did not answer in time")) is False

    async def test_an_empty_payload_is_asked_exactly_once(self, card):
        """The fake answers a 200 with no data; a retry would call the backend again."""
        client = FakeImageClient([None])
        client.b64 = ""
        calls = 0
        original = client.images.generate

        async def counting(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return await original(*args, **kwargs)

        client.images.generate = counting
        with pytest.raises(B.ImageGenError, match="no image data"):
            await B._generate_one(client, "a lantern", 1024)
        assert calls == 1, "an answer of 'nothing' is not made better by asking twice"


# ─────────────────── the single image is the batch of one ───────────────────

class TestTheSingleImageIsTheBatchOfOne:
    """`generate_image` and `generate_images` held two copies of the lock → switch → paint →
    restore sequence, and only the batch ever learned to keep one bad image from aborting the
    rest. The single path is now the batch of one, and these pin what that must not change."""

    async def test_the_single_path_still_raises_instead_of_returning_a_list(self, monkeypatch):
        async def boom(prompts, size=None, on_phase=None, records=None, seeds=None):
            return [B.ImageGenError("the switch refused") for _ in prompts]
        monkeypatch.setattr(B, "generate_images", boom)
        with pytest.raises(B.ImageGenError, match="the switch refused"):
            await B.generate_image("a bird")

    async def test_the_progress_name_is_still_plain_painting(self, monkeypatch):
        """`commands/generate_image_command.py` answers the phase name "painting" with the
        pixel size; a batch name ("painting 1/1") would silently lose that line."""
        seen: list[str] = []

        async def fake(prompts, size=None, on_phase=None, records=None, seeds=None):
            await B.emit_phase(on_phase, "painting 1/1")
            await B.emit_phase(on_phase, "loading")
            return [_PNG]

        monkeypatch.setattr(B, "generate_images", fake)

        def cb(name: str) -> None:
            seen.append(name)

        assert await B.generate_image("a bird", on_phase=cb) == _PNG
        assert seen == ["painting", "loading"], seen

    async def test_the_batch_phase_names_reach_the_caller_unchanged(self, monkeypatch):
        seen: list[str] = []

        async def fake(prompts, size=None, on_phase=None, records=None, seeds=None):
            await B.emit_phase(on_phase, "painting 2/3")
            return [_PNG for _ in prompts]

        monkeypatch.setattr(B, "generate_images", fake)
        await B.generate_image("a bird", on_phase=seen.append)
        assert seen == ["painting 2/3"]


# ─────────────────── is the thing at IMAGE_INFER_URL Studio? ───────────────────

class _ProbeClient:
    """Minimal httpx.AsyncClient double: answers by URL suffix."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers

    async def __aenter__(self) -> "_ProbeClient":
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def get(self, url: str, headers: Any = None) -> Resp:
        for suffix, answer in self.answers.items():
            if url.endswith(suffix):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(f"unexpected url {url}")


class TestTheStudioProbe:
    """A 2xx on /v1/models is not evidence the bot can paint: on 2026-12-05 a SearXNG container
    published the host port first and answered the bot's image calls with HTML."""

    def _probe(self, monkeypatch, answers: dict[str, Any]) -> Any:
        monkeypatch.setattr(B.httpx, "AsyncClient", lambda **kw: _ProbeClient(answers))
        return B.studio_probe

    async def test_both_studio_surfaces_are_a_pass(self, monkeypatch):
        probe = self._probe(monkeypatch, {
            "/v1/models": Resp(200, {"object": "list", "data": [{"id": "unsloth/x"}]}),
            "/api/inference/images/status": Resp(200, {"loaded": False, "resident_mib": None}),
        })
        ok, detail = await probe()
        assert ok is True and "management API" in detail, detail

    async def test_an_html_200_is_not_a_model_list(self, monkeypatch):
        probe = self._probe(monkeypatch, {
            "/v1/models": Resp(200, None, text="<!DOCTYPE html><html>SearXNG</html>"),
            "/api/inference/images/status": Resp(404, {"detail": "Not Found"}),
        })
        ok, detail = await probe()
        assert ok is False and "another service may own that host port" in detail, detail

    async def test_models_without_the_management_api_is_not_studio(self, monkeypatch):
        probe = self._probe(monkeypatch, {
            "/v1/models": Resp(200, {"object": "list", "data": []}),
            "/api/inference/images/status": Resp(404, {"detail": "Not Found"}),
        })
        ok, detail = await probe()
        assert ok is False and "not Studio" in detail, detail

    async def test_an_unreachable_backend_is_said_without_raising(self, monkeypatch):
        probe = self._probe(monkeypatch, {
            "/v1/models": httpx.ConnectError("connection refused"),
        })
        ok, detail = await probe()
        assert ok is False and "unreachable" in detail, detail

    async def test_a_refused_switch_names_what_the_backend_actually_answered(
            self, monkeypatch, logs):
        """The helper's refusal is about its own probe. The bot's probe runs in ITS container —
        the only address that matters — and its answer goes into the error the user sees."""
        monkeypatch.setattr(B, "_switcher_enabled", lambda: True)

        async def helper(client, method, path, **kwargs):
            return {"mode": "rag", "docker_ok": True}
        monkeypatch.setattr(B, "_helper", helper)

        async def refuse(mode):
            raise B.ImageGenError("gpu-switch refused the switch to image: backend unreachable")
        monkeypatch.setattr(B, "_switch_gpu_mode", refuse)

        async def probe():
            return False, "http://host.docker.internal:8888/v1/models -> HTTP 404 (text/html)"
        monkeypatch.setattr(B, "studio_probe", probe)

        with pytest.raises(B.ImageGenError) as exc:
            await B.ensure_image_mode()
        assert "backend unreachable" in str(exc.value)
        assert "HTTP 404" in str(exc.value), "the refusal alone does not say what answered"
        assert any("image switch refused" in r.getMessage() for r in logs)

    async def test_no_url_to_probe_is_said_plainly(self, monkeypatch):
        monkeypatch.setattr(B, "IMAGE_INFER_URL", "")
        ok, detail = await B.studio_probe()
        assert ok is False and "unset" in detail

    async def test_a_management_body_that_is_not_json_is_not_studio(self, monkeypatch):
        class BadJson(Resp):
            def json(self):
                raise ValueError("not json")
        monkeypatch.setattr(B, "IMAGE_INFER_URL", "http://studio.test:8888/v1")
        monkeypatch.setattr(B.httpx, "AsyncClient", lambda **kw: _ProbeClient({
            "/v1/models": Resp(200, {"object": "list", "data": []}),
            "/api/inference/images/status": BadJson(200, None, text="<html>"),
        }))
        ok, detail = await B.studio_probe()
        assert ok is False and "not Studio" in detail, detail

    async def test_a_refused_switch_with_a_healthy_backend_keeps_the_original_error(
            self, monkeypatch):
        monkeypatch.setattr(B, "_switcher_enabled", lambda: True)

        async def helper(client, method, path, **kwargs):
            return {"mode": "rag", "docker_ok": True}
        monkeypatch.setattr(B, "_helper", helper)

        async def refuse(mode):
            raise B.ImageGenError("gpu-switch refused the switch")
        monkeypatch.setattr(B, "_switch_gpu_mode", refuse)

        async def healthy():
            return True, "model list and Studio status both answer"
        monkeypatch.setattr(B, "studio_probe", healthy)

        with pytest.raises(B.ImageGenError) as exc:
            await B.ensure_image_mode()
        assert str(exc.value) == "gpu-switch refused the switch",             "a healthy probe must not decorate the error (the helper is the authority)"
