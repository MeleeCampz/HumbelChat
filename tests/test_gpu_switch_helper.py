"""scripts/gpu_switch_helper.py — the gpu-switch service internals.

Hermetic: the docker daemon and the Studio API are mocked at the module's
helper-function level. What is under test is the SWITCH LOGIC itself:
  * mode is DERIVED from live container state (no stale memory after a
    helper restart),
  * an image-mode switch is REFUSED before tearing RAG down when the image
    backend is unreachable (the 4070 must never end up with both services
    stopped by a failed switch),
  * GET /mode state reporting stays alive even when Studio is down,
  * P13 §B — the HTTP surface itself: what a malformed body does, what a refusal
    costs, what a non-JSON sidecar answer means, how many failed status reads
    before the load wait gives up,
  * P13 §C — the request paths run for real over loopback (docker TCP transport,
    the Studio status read with its API key, the entrypoint booted as a service),
  * P13 §D — the contract with the files around it: docker-compose.yml's published
    port and container names, scripts/gpu_switch.sh's default, .env.example's
    documented defaults. Those three are separate files and nothing but this test
    keeps them the same numbers.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import socket
import subprocess
import urllib.error
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import gpu_switch_helper as h  # noqa: E402

_REAL_DOCKER = h._docker                  # the autouse fixture monkeypatches h._docker
_REAL_DAEMON_REACHABLE = h._daemon_reachable
# The autouse fixture stubs both model-load calls out; the load-wait tests
# need the real one.
_REAL_LOAD_IMAGE_MODEL = h._load_image_model
_REAL_DOCKER_REQ = h._docker_req
_REAL_DOCKER_RUNNING = h._docker_running
_REAL_HEALTHY = h._healthy  # ... and so does it
_REAL_REQ = h._req
_REAL_STUDIO = h._studio
_REAL_IMAGE_STATUS = h._image_status
_REAL_BACKEND_REACHABLE = h._backend_reachable
_REAL_UNLOAD_IMAGE_MODEL = h._unload_image_model


@pytest.fixture(autouse=True)
def _fake_env(monkeypatch):
    """Neutralize the real docker daemon + Studio endpoints."""
    state = {"reranker": True, "embedder": True, "docker": [],
             "status": {"loaded": False}, "status_error": None}

    def fake_running(name):
        return state["reranker"] if name == h.RERANKER else state["embedder"]

    def fake_docker(name, action):
        state["docker"].append(f"{action}:{name}")
        state["reranker" if name == h.RERANKER else "embedder"] = (action == "start")

    def fake_status(strict=False):
        # the double keeps the real signature: _load_image_model polls with
        # strict=True and a zero-arg stand-in would hide that
        if state["status_error"]:
            raise state["status_error"]
        return state["status"]

    def fake_healthy(_name):
        return True

    monkeypatch.setattr(h, "_docker_running", fake_running)
    monkeypatch.setattr(h, "_docker", fake_docker)
    monkeypatch.setattr(h, "_image_status", fake_status)
    monkeypatch.setattr(h, "_healthy", fake_healthy)
    monkeypatch.setattr(h, "_load_image_model", lambda: None)
    monkeypatch.setattr(h, "_unload_image_model", lambda: None)
    monkeypatch.setattr(h, "_backend_reachable", lambda: True)
    monkeypatch.setattr(h, "_daemon_reachable", lambda: True)
    return state


class TestModeDerivation:
    def test_live_rag_containers_mean_rag_mode(self, _fake_env):
        assert h._current_mode() == "rag"

    def test_stopped_containers_mean_image_mode(self, _fake_env):
        # A helper restart while the RAG containers are stopped must NOT
        # report a stale "rag" (that would make the bot no-op its own switch).
        _fake_env["reranker"] = _fake_env["embedder"] = False
        assert h._current_mode() == "image"

    def test_partially_stopped_still_counts_as_rag(self, _fake_env):
        _fake_env["embedder"] = False
        assert h._current_mode() == "rag"

    def test_already_in_mode_is_a_noop(self, _fake_env):
        assert "already in rag mode" in h.switch("rag")
        assert _fake_env["docker"] == []


class TestSwitchSafety:
    def test_rag_switch_starts_both_containers(self, _fake_env):
        _fake_env["reranker"] = _fake_env["embedder"] = False
        detail = h.switch("rag")
        assert "healthy" in detail
        assert _fake_env["docker"] == [f"start:{h.RERANKER}", f"start:{h.EMBEDDER}"]

    def test_image_switch_stops_both_containers(self, _fake_env, monkeypatch):
        detail = h.switch("image")
        assert "resident" in detail
        assert _fake_env["docker"] == [f"stop:{h.RERANKER}", f"stop:{h.EMBEDDER}"]

    def test_image_switch_refused_when_backend_unreachable(self, _fake_env, monkeypatch):
        """THE safety property: RAG containers are still running → a switch
        with an unreachable Studio must refuse and touch nothing."""
        monkeypatch.setattr(h, "_backend_reachable", lambda: False)
        detail = h.switch("image")
        assert "refused" in detail
        assert _fake_env["docker"] == []          # nothing stopped
        assert _fake_env["reranker"] and _fake_env["embedder"]  # rag still live

    def test_already_image_mode_is_noop_even_with_backend_down(self, _fake_env, monkeypatch):
        """Manual gpu_switch.sh overlap: containers already stopped → the mode
        IS image already, so the switch is a pure no-op (the bot then loads the
        model through its own Studio API; no precheck needed)."""
        _fake_env["reranker"] = _fake_env["embedder"] = False
        monkeypatch.setattr(h, "_backend_reachable", lambda: False)
        detail = h.switch("image")
        assert "already in image mode" in detail
        assert _fake_env["docker"] == []

    def test_unknown_mode_rejected(self, _fake_env):
        with pytest.raises(ValueError):
            h.switch("chaos")


class TestStateEndpoint:
    def test_state_reports_mode_and_containers(self, _fake_env):
        st = h.state()
        assert st["mode"] == "rag"
        assert st["docker_ok"] is True
        assert st["rag"] == {"reranker_running": True, "embedder_running": True}
        assert st["image_loaded"] is False
        assert "image_status_error" not in st

    def test_state_survives_a_down_studio(self, _fake_env, monkeypatch):
        """GET /mode must not 500 when the image backend is down: the real
        _image_status swallows the error into {} — state() must flag it."""
        monkeypatch.setattr(h, "_image_status", lambda: {})
        st = h.state()
        assert st["mode"] == "rag"
        assert st["image_loaded"] is False
        assert st["image_status_error"] is True



def _require_af_unix() -> None:
    """Skip with a named reason on a platform that has no AF_UNIX at all.

    These arms prove the transport the deployment actually uses: the helper's container mounts
    /var/run/docker.sock and every daemon call goes over AF_UNIX (`_UnixHTTPConnection`). A machine
    without the socket family can neither prove nor disprove them, and a red line here reads as a
    defect in code the bot never runs on this platform — an honest skip with a reason, the P12 §vault
    fixture rule. Found by the host run of 2026-12-03, where these two were failures.
    """
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("no AF_UNIX on this platform: the arm under test is the deployment's docker "
                    "socket, which this machine does not have")

class TestDaemonTransport:
    """2026-11-05 live incident regression: the helper MUST speak to the
    daemon over the mounted unix socket. The original urllib version hit
    TCP :80, every call got ECONNREFUSED, _docker_running silently lied
    "not running" for live containers, mode misderived as "image" — and
    the rag heal 500'd with '<urlopen error [Errno 111] Connection refused>'."""

    def test_switch_refuses_when_daemon_unreachable(self, _fake_env, monkeypatch):
        monkeypatch.setattr(h, "_daemon_reachable", lambda: False)
        with pytest.raises(RuntimeError, match="daemon unreachable"):
            h.switch("rag")
        assert _fake_env["docker"] == []          # nothing touched

    def test_resolve_daemon_defaults_to_mounted_socket(self, monkeypatch):
        monkeypatch.delenv("DOCKER_HOST", raising=False)
        d = h._resolve_daemon()
        assert d.kind == "unix" and d.path == "/var/run/docker.sock"

    def test_resolve_daemon_ignores_windows_npipe(self, monkeypatch):
        monkeypatch.setenv("DOCKER_HOST", "npipe:////./pipe/docker_engine")
        d = h._resolve_daemon()
        assert d.kind == "unix" and d.path == "/var/run/docker.sock"

    def test_resolve_daemon_honours_unix_and_http(self, monkeypatch):
        monkeypatch.setenv("DOCKER_HOST", "unix:///run/custom.sock")
        assert h._resolve_daemon() == h._Daemon("unix", path="/run/custom.sock")
        monkeypatch.setenv("DOCKER_HOST", "http://dhost:2375")
        d = h._resolve_daemon()
        assert d.kind == "tcp" and (d.host, d.port, d.scheme) == ("dhost", 2375, "http")

    def test_docker_req_over_a_real_unix_socket(self, monkeypatch, tmp_path):
        """End-to-end transport proof: real AF_UNIX listener + the helper's
        _docker_req against it (no mocks)."""
        _require_af_unix()
        import socket as _sock
        import threading

        path = str(tmp_path / "docker-test.sock")
        srv = _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM)
        srv.bind(path)
        srv.listen(1)

        def serve():
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)  # we only need the request bytes
                body = b'{"APIVersion": "1.45"}'
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        t = threading.Thread(target=serve, daemon=True)
        t.start()
        monkeypatch.setattr(h, "DAEMON", h._Daemon("unix", path=path))
        assert h._docker_req("/_ping") == {"APIVersion": "1.45"}
        srv.close()

    def test_plain_text_ping_body_is_not_a_failure(self, monkeypatch, tmp_path):
        """Live 2026-11-09 regression: the real daemon answers /_ping with
        text/plain 'OK'. The JSON-only reader raised JSONDecodeError, so
        _daemon_reachable() reported a HEALTHY daemon as unreachable and switch()
        refused everything — docker_ok:false while container lookups worked.
        A 2xx body must count as reachable whatever its content type."""
        _require_af_unix()
        import socket as _sock
        import threading

        path = str(tmp_path / "ping-text.sock")
        srv = _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM)
        srv.bind(path)
        srv.listen(3)
        srv.settimeout(5)

        def serve():
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    return
                with conn:
                    conn.recv(4096)
                    body = b"OK"
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                                 b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)

        threading.Thread(target=serve, daemon=True).start()
        monkeypatch.setattr(h, "DAEMON", h._Daemon("unix", path=path))
        monkeypatch.setattr(h, "_daemon_reachable", _REAL_DAEMON_REACHABLE)
        assert h._docker_req("/_ping") == {"raw": "OK"}
        assert h._daemon_reachable() is True
        srv.close()

    def test_docker_idempotency_codes(self, monkeypatch):
        def raise_409(path, method="GET", timeout=30.0):
            raise h.DockerAPIError(409, "already started")
        monkeypatch.setattr(h, "_docker_req", raise_409)
        _REAL_DOCKER("x", "start")  # 409 tolerated

        def raise_404(path, method="GET", timeout=30.0):
            raise h.DockerAPIError(404, "no such container")
        monkeypatch.setattr(h, "_docker_req", raise_404)
        _REAL_DOCKER("x", "stop")   # 404 on stop tolerated
        with pytest.raises(RuntimeError, match="container not found"):
            _REAL_DOCKER("x", "start")  # 404 on start = wrong name -> loud fail


class TestStudioUrlDerivation:
    def test_studio_url_override_wins(self, monkeypatch):
        monkeypatch.setenv("STUDIO_URL", "http://studio-box:8888/")
        monkeypatch.setenv("IMAGE_INFER_URL", "http://image-box:8888/v1")
        assert h._resolve_studio_url() == "http://studio-box:8888"

    def test_v1_suffix_is_stripped(self, monkeypatch):
        monkeypatch.delenv("STUDIO_URL", raising=False)
        monkeypatch.setenv("IMAGE_INFER_URL", "http://host.docker.internal:8888/v1")
        assert h._env_url("IMAGE_INFER_URL", "INFER_URL", "http://x") == "http://host.docker.internal:8888"

    def test_falls_back_to_chat_backend_then_default(self, monkeypatch):
        monkeypatch.delenv("STUDIO_URL", raising=False)
        monkeypatch.delenv("IMAGE_INFER_URL", raising=False)
        monkeypatch.setenv("INFER_URL", "http://chat-box:8888/v1")
        assert h._env_url("IMAGE_INFER_URL", "INFER_URL", "http://x") == "http://chat-box:8888"
        monkeypatch.delenv("INFER_URL", raising=False)
        assert h._env_url("IMAGE_INFER_URL", "INFER_URL", "http://fallback:1") == "http://fallback:1"


# ── P13 §B: the HTTP surface itself ────────────────────────────────────────

class _FakeRequest(h.Handler):
    """A real Handler instance driven without a socket.

    Subclasses the handler so `_send`, `do_GET` and `do_POST` are the shipped
    methods, and supplies only the request plumbing they touch (path, headers,
    rfile, the send_* pair) plus a quiet log. Everything under test is the
    handler's own parsing and response shaping.
    """

    def __init__(self, path: str = "/mode", body: bytes = b"", headers: dict | None = None):
        self.path = path
        self.headers = {"Content-Length": str(len(body))} if headers is None else dict(headers)
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.codes: list[int] = []

    def send_response(self, code):  # noqa: D102
        self.codes.append(code)

    def send_header(self, key, value):  # noqa: D102
        pass

    def end_headers(self):  # noqa: D102
        pass

    def log_message(self, fmt, *args):  # noqa: D102 — no stderr noise from access log
        pass

    @property
    def json(self) -> dict:
        return json.loads(self.wfile.getvalue().decode() or "{}")


def _drive(method: str, *args, **kwargs) -> tuple[_FakeRequest, str | None]:
    """Run Handler.do_GET/do_POST, returning the request and any escape."""
    req = _FakeRequest(*args, **kwargs)
    try:
        getattr(req, f"do_{method}")()
        return req, None
    except BaseException as e:  # noqa: BLE001 — an escape IS the finding
        return req, f"{type(e).__name__}: {e}"


class TestPostRequestSurface:
    """P13 §B1/§B2 (measured against the shipped helper).

    A body that is valid JSON but not an object — `"image"`, `null`, `["rag"]`,
    what a hand-run curl or a proxy rewriting the body produces — reached
    `.get("mode")` on a str/NoneType/list. The AttributeError was raised inside
    do_POST, above its `except`: http.server logged a traceback and closed the
    connection WITHOUT ANY RESPONSE, and the bot then reported
    "gpu-switch helper unreachable at <url>" for a helper that was up and
    answering. A missing or non-string mode became a 500 with a full traceback
    for what is a bad request. Both are 400s now, with the expected shape named.
    """

    def test_non_object_json_body_is_a_400_not_a_crash(self, _fake_env, monkeypatch):
        seen: list[str] = []
        monkeypatch.setattr(h, "switch", lambda mode: seen.append(mode) or "ok")
        for body in (b'"image"', b"null", b'["rag"]', b"3"):
            req, escape = _drive("POST", body=body)
            assert escape is None, f"{body!r} escaped the handler: {escape}"
            assert req.codes == [400], f"{body!r} -> {req.codes}"
            assert "JSON object" in req.json["error"], req.json
        assert seen == [], "a rejected body must never reach switch()"

    def test_json_object_with_a_non_string_mode_is_a_400(self, _fake_env, monkeypatch):
        monkeypatch.setattr(h, "switch", lambda mode: "ok")
        for body in (b'{"mode": ["rag"]}', b'{"mode": null}', b"{}", b'{"mode": "imagae"}'):
            req, escape = _drive("POST", body=body)
            assert escape is None, f"{body!r} escaped: {escape}"
            assert req.codes == [400], f"{body!r} -> {req.codes}"
            assert "rag" in req.json["error"] and "image" in req.json["error"], req.json

    def test_body_without_content_length_is_a_400(self, _fake_env, monkeypatch):
        monkeypatch.setattr(h, "switch", lambda mode: "ok")
        req, escape = _drive("POST", body=b"", headers={})
        assert escape is None, escape
        assert req.codes == [400]
        assert "mode" in req.json["error"], req.json

    def test_malformed_json_still_400s(self, _fake_env):
        req, escape = _drive("POST", body=b"{mode: rag}")
        assert escape is None, escape
        assert req.codes == [400]

    def test_a_valid_switch_still_answers_200_with_the_contract_shape(self, _fake_env):
        req, escape = _drive("POST", body=b'{"mode": "image"}')
        assert escape is None, escape
        assert req.codes == [200], req.codes
        assert req.json["ok"] is True and req.json["mode"] == "image"
        # P11 §C pinned the bot's reading of this payload; the shape must not drift.
        assert "detail" in req.json

    def test_a_refusal_is_a_200_with_refused_detail(self, _fake_env, monkeypatch):
        monkeypatch.setattr(h, "_backend_reachable", lambda: False)
        req, escape = _drive("POST", body=b'{"mode": "image"}')
        assert escape is None, escape
        assert req.codes == [200], req.codes
        assert req.json["detail"].startswith("refused:"), req.json

    def test_a_real_switch_failure_is_the_only_500(self, _fake_env, monkeypatch):
        def boom(mode):
            raise RuntimeError("docker daemon unreachable")
        monkeypatch.setattr(h, "switch", boom)
        req, escape = _drive("POST", body=b'{"mode": "rag"}')
        assert escape is None, escape
        assert req.codes == [500], req.codes
        assert req.json["ok"] is False and "daemon unreachable" in req.json["error"]

    def test_unknown_path_unchanged(self, _fake_env):
        req, escape = _drive("GET", path="/modes")
        assert escape is None and req.codes == [404]

    def test_get_mode_answers_even_when_studio_is_down(self, _fake_env, monkeypatch):
        monkeypatch.setattr(h, "_image_status", lambda strict=False: {})
        req, escape = _drive("GET")
        assert escape is None, escape
        assert req.codes == [200]
        assert req.json["image_status_error"] is True


class TestStudioJsonHonesty:
    """P13 §B3: `{"mode": ...}`-style JSON-optional reading of Studio."""

    def test_non_json_answer_is_named_not_swallowed(self, monkeypatch):
        import urllib.request as _ur

        class _Resp:
            status = 200

            def read(self):
                return b"<html>502 Bad Gateway</html>"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(_ur, "urlopen", lambda req, timeout=None: _Resp())
        with pytest.raises(RuntimeError, match="non-JSON") as exc:
            h._req("http://studio/api/inference/images/status", require_json=True)
        assert "HTTP 200" in str(exc.value) and "502 Bad Gateway" in str(exc.value)

    def test_lenient_mode_stays_lenient_for_health_probes(self, monkeypatch):
        import urllib.request as _ur

        class _Resp:
            status = 200

            def read(self):
                return b"OK"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(_ur, "urlopen", lambda req, timeout=None: _Resp())
        assert h._req("http://reranker:8080/v1/models") == {}   # sidecar health: any answer is up

    def test_load_wait_fails_fast_when_status_cannot_be_read(self, monkeypatch):
        """The old poll read silence as "not loaded" for the whole
        IMAGE_LOAD_TIMEOUT_S (300 s by default) inside the switch lock — every
        one of those seconds is the 4070 held out of rag mode with the reranker
        and embedder stopped. The message the operator got was
        'image model not ready within 300s', never 'Studio is not answering'."""
        monkeypatch.setattr(h, "IMAGE_MODEL", "unsloth/test")
        monkeypatch.setattr(h, "LOAD_TIMEOUT_S", 3000.0)
        monkeypatch.setattr(h, "_studio", lambda *a, **k: {"ok": True})
        strict_reads: list[int] = []

        def status(strict=False):
            if not strict:
                return {"loaded": False}          # the entry check: "not loaded yet"
            strict_reads.append(1)
            raise ConnectionRefusedError("connection refused")

        monkeypatch.setattr(h, "_image_status", status)
        monkeypatch.setattr(time, "sleep", lambda s: None)
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        with pytest.raises(RuntimeError, match="not answering images/status"):
            h._load_image_model()
        assert len(strict_reads) == h._STATUS_FAILURE_LIMIT, strict_reads

    def test_load_wait_still_polls_a_slow_but_answering_studio(self, monkeypatch):
        monkeypatch.setattr(h, "IMAGE_MODEL", "unsloth/test")
        monkeypatch.setattr(h, "LOAD_TIMEOUT_S", 3000.0)
        monkeypatch.setattr(h, "_studio", lambda *a, **k: {"ok": True})
        reads = {"n": 0}

        def status(strict=False):
            if not strict:
                return {"loaded": False}
            reads["n"] += 1
            if reads["n"] == 1:
                raise ConnectionRefusedError("transient")
            return {"loaded": True}

        monkeypatch.setattr(h, "_image_status", status)
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        slept: list[float] = []
        monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))
        h._load_image_model()
        assert reads["n"] == 2 and slept, "a transient failure must not end the wait"


class TestOneContainerReadPerRequest:
    def test_state_reads_each_container_once(self, _fake_env, monkeypatch):
        calls: list[str] = []

        def running(name):
            calls.append(name)
            return True

        monkeypatch.setattr(h, "_docker_running", running)
        st = h.state()
        assert calls == [h.RERANKER, h.EMBEDDER], calls
        assert st["rag"] == {"reranker_running": True, "embedder_running": True}

    def test_image_switch_precheck_reuses_the_same_read(self, _fake_env, monkeypatch):
        calls: list[str] = []

        def running(name):
            calls.append(name)
            return True

        monkeypatch.setattr(h, "_docker_running", running)
        detail = h.switch("image")
        assert detail.startswith("reranker+embedder stopped"), detail
        # mode derivation + the "may not tear RAG down unless Studio can take
        # the card" precheck: two reads each, not three-plus-two
        assert calls == [h.RERANKER, h.EMBEDDER, h.RERANKER, h.EMBEDDER], calls


class TestModeClaimHonesty:
    def test_mode_from_failed_reads_is_said_out_loud(self, _fake_env, monkeypatch, caplog):
        """An unreachable daemon makes every _docker_running answer False, so
        mode derives as "image". switch() refuses in that state; GET /mode has
        no such guard, and the bot used to read `mode` alone."""
        monkeypatch.setattr(h, "_daemon_reachable", lambda: False)
        # What a failed daemon read actually returns: _docker_running swallows
        # its own error and answers False, which is how mode derives as "image".
        monkeypatch.setattr(h, "_docker_running", lambda name: False)
        with caplog.at_level(logging.ERROR, logger="gpu-switch"):
            st = h.state()
        assert st["docker_ok"] is False
        assert st["mode"] == "image"
        assert any("not a measurement" in m and "docker.sock" in m for m in caplog.messages), \
            caplog.messages


class TestGpuIdsParsing:
    def test_junk_tokens_are_named_and_the_valid_ones_kept(self, caplog):
        with caplog.at_level(logging.WARNING, logger="gpu-switch"):
            assert h._parse_gpu_ids("0, x") == [0]
        assert any("non-numeric" in m for m in caplog.messages), caplog.messages

    def test_empty_value_falls_back_to_the_rag_card(self):
        assert h._parse_gpu_ids("") == [0]
        assert h._parse_gpu_ids("0 1") == [0, 1]

    def test_a_gpu_outside_the_rag_card_is_warned_about(self, caplog):
        """AGENTS.md: GPU 1 is chat (Strata) and is NEVER touched. This is the
        one setting in the helper that could load the diffusion model onto it."""
        with caplog.at_level(logging.WARNING, logger="gpu-switch"):
            assert h._parse_gpu_ids("1") == [1]
        assert any("chat card" in m for m in caplog.messages), caplog.messages


class TestDaemonTransportTcp:
    """DAEMON is _Daemon(kind="unix", path=…) in production (the mounted socket) but the helper
    also supports ("tcp", host:port) for a remote daemon — an arm nothing ran."""

    def test_a_tcp_daemon_is_read_over_a_real_socket(self, monkeypatch):
        import http.server
        import threading

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = b'{"State": {"Running": true}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        monkeypatch.setattr(h, "DAEMON", h._Daemon(
            "tcp", host="127.0.0.1", port=port, scheme="http"))
        monkeypatch.setattr(h, "_docker_req", _REAL_DOCKER_REQ)
        try:
            assert h._docker_running(h.RERANKER) is True
        finally:
            srv.shutdown()
            srv.server_close()

    def test_a_tcp_daemon_error_status_is_an_api_error_not_a_silence(self, monkeypatch):
        import http.server
        import threading

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = b'{"message":"no such container"}'
                self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        monkeypatch.setattr(h, "DAEMON", h._Daemon(
            "tcp", host="127.0.0.1", port=port, scheme="http"))
        monkeypatch.setattr(h, "_docker_req", _REAL_DOCKER_REQ)
        try:
            with pytest.raises(h.DockerAPIError) as exc:
                h._docker_req(f"/containers/{h.RERANKER}/start", "POST")
            assert exc.value.status == 404
        finally:
            srv.shutdown()
            srv.server_close()
        # …and the error is a DockerAPIError, which is what _docker's 404-on-start
        # arm turns into "container not found" (covered in TestDaemonTransport).

    def test_default_ports_per_scheme(self, monkeypatch):
        seen: list[tuple[str, int]] = []

        class Conn:
            def __init__(self, host, port=None, timeout=None):
                seen.append((host, port))

            def request(self, *a):
                raise OSError("stopped at the connection")

            def close(self):
                pass

        import http.client
        monkeypatch.setattr(http.client, "HTTPConnection", Conn)
        monkeypatch.setattr(h, "DAEMON", h._Daemon("tcp", host="dockerhost", scheme="http"))
        with pytest.raises(OSError):
            _REAL_DOCKER_REQ("/_ping")
        assert seen == [("dockerhost", 2375)], seen
        seen.clear()
        monkeypatch.setattr(h, "DAEMON", h._Daemon("tcp", host="dockerhost", scheme="https"))
        with pytest.raises(OSError):
            _REAL_DOCKER_REQ("/_ping")
        assert seen == [("dockerhost", 443)], seen


class TestDaemonUnreachableIsLoud:
    def test_a_missing_socket_reports_false_and_says_the_path(self, monkeypatch, caplog, tmp_path):
        monkeypatch.setattr(h, "DAEMON", h._Daemon("unix", path=str(tmp_path / "absent.sock")))
        monkeypatch.setattr(h, "_daemon_reachable", _REAL_DAEMON_REACHABLE)
        with caplog.at_level(logging.ERROR, logger="gpu-switch"):
            assert h._daemon_reachable() is False
        assert any("absent.sock" in m for m in caplog.messages), caplog.messages

    def test_a_failing_container_lookup_counts_as_not_running(self, monkeypatch):
        def boom(path, method="GET", timeout=30.0):
            raise OSError("connection refused")
        monkeypatch.setattr(h, "_docker_req", boom)
        monkeypatch.setattr(h, "_docker_running", _REAL_DOCKER_RUNNING)
        assert h._docker_running(h.RERANKER) is False

    def test_a_container_json_without_a_state_reads_as_not_running(self, monkeypatch):
        monkeypatch.setattr(h, "_docker_req", lambda path, method="GET", timeout=30.0: {})
        monkeypatch.setattr(h, "_docker_running", _REAL_DOCKER_RUNNING)
        assert h._docker_running(h.RERANKER) is False


class TestHealthyPoll:
    def test_a_sidecar_that_answers_is_healthy(self, monkeypatch):
        import http.server
        import threading

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = b'{"data": []}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        monkeypatch.setattr(h, "_req", _REAL_REQ)
        try:
            assert _REAL_HEALTHY("127.0.0.1", port) is True
        finally:
            srv.shutdown()
            srv.server_close()

    def test_a_sidecar_that_never_answers_times_out(self, monkeypatch):
        monkeypatch.setattr(h, "HEALTH_TIMEOUT_S", 0.05)
        monkeypatch.setattr(h, "_req", lambda *a, **k: (_ for _ in ()).throw(OSError("refused")))
        monkeypatch.setattr(time, "sleep", lambda s: None)
        assert _REAL_HEALTHY("reranker-llama") is False



class TestLoadModelHttpCodes:
    def test_409_means_a_load_is_already_running_so_the_poll_continues(self, monkeypatch):
        import urllib.error
        monkeypatch.setattr(h, "IMAGE_MODEL", "unsloth/test")
        monkeypatch.setattr(h, "LOAD_TIMEOUT_S", 3000.0)
        polls: list[bool] = []
        loaded = {"n": 0}

        def studio(path, method="GET", body=None, timeout=60.0):
            raise urllib.error.HTTPError("http://studio/load", 409, "already loading",
                                         None, None)

        def status(strict=False):
            loaded["n"] += 1
            polls.append(bool(strict))
            # entry check (not strict) says "not yet"; the second poll says ready
            return {"loaded": loaded["n"] >= 2}

        monkeypatch.setattr(h, "_studio", studio)
        monkeypatch.setattr(h, "_image_status", status)
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        monkeypatch.setattr(time, "sleep", lambda s: None)
        h._load_image_model()                    # returns once the poll sees it ready
        assert polls == [False, True], polls   # entry check, then the poll that sees it ready

    def test_any_other_code_is_a_named_failure(self, monkeypatch):
        import urllib.error
        monkeypatch.setattr(h, "IMAGE_MODEL", "unsloth/test")

        def studio(path, method="GET", body=None, timeout=60.0):
            raise urllib.error.HTTPError("http://studio/load", 503, "no card", None,
                                         io.BytesIO(b'{"error": "gpu busy"}'))

        monkeypatch.setattr(h, "_studio", studio)
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        monkeypatch.setattr(time, "sleep", lambda s: None)
        with pytest.raises(RuntimeError, match="images/load -> HTTP 503") as exc:
            h._load_image_model()
        assert "gpu busy" in str(exc.value), exc.value

    def test_an_error_without_a_readable_body_still_names_the_code(self, monkeypatch):
        """The message builder used to call `e.read()` unconditionally: an HTTPError
        whose body cannot be read raised AttributeError, which the HTTP handler
        reported as an anonymous 500 instead of a load failure."""
        import urllib.error

        class DeadBody:
            def read(self):
                raise OSError("body already consumed")

            def close(self):
                pass

        monkeypatch.setattr(h, "IMAGE_MODEL", "unsloth/test")
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        monkeypatch.setattr(time, "sleep", lambda s: None)
        for fp, expect in ((DeadBody(), "bad gateway"), (io.BytesIO(b"gpu busy"), "gpu busy"),
                           (None, "HTTP 502")):
            def studio(path, method="GET", body=None, timeout=60.0, fp=fp):
                raise urllib.error.HTTPError("http://studio/load", 502, "bad gateway", None, fp)

            monkeypatch.setattr(h, "_studio", studio)
            with pytest.raises(RuntimeError, match="images/load -> HTTP 502") as exc:
                h._load_image_model()
            assert expect in str(exc.value), exc.value


def _free_loopback_port() -> int:
    """A port the OS just released, instead of one the test invented.

    A fixed port is how a test stops testing its own process: the host run of 2026-12-03 left a
    helper alive after Ctrl+C, and the next run's request was answered by THAT — a process the test
    never started, with an environment it never set.
    """
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _last_words(proc) -> str:
    """What the child printed, without waiting on a child that is still alive.

    `proc.stdout.read()` on a PIPE held by a live process never returns. That is the line that
    turned a 20-second failure into a 45-minute park in `suite312.log`: the test was about to say
    "the helper never answered", and to do so it read a pipe of a helper that was still running.
    Kill first, then read.
    """
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    out = proc.stdout.read() if proc.stdout is not None else ""
    return (out or "<the helper printed nothing>")[-1500:]


class TestTheServiceItselfStarts:
    def test_the_helper_is_killed_before_its_output_is_read(self):
        """`_last_words` is the anti-hang, and it is measurable: a child sleeping 30 s has to be
        dead and its pipe readable in about a second, not 29."""
        import subprocess
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        started = time.monotonic()
        words = _last_words(proc)
        assert proc.poll() is not None, "the child has to be dead before the pipe is read"
        assert time.monotonic() - started < 8, f"took {time.monotonic() - started:.1f}s — that is a wait, not a read"
        assert isinstance(words, str) and words

    def test_the_script_boots_and_answers_mode(self, tmp_path):
        """`if __name__ == "__main__"` is the container's entrypoint. Nothing ran
        it: a helper that cannot start is invisible to every floor and test above.
        Hermetic: a real loopback listener with the docker socket and Studio pointed
        at things that refuse instantly.

        The host run of 2026-12-03 parked in this test — `suite312.log` carries faulthandler's
        dump of it: `getresponse` → `_read_status` → `socket.readinto`, 25 % of the way through the
        suite. The request was ACCEPTED and never answered. What is measured is the shape of the
        failure; the inference is why: this test handed the helper `DOCKER_HOST=unix://<path>`, and
        on Windows AF_UNIX is a named-pipe open, which an absent pipe does not answer within the
        socket's own timeout — so the handler thread sits and no status line ever arrives. The
        docker half is now a TCP endpoint that refuses instantly on every platform, which is what
        "pointed at things that refuse instantly" was always supposed to mean.

        The host run of 2026-12-04 (`suite312b.log`) then failed it the honest way: the helper DID
        answer, but not before the 2 s client timeout. It was handed `:1` as the refusing endpoint —
        a low port that can sit in a Windows TCP exclusion/retry path — and `state()` makes three
        refused probes before it replies. The offline endpoints now come from `_free_loopback_port()`
        (a port the OS just released, refused at once), and the client timeout is wider than one
        answer so a slow-but-real reply still lands instead of being retried forever.
        """
        import http.client
        import subprocess

        port = _free_loopback_port()
        offline = _free_loopback_port()
        while offline == port:                      # must not be the helper's own listener
            offline = _free_loopback_port()
        absent = str(tmp_path / "absent.sock")
        env = {**os.environ, "PORT": str(port),
               "DOCKER_SOCKET": absent,
               "DOCKER_HOST": f"unix://{absent}" if os.name == "posix"
               else f"http://127.0.0.1:{offline}",
               "STUDIO_URL": f"http://127.0.0.1:{offline}",
               "IMAGE_MODEL": ""}
        proc = subprocess.Popen([sys.executable, "scripts/gpu_switch_helper.py"],
                                cwd=REPO, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        try:
            resp = body = None
            deadline = time.monotonic() + 25        # a bound someone can read, not 60 blind attempts
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    pytest.fail(f"the helper exited before it answered (code {proc.returncode}):\n"
                                f"{_last_words(proc)}")
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    conn.request("GET", "/mode")
                    resp = conn.getresponse()
                    body = json.loads(resp.read().decode())
                    conn.close()
                    break
                except OSError:
                    time.sleep(0.1)
            if resp is None:
                pytest.fail(f"the helper never answered within 25s on port {port}:\n{_last_words(proc)}")
            assert resp.status == 200
            assert body["mode"] == "image"          # no containers: derived, not remembered
            assert body["docker_ok"] is False       # the docker endpoint is deliberately unusable
            assert body["image_status_error"] is True
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()      # a helper that outlives this test answers the NEXT one
                proc.wait(timeout=5)


class TestStudioOverASocket:
    """`_studio` / `_image_status` / `_studio_headers` / `_backend_reachable` are
    the whole Studio side of the switch, and every test above reaches them through
    a monkeypatch. This one runs the real call chain against a real listener,
    which is the only way to see the auth header and the URL it actually builds."""

    class _Handler:
        pass

    def _serve(self, status: int = 200, body: bytes = b'{"loaded": true, "resident_mib": 12456}',
               seen: dict | None = None):
        import http.server
        import threading

        outer = seen

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if outer is not None:
                    outer["path"] = self.path
                    outer["auth"] = self.headers.get("Authorization")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def _point_at(self, monkeypatch, srv, api_key="secret-key"):
        monkeypatch.setattr(h, "STUDIO_URL", f"http://127.0.0.1:{srv.server_address[1]}")
        monkeypatch.setattr(h, "STUDIO_API_KEY", api_key)
        monkeypatch.setattr(h, "_req", _REAL_REQ)
        monkeypatch.setattr(h, "_studio", _REAL_STUDIO)
        monkeypatch.setattr(h, "_image_status", _REAL_IMAGE_STATUS)
        monkeypatch.setattr(h, "_backend_reachable", _REAL_BACKEND_REACHABLE)

    def test_the_status_read_is_a_real_request_with_the_api_key(self, monkeypatch):
        seen: dict[str, str] = {}
        srv = self._serve(seen=seen)
        self._point_at(monkeypatch, srv)
        try:
            assert h._image_status() == {"loaded": True, "resident_mib": 12456}
            assert seen["path"] == "/api/inference/images/status", seen
            assert seen["auth"] == "Bearer secret-key", seen
        finally:
            srv.shutdown()
            srv.server_close()

    def test_backend_reachable_is_decided_by_that_same_read(self, monkeypatch):
        srv = self._serve()
        self._point_at(monkeypatch, srv)
        try:
            assert h._backend_reachable() is True
        finally:
            srv.shutdown()
            srv.server_close()

    def test_an_error_answer_is_a_refusal_not_a_maybe(self, monkeypatch, caplog):
        srv = self._serve(status=503, body=b'{"error": "gpu busy"}')
        self._point_at(monkeypatch, srv)
        try:
            with caplog.at_level(logging.WARNING, logger="gpu-switch"):
                assert h._backend_reachable() is False
            assert any("image backend unreachable" in m and "503" in m for m in caplog.messages), \
                caplog.messages
        finally:
            srv.shutdown()
            srv.server_close()

    def test_strict_status_keeps_the_failure_an_error(self, monkeypatch):
        srv = self._serve(status=500, body=b'{"error": "boom"}')
        self._point_at(monkeypatch, srv)
        try:
            assert h._image_status() == {}                      # lenient: callers decide
            # A 5xx on the status read reaches the waiter as an error it can COUNT
            # (urllib raises HTTPError; _load_image_model counts any Exception).
            with pytest.raises((RuntimeError, urllib.error.HTTPError)) as exc:
                h._image_status(strict=True)
            assert "500" in str(exc.value), exc.value
        finally:
            srv.shutdown()
            srv.server_close()

    def test_a_json_array_answer_is_named_as_the_wrong_shape(self, monkeypatch):
        srv = self._serve(body=b'[{"loaded": true}]')
        self._point_at(monkeypatch, srv)
        try:
            with pytest.raises(RuntimeError, match="list, expected a JSON object"):
                h._image_status(strict=True)
        finally:
            srv.shutdown()
            srv.server_close()


class TestGetModeFailureArm:
    def test_a_state_that_raises_is_a_500_with_the_reason(self, _fake_env, monkeypatch):
        def boom():
            raise RuntimeError("image status exploded")
        monkeypatch.setattr(h, "state", boom)
        req, escape = _drive("GET")
        assert escape is None, escape
        assert req.codes == [500]
        assert "image status exploded" in req.json["error"], req.json


class TestRagRestoreHealthFailure:
    def test_containers_started_but_not_answering_is_said_out_loud(self, _fake_env, monkeypatch):
        """switch('rag') starting the containers is not the same as the card being
        usable; the detail string is what the bot logs and what an operator reads."""
        _fake_env["reranker"] = _fake_env["embedder"] = False
        monkeypatch.setattr(h, "_healthy", lambda name: False)
        detail = h.switch("rag")
        assert "health check failed" in detail, detail
        assert _fake_env["docker"] == [f"start:{h.RERANKER}", f"start:{h.EMBEDDER}"]


class TestModelLoadGuards:
    """The cheap guards the coverage ratchet named: a missing IMAGE_MODEL, a model
    that is already resident, and the unload that runs before a rag switch."""

    def test_no_image_model_configured_is_a_named_refusal(self, monkeypatch):
        monkeypatch.setattr(h, "IMAGE_MODEL", "")
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        with pytest.raises(RuntimeError, match="IMAGE_MODEL not configured"):
            h._load_image_model()

    def test_a_resident_model_costs_no_load_post(self, monkeypatch):
        monkeypatch.setattr(h, "IMAGE_MODEL", "unsloth/test")
        asked: list[str] = []
        monkeypatch.setattr(h, "_image_status", lambda strict=False: {"loaded": True})
        monkeypatch.setattr(h, "_studio", lambda *a, **k: asked.append(a[0]) or {})
        monkeypatch.setattr(h, "_load_image_model", _REAL_LOAD_IMAGE_MODEL)
        h._load_image_model()
        assert asked == [], asked

    def test_unload_only_asks_when_something_is_loaded(self, monkeypatch):
        asked: list[str] = []
        monkeypatch.setattr(h, "_image_status", lambda strict=False: {"loaded": True})
        monkeypatch.setattr(h, "_studio", lambda *a, **k: asked.append(a[0]) or {})
        monkeypatch.setattr(h, "_unload_image_model", _REAL_UNLOAD_IMAGE_MODEL)
        h._unload_image_model()
        assert asked == ["/api/inference/images/unload"], asked
        asked.clear()
        monkeypatch.setattr(h, "_image_status", lambda strict=False: {"loaded": False})
        h._unload_image_model()
        assert asked == [], "an empty card has nothing to unload"

    def test_a_failed_unload_does_not_block_the_rag_switch(self, monkeypatch, caplog):
        monkeypatch.setattr(h, "_image_status", lambda strict=False: {"loaded": True})

        def boom(*a, **k):
            raise ConnectionRefusedError("studio is down")

        monkeypatch.setattr(h, "_studio", boom)
        monkeypatch.setattr(h, "_unload_image_model", _REAL_UNLOAD_IMAGE_MODEL)
        with caplog.at_level(logging.WARNING, logger="gpu-switch"):
            h._unload_image_model()                      # must not raise
        assert any("image unload failed" in m for m in caplog.messages), caplog.messages

    def test_docker_success_and_idempotency_are_both_logged(self, monkeypatch, caplog):
        calls: list[str] = []

        def req(path, method="GET", timeout=30.0):
            calls.append(path)
            return {}

        monkeypatch.setattr(h, "_docker_req", req)
        monkeypatch.setattr(h, "_docker", _REAL_DOCKER)
        with caplog.at_level(logging.INFO, logger="gpu-switch"):
            h._docker(h.RERANKER, "start")
        assert any(f"docker start {h.RERANKER}" in m for m in caplog.messages), caplog.messages

        def conflict(path, method="GET", timeout=30.0):
            raise h.DockerAPIError(409, "already started")

        monkeypatch.setattr(h, "_docker_req", conflict)
        h._docker(h.EMBEDDER, "stop")                     # 409 is tolerated
        assert calls == [f"/containers/{h.RERANKER}/start"], calls

    def test_a_post_to_any_other_path_is_a_404(self, _fake_env):
        req, escape = _drive("POST", path="/mode/", body=b'{"mode": "rag"}')
        assert escape is None and req.codes == [404], (escape, req.codes)


class TestComposeContract:
    """The helper's OTHER half — its container's name, its listening port, the host
    port the CLI talks to — is written in three files that nothing kept in step:
    docker-compose.yml, scripts/gpu_switch.sh and the helper's own defaults. A
    rename in one was a silent "helper unreachable" or a switch that starts
    nothing. These read the files as text (no YAML dependency added to the suite)."""

    ROOT = Path(__file__).resolve().parent.parent
    HELPER_SRC = (ROOT / "scripts" / "gpu_switch_helper.py").read_text(encoding="utf-8")
    COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    CLI = (ROOT / "scripts" / "gpu_switch.sh").read_text(encoding="utf-8")
    ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")

    def _service_block(self, name: str) -> str:
        m = re.search(rf"^  {name}:\n((?:    .*\n|\n)*)", self.COMPOSE, re.M)
        assert m, f"service {name} not found in docker-compose.yml"
        return m.group(1)

    def test_the_host_port_the_cli_uses_is_the_port_compose_publishes(self):
        block = self._service_block("gpu-switch")
        mapping = re.search(r'-\s*"127\.0\.0\.1:\$\{HOST_GPU_SWITCH_PORT:-(\d+)\}:8080"', block)
        assert mapping, f"gpu-switch ports not wired to HOST_GPU_SWITCH_PORT:\n{block}"
        compose_default = mapping.group(1)
        cli = re.search(r"HOST_GPU_SWITCH_PORT:-(\d+)", self.CLI)
        assert cli, "scripts/gpu_switch.sh does not read HOST_GPU_SWITCH_PORT with a default"
        assert cli.group(1) == compose_default, \
            f"the CLI defaults to :{cli.group(1)}, compose publishes :{compose_default}"
        documented = re.search(r"^#?HOST_GPU_SWITCH_PORT=(\d+)", self.ENV_EXAMPLE, re.M)
        assert documented and documented.group(1) == compose_default, \
            ".env.example documents a different default than compose uses"

    def test_the_container_port_compose_maps_is_the_port_the_helper_listens_on(self):
        block = self._service_block("gpu-switch")
        container_port = re.search(r':(\d+)"\s*$', block.split("ports:")[1].split("healthcheck")[0],
                                   re.M).group(1)
        helper_default = re.search(r'os\.getenv\("PORT",\s*"(\d+)"\)', self.HELPER_SRC)
        assert helper_default and helper_default.group(1) == container_port, \
            f"compose maps container port {container_port}, the helper listens on " \
            f"{helper_default.group(1) if helper_default else '?'}"
        # …and the healthcheck probes that same internal port, not the host one.
        probe = re.search(r"urlopen\('http://127\.0\.0\.1:(\d+)/mode'", block)
        assert probe and probe.group(1) == container_port, \
            f"the healthcheck probes :{probe.group(1) if probe else '?'}, compose maps :{container_port}"

    def test_the_container_names_the_helper_starts_are_the_ones_compose_creates(self):
        """A compose `container_name:` rename leaves the helper start/stop-ing a
        name that does not exist, and its own logs then claim a mode it did not set."""
        # Read the DEFAULTS out of the source: the autouse fixture in this file
        # rebinds h.RERANKER/h.EMBEDDER to short names, and a compose contract is
        # about what the helper does when the variable is unset.
        defaults = dict(re.findall(r'(RERANKER|EMBEDDER) = os\.getenv\("[A-Z_]+", "([^"]+)"\)', self.HELPER_SRC))
        assert set(defaults) == {"RERANKER", "EMBEDDER"}, defaults
        names = set(re.findall(r"container_name:\s*(\S+)", self.COMPOSE))
        for var, default in defaults.items():
            assert default in names, (
                f"the helper's {var} default {default!r} is not a container compose creates "
                f"({sorted(n for n in names if 'rerank' in n or 'embed' in n)})")
        documented = dict(re.findall(r"^#?(RERANKER_CONTAINER|EMBEDDER_CONTAINER)=(\S+)",
                                     self.ENV_EXAMPLE, re.M))
        assert documented.get("RERANKER_CONTAINER") == defaults["RERANKER"], documented
        assert documented.get("EMBEDDER_CONTAINER") == defaults["EMBEDDER"], documented

class TestAnUnreadableAnswerStaysUnreadable:
    """P14 §E (typing pass): every reader here used to hand back whatever JSON decoded,
    including a bare scalar. A JSON `null` from the daemon reached
    `containers = _docker_req(...) or []` and read as ZERO CONTAINERS RUNNING — the §B6
    shape (a mode derived from a read that never happened) arriving from a different
    direction. Same for a scalar from Studio, which callers index as a mapping."""

    @staticmethod
    def _body(body: bytes):
        class _Resp:
            status = 200

            def read(self) -> bytes:
                return body

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _Resp()

    def test_a_scalar_studio_answer_is_named_not_indexed(self, monkeypatch):
        import urllib.request as _ur
        monkeypatch.setattr(_ur, "urlopen", lambda req, timeout=None: self._body(b"null"))
        with pytest.raises(RuntimeError, match="expected a JSON object or array"):
            h._req("http://studio/api/inference/images/status")

    def test_a_scalar_daemon_answer_is_an_api_error_not_an_empty_container_list(self, monkeypatch):
        class _Conn:
            def request(self, *a) -> None: pass

            def getresponse(self):
                class _R:
                    status = 200
                    def read(self) -> bytes: return b"null"
                return _R()

            def close(self) -> None: pass

        monkeypatch.setattr(h, "_UnixHTTPConnection", lambda *a: _Conn())
        with pytest.raises(h.DockerAPIError, match="not a JSON object or array"):
            h._docker_req("/containers/humbel-embedder/json")

    def test_a_list_answer_is_still_the_normal_containers_reply(self, monkeypatch):
        """The Docker API answers /containers/json with an ARRAY — that is not a failure
        and must not become one."""
        class _Conn:
            def request(self, *a) -> None: pass

            def getresponse(self):
                class _R:
                    status = 200
                    def read(self) -> bytes:
                        return b'[{"State": {"Running": true}}]'
                return _R()

            def close(self) -> None: pass

        monkeypatch.setattr(h, "_UnixHTTPConnection", lambda *a: _Conn())
        assert h._docker_req("/containers/json") == [{"State": {"Running": True}}]

    def test_docker_running_reports_false_for_a_non_object_inspect(self, monkeypatch):
        monkeypatch.setattr(h, "_docker_req", lambda *a, **k: [])
        # the autouse fixture stubs _docker_running itself; this test is about the real one
        assert _REAL_DOCKER_RUNNING("humbel-reranker") is False

    def test_docker_running_reports_false_when_the_state_block_is_not_an_object(self, monkeypatch):
        monkeypatch.setattr(h, "_docker_req", lambda *a, **k: {"State": "running"})
        assert _REAL_DOCKER_RUNNING("humbel-reranker") is False

    def test_a_real_state_block_still_reads_running(self, monkeypatch):
        monkeypatch.setattr(h, "_docker_req",
                            lambda *a, **k: {"State": {"Running": True}})
        assert _REAL_DOCKER_RUNNING("humbel-reranker") is True


class TestTheDaemonClaimIsReadable:
    """The unreachable-daemon log line used to print `DAEMON[1]` — a socket path or a
    ParseResult depending on the branch, which reads as noise in an operator's log."""

    def test_unix_transport_describes_the_socket(self):
        d = h._Daemon("unix", path="/var/run/docker.sock")
        assert d.describe() == "/var/run/docker.sock"

    def test_tcp_transport_describes_host_and_scheme(self):
        d = h._Daemon("tcp", host="127.0.0.1", port=2375, scheme="http")
        assert d.describe() == "http://127.0.0.1"

    def test_the_unreachable_log_says_which_transport_failed(self, monkeypatch, caplog, tmp_path):
        path = str(tmp_path / "absent.sock")
        monkeypatch.setattr(h, "DAEMON", h._Daemon("unix", path=path))
        monkeypatch.setattr(h, "_daemon_reachable", _REAL_DAEMON_REACHABLE)
        with caplog.at_level(logging.ERROR, logger="gpu-switch"):
            h._daemon_reachable()
        assert any("docker daemon unreachable via" in m and path in m
                   for m in caplog.messages), caplog.messages

    def test_the_http_access_log_is_a_log_line_not_stderr(self, caplog):
        """BaseHTTPRequestHandler writes to stderr by default; this helper is a container,
        and its request log belongs in the service log."""
        handler = h.Handler.__new__(h.Handler)
        with caplog.at_level(logging.DEBUG, logger="gpu-switch"):
            handler.log_message("GET %s", "/mode")
        assert any("http GET /mode" in r.getMessage() for r in caplog.records), caplog.text
