"""scripts/gpu_switch_helper.py — the gpu-switch service internals.

Hermetic: the docker daemon and the Studio API are mocked at the module's
helper-function level. What is under test is the SWITCH LOGIC itself:
  * mode is DERIVED from live container state (no stale memory after a
    helper restart),
  * an image-mode switch is REFUSED before tearing RAG down when the image
    backend is unreachable (the 4070 must never end up with both services
    stopped by a failed switch),
  * GET /mode state reporting stays alive even when Studio is down.
"""
from __future__ import annotations

import io
import json
import logging
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_switch_helper as h  # noqa: E402

_REAL_DOCKER = h._docker                  # the autouse fixture monkeypatches h._docker
_REAL_DAEMON_REACHABLE = h._daemon_reachable
# The autouse fixture stubs both model-load calls out; the load-wait tests
# need the real one.
_REAL_LOAD_IMAGE_MODEL = h._load_image_model  # ... and so does it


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

    def fake_status():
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
        assert h._resolve_daemon() == ("unix", "/var/run/docker.sock")

    def test_resolve_daemon_ignores_windows_npipe(self, monkeypatch):
        monkeypatch.setenv("DOCKER_HOST", "npipe:////./pipe/docker_engine")
        assert h._resolve_daemon() == ("unix", "/var/run/docker.sock")

    def test_resolve_daemon_honours_unix_and_http(self, monkeypatch):
        monkeypatch.setenv("DOCKER_HOST", "unix:///run/custom.sock")
        assert h._resolve_daemon() == ("unix", "/run/custom.sock")
        monkeypatch.setenv("DOCKER_HOST", "http://dhost:2375")
        kind, target = h._resolve_daemon()
        assert kind == "tcp" and (target.hostname, target.port) == ("dhost", 2375)

    def test_docker_req_over_a_real_unix_socket(self, monkeypatch, tmp_path):
        """End-to-end transport proof: real AF_UNIX listener + the helper's
        _docker_req against it (no mocks)."""
        import json as _json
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
        monkeypatch.setattr(h, "DAEMON", ("unix", path))
        assert h._docker_req("/_ping") == {"APIVersion": "1.45"}
        srv.close()

    def test_plain_text_ping_body_is_not_a_failure(self, monkeypatch, tmp_path):
        """Live 2026-11-09 regression: the real daemon answers /_ping with
        text/plain 'OK'. The JSON-only reader raised JSONDecodeError, so
        _daemon_reachable() reported a HEALTHY daemon as unreachable and switch()
        refused everything — docker_ok:false while container lookups worked.
        A 2xx body must count as reachable whatever its content type."""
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
        monkeypatch.setattr(h, "DAEMON", ("unix", path))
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
