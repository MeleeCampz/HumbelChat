#!/usr/bin/env python3
"""gpu_switch_helper.py — GPU mode switch service (GPU-split 2026-11).

Owns the mode of the 4070 Ti SUPER (GPU 0). Two modes, ONE at a time:

  "rag"    reranker-llama + embedder-llama running on GPU 0 (default state)
  "image"  those containers stopped, the Studio diffusion model loaded on
           GPU 0 (~12.5 GiB measured at Q4_K_M)

The 5070 (chat / Strata) is NEVER touched by anything in here.

Runs as the compose service "gpu-switch": it talks to the Docker daemon via
the mounted socket (sibling containers by name) and to Unsloth Studio's
management API on the host. Pure stdlib (urllib + http.server) — nothing to
install.

HTTP API (loopback/docker-network only — no auth, never publish to the LAN):

  GET  /mode   -> {"mode": "rag"|"image", "rag": {"reranker_running": bool,
                 "embedder_running": bool}, "image_loaded": bool,
                 "image_status_error": true  (only when Studio is unreachable)}
  POST /mode   {"mode": "rag"|"image"} -> {"ok": true, "mode": ..., "detail": "..."}
               refused switch -> 200 with detail starting "refused:"
               hard failure  -> 500 {"ok": false, "mode": ..., "error": "..."}

Run: compose owns this service — `docker compose up -d gpu-switch` (its command is
`python /app/scripts/gpu_switch_helper.py`, and ./scripts is mounted read-only into
it, so edits apply on the next restart, unlike every other script in here). The
manual CLI twin is `bash scripts/gpu_switch.sh status|image|rag`, which prefers this
helper and falls back to raw docker compose when it is down. Running it by hand on
the host works (`python3 scripts/gpu_switch_helper.py`) but you then supply
DOCKER_SOCKET/DOCKER_HOST and Studio reachability yourself, and the port it opens has
NO AUTH — keep it on loopback, never 0.0.0.0.

Both switches are IDEMPOTENT: asking for the mode you are already in no-ops.
The bot (bot_core/images.py) calls this around every generation via
GPU_SWITCH_URL. scripts/gpu_switch.sh is the manual CLI twin (it prefers this
helper and falls back to raw docker compose if the helper is down).

Env (the compose service mounts the repo .env, so the bot's image variables
are the single source of truth; a helper-only var can still override):
  RERANKER_CONTAINER / EMBEDDER_CONTAINER  names (default humbelchat-reranker-llama / humbelchat-embedder-llama)
  DOCKER_SOCKET        daemon unix socket path (default /var/run/docker.sock;
                       DOCKER_HOST unix://... or http(s)://... also honoured,
                       npipe:/tcp:// ignored with a warning)
  STUDIO_URL           explicit Studio base (wins over the chain below)
  IMAGE_INFER_URL      Studio OpenAI base (…/v1) — management endpoints are
                       derived by stripping the /v1 suffix
  INFER_URL            fallback (chat backend) if IMAGE_INFER_URL is unset
  IMAGE_INFER_API_KEY  bearer key (falls back to INFER_API_KEY)
  IMAGE_MODEL          Studio model path  (e.g. unsloth/Qwen-Image-2.1-Turbo-GGUF)
  IMAGE_GGUF_FILENAME  GGUF file inside that repo
  IMAGE_GPU_IDS        space/comma separated GPU ids for the load (default "0")
  IMAGE_LOAD_TIMEOUT_S image load readiness deadline (default 300)
  HEALTH_TIMEOUT_S     rag container health deadline (default 120)
  STATUS_FAILURE_LIMIT is a code constant (3): consecutive unreadable
                       images/status reads abort a load wait rather than polling
                       for the whole IMAGE_LOAD_TIMEOUT_S with the card held
  PORT                 listen port for the HTTP API (default 8080 inside the
                       container; compose publishes 127.0.0.1:HOST_GPU_SWITCH_PORT)
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
from typing import Any, NamedTuple
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] gpu-switch: %(message)s")
log = logging.getLogger("gpu-switch")

def _env_url(name: str, fallback_name: str, default: str) -> str:
    """URL env with fallback chain, mirroring config/settings.py's rule: the
    image backend falls back to the chat backend, then to the host default.
    Only the /v1 OpenAI suffix is stripped — never a trailing path segment."""
    raw = (os.getenv(name) or os.getenv(fallback_name) or default).strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    return raw.rstrip("/")


RERANKER = os.getenv("RERANKER_CONTAINER", "humbelchat-reranker-llama")
EMBEDDER = os.getenv("EMBEDDER_CONTAINER", "humbelchat-embedder-llama")


def _resolve_studio_url() -> str:
    """STUDIO_URL (explicit helper override) wins, else the bot's image-backend
    chain: IMAGE_INFER_URL → INFER_URL → host default."""
    override = os.getenv("STUDIO_URL", "").strip().rstrip("/")
    if override:
        return override
    return _env_url("IMAGE_INFER_URL", "INFER_URL", "http://host.docker.internal:8888")


STUDIO_URL = _resolve_studio_url()
STUDIO_API_KEY = os.getenv("IMAGE_INFER_API_KEY") or os.getenv("INFER_API_KEY", "")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "")
IMAGE_GGUF_FILENAME = os.getenv("IMAGE_GGUF_FILENAME", "")
def _parse_gpu_ids(raw: str) -> list[int]:
    """IMAGE_GPU_IDS, said out loud when it is not what it looks like.

    The old comprehension dropped every non-numeric token in silence: a typo like
    `IMAGE_GPU_IDS="0, x"` quietly became GPU 0. Worse, this service is defined by
    AGENTS.md as the owner of the RAG card (GPU 0) while GPU 1 is chat-only and
    "NEVER touched" — an id other than 0 is accepted (an operator may genuinely
    re-map the cards) but it is the one setting in this file that could put the
    diffusion model on the chat card, so it is named at startup instead of silently
    obeyed.
    """
    ids: list[int] = []
    junk: list[str] = []
    for p in (raw or "").replace(",", " ").split():
        if p.lstrip("-").isdigit():
            ids.append(int(p))
        else:
            junk.append(p)
    if junk:
        log.warning("IMAGE_GPU_IDS=%r: ignoring non-numeric token(s) %s — loading on GPU %s",
                    raw, junk, ids or [0])
    ids = ids or [0]
    if any(g != 0 for g in ids):
        log.warning("IMAGE_GPU_IDS=%r loads the diffusion model on GPU %s. This service owns "
                    "the RAG card (GPU 0) and GPU 1 is chat (Strata) per AGENTS.md — verify "
                    "that this is intended, it is the one setting here that can put image gen "
                    "on the chat card", raw, ids)
    return ids


IMAGE_GPU_IDS = _parse_gpu_ids(os.getenv("IMAGE_GPU_IDS", "0"))
LOAD_TIMEOUT_S = float(os.getenv("IMAGE_LOAD_TIMEOUT_S", "300"))
HEALTH_TIMEOUT_S = float(os.getenv("HEALTH_TIMEOUT_S", "120"))
DOCKER_SOCK_PATH = os.getenv("DOCKER_SOCKET", "/var/run/docker.sock")

#: How many consecutive unreadable images/status reads abort a load wait.
#: A Studio that cannot answer at all must fail the switch fast — every second
#: spent polling is a second the 4070 is held out of rag mode with the reranker
#: and embedder stopped (AGENTS.md: no half-switched card).
_STATUS_FAILURE_LIMIT = 3


class _UnixHTTPConnection(http.client.HTTPConnection):
    """http.client over an AF_UNIX socket (the mounted /var/run/docker.sock).
    urllib has NO unix transport: a plain urllib call to "http://localhost"
    goes to TCP port 80 and fails with ECONNREFUSED. That was the 2026-11-05
    live incident — every daemon call was refused, _docker_running silently
    reported every container as stopped, and mode was misderived as "image"
    while the RAG containers were actually running."""

    def __init__(self, sock_path: str, timeout: float) -> None:
        super().__init__("dockerd", timeout=timeout)
        self._sock_path = sock_path

    def connect(self) -> None:
        # Explicit AF_UNIX (not socket.create_connection(str)) — that form
        # only accepts path strings on some Python versions (3.14 unpacks the
        # str as (host, port) and raises). Production is 3.12; keep it proof.
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._sock_path)
        except BaseException:
            sock.close()
            raise
        self.sock = sock


class _Daemon(NamedTuple):
    """The resolved Docker transport: exactly one shape is filled, by `kind`."""

    kind: str                 # "unix" | "tcp"
    path: str = ""            # unix socket path
    host: str = ""            # tcp host
    port: int = 0             # tcp port (0 = derive from scheme at connect time)
    scheme: str = ""

    def describe(self) -> str:
        return self.path if self.kind == "unix" else f"{self.scheme}://{self.host}"


def _resolve_daemon() -> _Daemon:
    """Docker daemon endpoint as (kind, target). The compose service mounts
    /var/run/docker.sock, so the DEFAULT is that unix socket. An inherited
    DOCKER_HOST is honoured only when usable in here: unix://... -> that
    socket, http(s)://... -> TCP. Windows npipe: and bare tcp:// are useless
    from inside the container — warn and keep the mounted socket."""
    raw = (os.getenv("DOCKER_HOST") or "").strip().rstrip("/")
    if raw.startswith("unix://"):
        return _Daemon("unix", path=raw[len("unix://"):])
    if raw.startswith("http://") or raw.startswith("https://"):
        parsed = urllib.parse.urlparse(raw)
        return _Daemon("tcp", host=parsed.hostname or "", port=parsed.port or 0,
                       scheme=parsed.scheme)
    if raw:
        log.warning("DOCKER_HOST %r not usable from inside the helper "
                    "(no npipe/raw-tcp support) — using the mounted socket %s",
                    raw, DOCKER_SOCK_PATH)
    return _Daemon("unix", path=DOCKER_SOCK_PATH)


DAEMON = _resolve_daemon()


class DockerAPIError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"docker API HTTP {status}: {body}")
        self.status = status
        self.body = body


def _docker_req(path: str, method: str = "GET",
                 timeout: float = 30.0) -> list[Any] | dict[str, Any]:
    """One Docker daemon API call over the resolved transport."""
    if DAEMON.kind == "unix":
        conn: http.client.HTTPConnection = _UnixHTTPConnection(DAEMON.path, timeout)
    else:
        port = DAEMON.port or (443 if DAEMON.scheme == "https" else 2375)
        conn = http.client.HTTPConnection(DAEMON.host, port, timeout=timeout)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status >= 400:
            raise DockerAPIError(resp.status, raw.decode(errors="replace")[:200])
        try:
            parsed = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            # Docker's /_ping answers text/plain "OK", NOT JSON. A JSON-only
            # reader turned a perfectly healthy daemon into "unreachable" and
            # refused EVERY switch (live 2026-11-09: docker_ok false while the
            # container lookups — which really are JSON — read fine).
            # A 2xx/3xx body is a success regardless of its content type.
            return {"raw": raw.decode(errors="replace")[:200]}
        if isinstance(parsed, (list, dict)):
            return parsed
        # A 2xx body that is valid JSON but a bare scalar (null, a number, a string)
        # used to flow straight to callers that read the result as a sequence —
        # `containers = _docker_req(...) or []` turned a JSON `null` into "zero
        # containers running", which is the §B6 shape (a mode derived from a read
        # that never happened) (P14 §E).
        raise DockerAPIError(resp.status, f"daemon answered {type(parsed).__name__}, not a JSON object or array")
    finally:
        conn.close()


def _daemon_reachable() -> bool:
    """Fail LOUD: with the daemon unreachable, container-state checks would
    silently mean "everything stopped" and mode derivation would lie (the
    exact 2026-11-05 failure). Switches refuse instead of acting on lies."""
    try:
        # Non-JSON body is fine (see _docker_req): "OK" text is a good daemon.
        _docker_req("/_ping", timeout=10)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("docker daemon unreachable via %s: %s", DAEMON.describe(), e)
        return False

_lock = threading.Lock()          # switches are serialized (one at a time)


# ── tiny HTTP helpers ─────────────────────────────────────────────────────

def _req(url: str, method: str = "GET", body: dict[str, Any] | None = None,
         headers: dict[str, str] | None = None, timeout: float = 30.0,
         require_json: bool = False) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        raw = resp.read()
    try:
        parsed = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        if not require_json:
            return {}
        # P13 §B3. A JSON-optional reader turned a 200-that-is-not-JSON into
        # "no information", and the image-load poll read that as "not loaded"
        # for the whole IMAGE_LOAD_TIMEOUT_S (default 300 s) INSIDE the switch
        # lock — the failure the operator finally saw was "image model not
        # ready within 300s", never "Studio answered HTML", which is what a
        # proxy in front of Studio or a half-started container actually means.
        # Same defect class as bot_core/image_backend._json_reply (P11 §D).
        raise RuntimeError(
            f"{url} -> HTTP {status} answered non-JSON: {raw[:160].decode(errors='replace')}")
    if require_json and not isinstance(parsed, dict):
        raise RuntimeError(
            f"{url} -> HTTP {status} answered {type(parsed).__name__}, expected a JSON object")
    if not isinstance(parsed, (dict, list)):
        # Same class as the paragraph above, for the JSON-optional reader: a scalar
        # body is not "no information", it is an unreadable answer, and callers index
        # what they get (P14 §E).
        raise RuntimeError(
            f"{url} -> HTTP {status} answered {type(parsed).__name__}, expected a JSON object or array")
    return parsed


# ── docker (sibling containers via the mounted socket) ────────────────────

def _docker(name: str, action: str) -> None:
    """start|stop a sibling container. 409 'already started' / 404-on-stop
    are tolerated — switches must be idempotent."""
    try:
        _docker_req(f"/containers/{name}/{action}", "POST", timeout=60)
        log.info("docker %s %s", action, name)
    except DockerAPIError as e:
        if e.status == 409:
            log.info("docker %s %s: already in state (HTTP 409)", action, name)
            return
        if action == "stop" and e.status == 404:
            log.info("docker stop %s: not running (HTTP 404)", name)
            return
        if action == "start" and e.status == 404:
            # A missing container is NOT an idempotency state — it means a
            # wrong container name or a compose service that was never
            # created. Fail loudly instead of reporting a bogus rag mode.
            raise RuntimeError(
                "docker start " + name + ": container not found — check "
                "RERANKER_CONTAINER/EMBEDDER_CONTAINER + compose project "
                "prefix and whether the container exists: " + e.body)
        raise


def _docker_running(name: str) -> bool:
    try:
        info = _docker_req(f"/containers/{name}/json", timeout=15)
        if not isinstance(info, dict):
            # /containers/{id}/json answers an object; anything else is an unreadable
            # answer, and "not running" is the same verdict the except below gives (P14 §E).
            return False
        state = info.get("State") or {}
        return bool(state.get("Running")) if isinstance(state, dict) else False
    except Exception:  # noqa: BLE001 — unreachable counts as "not running";
        # switch() pre-checks _daemon_reachable(), so a lying mode can't act.
        return False


def _healthy(name: str, port: int = 8080) -> bool:
    """Poll the llama.cpp server's own /v1/models over the compose network."""
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            _req(f"http://{name}:{port}/v1/models", timeout=3)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return False


# ── Studio (image model) ──────────────────────────────────────────────────

def _studio_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {STUDIO_API_KEY}"} if STUDIO_API_KEY else {}


def _studio(path: str, method: str = "GET", body: dict[str, Any] | None = None,
            timeout: float = 60.0) -> Any:
    return _req(f"{STUDIO_URL}{path}", method, body, _studio_headers(), timeout,
                require_json=True)


def _image_status(strict: bool = False) -> dict[str, Any]:
    """Studio images/status — RESILIENT: {} when the backend is unreachable
    (callers decide; a down Studio must not crash GET /mode).

    `strict=True` is the load-poll's view: there, "no answer" has to stay an
    error so the waiter can count it and fail fast instead of reading silence
    as "not loaded" for the whole load deadline."""
    try:
        reply = _studio("/api/inference/images/status")
        if not isinstance(reply, dict):
            # Callers index this (`.get("loaded")`); a list or scalar is an unreadable
            # answer, not a status (P14 §E).
            raise RuntimeError(
                f"images/status answered {type(reply).__name__}, expected a JSON object")
        return reply
    except Exception as e:  # noqa: BLE001
        log.warning("images/status failed: %s", e)
        if strict:
            raise
        return {}


def _load_image_model() -> None:
    if not IMAGE_MODEL:
        raise RuntimeError("IMAGE_MODEL not configured for the gpu-switch helper")
    if _image_status().get("loaded"):
        return
    payload = {"model_path": IMAGE_MODEL, "model_kind": "gguf",
               "gguf_filename": IMAGE_GGUF_FILENAME, "gpu_ids": IMAGE_GPU_IDS}
    log.info("loading image model %s on GPU %s", IMAGE_MODEL, IMAGE_GPU_IDS)
    try:
        _studio("/api/inference/images/load", "POST", payload, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code != 409:  # 409 = a load is already in progress -> just poll
            # `e.read()` only works when the error carries a readable body. An
            # HTTPError built without one (or with the body already consumed)
            # would turn a named load failure into an AttributeError, which the
            # handler reports as a 500 with no useful text.
            try:
                detail = e.read().decode(errors="replace")[:200]
            except Exception:  # noqa: BLE001
                detail = str(e)
            raise RuntimeError(f"images/load -> HTTP {e.code}: {detail}")
        log.info("image load already in progress — polling for ready")
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    unreadable = 0
    while time.monotonic() < deadline:
        time.sleep(10)
        try:
            st = _image_status(strict=True)
        except Exception as e:  # noqa: BLE001 — counted, not swallowed
            unreadable += 1
            log.warning("images/status unreadable while waiting for the load "
                        "(%d/%d): %s", unreadable, _STATUS_FAILURE_LIMIT, e)
            if unreadable >= _STATUS_FAILURE_LIMIT:
                raise RuntimeError(
                    f"Studio is not answering images/status during the load "
                    f"({unreadable} attempts): {e}")
            continue
        unreadable = 0
        if st.get("loaded"):
            return
    raise RuntimeError(f"image model not ready within {LOAD_TIMEOUT_S:.0f}s")


def _unload_image_model() -> None:
    try:
        if _image_status().get("loaded"):
            _studio("/api/inference/images/unload", "POST", {}, timeout=120)
    except Exception as e:  # noqa: BLE001 — best-effort; containers can start anyway
        log.warning("image unload failed (continuing): %s", e)


# ── mode switches ─────────────────────────────────────────────────────────

def _rag_running() -> tuple[bool, bool]:
    """(reranker_running, embedder_running), read ONCE per request.

    P13 §B5: `state()` used to call `_docker_running` three times (twice through
    `_current_mode()`) and `switch()` two more, so one `GET /mode` cost five
    daemon round trips — serialized behind the same lock the compose healthcheck
    probes every 30 s, and each round trip is a request that can time out during
    a live switch. One read per request, same answers.
    """
    return _docker_running(RERANKER), _docker_running(EMBEDDER)


def _current_mode() -> str:
    """Mode is DERIVED from live container state, never remembered across
    restarts: the helper restarting while the RAG containers are stopped must
    not report a stale "rag" mode (which would make the bot no-op its own
    switch and paint against a half-set card)."""
    rer, emb = _rag_running()
    return "rag" if (rer or emb) else "image"


def _backend_reachable() -> bool:
    """Is the Studio image backend answering (or the model already resident)?
    Used to refuse an image-mode switch BEFORE tearing RAG down."""
    try:
        _studio("/api/inference/images/status", timeout=15)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("image backend unreachable: %s", e)
        return False


def switch(mode: str) -> str:
    if mode not in ("rag", "image"):
        raise ValueError(f"unknown mode {mode!r}")
    if not _daemon_reachable():
        raise RuntimeError(
            "docker daemon unreachable — refusing to switch (container state "
            "would be unknowable; check the docker.sock mount on this service)")
    current = _current_mode()
    if current == mode:
        return f"already in {mode} mode"
    if mode == "image":
        # Never enter the destructive part (stopping RAG) unless the image
        # backend can actually take the card — otherwise the 4070 lands in a
        # half-switched state with BOTH services down. Containers already
        # stopped (manual gpu_switch.sh overlap) skip the precheck so a
        # recovery attempt can still proceed.
        rer_live, emb_live = _rag_running()
        if (rer_live or emb_live) and not _backend_reachable():
            return ("refused: image backend unreachable — staying in rag mode "
                    f"(check Studio at {STUDIO_URL})")
        _docker(RERANKER, "stop")
        _docker(EMBEDDER, "stop")
        _load_image_model()      # raises -> HTTP 500 to the bot, stays image-side
        return "reranker+embedder stopped, image model resident on GPU 0"
    # -> rag
    _unload_image_model()
    _docker(RERANKER, "start")
    _docker(EMBEDDER, "start")
    ok_r = _healthy(RERANKER)
    ok_e = _healthy(EMBEDDER)
    if not (ok_r and ok_e):
        return "rag mode restored BUT health check failed (check docker logs)"
    return "reranker+embedder healthy on GPU 0"


def state() -> dict[str, Any]:
    docker_ok = _daemon_reachable()      # read FIRST: it decides whether the
    # mode below is a measurement or a guess (see the mode_known note).
    rer_running, emb_running = _rag_running()
    st = _image_status()
    out = {
        "mode": "rag" if (rer_running or emb_running) else "image",
        "docker_ok": docker_ok,
        "rag": {"reranker_running": rer_running,
                "embedder_running": emb_running},
        "image_loaded": bool(st.get("loaded")),
    }
    if not st:
        out["image_status_error"] = True  # Studio down / unreachable
    if not docker_ok:
        # The mode claim here is DERIVED FROM READS THAT ALL FAILED: every
        # _docker_running swallowed its own failure and answered False, so an
        # unreachable daemon reports mode="image" with both sidecars "stopped".
        # switch() refuses in that state (it pre-checks the daemon), but GET /mode
        # has no such guard, and bot_core/image_backend.ensure_image_mode used to
        # read `mode` alone: a broken docker.sock mount made it skip its own switch
        # and tell retrieval the card was image-side. `docker_ok` has been in this
        # payload since the 2026-11-05 incident and NOTHING read it — the mode
        # string stays as it was (gpu_switch.sh and the bot both parse it) and the
        # uncertainty is now consumed instead of being silently believed.
        log.error("GET /mode reporting mode=%s while the docker daemon is unreachable — "
                  "this is not a measurement; check the docker.sock mount on this service",
                  out["mode"])
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 — http.server API
        if self.path != "/mode":
            return self._send(404, {"error": "unknown path"})
        try:
            with _lock:
                self._send(200, state())
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": str(e)[:200]})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/mode":
            return self._send(404, {"error": "unknown path"})
        # P13 §B1/§B2. The old parser read `.get("mode")` off whatever JSON came
        # back and caught only json.JSONDecodeError. A body that is valid JSON
        # but not an object — `"image"`, `null`, `["rag"]` (a hand-run curl, a
        # proxy rewriting the body, a stale client) — raised AttributeError
        # INSIDE the handler, above every `except`: http.server printed a
        # traceback and closed the connection with NO response, and the bot
        # reported the helper as "unreachable at <url>" when it was up and
        # answering. A missing or non-string mode became a 500 with a traceback
        # for what is a bad request.
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except (json.JSONDecodeError, ValueError) as e:
            return self._send(400, {"error": f"invalid JSON body: {e}"[:200]})
        if not isinstance(body, dict):
            return self._send(400, {"error": f"body must be a JSON object "
                                             f"({{'mode': 'rag'|'image'}}), got "
                                             f"{type(body).__name__}"})
        mode = body.get("mode")
        if mode not in ("rag", "image"):
            return self._send(400, {"error": f"mode must be 'rag' or 'image', got {mode!r}"})
        try:
            with _lock:
                detail = switch(mode)
            self._send(200, {"ok": True, "mode": _current_mode(), "detail": detail})
        except Exception as e:  # noqa: BLE001
            log.error("switch to %s failed: %s", mode, e, exc_info=True)
            self._send(500, {"ok": False, "mode": _current_mode(),
                             "error": str(e)[:300]})

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet the default access log
        log.debug("http " + fmt, *args)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    log.info("gpu-switch helper listening on :%d (mode=%s, studio=%s, image=%s)",
             port, _current_mode(), STUDIO_URL, IMAGE_MODEL or "-")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
