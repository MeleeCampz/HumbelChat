"""Shared pytest fixtures for discord-ai-bot tests.

Provides:
  ix                   -- fixture that creates a mock Interaction (async-compatible)
  temp_kb_dir          -- temporary KB directory with test files
  temp_characters_file -- temporary characters.json file
"""
from __future__ import annotations


import json
import os
import pathlib
import tempfile
from unittest.mock import MagicMock, AsyncMock

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """`--update-goldens` rewrites tests/golden/*.txt (the frozen prompt wording).

    A golden file only means something if accepting a new one is a deliberate,
    reviewable act: the flag is the act, and the diff is the review.
    """
    parser.addoption("--update-goldens", action="store_true", default=False,
                     help="rewrite the committed golden files (prompts, snapshots)")

# Prevent main.py from attaching production log-file handlers when the test
# suite imports it (code review §1.10). Must be set before `import main`.
os.environ["BOT_NO_LOG_FILES"] = "1"
#
# main.py also runs load_dotenv() at import time, and .env sets
# KB_PATH=./data/knowledge (a Docker-relative path). load_dotenv() does not
# override pre-existing variables, so pinning the absolute repo default here
# keeps os.environ clean: tests that re-import config.settings
# (importlib.reload in test_p5_streaming / test_path_resolution) must never
# observe a relative KB_PATH.
os.environ["KB_PATH"] = str(pathlib.Path(__file__).resolve().parent.parent / "data" / "knowledge")
#
# Same hazard for the reranker: the host .env sets RERANK_MODE=http +
# RERANK_API_BASE (TEI on GPU 1). If main.py's load_dotenv() runs before a
# config.settings re-import, tests would silently switch to HTTP mode and make
# real network calls. Pin both so tests always observe the in-process local
# default unless they monkeypatch them explicitly.
os.environ["RERANK_MODE"] = "local"
os.environ["RERANK_API_BASE"] = ""
#
# AI turn logger: config.settings reads AI_TURN_LOG_DIR at import time
# (default: logs/ai_turns relative to CWD). Without this pin, any test that
# exercises an /ai code path writes real JSON records into the repo's live
# log directory — 69 fixture "hello" turns leaked in on 2026-10-24 exactly
# this way. Point it at a throwaway dir for the whole session; tests that
# assert logging behaviour (test_turn_logger.py) stub their own tmp_path.
os.environ["AI_TURN_LOG_DIR"] = tempfile.mkdtemp(prefix="ai_turns_test_")
# The 2026-10-15 reranker swap added two more .env vars with the same hazard:
# a reload bakes RERANK_API_FORMAT=jina / RERANK_INSTRUCT into config.settings
# and later TEI-format tests then see jina payloads (KeyError 'texts').
os.environ["RERANK_API_FORMAT"] = "tei"
os.environ["RERANK_INSTRUCT"] = ""
# Same hazard for the Qwen3-Embedding query-side instruct: .env sets it for the
# host deployment, but tests must observe the empty (off) default unless a test
# sets it explicitly (test_query_instruct::test_query_plain_by_default et al.).
os.environ["EMBED_QUERY_INSTRUCT"] = ""
#
# Same hazard for the agent-mode gate: .env sets RAG_AGENT_MODE=always for the
# host deployment. The autouse fixture's `import main` runs load_dotenv(), and
# test_p5_streaming / test_path_resolution then importlib.reload(config.settings)
# — baking "always" into the module for every LATER test, so ask_ai tests
# (test_reasoning_effort, test_turn_logger, ...) silently took the agent loop and
# failed. Pin the off default; per-test overrides go through monkeypatch on the
# module attribute (test_agent_trigger), which this does not disturb.
os.environ["RAG_AGENT_MODE"] = "off"
# Same hazard for the per-task reasoning-effort knobs: .env sets
# AI_REASONING_EFFORT=low / SUMMARY_REASONING_EFFORT=low for the host
# deployment, but the call-site tests assert the UNSET defaults (thinking-off
# payloads) unless they set the env var explicitly. Pin all four empty so a
# reload after main's load_dotenv() can't bake the host values in.
for _var in ("AI_REASONING_EFFORT", "SUMMARY_REASONING_EFFORT",
             "RECAP_REASONING_EFFORT", "MERGE_LOG_REASONING_EFFORT"):
    os.environ[_var] = ""
#
# The inference endpoints themselves (P12 §C1). These were not pinned at all, so
# whichever host a test happened to point them at became the endpoint every
# LATER test saw: measured, tests/test_kb_vector_index.py's "failsoft" test spent
# 10.8 s of wall clock in four real HTTP attempts to a live-looking host because
# an earlier file had repointed EMBED_URL, and 0.03 s when its own file ran
# alone. Pin them to a port nothing listens on, so a test that reaches an
# endpoint at all fails fast and loudly instead of paying a real round trip.
os.environ["INFER_URL"] = "http://127.0.0.1:1/v1"
os.environ["EMBED_URL"] = "http://127.0.0.1:1/v1"
os.environ["IMAGE_INFER_URL"] = ""
#
# The sidecar retry ladder costs 1.5 + 3.0 s per endpoint for a policy the
# failsoft/degradation tests are not measuring (P12 §C3). 0 here; the production
# default is pinned by name in tests/test_p12_test_infrastructure.py.
os.environ["RAG_SIDECAR_RETRY_BACKOFF_S"] = "0"
#
# Campaign-vault fixtures (tests/vault.py) re-exported here so any test file can
# ask for them by name: `vault`, `vault_profile`, `vault_sheet`,
# `vault_policy_note`. They SKIP, naming the file they wanted, when data/ is not
# present — see that module's docstring for why an unguarded vault test is worse
# than a skipped one. Imported AFTER every env pin above because importing the
# vault fixtures imports bot_core.images, and config.settings bakes KB_PATH at
# import time.
from tests.vault import (  # noqa: E402,F401
    vault,
    vault_policy_note,
    vault_profile,
    vault_sheet,
)

#
# NOTE: .env is intentionally NOT loaded here (a full load_dotenv() would
# leak KB_PATH/CHUNK_SIZE/etc. into every test and break the assumptions of
# tests that monkeypatch env explicitly).  A few modules bake env values at
# import time (config.settings.DEFAULT_MODEL from MODEL_NAME, mirroring
# production where main.py runs load_dotenv() first); tests must therefore
# read such constants as module attributes (``settings.DEFAULT_MODEL``) rather
# than binding them with ``from config.settings import DEFAULT_MODEL``, or
# results depend on test-file ordering.


@pytest.fixture(autouse=True)
def _reset_sidecar_circuits():
    """Circuit breakers (kb.embedder / kb.reranker) are process-global state.

    Tests that simulate connect failures deliberately TRIP them; without a
    reset the trip leaks into every later test and silently disables the
    dense leg / rerank stage there (review 2026-11 R2 added the breakers).
    """
    def _reset() -> None:
        try:
            from kb.embedder import reset_circuit_breaker
            reset_circuit_breaker()
        except Exception:
            pass
        try:
            from kb.reranker import reset_reranker_circuit_breaker
            reset_reranker_circuit_breaker()
        except Exception:
            pass
        try:
            # kb.retrievers' GPU-mode flag is global too — an images test that
            # enters an image window would otherwise disable the dense leg
            # for every later test.
            from kb.retrievers import set_gpu_mode
            set_gpu_mode("rag")
        except Exception:
            pass
    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _quiet_file_loggers():
    """Extra safety net: strip any file handlers the main import may have added."""
    import logging
    root = logging.getLogger()
    removed = [h for h in list(root.handlers) if isinstance(h, logging.FileHandler)]
    for h in removed:
        root.removeHandler(h)
        h.close()
    yield
    for h in removed:
        h.close()


@pytest.fixture(autouse=True)
def _disable_history_persistence(tmp_path, monkeypatch):
    """Keep tests from writing to (or reading from) the real history file."""
    monkeypatch.setenv("HISTORY_PERSIST_FILE", str(tmp_path / "history_test.json"))
    from bot_core import history as _h
    monkeypatch.setattr(_h, "_persist_path", None, raising=False)
    _h._chat_history.clear()
    _h._active_characters.clear()


@pytest.fixture(autouse=True)
def _disable_reminders_persistence(tmp_path, monkeypatch):
    """Keep reminder tests from writing to the real reminders file."""
    monkeypatch.setenv("REMINDERS_PERSIST_FILE", str(tmp_path / "reminders_test.json"))
    from bot_core import reminders as _r
    monkeypatch.setattr(_r, "_store_path", None, raising=False)
    _r._reminders.clear()
    _r._tasks.clear()
    _r._retry_tasks.clear()
    # Whatever lock state this module keeps, cleared — tolerant of a module
    # that has no such dict, so a regression check against older code reports a
    # failed behaviour rather than erroring every test in the file.
    for _name in ("_deliver_locks", "_deliver_lock_waiters"):
        _state = getattr(_r, _name, None)
        if _state is not None:
            _state.clear()


@pytest.fixture(autouse=True)
def _isolate_sessions(tmp_path, monkeypatch):
    """Keep session tests from writing to the real sessions file / KB.

    Points SESSIONS_PERSIST_FILE at a temp file and redirects the notes
    directory (via ``sessions.notes_dir``) into a temp dir so per-session
    markdown files never land in the real knowledge base.  config.settings
    itself is left untouched — path-resolution tests rely on its constants.
    """
    kb = tmp_path / "kb_sessions_test"
    kb.mkdir(exist_ok=True)
    monkeypatch.setenv("SESSIONS_PERSIST_FILE", str(tmp_path / "sessions_test.json"))
    from bot_core import sessions as _sess
    monkeypatch.setattr(_sess, "notes_dir", lambda: kb, raising=False)
    monkeypatch.setattr(_sess, "_store_path", None, raising=False)
    _sess._state["session"] = None
    _sess._state["last_ended"] = None
    _sess._state["last_start_at"] = None
    _sess._state["next_session_reminders"] = []
    # /end_session's in-flight claim (P5 §1) is module state too: a test that
    # abandoned a run mid-flight must not leave the next test's session claimed.
    _claims = getattr(_sess, "_end_in_flight", None)
    if isinstance(_claims, (set, list, dict)):
        _claims.clear()
    yield
    _claims = getattr(_sess, "_end_in_flight", None)
    if isinstance(_claims, (set, list, dict)):
        _claims.clear()


@pytest.fixture(autouse=True)
def _clear_model_list_cache():
    """ai_client caches the backend's model list (300 s TTL); keep tests
    hermetic by clearing it between tests."""
    try:
        from bot_core import ai_client
        ai_client._clear_model_list_cache()
    except Exception:
        pass
    yield


@pytest.fixture(autouse=True)
def _reset_kb_retrievers_singleton(monkeypatch):
    """Reset the vector-index singleton between tests.

    ``/reindex_kb`` now swaps a freshly built store into the module-level
    ``kb.retrievers._index_store`` singleton (P0 #1). Without this, a mock
    store swapped in by one test would leak into the RAG path of later tests.
    """
    try:
        from kb import retrievers as _r
    except Exception:
        return
    monkeypatch.setattr(_r, "_index_store", None, raising=False)
    monkeypatch.setattr(_r, "_kb_path_for_store", None, raising=False)
    monkeypatch.setattr(_r, "_index_init_lock", None, raising=False)


@pytest.fixture(autouse=True)
def _no_auto_index_on_upload(monkeypatch):
    """Keep /upload_kb tests from touching the real embedding backend.

    The upload handler now auto-indexes new documents via
    ``kb.retrievers.update_kb_document``; stub it out so tests stay fast and
    hermetic (no network, no repo-local index cache writes).
    """
    try:
        from kb import retrievers as _r
        monkeypatch.setattr(_r, "update_kb_document", AsyncMock(return_value=True), raising=False)
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _disable_backend_health_probe(monkeypatch):
    """Prevent tests from starting the background liveness probe."""
    monkeypatch.setenv("AI_HEALTH_CHECK_INTERVAL", "0")

    try:
        from bot_core import health
        monkeypatch.setattr(health, "AI_HEALTH_CHECK_INTERVAL", 0)
    except Exception:
        pass

    try:
        import main
        monkeypatch.setattr(main, "start_backend_health_probe", lambda bot=None: None)
    except Exception:
        pass


# The one address family a test may reach without saying so: loopback. A test
# that runs a local server binds one; a test that expects a backend to be DOWN
# gets an instant refusal. Anything else has to be opted into.
_LOOPBACK = ("localhost", "127.", "::1", "[::1]")


@pytest.fixture(autouse=True)
def _no_outside_network(request, monkeypatch):
    """Nothing in this suite may ask for a resource outside the machine.

    Found while measuring where the suite's wall-clock seconds go. Three things
    came out of it, all caught by the same probe:

    * `tests/test_command_regressions.py` fetched `http://example.com/…` for real — three
      tests whose assertions are about OUR redirect/size limits, decided by
      whatever a public web server answers.
    * `tests/test_kb_vector_index.py::…::test_query_with_embeddings_failsoft`
      spent 12.6 s in four real HTTP attempts to the configured embedding
      endpoint: it asserted `results == [] and q_emb == []`, which the failsoft
      branch returns whether the call hit a stub or a live backend, so the test
      cannot tell "the stub failed as installed" from "the network was reachable".
    * an image test whose GPU-switch calls were supposedly stubbed still opened a
      client and resolved a host.

    The guard sits on httpx's real transports, not on `socket`, so
    `httpx.MockTransport`, `httpx.ASGITransport` and in-process ASGI apps keep
    working untouched — they never resolve or connect. A test that genuinely
    means to talk to a live service marks itself `allow_network`.
    """
    if request.node.get_closest_marker("allow_network"):
        return
    import httpx

    def _checked(url) -> None:
        host = (getattr(url, "host", "") or "").strip().lower()
        if any(host == h or host.startswith(h) for h in _LOOPBACK):
            return
        raise AssertionError(
            f"network tripwire: {request.node.nodeid} asked {getattr(url, 'url', url)!r} "
            f"(host {host!r}). This suite is hermetic by promise — stub the transport, "
            "point it at loopback, or mark the test @pytest.mark.allow_network."
        )

    real_async = httpx.AsyncHTTPTransport.handle_async_request
    real_sync = httpx.HTTPTransport.handle_request

    async def _guard_async(self, request):
        _checked(request.url)
        return await real_async(self, request)

    def _guard_sync(self, request):
        _checked(request.url)
        return real_sync(self, request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _guard_async)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _guard_sync)

    # …and on name resolution itself. utils/url_fetch resolves the host it is
    # about to connect to (SSRF pinning — `_checked_connect_ip`, so a redirect
    # cannot hop to a link-local metadata address), which means a test that
    # stubs the httpx client still performs a REAL DNS lookup: measured, three
    # tests in tests/test_command_regressions.py resolved `example.com` while their
    # download was fully stubbed. Their assertions were being decided by a
    # public resolver.
    import socket

    real_lookup = socket.getaddrinfo

    def _guard_lookup(host, *args, **kwargs):
        h = (host.decode("idna", "ignore") if isinstance(host, bytes) else str(host or "")
             ).strip().lower()
        if any(h == x or h.startswith(x) for x in _LOOPBACK):
            return real_lookup(host, *args, **kwargs)
        raise AssertionError(
            f"network tripwire: {request.node.nodeid} resolved {host!r}. "
            "Stub the resolver (utils.url_fetch._checked_connect_ip) or mark the "
            "test @pytest.mark.allow_network."
        )

    monkeypatch.setattr(socket, "getaddrinfo", _guard_lookup)



def _build_ix(**attrs) -> MagicMock:
    """The shared interaction double (tests/doubles.py).

    Kept under this name because ~15 test files ask for it. It used to be a
    hand-rolled MagicMock here, and `ix.response.is_done()` returned a MagicMock
    — truthy — so every test built on it was measuring the "token already used"
    branch by accident. The double now comes from one place with Discord's
    limits inside it; `responded` / `deferred` / `expired` / `channel_send_error`
    / `channel` are taken out of **attrs for that purpose and everything else is
    set as an attribute, as before.
    """
    from tests._shared import mock_interaction

    opts = {}
    for key in ("responded", "deferred", "expired", "channel_send_error", "channel"):
        if key in attrs:
            opts[key] = attrs.pop(key)
    return mock_interaction(**opts, **attrs)


@pytest.fixture
def ix():
    """Return a mock Interaction with async-compatible followup.send / response.send_message."""
    return _build_ix()


@pytest.fixture
def temp_kb_dir(tmp_path) -> pathlib.Path:
    kb_root = tmp_path / "kb_test"
    kb_root.mkdir()
    (kb_root / "test_doc.txt").write_text(
        "Test document content for knowledge base.\nLine 2 of the doc."
    )
    subfolder = kb_root / "subfolder"
    subfolder.mkdir()
    (subfolder / "nested.md").write_text("# Nested KB File\nContent in a subfolder.")
    return kb_root


@pytest.fixture
def temp_characters_file(tmp_path) -> pathlib.Path:
    cfg = {
        "default": "assistant",
        "characters": {
            "system":   {"display": "System",       "model": "", "system_prompt": "Be helpful."},
            "assistant":{"display": "Assistant",    "model": "gemma4:latest"},
        },
    }
    p = tmp_path / "test_characters.json"
    p.write_text(json.dumps(cfg))
    return p
