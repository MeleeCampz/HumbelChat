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
os.environ.setdefault(
    "KB_PATH", str(pathlib.Path(__file__).resolve().parent.parent / "data" / "knowledge")
)
#
# Same hazard for the reranker: the host .env sets RERANK_MODE=http +
# RERANK_API_BASE (TEI on GPU 1). If main.py's load_dotenv() runs before a
# config.settings re-import, tests would silently switch to HTTP mode and make
# real network calls. Pin both so tests always observe the in-process local
# default unless they monkeypatch them explicitly.
os.environ.setdefault("RERANK_MODE", "local")
os.environ.setdefault("RERANK_API_BASE", "")
#
# AI turn logger: config.settings reads AI_TURN_LOG_DIR at import time
# (default: logs/ai_turns relative to CWD). Without this pin, any test that
# exercises an /ai code path writes real JSON records into the repo's live
# log directory — 69 fixture "hello" turns leaked in on 2026-10-24 exactly
# this way. Point it at a throwaway dir for the whole session; tests that
# assert logging behaviour (test_turn_logger.py) stub their own tmp_path.
os.environ.setdefault(
    "AI_TURN_LOG_DIR", tempfile.mkdtemp(prefix="ai_turns_test_")
)
# The 2026-10-15 reranker swap added two more .env vars with the same hazard:
# a reload bakes RERANK_API_FORMAT=jina / RERANK_INSTRUCT into config.settings
# and later TEI-format tests then see jina payloads (KeyError 'texts').
os.environ.setdefault("RERANK_API_FORMAT", "tei")
os.environ.setdefault("RERANK_INSTRUCT", "")
# Same hazard for the Qwen3-Embedding query-side instruct: .env sets it for the
# host deployment, but tests must observe the empty (off) default unless a test
# sets it explicitly (test_query_instruct::test_query_plain_by_default et al.).
os.environ.setdefault("EMBED_QUERY_INSTRUCT", "")
#
# Same hazard for the agent-mode gate: .env sets RAG_AGENT_MODE=always for the
# host deployment. The autouse fixture's `import main` runs load_dotenv(), and
# test_p5_streaming / test_path_resolution then importlib.reload(config.settings)
# — baking "always" into the module for every LATER test, so ask_ai tests
# (test_reasoning_effort, test_turn_logger, ...) silently took the agent loop and
# failed. Pin the off default; per-test overrides go through monkeypatch on the
# module attribute (test_agent_trigger), which this does not disturb.
os.environ.setdefault("RAG_AGENT_MODE", "off")
# Same hazard for the per-task reasoning-effort knobs: .env sets
# AI_REASONING_EFFORT=low / SUMMARY_REASONING_EFFORT=low for the host
# deployment, but the call-site tests assert the UNSET defaults (thinking-off
# payloads) unless they set the env var explicitly. Pin all four empty so a
# reload after main's load_dotenv() can't bake the host values in.
for _var in ("AI_REASONING_EFFORT", "SUMMARY_REASONING_EFFORT",
             "RECAP_REASONING_EFFORT", "MERGE_LOG_REASONING_EFFORT"):
    os.environ.setdefault(_var, "")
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



def _build_ix(**attrs) -> MagicMock:
    """Return a mock Interaction where followup.send / response.send_message are real async."""
    sent = []

    async def on_send(content="", ephemeral=False, **_kw):
        # **_kw: callers may pass extras (e.g. file= for /session_file);
        # only the content string is collected in ix._sent.
        sent.append(str(content))

    ix = MagicMock()
    # followup.send is used for the final reply
    ix.followup.send.side_effect   = on_send
    # response.send_message is used for error paths in /remind etc.
    ix.response.send_message.side_effect = on_send
    # response.defer is used for defer-before-followup
    ix.response.defer = AsyncMock()
    # interaction.channel: handlers that must post OUTSIDE the 15-minute
    # interaction-token window (/end_session's recap) send here instead of via
    # followup.send, so its content lands in _sent like every other reply.
    # A test that needs a different channel (or None) still overrides this.
    chan = MagicMock()
    chan.id = 869602082552954973
    chan.name = "session-log"
    chan.send = AsyncMock(side_effect=on_send)
    ix.channel = chan

    ix._sent = sent
    for k, v in attrs.items():
        setattr(ix, k, v)
    return ix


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
