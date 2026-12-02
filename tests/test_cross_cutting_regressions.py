"""Regression tests for the 2026-07 full-repo audit (see BUG_REPORT.md).

Each test locks in one fixed bug so it can never silently return:

  H1  sessions: unnamed-session folders were invisible to the per-day index
      counter → same-day collision overwrote the previous notes.md.
  H2  history: a persisted "None" guild key (DM turns) aborted the ENTIRE
      load, dropping later channels and all active-character selections.
  M2  kb storage: the UUID-prefix stripper ate any leading all-hex word
      ("cafe_notes.md" → "notes.md", "add_this.md" → "this.md").
  M3  errors: every HTTP 400 was reported as "model not found".
  M4  reminders: fired entries + per-id locks were never pruned (unbounded
      growth); rearm now also prunes legacy ``fired: true`` tombstones.
  M5  kb index: force-rebuild deleted the live on-disk cache up front — a
      failed rebuild left nothing; now the old cache survives until the new
      one is published via the atomic temp-file swap.

Renamed by P12 (was `test_audit_regressions.py`): the name recorded WHEN the
bugs were found, which is a date, not a subject. These lock regressions that
cross package boundaries — sessions, history, kb storage, error taxonomy,
reminders, dependency pins. The audit they came from (2026-07, BUG_REPORT.md)
is still named in the docstring above.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.kb_mocks import FakeEmbedder

from bot_core import history as H
from bot_core import reminders as R
from bot_core import sessions as S
from kb.storage import _sanitize_filename


# ──────────────────────────── H1: sessions ───────────────────────────────

class TestSessionIndexUnnamedFolders:
    @pytest.fixture(autouse=True)
    def _notes(self, tmp_path, monkeypatch):
        self.notes = tmp_path / "notes"
        self.notes.mkdir()
        monkeypatch.setattr(S, "notes_dir", lambda: self.notes, raising=False)

    def _today_prefix(self) -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def test_unnamed_folders_are_counted(self):
        (self.notes / "SESSION_01").mkdir()
        (self.notes / "SESSION_02").mkdir()
        assert S._next_session_index() == 3

    def test_named_and_unnamed_mixed(self):
        (self.notes / "SESSION_01_quest").mkdir()
        (self.notes / "SESSION_02").mkdir()
        assert S._next_session_index() == 3

    def test_two_unnamed_sessions_same_day_keep_separate_notes(self):
        """The exact data-loss scenario: start → end → start again, no name."""
        s1, _ = S.start_session()
        S.end_session()  # end_session rewrites notes.md — write AFTER it
        f1 = Path(s1["file"])
        f1.write_text("FIRST SESSION NOTES", encoding="utf-8")
        s2, _ = S.start_session()
        f2 = Path(s2["file"])
        assert f1 != f2, "second unnamed session must not reuse the folder"
        assert f1.read_text(encoding="utf-8") == "FIRST SESSION NOTES"
        idx1 = int(f1.parent.name.split("_")[1])
        idx2 = int(f2.parent.name.split("_")[1])
        assert idx2 == idx1 + 1


# ──────────────────────────── H2: history ────────────────────────────────

class TestHistoryLoadWithNoneKeys:
    @pytest.fixture
    def persist_path(self, tmp_path, monkeypatch):
        p = tmp_path / "history.json"
        monkeypatch.setenv("HISTORY_PERSIST_FILE", str(p))
        monkeypatch.setattr(H, "_persist_path", None, raising=False)
        H._chat_history.clear()
        H._active_characters.clear()
        yield p
        monkeypatch.setattr(H, "_persist_path", None, raising=False)
        H._chat_history.clear()
        H._active_characters.clear()

    def test_none_guild_key_loads_everything_after_it(self, persist_path):
        """A DM turn persisted under guild key "None" used to abort the whole
        load (int("None") raised into the outer handler)."""
        payload = {
            "history": {
                "None": {"500": [{"role": "user", "content": "dm turn"}]},
                "111": {"222": [{"role": "user", "content": "guild turn"}]},
            },
            "active_characters": {
                "None:500": "Dana",
                "111:222": "Trixy",
            },
        }
        persist_path.write_text(json.dumps(payload), encoding="utf-8")

        H.load_persisted()

        # Everything loaded — nothing after the "None" key may be dropped.
        assert H.get_history(None, 500) == [{"role": "user", "content": "dm turn"}]
        assert H.get_history(111, 222) == [{"role": "user", "content": "guild turn"}]
        # get_active_char_key() intentionally refuses None-guild lookups, so
        # assert on the map itself — the point is the entry LOADED (it used to
        # be dropped along with everything else after the "None" key).
        assert H._active_characters.get((None, 500)) == "Dana"
        assert H.get_active_char_key(111, 222) == "Trixy"

    def test_roundtrip_with_dm_turn(self, persist_path):
        """Save → wipe memory → load must be symmetric for DM (None) keys."""
        H.set_history(None, 500, [{"role": "user", "content": "dm"}])
        H._active_characters[(None, 500)] = "Dana"  # set_active_char_key skips None guilds
        H._save_to_disk()
        H._chat_history.clear()
        H._active_characters.clear()
        H.load_persisted()
        assert H.get_history(None, 500) == [{"role": "user", "content": "dm"}]
        assert H._active_characters.get((None, 500)) == "Dana"


# ─────────────────────── M2: filename sanitizer ──────────────────────────

class TestSanitizeFilenameHexWords:
    def test_hex_like_first_words_are_kept(self):
        # "cafe", "add", "bad", "face", "dead", "beef" are all valid hex —
        # the old stripper removed them.
        assert _sanitize_filename("cafe_notes.md") == "cafe_notes.md"
        assert _sanitize_filename("add_this.md") == "add_this.md"
        assert _sanitize_filename("dead_end.txt") == "dead_end.txt"

    def test_real_uuid_prefix_still_stripped(self):
        u32 = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        assert _sanitize_filename(f"{u32}_notes.md") == "notes.md"

    def test_leading_underscore_kept(self):
        assert _sanitize_filename("_leading_underscore.md") == "_leading_underscore.md"


# ─────────────────── M3: HTTP 400 classification ─────────────────────────

class TestBadRequestClassification:
    def _exc(self, status: int, msg: str) -> Exception:
        class FakeAPIError(Exception):
            response = type("Response", (), {"status_code": status})

        return FakeAPIError(msg)

    def test_context_length_400_is_not_model_not_found(self):
        from bot_core.errors import BadRequestError, classify_ai_error
        exc = self._exc(400, "context_length_exceeded: this model's maximum context length is 8192 tokens")
        classified = classify_ai_error(exc, model="gemma")
        assert isinstance(classified, BadRequestError)
        assert classified.category == "bad_request"
        assert "context" in classified.user_message.lower()

    def test_400_mentioning_model_is_still_model_not_found(self):
        from bot_core.errors import ModelNotFoundError, classify_ai_error
        classified = classify_ai_error(self._exc(400, "invalid model name"), model="bad-model")
        assert isinstance(classified, ModelNotFoundError)

    def test_404_is_model_not_found(self):
        from bot_core.errors import ModelNotFoundError, classify_ai_error
        classified = classify_ai_error(self._exc(404, "no such route"), model="m")
        assert isinstance(classified, ModelNotFoundError)


# ─────────────────── M4: reminder store pruning ──────────────────────────

class TestReminderTombstonePruning:
    @pytest.fixture(autouse=True)
    def _store(self, tmp_path, monkeypatch):
        self.path = tmp_path / "reminders.json"
        monkeypatch.setenv("REMINDERS_PERSIST_FILE", str(self.path))
        monkeypatch.setattr(R, "_store_path", None, raising=False)
        R._reminders.clear()
        R._tasks.clear()
        yield
        R._reminders.clear()
        R._tasks.clear()

    def test_rearm_prunes_fired_tombstones(self):
        R._reminders["old1"] = {
            "channel_id": 1, "message": "x", "delay_sec": 60,
            "fires_at": time.time() - 300, "created_at": time.time() - 400,
            "fired": True,
        }
        R._reminders["live"] = {
            "channel_id": 2, "message": "y", "delay_sec": 60,
            "fires_at": time.time() + 300, "created_at": time.time(),
            "fired": False,
        }
        R._save()  # persist both, as an older build would
        count = R.rearm_pending_reminders()
        assert count == 1
        assert "old1" not in R._reminders, "tombstone must be pruned from memory"
        payload = json.loads(self.path.read_text())
        assert "old1" not in payload, "pruning must persist to disk"
        assert "live" in payload


# ─────────── M5: force-rebuild keeps the old cache until success ─────────

class TestForceRebuildCacheSafety:
    @pytest.fixture
    def kb_dir(self, tmp_path):
        kb = tmp_path / "kb"
        kb.mkdir()
        (kb / "doc.md").write_text(
            "# Doc\n\nSome sufficiently long text to be worth embedding into a vector cache."
        )
        return kb

    async def test_failed_force_rebuild_preserves_old_cache(self, tmp_path, kb_dir):
        from kb.index import KBIndexStore

        persist = tmp_path / "cache"
        store = KBIndexStore(kb_dir, persist_dir=persist, model_name="test-model")
        store._embedder = FakeEmbedder()
        await store.load()
        db = store._db_path
        assert db.exists()
        rows_before = sqlite3.connect(db).execute(
            "SELECT COUNT(*) FROM document_index").fetchone()[0]
        assert rows_before > 0

        # Second store, same persist dir, embedding backend DOWN.
        store2 = KBIndexStore(kb_dir, persist_dir=persist, model_name="test-model")
        store2._embedder = FakeEmbedder(fail=True)
        idx = await store2.load(force_rebuild=True)
        assert idx.is_empty()  # nothing could be embedded

        # ...but the previous cache must survive intact (old code unlinked it).
        assert db.exists(), "failed rebuild must NOT delete the live cache"
        rows_after = sqlite3.connect(db).execute(
            "SELECT COUNT(*) FROM document_index").fetchone()[0]
        assert rows_after == rows_before

    async def test_successful_force_rebuild_publishes_new_cache(self, tmp_path, kb_dir):
        from kb.index import KBIndexStore

        persist = tmp_path / "cache"
        store = KBIndexStore(kb_dir, persist_dir=persist, model_name="test-model")
        store._embedder = FakeEmbedder()
        await store.load()
        db = store._db_path
        assert db.exists()

        store2 = KBIndexStore(kb_dir, persist_dir=persist, model_name="test-model")
        store2._embedder = FakeEmbedder()
        idx = await store2.load(force_rebuild=True)
        assert not idx.is_empty()
        rows = sqlite3.connect(db).execute(
            "SELECT COUNT(*) FROM document_index").fetchone()[0]
        assert rows > 0
        # Atomic swap leaves no stray temp files behind.
        assert not list(persist.glob("*.tmp"))


# ─────────────── L2/L4/L8: low-priority polish locks ─────────────────────

class TestLowPrioPolish:
    def test_chunker_hash_is_stable_across_processes(self):
        """hash() is PYTHONHASHSEED-randomized; _hash must not be."""
        import subprocess
        import sys
        code = (
            "from kb.chunker import Chunker;"
            "print(Chunker._hash('Some Section Header'))"
        )
        outs = set()
        for seed in ("0", "123"):
            r = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True,
                # Keep the base environment (Windows Python needs SYSTEMROOT &
                # co. just to import asyncio) and only override the hash seed.
                env={**__import__("os").environ, "PYTHONHASHSEED": seed},
                cwd=".",
            )
            assert r.returncode == 0, r.stderr
            outs.add(r.stdout.strip())
        assert len(outs) == 1, f"_hash differs across PYTHONHASHSEED: {outs}"

    @pytest.mark.asyncio
    async def test_remind_unit_wording(self, ix):
        from commands.utility_commands import handle_remind_command
        ix.channel = MagicMock()
        ix.channel.id = 99
        await handle_remind_command(ix, time_value=30, time_unit="seconds", message="x")
        assert "**30 seconds**" in ix._sent[0], "plural must stay plural"
        ix._sent.clear()
        ix._fresh_response()      # the second /remind is a second interaction
        await handle_remind_command(ix, time_value=1, time_unit="hours", message="y")
        assert "**1 hour**" in ix._sent[0], "value 1 must be singular"

    @pytest.mark.parametrize(
        ("env", "expected"),
        [({"RERANK_TOP_K": "7"}, 7), ({"RAG_VECTOR_TOP_K": "9"}, 9)],
    )
    def test_rerank_top_k_env_alias(self, env, expected):
        """RERANK_TOP_K wins; legacy RAG_VECTOR_TOP_K still honored.

        Run in a SUBPROCESS: reloading config.settings in-process re-evaluates
        every module-level constant and leaks into sibling tests (the fail-soft
        embedding tests depend on the exact import-time settings state).
        """
        import os
        import subprocess
        import sys
        code = "import config.settings as s; print(s.RERANK_TOP_K)"
        e = {k: v for k, v in os.environ.items()
             if k not in ("RERANK_TOP_K", "RAG_VECTOR_TOP_K")}
        e.update(env)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, env=e, cwd=".")
        assert r.returncode == 0, r.stderr
        assert int(r.stdout.strip()) == expected


# ─────────────── dep pins: pillow/fastembed conflict (2026-11-17) ────────────
# `docker compose up -d --build` failed with pip ResolutionImpossible:
# requirements.txt pinned pillow==13.0.0 (added for the session-moment PNG→webp
# archiving) while fastembed==0.8.0 requires pillow<13.0. Locked here so a
# version bump can never break the production image build silently again.
class TestDependencyPinsResolve:
    # Upper bound fastembed puts on pillow, per its PyPI metadata (2026-11-17).
    # Keyed by fastembed version — add the new row when bumping fastembed.
    FASTEMBED_PILLOW_CAP = {
        "0.8.0": "13.0",
        "0.8.1": "13.0",
        "0.9.0": "13.0",
        "0.9.1": "14.0",
    }

    @staticmethod
    def _requirement_pins() -> dict[str, str]:
        """{name: pinned version} from the `name==version` lines of requirements.txt."""
        from pathlib import Path

        pins: dict[str, str] = {}
        for raw in Path("requirements.txt").read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            name, sep, ver = line.partition("==")
            if sep and ver:
                pins[name.strip().lower()] = ver.split(",")[0].strip()
        return pins

    @staticmethod
    def _pyproject_pins() -> dict[str, str]:
        """{name: pinned version} from [project].dependencies in pyproject.toml."""
        import tomllib
        from pathlib import Path

        data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
        pins: dict[str, str] = {}
        for req in data["project"]["dependencies"]:
            name, sep, ver = req.partition("==")
            if sep and ver:
                pins[name.strip().lower()] = ver.split(",")[0].strip()
        return pins

    def test_pillow_pin_respects_fastembed_cap(self):
        from packaging.version import Version

        pins = self._requirement_pins()
        assert "pillow" in pins, "pillow must be pinned (session_images PNG→webp)"
        assert "fastembed" in pins, "fastembed pin is the constraint source here"
        cap = self.FASTEMBED_PILLOW_CAP.get(pins["fastembed"])
        assert cap is not None, (
            f"fastembed=={pins['fastembed']} is not in FASTEMBED_PILLOW_CAP — "
            "check its PyPI pillow constraint and add the row"
        )
        assert Version(pins["pillow"]) < Version(cap), (
            f"pillow=={pins['pillow']} conflicts with fastembed=="
            f"{pins['fastembed']} (needs pillow<{cap}) — pip cannot resolve it, "
            "so `docker compose up --build` fails. Either lower pillow or bump "
            "fastembed to a release whose pillow cap allows it."
        )

    def test_requirements_and_pyproject_core_pins_agree(self):
        """The two dependency lists must not drift apart on shared packages."""
        req = self._requirement_pins()
        proj = self._pyproject_pins()
        shared = set(req) & set(proj)
        assert shared, "expected overlapping core pins (discord.py, openai, …)"
        mismatched = {k: (req[k], proj[k]) for k in shared if req[k] != proj[k]}
        assert not mismatched, (
            "requirements.txt and pyproject.toml disagree — the container build "
            f"and `pip install -e .` would resolve different versions: {mismatched}"
        )
