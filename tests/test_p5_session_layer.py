"""P5 session layer — regression tests for the defects found by the sweep audit.

Package: bot_core/sessions.py, bot_core/session_images.py, bot_core/turn_logger.py,
bot_core/vault_sync.py, commands/session_commands.py.

Every test here is written against the behaviour that SHOULD hold and was
verified to FAIL on the pre-fix code (see docs/internal/quality/P5_sessions.md,
§1–§9).  Hermetic: git runs against a local bare repo (no network), the AI
calls are stubbed, no Discord connection.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import time
from unittest.mock import AsyncMock, MagicMock, patch
from types import SimpleNamespace

import pytest

import bot_core.session_images as si
import bot_core.sessions as S
import bot_core.turn_logger as tl
import bot_core.vault_sync as vs
import bot_core.image_backend as backend  # the 4070 face (moved out of images.py in P11)
from bot_core import images as images


# ── §1 — /end_session has no in-flight guard ──────────────────────────────
# Promised by the P3 live checkpoint: "a second /end_session while the first is
# running still runs twice — the per-session in-flight guard is scheduled for
# P5 (sessions.py)".

@pytest.fixture(autouse=True)
def _clean_sessions():
    S._state["session"] = None
    S._state["last_ended"] = None
    S._state["last_start_at"] = None
    S._state["next_session_reminders"] = []
    for name in ("_end_in_flight",):
        holder = getattr(S, name, None)
        if isinstance(holder, (set, list, dict)):
            holder.clear()
    yield
    S._state["session"] = None
    S._state["last_ended"] = None
    S._state["last_start_at"] = None
    S._state["next_session_reminders"] = []
    holder = getattr(S, "_end_in_flight", None)
    if isinstance(holder, (set, list, dict)):
        holder.clear()


class TestEndSessionReentrancy:
    def test_a_session_can_be_claimed_only_once(self):
        S.start_session(name="One")
        s = S.get_current_session()
        assert S.claim_session_end(s) is True
        assert S.end_in_progress(s) is True
        assert S.claim_session_end(s) is False      # a second /end_session
        S.release_session_end(s)
        assert S.end_in_progress(s) is False
        assert S.claim_session_end(s) is True       # the claim is reusable

    def test_claim_is_per_session_not_global(self):
        S.start_session(name="A")
        a = S.get_current_session()
        S.claim_session_end(a)
        other = {"id": "other-session", "name": "B"}
        assert S.claim_session_end(other) is True   # ending A does not block B

    @pytest.mark.asyncio
    async def test_second_end_while_the_first_is_writing_the_recap_is_refused(self, ix):
        """The guard must bite at the moment the AI work starts, not after it.

        SESSION_12 measured recap 4 m 53 s + merge 15 m 26 s: a second
        /end_session inside that window ends the SAME session twice — two
        recaps, two merges, two GPU highlight batches, two channel posts.
        """
        from commands.session_commands import handle_end_session
        from tests._shared import make_interaction

        S.start_session(name="DoubleEnd")
        S.add_note("the only note", author="Alice")
        recap_calls: list[str] = []
        second_attempt: list[list[str]] = []

        # The second click is a SECOND interaction: Discord gives every
        # /end_session its own token, and the shared double now enforces that
        # (one interaction answers once), so the concurrent attempt gets its own.
        second_ix = make_interaction()

        async def slow_recap(*_a, **_kw):
            # While the FIRST run is inside its AI call, fire the second one.
            second_attempt.append(list(ix._sent))
            await handle_end_session(second_ix)
            recap_calls.append("recap")
            return "What happened: once."

        async def fake_merge(*_a, **_kw):
            return None

        with patch("commands.session_commands._generate_recap", side_effect=slow_recap), \
             patch("commands.session_commands._generate_merged_log", side_effect=fake_merge):
            await handle_end_session(ix)

        assert recap_calls == ["recap"], "the recap/merge must run exactly once"
        assert any("already" in m for m in second_ix._sent), \
            "the second attempt must be refused"
        # …and it was refused while the first run had only its status line out —
        # no recap, no merge, no post from a doubled end.
        seen_by_second_attempt = second_attempt[0]
        assert any("ending the session" in m for m in seen_by_second_attempt)
        assert not any("Session ended" in m for m in seen_by_second_attempt), \
            "the second run must be turned away before the first one finished"
        ended = S.get_last_session()
        assert ended["overview"] == "What happened: once."

    @pytest.mark.asyncio
    async def test_guard_is_released_when_the_end_finishes(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="First")
        S.add_note("note", author="Alice")
        with patch("commands.session_commands._generate_recap",
                   new=AsyncMock(return_value="recap one")), \
             patch("commands.session_commands._generate_merged_log",
                   new=AsyncMock(return_value=None)):
            await handle_end_session(ix)
        S._state["session"] = None
        # A second /end_session is a second interaction; re-arm the double rather
        # than let it answer the same token twice.
        ix._fresh_response()
        S.start_session(name="Second")
        S.add_note("note 2", author="Bob")
        with patch("commands.session_commands._generate_recap",
                   new=AsyncMock(return_value="recap two")), \
             patch("commands.session_commands._generate_merged_log",
                   new=AsyncMock(return_value=None)):
            await handle_end_session(ix)
        assert any("recap two" in m for m in ix._sent)

    @pytest.mark.asyncio
    async def test_guard_is_released_even_when_the_ai_work_raises(self, ix):
        from commands.session_commands import handle_end_session
        S.start_session(name="Crashy")
        S.add_note("note", author="Alice")
        with patch("commands.session_commands._generate_recap",
                   side_effect=RuntimeError("backend exploded")), \
             patch("commands.session_commands._generate_merged_log",
                   new=AsyncMock(return_value=None)):
            await handle_end_session(ix)          # must not propagate
        assert S._end_in_flight == set(), "a failed end must not leave the session claimed"

    @pytest.mark.asyncio
    async def test_stale_auto_end_refuses_to_double_end_a_session_that_is_already_ending(self, ix):
        """start_session's 12 h auto-end must respect the claim too."""
        from commands.session_commands import handle_start_session
        S.start_session(name="Stale")
        stale = S.get_current_session()
        stale["started_at"] = time.time() - 13 * 3600
        S._state["last_start_at"] = time.time() - 13 * 3600
        assert S.claim_session_end(stale) is True   # /end_session is mid-flight

        await handle_start_session(ix, name="Fresh")

        assert any("already" in m for m in ix._sent)
        assert S.get_current_session() is stale, \
            "the auto-end must not run a second end over the same session"
        assert S._state["last_ended"] is None, "nothing was ended"
        assert S.get_current_session()["name"] == "Stale"


# ── §2 — session_images: moments and paint results can come apart ─────────

def _si_session(tmp_path) -> dict:
    d = tmp_path / "SessionLogs" / "SESSION_01_t"
    d.mkdir(parents=True)
    (d / "notes.md").write_text("# Session: t\n\nBody.\n", encoding="utf-8")
    return {"id": "20260101000000", "name": "t", "dir": str(d),
            "file": str(d / "notes.md"), "notes": [[1, "n"]], "merged_log": None}


_MOMENTS = json.dumps([
    {"title": "The Bridge", "scene": "Trixy crosses."},
    {"title": "Marvin Awakens", "scene": "Marvin opens his eyes."},
    {"title": "Bubo's Miracle", "scene": "Bubo heals Romi."},
])


def _si_patch(monkeypatch, *, prepare_fails: set[int], png: bytes = b"\x89PNG\r\n\x1a\nfake"):
    calls: list = []

    async def fake_select(session, guild_id, channel_id):
        return si._parse_moments(_MOMENTS)

    async def fake_prepare(text, raw=False, **kw):
        calls.append(("prepare", text))
        idx = sum(1 for c in calls if c[0] == "prepare") - 1
        return [] if idx in prepare_fails else [f"REWRITTEN:{text[:12]}"]

    async def fake_batch(prompts, size=None, on_phase=None, records=None):
        calls.append(("batch", tuple(prompts)))
        return [png for _ in prompts]

    monkeypatch.setattr(si, "_select_moments", fake_select)
    monkeypatch.setattr(images, "prepare_frames", fake_prepare)
    monkeypatch.setattr(images, "generate_images", fake_batch)
    monkeypatch.setattr(si, "SESSION_IMAGES", True)
    monkeypatch.setattr(backend, "IMAGE_MODEL", "unsloth/Qwen-Image-x")
    chan = MagicMock()
    chan.send = AsyncMock(return_value=MagicMock(edit=AsyncMock(), delete=AsyncMock()))
    monkeypatch.setattr(si, "resolve_channel", AsyncMock(return_value=(chan, "cache")))
    return calls, chan


class TestMomentResultPairing:
    @pytest.mark.asyncio
    async def test_a_prompt_that_cannot_be_prepared_does_not_shift_results_onto_the_wrong_moment(
            self, monkeypatch, tmp_path):
        """Moment 2 fails to prepare ⇒ results[1] belongs to moment 3.

        The old code built ``prompts`` (3 → 2 entries) and then zipped the
        results back onto ``moments``, so moment 2 got moment 3's image,
        moment 3 was dropped by the zip, and the failure line named the wrong
        moment.
        """
        calls, chan = _si_patch(monkeypatch, prepare_fails={1})
        await si.generate_session_highlights(_si_session(tmp_path), 123)

        batch = next(c[1] for c in calls if c[0] == "batch")
        assert len(batch) == 2, "only the two preparable prompts are painted"
        captions = [c.args[0] for c in chan.send.await_args_list
                    if c.args and "file" in c.kwargs]
        assert captions == ["🎨 The Bridge", "🎨 Bubo's Miracle"], \
            f"results must stay paired with their own moment, got {captions}"
        texts = [c.args[0] for c in chan.send.await_args_list if c.args]
        assert any("Marvin Awakens" in t for t in texts if "Could not paint" in t)
        assert not any("Bubo" in t for t in texts if "Could not paint" in t)

    @pytest.mark.asyncio
    async def test_a_dropped_moment_is_archived_under_its_own_index(self, monkeypatch, tmp_path):
        calls, _chan = _si_patch(monkeypatch, prepare_fails={0})
        s = _si_session(tmp_path)
        await si.generate_session_highlights(s, 123)
        imgs = sorted(p.name for p in (tmp_path / "Images").iterdir())
        assert len(imgs) == 2, imgs
        # Moments 2 and 3 keep their own ordinals — not 1 and 2.
        assert any("moment-2" in n for n in imgs) and any("moment-3" in n for n in imgs), imgs

    @pytest.mark.asyncio
    async def test_no_prompt_surviving_preparation_reports_the_moments_that_failed(
            self, monkeypatch, tmp_path):
        calls, chan = _si_patch(monkeypatch, prepare_fails={0, 1, 2})
        await si.generate_session_highlights(_si_session(tmp_path), 123)
        assert not any(c[0] == "batch" for c in calls), "nothing paintable ⇒ no GPU window"
        texts = [c.args[0] for c in chan.send.await_args_list if c.args]
        assert any("came out empty" in t for t in texts)


# ── §3 — one broken archive must not lose the images already painted ──────

class TestArchiveFailureIsolation:
    @pytest.mark.asyncio
    async def test_an_archive_that_raises_anything_keeps_the_other_moments(
            self, monkeypatch, tmp_path):
        """`_archive` guarded only OSError; `embed_moment_image` raises KeyError
        on a session dict without "file" — which aborted the whole delivery loop.
        """
        calls, chan = _si_patch(monkeypatch, prepare_fails=set())
        monkeypatch.setattr(si, "embed_moment_image",
                            MagicMock(side_effect=RuntimeError("notes file is gone")))
        await si.generate_session_highlights(_si_session(tmp_path), 123)  # must not raise
        captions = [c.args[0] for c in chan.send.await_args_list
                    if c.args and "file" in c.kwargs]
        assert len(captions) == 3, f"every painted moment must still be posted, got {captions}"

    @pytest.mark.asyncio
    async def test_a_session_without_a_dir_key_still_gets_its_images_posted(
            self, monkeypatch, tmp_path):
        calls, chan = _si_patch(monkeypatch, prepare_fails=set())
        s = _si_session(tmp_path)
        s.pop("dir")                      # what a hand-repaired store can look like
        await si.generate_session_highlights(s, 123)   # must not raise
        captions = [c.args[0] for c in chan.send.await_args_list
                    if c.args and "file" in c.kwargs]
        assert len(captions) == 3


# ── §4 — the gate must not read every document to ask "anything recorded?" ─

class TestGateIsCheap:
    def test_will_generate_does_not_read_document_bodies(self, monkeypatch, tmp_path):
        """The gate used to run the whole 60 000-char assembly just to look at
        the file names — twice per /end_session (gate + task)."""
        boom = MagicMock(side_effect=AssertionError("the gate must not assemble document text"))
        monkeypatch.setattr(si, "session_documents_text", boom)
        monkeypatch.setattr(S, "session_documents_text", boom)
        monkeypatch.setattr(S, "_read_doc_head", boom)
        monkeypatch.setattr(si, "SESSION_IMAGES", True)
        monkeypatch.setattr(backend, "IMAGE_MODEL", "unsloth/Qwen-Image-x")
        s = _si_session(tmp_path)
        att = pathlib.Path(s["dir"]) / S.SUBDIR_ATTACHMENTS
        att.mkdir(parents=True)
        (att / "log.md").write_text("x" * 120_000, encoding="utf-8")
        assert si.will_generate(s, 123) is True

    def test_will_generate_false_when_nothing_is_recorded(self, monkeypatch, tmp_path):
        monkeypatch.setattr(si, "SESSION_IMAGES", True)
        monkeypatch.setattr(backend, "IMAGE_MODEL", "unsloth/Qwen-Image-x")
        s = _si_session(tmp_path)
        s["notes"] = []
        s["merged_log"] = None
        assert si.will_generate(s, 123) is False


# ── §5 — the document budget must bound what it actually assembles ────────

class TestSessionDocsBudget:
    def _docs(self, tmp_path, n: int, size: int) -> dict:
        d = tmp_path / "SessionLogs" / "SESSION_02_b"
        att = d / S.SUBDIR_ATTACHMENTS
        att.mkdir(parents=True)
        for i in range(n):
            (att / f"doc{i}.md").write_text(f"doc {i} " + ("x" * size), encoding="utf-8")
        return {"id": "x", "name": "b", "dir": str(d), "file": str(d / "notes.md"),
                "notes": [], "merged_log": None}

    def test_assembled_text_never_exceeds_the_budget_including_headers(self, tmp_path):
        s = self._docs(tmp_path, 8, 9_000)
        text, refs = S.session_documents_text(s)
        assert len(refs) == 8
        assert len(text) <= S.SESSION_DOCS_BUDGET, (
            f"returned {len(text)} chars against a {S.SESSION_DOCS_BUDGET} budget — "
            "the Source: headers and the omission note are not counted")

    def test_every_included_document_keeps_its_header_and_omitted_ones_are_named(
            self, tmp_path):
        s = self._docs(tmp_path, 8, 9_000)
        text, refs = S.session_documents_text(s)
        included = [r for r in refs if f"Source: {r}\n" in text]
        assert included and len(included) < len(refs)
        omitted = [r for r in refs if r not in included]
        assert any(o in text for o in omitted), \
            "the model must be told which material was left out"

    def test_a_single_oversized_document_is_trimmed_and_says_so(self, tmp_path):
        d = tmp_path / "SessionLogs" / "SESSION_03_o"
        (d / S.SUBDIR_ATTACHMENTS).mkdir(parents=True)
        (d / S.SUBDIR_ATTACHMENTS / "big.md").write_text("y" * 5_000_000, encoding="utf-8")
        s = {"id": "x", "name": "o", "dir": str(d), "file": str(d / "notes.md"),
             "notes": [], "merged_log": None}
        text, refs = S.session_documents_text(s)
        assert len(refs) == 1
        assert len(text) <= S.SESSION_DOCS_BUDGET
        assert "truncated" in text

    def test_reading_a_document_never_reads_more_than_the_budget_can_hold(self, tmp_path):
        """The old code called read_text() on every document before trimming it:
        a 5 MB upload was loaded whole to feed a 60 000-char budget."""
        big = tmp_path / "big.md"
        big.write_text("z" * 5_000_000, encoding="utf-8")
        head = S._read_doc_head(big, 1000)
        assert len(head) <= 1001, f"read {len(head)} chars from a 5 MB file with a 1000 limit"

    def test_short_documents_are_included_whole(self, tmp_path):
        s = self._docs(tmp_path, 3, 200)
        text, refs = S.session_documents_text(s)
        assert len(refs) == 3 and len(text) <= S.SESSION_DOCS_BUDGET
        assert all("truncated" not in text for _ in refs)
        assert all(f"Source: {r}\n\n" in text for r in refs)


# ── §6/§7 — turn_logger: one path, one file per turn ──────────────────────

class TestTurnLoggerPaths:
    def test_turns_dir_is_the_folder_the_writer_uses(self, monkeypatch, tmp_path):
        """`turns_dir()` read os.getenv while finish_turn/_rotate used the
        imported constant — two answers for one directory (P2's rule)."""
        monkeypatch.setenv("AI_TURN_LOG_DIR", str(tmp_path / "env_dir"))
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "const_dir"))
        assert tl.turns_dir() == pathlib.Path(tmp_path / "const_dir")

    def test_two_turns_in_the_same_second_are_both_kept(self, monkeypatch, tmp_path):
        """Second-resolution timestamp + message slug: the second turn silently
        overwrote the first record (measured: 2 turns → 1 file, only the
        second response survived)."""
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "turns"))
        monkeypatch.setattr(tl, "AI_TURN_LOG_KEEP", 0)
        for i, text in enumerate(("hello there", "hello    there")):
            rec = tl.new_turn(channel_id=1, username="u", char_key=None,
                              model="m", user_message=text)
            tl.finish_turn(rec, response_text=f"answer {i}")
        files = sorted(p.name for p in (tmp_path / "turns").glob("*.json"))
        assert len(files) == 2, files
        bodies = {json.loads(p.read_text(encoding="utf-8"))["response"]["text"]
                  for p in (tmp_path / "turns").glob("*.json")}
        assert bodies == {"answer 0", "answer 1"}

    def test_different_messages_with_the_same_slug_are_both_kept(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "turns"))
        monkeypatch.setattr(tl, "AI_TURN_LOG_KEEP", 0)
        long = "the same forty characters cut off at the "
        for i in (0, 1, 2):
            rec = tl.new_turn(channel_id=1, username="u", char_key=None, model="m",
                              user_message=long + f"{i} tail differs")
            tl.finish_turn(rec, response_text=f"r{i}")
        files = sorted(p.name for p in (tmp_path / "turns").glob("*.json"))
        assert len(files) == 3, files

    def test_rotation_still_keeps_the_newest(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "turns"))
        monkeypatch.setattr(tl, "AI_TURN_LOG_KEEP", 2)
        for i in range(5):
            rec = tl.new_turn(channel_id=1, username="u", char_key=None, model="m",
                              user_message="same message")
            tl.finish_turn(rec, response_text=f"r{i}")
        files = sorted((tmp_path / "turns").glob("*.json"))
        assert len(files) == 2, [f.name for f in files]

    def test_every_recording_step_swallows_garbage(self, monkeypatch, tmp_path):
        """The four `except Exception` guards are this module's contract — a turn
        record is diagnostics and must never break the turn that produced it.
        None of them was covered: a raise added to any of the four would have
        shipped silently."""
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "turns"))
        rec = tl.new_turn(channel_id=1, username="u", char_key=None, model="m",
                          user_message="hello")
        tl.set_retrieval(rec, attached_files=5, rag_chars=10)                      # list(5)
        tl.set_prompt(rec, messages=[{"role": "user"}], total_chars="not a number")  # "x" // 4
        tl.set_agent(rec, trigger="auto",
                     meta=SimpleNamespace(tool_calls=5, tool_calls_detail=5,
                                          gathered_context="", errors=""))
        tl.finish_turn(rec, response_text="answer")
        files = list((tmp_path / "turns").glob("*.json"))
        assert len(files) == 1, "the record is still written, just without those sections"
        body = json.loads(files[0].read_text(encoding="utf-8"))
        assert body["response"]["text"] == "answer"
        assert body["retrieval"] is None and body["prompt"] is None and body["agent"] is None, \
            "the three sections that raised stayed empty; the record itself survived"

    def test_a_record_that_cannot_be_started_returns_none(self, monkeypatch):
        monkeypatch.setattr(tl, "datetime", None)
        assert tl.new_turn(channel_id=1, username="u", char_key=None, model="m",
                           user_message="hello") is None

    def test_rotation_failure_is_not_an_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "turns"))
        monkeypatch.setattr(tl, "AI_TURN_LOG_KEEP", "not a number")
        rec = tl.new_turn(channel_id=1, username="u", char_key=None, model="m",
                          user_message="hello")
        tl.finish_turn(rec, response_text="answer")      # rotation raises inside
        assert list((tmp_path / "turns").glob("*.json")), "the record survives its rotation"

    def test_a_stale_file_that_will_not_delete_is_not_an_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tl, "AI_TURN_LOG_DIR", str(tmp_path / "turns"))
        monkeypatch.setattr(tl, "AI_TURN_LOG_KEEP", 1)

        def stubborn(self, *a, **kw):
            raise OSError("simulated: device busy")

        monkeypatch.setattr(pathlib.Path, "unlink", stubborn)
        for i in range(3):
            rec = tl.new_turn(channel_id=1, username="u", char_key=None, model="m",
                              user_message="same message")
            tl.finish_turn(rec, response_text=f"r{i}")
        assert len(list((tmp_path / "turns").glob("*.json"))) == 3, "cleanup is best-effort"


# ── §8 — vault_sync cannot clone into the dir the session layer created ────
# main.py calls load_persisted() (which creates SESSIONS_NOTES_DIR inside the
# campaign vault) long before start_vault_sync(); git clone refuses a non-empty
# directory, so a campaign vault configured after the bot first wrote session
# notes NEVER synced — every tick logged "already exists and is not an empty
# directory".  Measured with a real git binary against a local bare repo.

pytestmark_git = pytest.mark.skipif(shutil.which("git") is None, reason="git binary required")


async def _make_remote(root: pathlib.Path) -> pathlib.Path:
    remote = root / "remote.git"
    rc, out = await vs._git(["init", "--bare", "-q", str(remote)], root)
    assert rc == 0, out
    seed = root / "seed"
    seed.mkdir()
    (seed / "index.md").write_text("# vault home\n", encoding="utf-8")
    (seed / "Characters").mkdir()
    (seed / "Characters" / "Traxy.md").write_text("# Traxy\n", encoding="utf-8")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@t.l", "commit", "-q", "-m", "remote"],
                 ["branch", "-M", "main"], ["remote", "add", "origin", str(remote)],
                 ["push", "-q", "-u", "origin", "main"]):
        rc, out = await vs._git(args, seed)
        assert rc == 0, (args, out)
    return remote


async def _make_remote_with(root: pathlib.Path, branch_names: list[str]) -> pathlib.Path:
    """A bare remote holding *branch_names* whose HEAD points at a branch it lacks.

    That is the shape ``ls-remote --symref HEAD`` answers nothing for, which is what
    forces the branch to be resolved from the remote's heads.
    """
    remote = root / "remote_multi.git"
    rc, out = await vs._git(["init", "--bare", "-q", str(remote)], root)
    assert rc == 0, out
    seed = root / "seed_multi"
    seed.mkdir()
    (seed / "index.md").write_text("# vault home\n", encoding="utf-8")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@t.l", "commit", "-q", "-m", "remote"]):
        rc, out = await vs._git(args, seed)
        assert rc == 0, (args, out)
    for name in branch_names:
        rc, out = await vs._git(["branch", name], seed)
        assert rc == 0, (name, out)
        rc, out = await vs._git(["push", "-q", str(remote), name], seed)
        assert rc == 0, (name, out)
    return remote


@pytestmark_git
class TestVaultAdoption:
    async def test_an_existing_non_empty_vault_dir_becomes_a_checkout(self, tmp_path):
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        # The session side exists FIRST (the normal order of operations).
        notes = vault / "session_notes" / "SESSION_01_x"
        notes.mkdir(parents=True)
        (notes / "notes.md").write_text("# Session: x\n\n- Started: now\n", encoding="utf-8")

        err = await vs.ensure_cloned(str(remote), vault, two_way=True)
        assert err is None, err
        assert (vault / ".git").is_dir()
        # The remote's own material is present…
        assert (vault / "index.md").is_file() and (vault / "Characters" / "Traxy.md").is_file()
        # …and the session notes the bot already wrote are NOT thrown away.
        assert (notes / "notes.md").is_file()

    async def test_adopted_vault_pushes_the_session_notes_without_deleting_the_remote(
            self, tmp_path):
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        notes = vault / "session_notes" / "SESSION_01_x"
        notes.mkdir(parents=True)
        (notes / "notes.md").write_text("# Session: x\n\n- Started: now\n", encoding="utf-8")
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None

        ok, changed, err = await vs.campaign_sync(vault, sessions_relpath="session_notes")
        assert ok, err
        assert changed is True
        rc, files = await vs._git(["ls-tree", "-r", "--name-only", "HEAD"], vault)
        assert rc == 0, files
        names = files.splitlines()
        assert "session_notes/SESSION_01_x/notes.md" in names, names
        # The remote's own files survived the adoption (the old clone-into-a-
        # temp-.git trick would have shown them as DELETED and pushed that).
        assert "index.md" in names and "Characters/Traxy.md" in names, names

    async def test_a_failed_adoption_leaves_no_half_initialised_repo(self, tmp_path):
        """A `.git` left behind by a failed adoption would make the next tick
        skip ensure_cloned and fail 'cannot determine branch' forever."""
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        (vault / "session_notes" / "notes.md").write_text("# orphan\n", encoding="utf-8")
        before = sorted(p.name for p in vault.iterdir())

        err = await vs.ensure_cloned(str(tmp_path / "does-not-exist.git"), vault, two_way=True)
        assert err is not None
        assert not (vault / ".git").exists(), "a poisoned checkout must not survive"
        assert sorted(p.name for p in vault.iterdir()) == before
        assert (vault / "session_notes" / "notes.md").is_file()

    async def test_ensure_cloned_is_still_idempotent_after_adoption(self, tmp_path):
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        seen = (vault / "index.md").read_text(encoding="utf-8")
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        assert (vault / "index.md").read_text(encoding="utf-8") == seen
        assert (vault / "session_notes").is_dir(), "an existing checkout is left alone"

    async def test_the_remote_s_only_branch_is_used_when_its_head_points_nowhere(self, tmp_path):
        """A repo whose HEAD names a branch it does not have answers nothing to
        ``ls-remote --symref`` — the branch then has to come from its heads, and
        NOT from whatever ``git init`` defaults to (``master`` against a ``trunk``
        remote fails every tick)."""
        remote = await _make_remote_with(tmp_path, ["trunk"])
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        rc, branch = await vs._git(["rev-parse", "--abbrev-ref", "HEAD"], vault)
        assert branch.strip() == "trunk", branch
        assert (vault / "index.md").is_file()

    async def test_main_is_preferred_when_the_remote_has_several_branches(self, tmp_path):
        remote = await _make_remote_with(tmp_path, ["dev", "main"])
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        rc, branch = await vs._git(["rev-parse", "--abbrev-ref", "HEAD"], vault)
        assert branch.strip() == "main", branch

    async def test_adoption_refuses_to_guess_between_branches_it_cannot_rank(self, tmp_path):
        """Several branches and no readable HEAD: pulling the wrong one into the
        knowledge base is worse than not syncing yet, so refuse and say why."""
        remote = await _make_remote_with(tmp_path, ["feature", "trunk"])
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        (vault / "session_notes" / "notes.md").write_text("# Session: x\n", encoding="utf-8")

        err = await vs.ensure_cloned(str(remote), vault, two_way=True)
        assert err is not None and "several branches" in err, err
        assert "feature" in err and "trunk" in err, "name what it refused to choose between"
        assert not (vault / ".git").exists(), "refusing must not create a repo"
        assert (vault / "session_notes" / "notes.md").is_file()

    async def test_a_folder_holding_only_empty_folders_still_gets_the_remote_files(self, tmp_path):
        """The session layer creates FOLDERS; an empty one is 'non-empty' to
        ``git clone`` but 'nothing local' to git. Nothing to commit, so the
        remote's content is taken directly."""
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes" / "SESSION_01_x").mkdir(parents=True)
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        assert (vault / "index.md").is_file() and (vault / "Characters" / "Traxy.md").is_file()
        assert (vault / "session_notes" / "SESSION_01_x").is_dir()

    async def test_a_local_edit_the_remote_disagrees_with_keeps_the_local_content(self, tmp_path):
        """Same file on both sides: the rebase conflicts. The local side wins by
        ruling (the bot's newer session notes must not be replaced by the remote's
        copy), the repo survives, and the tick reports it for a human."""
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        vault.mkdir(parents=True)
        (vault / "index.md").write_text("# LOCAL version, newer\n", encoding="utf-8")

        err = await vs.ensure_cloned(str(remote), vault, two_way=True)
        assert err is not None and "conflict" in err, err
        assert (vault / "index.md").read_text(encoding="utf-8") == "# LOCAL version, newer\n"
        assert (vault / ".git").is_dir(), "the next tick has to be able to retry"
        rc, branch = await vs._git(["rev-parse", "--abbrev-ref", "HEAD"], vault)
        assert branch.strip() == "main", "a correctly named branch, or campaign_sync fails forever"

    async def test_a_git_failure_mid_adoption_is_rolled_back(self, tmp_path, monkeypatch):
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        (vault / "session_notes" / "notes.md").write_text("# Session: x\n", encoding="utf-8")
        real = vs._git

        async def failing(args, cwd):
            if args[0] == "remote":
                return 128, "simulated: git remote add failed"
            return await real(args, cwd)

        monkeypatch.setattr(vs, "_git", failing)
        err = await vs.ensure_cloned(str(remote), vault, two_way=True)
        assert err is not None and "remote add" in err, err
        assert not (vault / ".git").exists(), "only the .git this adoption made is removed"
        assert (vault / "session_notes" / "notes.md").is_file()

    @pytest.mark.parametrize("stage,expected", [
        ("init", "adopt failed (git init)"),
        ("status", "adopt failed (git status)"),
        ("add", "adopt failed (git add)"),
        ("commit", "adopt failed (git commit)"),
        ("fetch", "clone failed"),
        ("reset", "adopt failed (checkout of origin/main)"),
    ])
    async def test_each_adoption_failure_is_reported_and_leaves_no_broken_repo(
            self, tmp_path, monkeypatch, stage, expected):
        """Every step of an adoption can fail (git, the disk, the remote). Each
        one must name itself, and must not leave the half-made checkout behind —
        that would make every later tick skip ``ensure_cloned`` and fail on a
        repo with no remote."""
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        if stage != "reset":
            # 'reset' is the empty-folder branch: nothing local to commit.
            (vault / "session_notes" / "notes.md").write_text("# Session: x\n", encoding="utf-8")
        real = vs._git

        async def failing(args, cwd):
            if args[0] == stage:
                return 128, f"simulated: git {stage} failed"
            return await real(args, cwd)

        monkeypatch.setattr(vs, "_git", failing)
        err = await vs.ensure_cloned(str(remote), vault, two_way=True)
        assert err is not None and expected in err, err
        assert not (vault / ".git").exists()
        assert (vault / "session_notes").is_dir() and (vault / "session_notes").exists()

    async def test_a_remote_with_no_branch_at_all_is_refused(self, tmp_path):
        """An empty remote (no commits yet) has nothing to adopt ONTO."""
        remote = tmp_path / "empty.git"
        rc, out = await vs._git(["init", "--bare", "-q", str(remote)], tmp_path)
        assert rc == 0, out
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        (vault / "session_notes" / "notes.md").write_text("# Session: x\n", encoding="utf-8")

        err = await vs.ensure_cloned(str(remote), vault, two_way=True)
        assert err is not None and "no branches" in err, err
        assert not (vault / ".git").exists()
        assert (vault / "session_notes" / "notes.md").is_file()

    async def test_a_vault_path_that_is_a_file_reports_a_clone_failure(self, tmp_path):
        """``_dir_has_content`` must not raise on a path that is not a folder."""
        target = tmp_path / "kb" / "campaign_vault"
        target.parent.mkdir(parents=True)
        target.write_text("not a folder", encoding="utf-8")
        err = await vs.ensure_cloned(str(tmp_path / "nope.git"), target, two_way=False)
        assert err is not None and "clone failed" in err, err

    async def test_unpushed_commits_reports_zero_when_the_remote_ref_is_missing(self, tmp_path):
        remote = await _make_remote(tmp_path)
        vault = tmp_path / "kb" / "campaign_vault"
        (vault / "session_notes").mkdir(parents=True)
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        assert await vs._unpushed_commits(vault, "nosuchbranch") == 0
        assert await vs._unpushed_commits(vault, "main") == 0


class TestTheAdoptionRollbackToleratesReadOnlyGitObjects:
    """`_rollback` removes the `.git` an aborted adoption created. On Windows a denied unlink of
    git's 0444 object files made `shutil.rmtree(..., ignore_errors=True)` leave that `.git` behind,
    `ensure_cloned` then read the next tick as "already cloned", and the vault was stuck on a repo
    with no remote — the three `TestVaultAdoption` failures on the host (suite312b.log, 2026-12-04)."""

    def test_a_read_only_tree_is_still_removed(self, tmp_path):
        tree = tmp_path / ".git" / "objects" / "09"
        tree.mkdir(parents=True)
        blob = tree / "903581ad2d76b7db4dd2cf58d37ed7fe361772"
        blob.write_text("x", encoding="utf-8")
        if os.name == "nt":
            blob.chmod(0o400)      # Windows: a read-only FILE is what rmtree cannot unlink
        else:
            tree.chmod(0o500)      # POSIX: a directory without write permission denies the unlink
        vs._remove_tree_tolerantly(tmp_path / ".git")
        assert not (tmp_path / ".git").exists()


# ── §11 — the bot writes in TWO vault folders; the sync knew only one ──────
# Found by the offline rehearsal and CONFIRMED on the live vault:
#   data/knowledge/humblewood $ git status --porcelain HumbleWood/Images
#   ?? HumbleWood/Images/Session_11_moment-1.png   (and -2, -3)
# while 25 older images in that folder ARE tracked. A session's highlights are
# archived to …/HumbleWood/Images — one level ABOVE …/HumbleWood/SessionLogs, and
# campaign_sync scoped `add -A` to the session-log folder only. So every highlight
# was written to disk, its `![[Session_11_moment-1.png]]` line was pushed inside
# notes.md, and the image itself never left the bot host: on any other machine the
# vault shows a broken embed for a moment the session log says happened.

@pytestmark_git
class TestVaultSyncCoversWhatTheBotWrites:
    async def _vault(self, tmp_path) -> pathlib.Path:
        """A vault cloned the normal way, holding the production layout."""
        remote = tmp_path / "vault.git"
        rc, out = await vs._git(["init", "--bare", "-q", "-b", "main", str(remote)], tmp_path)
        assert rc == 0, out
        seed = tmp_path / "seed2"
        seed.mkdir()
        (seed / "index.md").write_text("# vault\n", encoding="utf-8")
        (seed / "HumbleWood").mkdir()
        (seed / "HumbleWood" / "World").mkdir()
        (seed / "HumbleWood" / "World" / "Alderheart.md").write_text("# Alderheart\n", encoding="utf-8")
        for args in (["init", "-q", "-b", "main"], ["add", "-A"],
                     ["-c", "user.name=s", "-c", "user.email=s@s", "commit", "-q", "-m", "home"]):
            rc, out = await vs._git(args, seed)
            assert rc == 0, (args, out)
        rc, out = await vs._git(["push", "-q", str(remote), "main"], seed)
        assert rc == 0, out
        vault = tmp_path / "kb" / "humblewood"
        vault.parent.mkdir(parents=True)
        assert await vs.ensure_cloned(str(remote), vault, two_way=True) is None
        return vault

    def test_the_image_folder_is_named_from_the_session_log_folder(self, monkeypatch):
        """The two helpers must answer the SAME folder, or the scope the sync
        adds is not the folder the highlights are written into."""
        from bot_core import sessions as sess
        from config import settings
        monkeypatch.setattr(settings, "SESSION_IMAGES_DIR", "")
        logs = pathlib.Path("/kb/humblewood/HumbleWood/SessionLogs")
        session = logs / "SESSION_07_We_fucked_up"
        assert sess.session_images_root(logs) == sess.session_images_dir(session), \
            "…/HumbleWood/Images from both sides"
        assert vs.sessions_scope(pathlib.Path("/kb/humblewood"), sess.session_images_root(logs)) \
            == "HumbleWood/Images"

    def test_an_override_outside_the_vault_adds_no_scope(self, monkeypatch, tmp_path):
        from bot_core import sessions as sess
        from config import settings
        monkeypatch.setattr(settings, "SESSION_IMAGES_DIR", "/elsewhere/images")
        vault = tmp_path / "kb" / "humblewood"
        logs = vault / "HumbleWood" / "SessionLogs"
        assert sess.session_images_root(logs) == pathlib.Path("/elsewhere/images")
        assert vs.sessions_scope(vault, sess.session_images_root(logs)) is None

    async def test_highlights_reach_the_remote_with_the_session_log(self, tmp_path):
        vault = await self._vault(tmp_path)
        logs = vault / "HumbleWood" / "SessionLogs"
        (logs / "SESSION_11_Bridge").mkdir(parents=True)
        (logs / "SESSION_11_Bridge" / "notes.md").write_text(
            "# Session: Bridge\n\n## Momente\n\n![[Session_11_moment-1_the_bridge.png]]\n",
            encoding="utf-8")
        images = vault / "HumbleWood" / "Images"
        images.mkdir(parents=True)
        (images / "Session_11_moment-1_the_bridge.png").write_bytes(b"\x89PNG fake")

        ok, changed, err = await vs.campaign_sync(
            vault, sessions_relpath="HumbleWood/SessionLogs",
            extra_relpaths=("HumbleWood/Images",))
        assert ok, err
        assert changed is True
        names = (await vs._git(["ls-tree", "-r", "--name-only", "HEAD"], vault))[1].splitlines()
        assert "HumbleWood/SessionLogs/SESSION_11_Bridge/notes.md" in names, names
        assert "HumbleWood/Images/Session_11_moment-1_the_bridge.png" in names, \
            "the embed in notes.md must not point at a file only the bot host has"
        rc, out = await vs._git(["ls-tree", "-r", "--name-only", "main", vault], vault)
        assert "HumbleWood/Images/Session_11_moment-1_the_bridge.png" in out.splitlines(), out

    async def test_without_the_extra_scope_the_highlight_is_left_behind(self, tmp_path):
        """The pre-fix shape, pinned: the same run scoped to the session logs
        alone pushes the embed and NOT the image it points at."""
        vault = await self._vault(tmp_path)
        logs = vault / "HumbleWood" / "SessionLogs"
        (logs / "SESSION_11_Bridge").mkdir(parents=True)
        (logs / "SESSION_11_Bridge" / "notes.md").write_text(
            "# Session: Bridge\n\n## Momente\n\n![[Session_11_moment-1.png]]\n", encoding="utf-8")
        images = vault / "HumbleWood" / "Images"
        images.mkdir(parents=True)
        (images / "Session_11_moment-1.png").write_bytes(b"\x89PNG fake")

        ok, _changed, err = await vs.campaign_sync(vault, sessions_relpath="HumbleWood/SessionLogs")
        assert ok, err
        rc, out = await vs._git(["ls-tree", "-r", "--name-only", "main", vault], vault)
        names = out.splitlines()
        assert "HumbleWood/SessionLogs/SESSION_11_Bridge/notes.md" in names
        assert "HumbleWood/Images/Session_11_moment-1.png" not in names, \
            "this is the bug: the notes.md embed reached the vault, the image did not"

    async def test_a_scope_whose_folder_does_not_exist_yet_does_not_break_the_tick(self, tmp_path):
        """A fresh vault has no Images/ folder until the first highlight is
        painted. Asking git about it used to fail the whole commit step —
        ``fatal: pathspec 'HumbleWood/Images' did not match any files`` — which
        would have stopped the session notes from syncing on every tick."""
        vault = await self._vault(tmp_path)
        logs = vault / "HumbleWood" / "SessionLogs"
        (logs / "SESSION_12").mkdir(parents=True)
        (logs / "SESSION_12" / "notes.md").write_text("# Session\n", encoding="utf-8")

        ok, changed, err = await vs.campaign_sync(
            vault, sessions_relpath="HumbleWood/SessionLogs",
            extra_relpaths=("HumbleWood/Images",))
        assert ok, err
        assert changed is True
        assert not (vault / "HumbleWood" / "Images").exists()
        rc, out = await vs._git(["ls-tree", "-r", "--name-only", "main", vault], vault)
        assert "HumbleWood/SessionLogs/SESSION_12/notes.md" in out.splitlines(), out

    async def test_a_local_edit_outside_the_scopes_is_still_left_alone(self, tmp_path):
        """The scope rule survives the widening: a hand edit elsewhere in the
        vault is the user's, and the bot must not commit it."""
        vault = await self._vault(tmp_path)
        (vault / "HumbleWood" / "World" / "Alderheart.md").write_text(
            "# Alderheart\n\nHand-edited on the bot host.\n", encoding="utf-8")
        logs = vault / "HumbleWood" / "SessionLogs"
        (logs / "SESSION_12").mkdir(parents=True)
        (logs / "SESSION_12" / "notes.md").write_text("# Session\n", encoding="utf-8")

        ok, _changed, err = await vs.campaign_sync(
            vault, sessions_relpath="HumbleWood/SessionLogs",
            extra_relpaths=("HumbleWood/Images",))
        assert ok, err
        rc, out = await vs._git(["ls-tree", "-r", "--name-only", "main", vault], vault)
        names = out.splitlines()
        assert "HumbleWood/SessionLogs/SESSION_12/notes.md" in names
        rc, status = await vs._git(["status", "--porcelain"], vault)
        assert "HumbleWood/World/Alderheart.md" in status, "still uncommitted, as it was"


# ── §9 — one malformed queue entry poisoned every future delivery ──────────

class TestNextSessionReminderQueueHardened:
    def _write_store(self, tmp_path, payload: dict) -> pathlib.Path:
        p = tmp_path / "sessions_store.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_malformed_entry_is_dropped_at_load_and_the_good_ones_survive(
            self, tmp_path, monkeypatch):
        p = self._write_store(tmp_path, {
            "next_session_reminders": [
                {"message": "no channel id at all"},
                {"channel_id": "not-a-snowflake", "message": "bad id"},
                {"channel_id": 123, "message": ""},
                7,
                {"channel_id": 555, "message": "bring the map"},
            ]})
        monkeypatch.setattr(S, "_store_path", p)
        S.load_persisted()
        queued = S.list_queued_reminders()
        assert [r["message"] for r in queued] == ["bring the map"], queued
        assert queued[0]["channel_id"] == 555

    @pytest.mark.asyncio
    async def test_delivery_survives_a_bad_entry_and_still_delivers_the_good_ones(self):
        """The KeyError used to escape deliver_queued_reminders, so the VALID
        entry behind it was never delivered either — on every start, forever."""
        S._state["next_session_reminders"] = [
            {"message": "orphan, no channel_id"},
            {"channel_id": 777, "message": "good reminder"},
        ]
        chan = MagicMock()
        chan.send = AsyncMock()
        bot = MagicMock()
        bot.get_channel.side_effect = lambda cid: chan if cid == 777 else None
        with patch("bot_core.channel_delivery.get_bot", return_value=bot):
            n = await S.deliver_queued_reminders(bot)
        assert n == 1, "the valid reminder must still be delivered"
        assert not any("orphan" in c.args[0] for c in chan.send.await_args_list)
        assert "good reminder" in chan.send.await_args.args[0]

    def test_queueing_rejects_an_unusable_channel_instead_of_storing_a_time_bomb(self):
        with pytest.raises(ValueError):
            S.queue_next_session_reminder("not-a-channel", "message")
        with pytest.raises(ValueError):
            S.queue_next_session_reminder(123, "   ")
        assert S.list_queued_reminders() == []

    @pytest.mark.asyncio
    async def test_an_empty_reminder_is_refused_by_the_command(self, ix):
        """§9 at the boundary: the command is where a validation error becomes a
        sentence the user can act on, not a traceback."""
        from commands.session_commands import handle_remind_next_session
        await handle_remind_next_session(ix, "   ")
        assert any("reminder is empty" in m for m in ix._sent)
        assert S.list_queued_reminders() == []

    @pytest.mark.asyncio
    async def test_a_reminder_the_store_rejects_is_said_and_not_stored(self, ix, monkeypatch):
        from commands.session_commands import handle_remind_next_session

        def refuse(channel_id, message):
            raise ValueError("channel id is not a number")

        monkeypatch.setattr(S, "queue_next_session_reminder", refuse)
        await handle_remind_next_session(ix, "a thing")
        assert any("Could not queue the reminder" in m and "not a number" in m for m in ix._sent)
        assert S.list_queued_reminders() == []


# ── §10 — the commands must not reach into the store's private layout ─────

class TestSessionSurfaceIsPublic:
    def test_session_commands_uses_no_private_sessions_helpers(self):
        """commands/session_commands.py read ``S._SUBDIR_*``, ``S._session_docs``
        and ``S._session_dir`` — the store's private layout (the P3 rule: a
        package talks to its neighbour through that neighbour's public surface)."""
        import inspect
        import commands.session_commands as sc
        src = inspect.getsource(sc)
        offenders = [name for name in dir(S)
                     if name.startswith("_") and f"S.{name}" in src]
        assert offenders == [], f"private store members used by the command layer: {offenders}"

    def test_public_layout_names_exist(self):
        assert S.SUBDIR_ATTACHMENTS == ".attachments"
        assert S.SUBDIR_TRANSCRIPTS == ".transcripts"
        assert S.NOTES_FILE == "notes.md"
        assert callable(S.session_folder)
        assert callable(S.session_document_entries)

    @pytest.mark.asyncio
    async def test_session_info_lists_documents_through_the_public_surface(self, ix):
        from commands.session_commands import handle_session_info
        S.start_session(name="Listing")
        s = S.get_current_session()
        S.add_document("the log text", title="Session log", session=s)
        S.add_note("a note", author="Alice")
        await handle_session_info(ix)
        text = ix._sent[0]
        assert "Attachments (1)" in text and ".md" in text, text
        assert "the log text" not in text, "the listing shows names, not bodies"


# ── §12 — a cancelled index task escaped the "never raises" guard ─────────
# Found by the offline rehearsal's REAL run (scripts/qa_p5_session_rehearsal.py),
# not by a unit test: with no embedding backend reachable, the task that keeps a
# session file RAG-searchable was cancelled inside kb/index.py, and _on_done read
# its result with `except Exception` — CancelledError is a BaseException, so it
# escaped and asyncio reported "Exception in callback _index_session_file…._on_done()"
# with a full traceback, from a function whose docstring says "Never raises".

class TestSessionFileIndexingNeverRaises:
    @pytest.mark.asyncio
    async def test_a_cancelled_index_task_is_logged_and_not_left_to_asyncio(self, tmp_path, monkeypatch, caplog):
        import kb.retrievers as retrievers

        async def cancelled(path):        # what a backend timeout does downstream
            raise asyncio.CancelledError()

        monkeypatch.setattr(retrievers, "update_kb_document", cancelled)
        f = tmp_path / "notes.md"
        f.write_text("session body", encoding="utf-8")

        reported: list[dict] = []
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _l, ctx: reported.append(ctx))
        try:
            S._index_session_file(f)
            for _ in range(20):
                await asyncio.sleep(0)     # let the task and its callback run
        finally:
            loop.set_exception_handler(previous)

        assert reported == [], f"asyncio had to report the callback: {reported}"
        assert "was cancelled" in caplog.text, caplog.text

    @pytest.mark.asyncio
    async def test_an_index_task_that_raises_normally_is_still_only_a_log_line(self, tmp_path, monkeypatch, caplog):
        import kb.retrievers as retrievers

        async def broken(path):
            raise RuntimeError("index store is closed")

        monkeypatch.setattr(retrievers, "update_kb_document", broken)
        f = tmp_path / "notes.md"
        f.write_text("session body", encoding="utf-8")

        reported: list[dict] = []
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _l, ctx: reported.append(ctx))
        try:
            S._index_session_file(f)
            for _ in range(20):
                await asyncio.sleep(0)
        finally:
            loop.set_exception_handler(previous)

        assert reported == [], reported
        assert "index store is closed" in caplog.text, caplog.text
