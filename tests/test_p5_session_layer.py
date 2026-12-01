"""P5 session layer — regression tests for the defects found by the sweep audit.

Package: bot_core/sessions.py, bot_core/session_images.py, bot_core/turn_logger.py,
bot_core/vault_sync.py, commands/session_commands.py.

Every test here is written against the behaviour that SHOULD hold and was
verified to FAIL on the pre-fix code (see docs/internal/quality/P5_sessions.md,
§1–§9).  Hermetic: git runs against a local bare repo (no network), the AI
calls are stubbed, no Discord connection.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import bot_core.session_images as si
import bot_core.sessions as S
import bot_core.turn_logger as tl
import bot_core.vault_sync as vs
from bot_core import images as images
from bot_core import sessions as sessions_mod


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

        S.start_session(name="DoubleEnd")
        S.add_note("the only note", author="Alice")
        recap_calls: list[str] = []
        second_attempt: list[list[str]] = []

        async def slow_recap(*_a, **_kw):
            # While the FIRST run is inside its AI call, fire the second one.
            second_attempt.append(list(ix._sent))
            await handle_end_session(ix)
            recap_calls.append("recap")
            return "What happened: once."

        async def fake_merge(*_a, **_kw):
            return None

        with patch("commands.session_commands._generate_recap", side_effect=slow_recap), \
             patch("commands.session_commands._generate_merged_log", side_effect=fake_merge):
            await handle_end_session(ix)

        assert recap_calls == ["recap"], "the recap/merge must run exactly once"
        assert any("already" in m for m in ix._sent), "the second attempt must be refused"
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
        return None if idx in prepare_fails else f"REWRITTEN:{text[:12]}"

    async def fake_batch(prompts, size=None, on_phase=None):
        calls.append(("batch", tuple(prompts)))
        return [png for _ in prompts]

    monkeypatch.setattr(si, "_select_moments", fake_select)
    monkeypatch.setattr(images, "prepare_prompt", fake_prepare)
    monkeypatch.setattr(images, "generate_images", fake_batch)
    monkeypatch.setattr(si, "SESSION_IMAGES", True)
    monkeypatch.setattr(images, "IMAGE_MODEL", "unsloth/Qwen-Image-x")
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
        monkeypatch.setattr(images, "IMAGE_MODEL", "unsloth/Qwen-Image-x")
        s = _si_session(tmp_path)
        att = pathlib.Path(s["dir"]) / S.SUBDIR_ATTACHMENTS
        att.mkdir(parents=True)
        (att / "log.md").write_text("x" * 120_000, encoding="utf-8")
        assert si.will_generate(s, 123) is True

    def test_will_generate_false_when_nothing_is_recorded(self, monkeypatch, tmp_path):
        monkeypatch.setattr(si, "SESSION_IMAGES", True)
        monkeypatch.setattr(images, "IMAGE_MODEL", "unsloth/Qwen-Image-x")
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
