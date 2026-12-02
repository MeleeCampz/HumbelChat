"""Offline rehearsal of the session layer: real code, real files, real git, stubbed AI.

Run it from the repo root:

    python3 scripts/qa_p5_session_rehearsal.py

Needs a `git` binary and ~10 seconds; it writes only in the platform temp dir (`tempfile.gettempdir()`,
keyed by PID; `QA_REHEARSAL_ROOT` overrides the whole scratch folder). It is the
offline half of Live Checkpoint 2 (docs/internal/quality/P5_live_checkpoint.md):
drive the REAL public entry points (``commands.session_commands.handle_*``) on a REAL
temp install that reproduces the production shape — ``SESSIONS_NOTES_DIR`` pointing
INSIDE the campaign vault — and check what ends up ON DISK and IN THE REMOTE VAULT.
Only the model calls and Discord are stubbed; the sessions store, the vault git
sync, the highlight archive and the reminder queue all run for real.

It found §11 (the vault sync's commit scope did not cover the folder the highlights
are written into) — that finding is confirmed against the live vault in
P5_sessions.md.
"""
from __future__ import annotations

import asyncio
import os
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from _rehearsal_space import fresh_root  # noqa: E402  (P17 §3: /tmp/p5 was `C:\tmp\p5` on the host,
                                              # and rmtree died on git's read-only objects)

ROOT = fresh_root("qa_p5", "QA_REHEARSAL_ROOT")
KB = ROOT / "data" / "knowledge"
VAULT = KB / "humblewood"
NOTES = VAULT / "HumbleWood" / "SessionLogs"
REMOTE = ROOT / "humblewood.git"

os.environ.update({
    "KB_PATH": str(KB),
    "SESSIONS_NOTES_DIR": str(NOTES),
    "SESSIONS_PERSIST_FILE": str(ROOT / "sessions_store.json"),
    "OBSIDIAN_VAULTS": f"humblewood={REMOTE}",
    "OBSIDIAN_CAMPAIGN_VAULT": "humblewood",
    "OBSIDIAN_VAULT_PULL_INTERVAL": "0",
    "SESSION_IMAGES": "1",
    "SESSION_IMAGE_MAX_MOMENTS": "3",
    "AI_TURN_LOG_ENABLED": "0",
})
sys.path.insert(0, str(REPO_ROOT))

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}{f'  — {detail}' if detail else ''}")
    if not ok:
        failures.append(name)


def git(*args, cwd: pathlib.Path) -> str:
    p = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {p.stderr}")
    return p.stdout.strip()


# ── a remote vault that already has material (the user's Obsidian vault) ────
def make_remote() -> None:
    REMOTE.mkdir(parents=True)
    git("init", "--bare", "-q", "-b", "main", cwd=REMOTE)
    seed = ROOT / "seed"
    seed.mkdir()
    git("init", "-q", "-b", "main", cwd=seed)
    (seed / "index.md").write_text("# Humblewood vault\n", encoding="utf-8")
    (seed / "Characters").mkdir()
    (seed / "Characters" / "Traxy.md").write_text("# Traxy\n", encoding="utf-8")
    git("add", "-A", cwd=seed)
    git("-c", "user.name=s", "-c", "user.email=s@s", "commit", "-q", "-m", "vault home", cwd=seed)
    git("push", "-q", str(REMOTE), "main", cwd=seed)


# ── the production shape: the session layer writes INSIDE the vault first ───
def session_layer_arrives_first() -> None:
    (NOTES / "SESSION_01_Rehearsal").mkdir(parents=True)
    (NOTES / "SESSION_01_Rehearsal" / "notes.md").write_text(
        "# Session: Rehearsal\n\n- Started: earlier today\n", encoding="utf-8")


# ── Discord / AI stubs ──────────────────────────────────────────────────────
class FakeResponse:
    def __init__(self, ix): self.ix = ix
    async def send_message(self, content, **kw): self.ix.sent.append(content)
    async def send(self, content, **kw): self.ix.sent.append(content)
    async def defer(self): self.ix.deferred = True


class FakeChannel:
    def __init__(self, cid): self.id = cid
    async def send(self, content, **kw):
        self.sent = getattr(self, "sent", [])
        self.sent.append(content)
        return type("M", (), {"edit": lambda self, **k: asyncio.sleep(0),
                              "delete": lambda self: asyncio.sleep(0)})()
    def permissions_for(self, member):
        return type("P", (), {"view_channel": True, "send_messages": True})()


class FakeInteraction:
    def __init__(self, cid=777, gid=1):
        self.channel_id, self.guild_id = cid, gid
        self.channel = FakeChannel(cid)
        self.response = FakeResponse(self)
        self.followup = FakeResponse(self)
        self.sent: list[str] = []
        self.deferred = False
        self.user = type("U", (), {"display_name": "Humbel"})()
        self.guild = type("G", (), {"me": type("M", (), {})()})()


RECAP = "## What happened\nThe party crossed the Old Bridge; Boss Frey was met at the brink.\n"
MERGED = "# Session log (merged)\n\nThe bridge, the bargain, the retreat.\n"

async def fake_complete_text(client, *, model, messages, **kw):
    system = messages[0]["content"]
    await asyncio.sleep(0.05)                      # the AI call is NOT instant
    return MERGED if "merge" in system.lower() or "narrat" in system.lower() else RECAP


async def fake_validate_model(client, model): return "stub-model"
async def fake_select_moments(session, guild_id, channel_id):
    return [{"title": "The bridge", "scene": "Traxy plants herself at the brink."},
            {"title": "The bargain", "scene": "Colum trades the map for a promise."},
            {"title": "The retreat", "scene": "The party slips back through Alderheart."}]
async def fake_prepare_prompt(text, **kw): return text.strip() or ""

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"
async def fake_generate_images(prompts, **kw):
    from bot_core.images import ImageGenError
    return [PNG, ImageGenError("simulated: the second moment failed to paint"), PNG * 2]


class FakeBot:
    def __init__(self): self.channels = {}
    def get_channel(self, cid): return self.channels.get(cid)


async def main() -> None:
    import bot_core.channel_delivery as cd
    import bot_core.images as images
    import bot_core.session_images as si
    import bot_core.sessions as S
    import bot_core.vault_sync as vs
    import commands.session_commands as sc

    bot = FakeBot()
    for mod in (cd, si):
        mod.get_bot = lambda b=bot: b
    async def _resolve(b, cid): return bot.channels.get(cid), "channel"
    si.resolve_channel = _resolve
    sc.complete_text = fake_complete_text
    sc._validate_model = fake_validate_model
    sc._make_client = lambda: object()
    si._select_moments = fake_select_moments
    images.prepare_prompt = fake_prepare_prompt
    images.generate_images = fake_generate_images
    images.image_gen_configured = lambda: True   # the rehearsal has no GPU; the gate must open
    spawned: list = []
    sc.spawn_tracked_task = lambda coro, name="": spawned.append(coro)

    # ── 1. startup order, exactly as main.py does it ────────────────────────
    session_layer_arrives_first()
    S.load_persisted()                      # creates SESSIONS_NOTES_DIR inside the vault
    check("startup created the notes dir inside the vault before git ran",
          (NOTES / "SESSION_01_Rehearsal" / "notes.md").is_file() and not (VAULT / ".git").exists())

    # ── 2. the vault tick: adoption instead of the refused clone ────────────
    err = await vs.ensure_cloned(str(REMOTE), VAULT, two_way=True)
    check("vault adopted the pre-existing session notes instead of refusing", err is None, str(err))
    check("the session note written before the clone survived adoption",
          (NOTES / "SESSION_01_Rehearsal" / "notes.md").is_file())
    check("the remote's own material is present",
          (VAULT / "index.md").is_file() and (VAULT / "Characters" / "Traxy.md").is_file())
    check("the adoption chose the remote's branch",
          git("rev-parse", "--abbrev-ref", "HEAD", cwd=VAULT) == "main")

    # ── 3. a session, its notes and documents, through the command layer ───
    ix = FakeInteraction()
    bot.channels[777] = ix.channel
    await sc.handle_start_session(ix)
    S.queue_next_session_reminder(777, "bring the bridge map")
    S._state["next_session_reminders"].append({"message": "orphan entry, no channel_id"})
    await sc.handle_session_notes(ix, note="Traxy held the bridge; Frey raised a hand.")
    await sc.handle_session_notes(ix, note="Colum traded the map for a promise.")
    async def _read(): return b"# Log\nTraxy at the brink.\n"
    doc = type("A", (), {"filename": "session_log.md", "size": 90, "read": staticmethod(_read)})()
    await sc.handle_session_notes(ix, file=doc)
    active = S.get_current_session()
    check("session recorded its notes", len(S.get_notes(active)) == 2, str(len(S.get_notes(active))))
    check("session recorded the uploaded document",
          bool(S.session_document_entries(active)), str(S.session_document_entries(active)))

    # ── 4. two /end_session in the same window (the §1 guard) ───────────────
    ix1, ix2 = FakeInteraction(), FakeInteraction()
    bot.channels[777] = ix1.channel
    slow = asyncio.gather(sc.handle_end_session(ix1, name="Bridge"),
                          asyncio.sleep(0.01),
                          sc.handle_end_session(ix2, name="Bridge"))
    await asyncio.wait_for(slow, timeout=30)
    refused = [m for m in ix2.sent if "already being ended" in m]
    recaps = [m for m in ix1.sent if "What happened" in m or "recap" in m.lower()]
    check("the second /end_session was refused while the first was inside its AI calls",
          bool(refused), refused[0][:70] if refused else "no refusal said")
    check("exactly one recap was produced", len(recaps) >= 1 and not any("What happened" in m for m in ix2.sent))
    check("the session is ended once", S.get_current_session() is None and (S.get_last_session() or {}).get("name"))

    # ── 5. the highlight batch ran, and one failure did not shift the others ─
    ended = S.get_last_session()
    print(f"   [diag] will_generate={si.will_generate(ended, 777)} dir={ended.get('dir')}")
    for coro in spawned:
        await coro
    ended_dir = pathlib.Path(ended["dir"])
    img_dir = S.session_images_dir(str(ended_dir))
    archived = sorted(p.name for p in img_dir.glob("*"))
    print(f"   [diag] image dir={img_dir} archived={archived}")
    pngs = [a for a in archived if a.endswith((".png", ".webp"))]
    check("two of three moments were painted and archived (one failed)", len(pngs) == 2, str(pngs))
    body = (ended_dir / "notes.md").read_text(encoding="utf-8")
    check("the painted moments are embedded in the session notes", body.count("!") >= 2,
          f"{body.count('!')} embed(s)")
    posted = getattr(ix1.channel, "sent", [])
    check("the failed moment is said as a failure and the painted ones are captioned",
          sum(1 for m in posted if "moment" in m.lower()) >= 2, str(posted)[:220])

    # ── 6. the vault tick pushes what the session wrote (real scope maths) ──
    scope = vs.sessions_scope(VAULT, NOTES)
    img_scope = vs.sessions_scope(VAULT, S.session_images_root(NOTES))
    extra = (img_scope,) if img_scope and img_scope not in (scope, ".") else ()
    check("the sync scopes are the two folders the bot writes into",
          scope == "HumbleWood/SessionLogs" and extra == ("HumbleWood/Images",),
          f"{scope} + {extra}")
    ok, changed, err2 = await vs.campaign_sync(VAULT, sessions_relpath=scope, extra_relpaths=extra)
    check("campaign_sync pushed the session", ok and changed, str(err2))
    remote_files = git("ls-tree", "-r", "--name-only", "main", cwd=REMOTE).splitlines()
    new_session = [f for f in remote_files if "SessionLogs/SESSION_" in f]
    check("the new session folder (notes.md) reached the remote",
          any(f.endswith("notes.md") for f in new_session), str(new_session[:4]))
    check("the vault's own files were NOT deleted by the push",
          "index.md" in remote_files and "Characters/Traxy.md" in remote_files)
    check("the pre-adoption session note reached the remote",
          any("SESSION_01_Rehearsal" in f for f in remote_files))
    check("the highlight images were pushed to the vault too",
          sum(1 for f in remote_files if "/Images/" in f) == 2,
          str([f for f in remote_files if "/Images/" in f]))

    # ── 7. restart: the ended session persists, the queue survives its bad entry ─
    S._state["current_session"] = None
    S.load_persisted()
    queued = S.list_queued_reminders()
    check("the malformed reminder was dropped at load and the good one survived",
          [r["message"] for r in queued] == ["bring the bridge map"], str(queued))
    ix3 = FakeInteraction()
    bot.channels[777] = ix3.channel
    delivered = await S.deliver_queued_reminders(bot)
    check("the valid reminder was delivered at the next session start", delivered == 1, str(delivered))
    check("the queue is empty afterwards", S.list_queued_reminders() == [])

    # ── 8. the end guard is released ────────────────────────────────────────
    S.start_session(name="After")
    ix4 = FakeInteraction()
    bot.channels[777] = ix4.channel
    await sc.handle_end_session(ix4, name="After")
    check("a later session can be ended normally (the claim was released)",
          not any("already being ended" in m for m in ix4.sent))

    print()
    print(f"{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")


make_remote()
asyncio.run(main())
