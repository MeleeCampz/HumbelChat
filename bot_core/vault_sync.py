"""Obsidian vault sync (#19) — git-backed KB vaults, one-way or two-way.

The user keeps their Obsidian vaults as (private) GitHub repos, synced between
machines with the Obsidian Git plugin.  This module mirrors those repos into
the knowledge base and keeps the RAG index in step:

- Every configured vault is cloned into ``<KB_PATH>/<vault-name>/`` (dot-dirs
  like ``.git/`` / ``.obsidian/`` are already skipped by the KB indexer).  When
  that folder already holds content — which is the NORMAL state for the campaign
  vault, because ``SESSIONS_NOTES_DIR`` points inside it and the session layer
  creates it at startup — it is adopted rather than skipped: see
  :func:`ensure_cloned` / :func:`_adopt_existing_dir`, since ``git clone`` refuses
  a non-empty directory.
- **One-way vaults** (the default): pure mirrors — ``fetch`` + hard reset to
  the remote; the bot never writes into them.
- **Campaign vault** (``OBSIDIAN_CAMPAIGN_VAULT``, exactly one, two-way): the
  session-notes dir is pointed inside it via ``SESSIONS_NOTES_DIR``.  Each tick
  pulls the user's Obsidian edits, then commits + pushes any local changes the
  bot made (session notes / recaps / merged logs), so those appear in Obsidian
  on every machine.

A single tracked background task (``vault_sync_loop``) does all of this on a
fixed interval; after any vault change it re-indexes only changed files via
the existing ``kb.retrievers.sync_kb_store`` path.  Git failures are logged and
retried next tick — they never crash the loop or the bot.

No new dependencies: ``subprocess`` + ``asyncio`` only, all git calls off the
event loop (P0 #4 convention).
"""
from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

log = logging.getLogger("bot.vault_sync")

#: ``user:token@`` inside a URL — replaced before anything is logged.
_CREDENTIAL_RE = re.compile(r"(?<=://)[^@/\s]+@")


def _redact(text: str) -> str:
    """Mask embedded credentials (``https://user:TOKEN@…``) for safe logging."""
    return _CREDENTIAL_RE.sub("***@", text)


def _remove_tree_tolerantly(path: pathlib.Path) -> None:
    """``shutil.rmtree`` that survives a read-only git object on Windows.

    git writes its object files 0444 and Windows refuses to unlink those; with
    ``ignore_errors=True`` the half-made ``.git`` then stayed behind, ``ensure_cloned`` saw
    ``.git`` on the next tick and returned "already cloned", and the vault was stuck on a repo
    with no remote — the exact failure the adoption rollback exists to prevent. Opening the
    refused path (the file, then its directory) and retrying the one removal is the repair;
    ``scripts/_rehearsal_space.remove_tree`` carries the same shape for the rehearsals' scratch
    trees. Kept local because production must not import from ``scripts/``.
    """
    if not path.exists():
        return

    def _retry(func: Any, failed: str) -> None:
        if func not in (os.unlink, os.rmdir):   # shutil also reports os.close/os.lstat here
            return
        target = pathlib.Path(failed)
        for p in (target, target.parent):
            try:
                os.chmod(p, 0o700)
            except OSError:
                pass
        try:
            func(failed)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        def onexc(func: Any, failed: str, exc: BaseException) -> None:
            _retry(func, failed)
        shutil.rmtree(path, onexc=onexc)
    else:  # pragma: no cover - dev/ship is 3.12; kept so 3.10/3.11 still adopt
        def onerror(func: Any, failed: str, exc_info: Any) -> None:
            _retry(func, failed)
        shutil.rmtree(path, onerror=onerror)

#: Wall-clock cap for any single git call (clone/fetch/pull/push).
GIT_TIMEOUT = 120.0

#: Local identity used when committing in the two-way campaign vault.
_BOT_GIT_NAME = "HumbelChat (bot)"
_BOT_GIT_EMAIL = "humbelchat-bot@localhost"

#: Commit message for the one-off adoption of a vault folder that already had
#: content in it (see :func:`_adopt_existing_dir`).
_ADOPT_COMMIT_MESSAGE = "adopt pre-existing vault content"


def _run_git(args: list[str], cwd: pathlib.Path) -> tuple[int, str]:
    """Run ``git <args>`` in *cwd*; return ``(returncode, output)``.

    *output* is **stdout** on success (branch names, HEAD shas, status lines)
    and the **stderr tail** on failure.  Synchronous — always call via
    :func:`asyncio.to_thread`.  Timeouts and missing git binaries are reported
    as non-zero returns, never raised.
    """
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return 1, f"git {' '.join(args)} timed out after {GIT_TIMEOUT:.0f}s"
    except (OSError, FileNotFoundError) as exc:
        return 1, f"git unavailable: {exc}"
    if proc.returncode == 0:
        return 0, (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip() or (proc.stdout or "").strip()
    if len(stderr) > 500:
        stderr = "…" + stderr[-500:]
    return proc.returncode, stderr


async def _git(args: list[str], cwd: pathlib.Path) -> tuple[int, str]:
    """Off-loop wrapper around :func:`_run_git`."""
    return await asyncio.to_thread(_run_git, args, cwd)


def parse_vaults(raw: str) -> dict[str, str]:
    """Parse ``OBSIDIAN_VAULTS`` into an ordered ``{name: git_url}`` mapping.

    Format: semicolon-separated ``name=git_url`` entries, e.g.
    ``humblewood=https://…;dnd_handbook=https://…``.  Blank and malformed
    entries (no ``=``, empty name/url) are skipped with a warning.  Names that
    would escape the KB dir (path separators / ``..``) are rejected — each
    vault is cloned to ``<KB_PATH>/<name>/``.
    """
    vaults: dict[str, str] = {}
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, url = entry.partition("=")
        name, url = name.strip(), url.strip()
        if not sep or not name or not url:
            log.warning("Vault sync: skipping malformed OBSIDIAN_VAULTS entry: %r", _redact(entry))
            continue
        if (
            ".." in pathlib.PurePosixPath(name).parts
            or "/" in name
            or "\\" in name
            or name.startswith(".")  # dot-dirs are skipped by the KB indexer
        ):
            log.warning("Vault sync: rejecting unsafe vault name: %r", name)
            continue
        vaults[name] = url
    return vaults


async def ensure_cloned(url: str, dir_path: pathlib.Path, *, two_way: bool = False) -> str | None:
    """Make *dir_path* a git checkout of *url* (clone, or adopt what is already there).

    Returns ``None`` on success (already present, freshly cloned, or adopted),
    otherwise an error string for the caller to log and retry next tick.  For
    two-way vaults a local commit identity is configured so session-note commits
    work without any host-level git config.
    """
    if (dir_path / ".git").exists():
        return None
    dir_path.parent.mkdir(parents=True, exist_ok=True)
    if dir_path.exists() and _dir_has_content(dir_path):
        return await _adopt_existing_dir(url, dir_path, two_way=two_way)
    rc, err = await _git(["clone", "--quiet", url, str(dir_path)], dir_path.parent)
    if rc != 0:
        return f"clone failed for {_redact(url)}: {(_redact(err) or 'unknown error')}"
    log.info("Vault sync: cloned %s → %s", _redact(url).split("@")[-1][:80], dir_path)
    if two_way:
        await _configure_identity(dir_path)
    return None


async def _configure_identity(dir_path: pathlib.Path) -> None:
    """Local commit identity for a two-way vault (no host git config needed)."""
    for args in (
        ["config", "user.name", _BOT_GIT_NAME],
        ["config", "user.email", _BOT_GIT_EMAIL],
    ):
        rc, err = await _git(args, dir_path)
        if rc != 0:
            log.warning("Vault sync: git config failed in %s: %s", dir_path, err)


def _dir_has_content(dir_path: pathlib.Path) -> bool:
    """Does this folder hold anything (the case ``git clone`` refuses)?"""
    try:
        return any(True for _ in dir_path.iterdir())
    except OSError:
        return False


async def _resolve_remote_branch(url: str, cwd: pathlib.Path) -> tuple[str | None, str]:
    """The remote's default branch, plus a human-readable note about what was found.

    ``ls-remote --symref HEAD`` is the honest answer.  A repo whose HEAD points at a
    missing branch answers nothing, so fall back to its only branch — or to
    main/master when it has several.  Several branches with no readable HEAD is
    refused rather than guessed: adopting a campaign vault onto the wrong branch
    would pull the wrong material into the knowledge base, and the branch a vault
    syncs is the user's decision, not a coin flip.  Never guessed from the local
    side either: the vault's branch is whatever the user's other machines push to.
    """
    rc, out = await _git(["ls-remote", "--symref", url, "HEAD"], cwd)
    if rc == 0:
        for line in out.splitlines():
            m = re.match(r"^ref:\s+refs/heads/(\S+)\s", line.strip())
            if m:
                return m.group(1), f"branch {m.group(1)}"
    rc, out = await _git(["ls-remote", "--heads", url], cwd)
    if rc != 0:
        return None, f"{_redact(url)} could not be read"
    names = [line.split("refs/heads/", 1)[1].strip()
             for line in out.splitlines() if "refs/heads/" in line]
    if not names:
        return None, f"{_redact(url)} has no branches"
    if len(names) == 1:
        return names[0], f"its only branch {names[0]}"
    for preferred in ("main", "master"):
        if preferred in names:
            return preferred, f"branch {preferred} (of {', '.join(names)})"
    return None, f"its HEAD points nowhere and it has several branches: {', '.join(names)}"


async def _adopt_existing_dir(
    url: str, dir_path: pathlib.Path, *, two_way: bool
) -> str | None:
    """Bring a pre-existing, not-yet-a-repo vault folder into git. NOTHING is deleted.

    Why this exists (P5 §8): the campaign vault is configured by pointing
    ``SESSIONS_NOTES_DIR`` *inside* it, and the session layer creates that folder
    at startup — long before ``start_vault_sync()`` ever runs.  So by the first
    vault tick the target dir exists and is non-empty, and
    ``git clone … <dir>`` refuses exactly that (“destination path … already exists
    and is not an empty directory”): the vault never synced, on every tick, and
    session notes never reached Obsidian.

    The order is chosen so that a local file is never overwritten by the remote's
    copy of it (the tempting shortcut — clone somewhere and move its ``.git`` in,
    then materialize the checkout — does exactly that, and the newer local session
    notes would be the loser):

    1. read the remote's branch first, so an unreachable remote changes nothing here;
    2. ``init`` on a branch NAMED LIKE THE REMOTE'S (``campaign_sync`` reads the
       local branch name, and an ``init`` default of ``master`` against a ``main``
       remote would fail forever);
    3. commit the local content as it is;
    4. fetch, then ``pull --rebase --autostash`` — the remote's history lands
       UNDERNEATH the local commit and the remote's files appear in the worktree.

    A conflict aborts the rebase and keeps the local commit on the correctly named
    branch: the ``.git`` stays (the next tick retries through the normal
    ``campaign_sync`` path) and no file is touched.
    """
    branch, note = await _resolve_remote_branch(url, dir_path.parent)
    if branch is None:
        # Read the remote BEFORE creating anything local: an adoption that cannot
        # decide its branch must leave the folder exactly as it found it.
        return (f"could not adopt {dir_path}: {_redact(url)} has no readable default branch "
                f"({note}) — set the remote's HEAD (or point the vault at one branch) "
                "and the next tick will sync it")

    rc, err = await _git(["init", "--quiet", "-b", branch], dir_path)
    if rc != 0:
        return f"adopt failed (git init) in {dir_path}: {err or 'unknown error'}"

    def _rollback() -> None:
        # A half-adopted checkout makes every later tick fail the same way; only
        # the .git this function created is removed.
        _remove_tree_tolerantly(dir_path / ".git")

    rc, err = await _git(["remote", "add", "origin", url], dir_path)
    if rc != 0:
        _rollback()
        return f"adopt failed (git remote add) in {dir_path}: {err or 'unknown error'}"
    if two_way:
        await _configure_identity(dir_path)

    rc, status = await _git(["status", "--porcelain"], dir_path)
    if rc != 0:
        _rollback()
        return f"adopt failed (git status) in {dir_path}: {status or 'unknown error'}"
    local_content = bool(status.strip())
    if local_content:
        for args in (["add", "-A"], ["commit", "--quiet", "-m", _ADOPT_COMMIT_MESSAGE]):
            rc, err = await _git(args, dir_path)
            if rc != 0:
                _rollback()
                return f"adopt failed (git {args[0]}) in {dir_path}: {err or 'unknown error'}"

    rc, err = await _git(["fetch", "--quiet", "origin", branch], dir_path)
    if rc != 0:
        _rollback()
        return f"clone failed for {_redact(url)}: {(_redact(err) or 'unknown error')}"

    if local_content:
        rc, err = await _git(["pull", "--rebase", "--autostash", "--quiet", "origin", branch], dir_path)
        if rc != 0:
            # Local content is KEPT (commit + branch survive) and retried next tick.
            await _git(["rebase", "--abort"], dir_path)
            log.warning(
                "Vault sync: adopting %s conflicts with %s — local content kept, "
                "resolve in Obsidian or on the bot host if it persists: %s",
                dir_path.name, _redact(url), err,
            )
            return f"adopt conflict for {dir_path.name} (local content kept): {err or 'unknown error'}"
    else:
        # Only empty folders here: nothing local can be lost.
        rc, err = await _git(["reset", "--hard", "--quiet", f"origin/{branch}"], dir_path)
        if rc != 0:
            _rollback()
            return f"adopt failed (checkout of origin/{branch}) in {dir_path}: {err or 'unknown error'}"

    log.info(
        "Vault sync: adopted pre-existing content in %s (%s, cloned remote history "
        "underneath it; nothing deleted) — %s",
        dir_path.name, f"branch {branch}", _redact(url).split("@")[-1][:80],
    )
    return None


async def mirror_pull(dir_path: pathlib.Path) -> tuple[bool, bool, str | None]:
    """One-way vault tick: hard-reset the checkout to the remote HEAD.

    The bot never writes into one-way vaults, so ``reset --hard`` is always
    safe.  Returns ``(ok, changed, error)`` — *changed* means the HEAD moved
    (or local drift was discarded), i.e. the KB index may need a refresh.
    """
    rc, branch = await _git(["rev-parse", "--abbrev-ref", "HEAD"], dir_path)
    if rc != 0 or not branch.strip():
        return False, False, f"cannot determine branch: {branch}"
    branch = branch.strip()

    before_rc, before = await _git(["rev-parse", "HEAD"], dir_path)
    if before_rc != 0:
        return False, False, f"cannot read HEAD: {before}"

    rc, err = await _git(["fetch", "--quiet", "origin", branch], dir_path)
    if rc != 0:
        return False, False, f"fetch failed: {err or 'unknown error'}"

    rc, err = await _git(["reset", "--hard", "--quiet", "FETCH_HEAD"], dir_path)
    if rc != 0:
        return False, False, f"reset failed: {err or 'unknown error'}"

    _, after = await _git(["rev-parse", "HEAD"], dir_path)
    changed = before.strip() != after.strip()
    if changed:
        log.info("Vault sync: %s updated to %s", dir_path.name, after.strip()[:8])
    return True, changed, None


def sessions_scope(vault_dir: pathlib.Path, sessions_dir: pathlib.Path) -> str | None:
    """Relative git pathspec of *sessions_dir* inside *vault_dir*, or ``None``.

    Used to scope the campaign vault's commit to the session-notes subpath so
    bot commits only ever contain session data.  Returns ``"."`` when the two
    are the same directory; ``None`` when the sessions dir is outside the
    vault (misconfiguration → caller falls back to whole-tree commits).
    """
    try:
        rel = pathlib.Path(sessions_dir).resolve().relative_to(
            pathlib.Path(vault_dir).resolve()
        )
    except ValueError:
        return None
    return rel.as_posix() or "."


async def campaign_sync(
    dir_path: pathlib.Path,
    sessions_relpath: str | None = None,
    extra_relpaths: Sequence[str] = (),
) -> tuple[bool, bool, str | None]:
    """Two-way (campaign vault) tick: pull remote edits, push local commits.

    Order per tick:
      1. ``fetch`` + ``pull --rebase --autostash`` — bring in the user's
         Obsidian edits from other machines.
      2. If the worktree is dirty (the bot wrote session notes since the last
         tick) → ``add -A`` + commit + push.  When *sessions_relpath* /
         *extra_relpaths* are given the status check and ``add`` are scoped to
         those subpaths, so local changes anywhere else in the vault are never
         committed by the bot.  The extra paths exist because the bot writes in
         more than one place: a session's key-moment images land in the vault's
         ``Images/`` folder, one level ABOVE the session-log folder, so a commit
         scoped to the session logs left every highlight on the bot host while
         the ``![[…]]`` line that references it was pushed (P5 §11).
         A rejected push gets one retry after a fresh rebase; a conflicting
         rebase is aborted, local changes are KEPT, and the tick ends with a
         warning (retried next tick).

    Returns ``(ok, index_changed, error)`` — *index_changed* covers both
    pulled remote changes and locally committed notes.
    """
    paths = [p for p in (sessions_relpath, *extra_relpaths) if p]
    # A pathspec for a folder that does not exist YET (a fresh vault: no session
    # written, no highlight painted) makes `git add` fail outright —
    # "pathspec 'HumbleWood/Images' did not match any files" — which would report
    # "commit failed" on every tick and stop the notes that COULD be pushed. Only
    # scopes that are on disk are asked about; when none are, the bot has written
    # nothing and the commit step is skipped.
    live = [p for p in paths if p == "." or (dir_path / p).is_dir()]
    scope_args = ["--", *live] if live else []
    nothing_written_yet = bool(paths) and not live
    rc, branch = await _git(["rev-parse", "--abbrev-ref", "HEAD"], dir_path)
    if rc != 0 or not branch.strip():
        return False, False, f"cannot determine branch: {branch}"
    branch = branch.strip()

    _, before = await _git(["rev-parse", "HEAD"], dir_path)

    # 1. Pull remote edits (user's Obsidian commits from other machines).
    rc, err = await _git(["fetch", "--quiet", "origin", branch], dir_path)
    if rc != 0:
        return False, False, f"fetch failed: {err or 'unknown error'}"
    rc, err = await _git(
        ["pull", "--rebase", "--autostash", "--quiet", "origin", branch], dir_path
    )
    if rc != 0:
        # Conflicting rebase (e.g. both sides touched the same note): abort,
        # keep our local changes, warn — retried on the next tick.
        await _git(["rebase", "--abort"], dir_path)
        log.warning(
            "Vault sync: %s pull conflict — kept local changes, will retry; "
            "resolve in Obsidian or on the bot host if it persists: %s",
            dir_path.name, err,
        )
        return False, False, f"pull conflict (local changes kept): {err}"

    # 2. Commit + push anything the bot wrote since the last tick.
    if nothing_written_yet:
        dirty = False
    else:
        rc, status = await _git(["status", "--porcelain", *scope_args], dir_path)
        if rc != 0:
            return False, False, f"status failed: {status}"
        dirty = bool(status.strip())
    if dirty:
        for args in (
            ["add", "-A", *scope_args],
            ["commit", "--quiet", "-m", "session notes update"],
        ):
            rc, err = await _git(args, dir_path)
            if rc != 0:
                return False, True, f"commit failed: {err or 'unknown error'}"

    # A worktree can be clean and still be AHEAD of the remote: a commit whose
    # push failed twice, and the commit _adopt_existing_dir() made, both leave
    # nothing dirty — and the dirty check alone was what decided whether to push,
    # so such a commit sat on the bot forever while the vault looked healthy and
    # the notes it held never reached Obsidian (P5 §8).
    unpushed = await _unpushed_commits(dir_path, branch)
    pushed = False
    if dirty or unpushed:
        rc, err = await _git(["push", "--quiet", "origin", branch], dir_path)
        if rc != 0:
            # Remote advanced meanwhile → rebase and retry once.
            rc2, err2 = await _git(
                ["pull", "--rebase", "--autostash", "--quiet", "origin", branch], dir_path
            )
            if rc2 != 0:
                await _git(["rebase", "--abort"], dir_path)
                log.warning(
                    "Vault sync: %s push conflict — local commit kept, will retry "
                    "next tick; resolve in Obsidian or on the bot host if it persists: %s",
                    dir_path.name, err2,
                )
                return False, True, f"push conflict (local commit kept): {err2}"
            rc, err = await _git(["push", "--quiet", "origin", branch], dir_path)
            if rc != 0:
                log.warning("Vault sync: %s push failed: %s", dir_path.name, err)
                return False, True, f"push failed: {err or 'unknown error'}"
        pushed = True
        log.info("Vault sync: %s pushed %s to origin/%s",
                 dir_path.name, "session-data commit" if dirty else f"{unpushed} unpushed commit(s)",
                 branch)

    _, after = await _git(["rev-parse", "HEAD"], dir_path)
    index_changed = before.strip() != after.strip() or dirty or unpushed > 0
    if index_changed and not pushed:
        log.info("Vault sync: %s pulled remote changes", dir_path.name)
    return True, index_changed, None


async def _unpushed_commits(dir_path: pathlib.Path, branch: str) -> int:
    """How many local commits ``origin/<branch>`` does not have (0 when unanswerable)."""
    rc, out = await _git(["rev-list", "--count", f"origin/{branch}..HEAD"], dir_path)
    if rc != 0 or not out.strip().isdigit():
        return 0
    return max(0, int(out.strip()))


async def vault_sync_loop() -> None:
    """Background loop: sync every configured vault, then re-index once.

    Runs as a tracked task (cancelled on bot shutdown).  A failing vault is
    logged and skipped — it never blocks the others or crashes the loop.
    With ``OBSIDIAN_VAULT_PULL_INTERVAL`` ≤ 0 it does a single startup pass.
    """
    from config.settings import (
        KB_PATH,
        OBSIDIAN_CAMPAIGN_VAULT,
        OBSIDIAN_VAULTS,
        OBSIDIAN_VAULT_PULL_INTERVAL,
    )

    vaults = parse_vaults(OBSIDIAN_VAULTS)
    if not vaults:
        return  # defensive — start_vault_sync() already guards this

    campaign = OBSIDIAN_CAMPAIGN_VAULT.strip()
    if campaign and campaign not in vaults:
        log.warning(
            "Vault sync: OBSIDIAN_CAMPAIGN_VAULT %r is not in OBSIDIAN_VAULTS — "
            "treating all vaults as one-way", campaign,
        )
        campaign = ""

    # Scope the campaign vault's commits to what the bot WRITES inside the vault
    # (None = whole-tree fallback): the session-log folder, and the Images/ folder
    # its highlights are archived into — one level above the logs, so it is not
    # covered by the session-log scope on its own (P5 §11).
    scope: str | None = None
    extra_scopes: tuple[str, ...] = ()
    if campaign:
        from bot_core.sessions import session_images_root
        from config.settings import SESSIONS_NOTES_DIR
        vault_dir = pathlib.Path(KB_PATH) / campaign
        scope = sessions_scope(vault_dir, pathlib.Path(SESSIONS_NOTES_DIR))
        if scope is None:
            log.warning(
                "Vault sync: SESSIONS_NOTES_DIR (%s) is outside the campaign vault "
                "(%s) — committing whole-tree changes instead",
                SESSIONS_NOTES_DIR, KB_PATH / campaign,
            )
        else:
            images_dir = session_images_root(SESSIONS_NOTES_DIR)
            image_scope = sessions_scope(vault_dir, images_dir)
            if image_scope and image_scope not in (scope, "."):
                extra_scopes = (image_scope,)
            elif image_scope is None:
                log.info(
                    "Vault sync: the session image folder (%s) is outside the campaign "
                    "vault (%s) — highlights are archived on disk and not pushed",
                    images_dir, vault_dir,
                )

    interval = OBSIDIAN_VAULT_PULL_INTERVAL
    log.info(
        "Vault sync: started (%d vault(s)%s, every %ss)",
        len(vaults),
        f", two-way: {campaign}" if campaign else "",
        interval if interval > 0 else "startup-only",
    )

    while True:
        try:
            changed_names: list[str] = []
            for name, url in vaults.items():
                vdir = pathlib.Path(KB_PATH) / name
                err = await ensure_cloned(url, vdir, two_way=(name == campaign))
                if err is not None:
                    log.warning("Vault sync: %s: %s (retrying next tick)", name, _redact(err))
                    continue
                if name == campaign:
                    ok, changed, err = await campaign_sync(
                        vdir, sessions_relpath=scope, extra_relpaths=extra_scopes)
                else:
                    ok, changed, err = await mirror_pull(vdir)
                if not ok and err:
                    log.warning("Vault sync: %s: %s (retrying next tick)", name, _redact(err))
                elif changed:
                    changed_names.append(name)

            if changed_names:
                try:
                    from kb.retrievers import sync_kb_store
                    idx, report = await sync_kb_store()
                    count = idx.count() if idx is not None else 0
                    log.info(
                        "Vault sync: %s changed — re-indexed %s file(s); index now %s chunk(s)",
                        ", ".join(changed_names),
                        report.get("changed_count", 0),
                        f"{count:,}",
                    )
                except Exception:
                    log.exception("Vault sync: KB re-index after vault changes failed")
        except Exception:
            # The loop must never die: an unexpected error (disk full, OS error
            # in mkdir, …) is logged and retried on the next tick.
            log.exception("Vault sync: unexpected error in sync tick — retrying")

        if interval <= 0:
            break
        await asyncio.sleep(interval)


def start_vault_sync() -> None:
    """Entry point called from ``main.py`` on startup.

    No-op (with an info log) when ``OBSIDIAN_VAULTS`` is empty; otherwise
    spawns the tracked background loop.
    """
    from config.settings import OBSIDIAN_VAULTS
    from utils.background_tasks import spawn_tracked_task

    if not parse_vaults(OBSIDIAN_VAULTS):
        log.info("Obsidian vault sync disabled (OBSIDIAN_VAULTS empty)")
        return
    spawn_tracked_task(vault_sync_loop(), name="obsidian-vault-sync")


__all__ = [
    "GIT_TIMEOUT",
    "_redact",
    "parse_vaults",
    "ensure_cloned",
    "mirror_pull",
    "sessions_scope",
    "campaign_sync",
    "vault_sync_loop",
    "start_vault_sync",
]
