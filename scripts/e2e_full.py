#!/usr/bin/env python3
"""One command that drives the WHOLE slash-command surface — including the tiers that
write state — without touching production data.

Why this exists
---------------
``scripts/e2e_emulate.py --all`` already drives every registered command with a mock
interaction, but it reads PRODUCTION paths: ``/upload_kb`` would land a document in the
real knowledge base, ``/clear_history`` would empty the live history file, ``/end_session``
would close the guild's running session, and ``/reindex_kb`` would rewrite the 130 MB
production vector index. That is why the ``mutating`` and ``heavy`` tiers were opt-in and
in practice never run unattended — the half of the surface where the writes happen was
the half nobody exercised.

This script closes that gap by ISOLATION, not by trust:

1. it builds a scratch tree under ``data/.e2e_scratch/run-<ts>/`` (inside the ``./data``
   bind mount, so the container sees it at ``/app/data/.e2e_scratch/run-<ts>/``);
2. it copies the knowledge base — docs, session notes AND ``.vector_index_cache/`` —
   so dense retrieval works and ``/reindex_kb`` never rebuilds from scratch;
3. it copies the item tables and starts empty history / session / reminder stores;
4. it runs ``scripts/e2e_emulate.py --all`` inside the running bot container with every
   one of those paths overridden by ``docker compose exec -e`` **before** ``import main``
   reads ``config.settings``;
5. it proves the isolation afterwards: the production state files' size+mtime are
   compared before and after, and a change is a FAIL, not a footnote;
6. it writes ``report.json`` next to the scratch tree and prints one summary line
   (``E2E_FULL_JSON={…}``) for a machine reader.

Usage (from the repo root, host venv — it shells out to ``docker compose exec``):

    .\\.venv\\Scripts\\python.exe scripts\\e2e_full.py              # safe,chat,image,mutating
    .\\.venv\\Scripts\\python.exe scripts\\e2e_full.py --tiers all  # + heavy (/sync_kb, /reindex_kb)
    .\\.venv\\Scripts\\python.exe scripts\\e2e_full.py --tiers mutating --keep

``paint`` and ``discord`` are refused by name: a real ``/generate_image`` owns the 4070 and
must be run by a person (AGENTS.md GPU split), and ``/sync`` re-uploads the global command
set over the live Discord API — a mock interaction has no logged-in client, so an automated
row would report its failure reply as a pass. The scratch tree is removed on exit unless
``--keep``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: Everything the run creates lives under here. Inside the bind mount on purpose: the
#: container reaches the same tree as `/app/data/.e2e_scratch/...`, so no `docker cp` and
#: no container-local temp dir that a crash would leak.
SCRATCH_PARENT = ROOT / "data" / ".e2e_scratch"
_CONTAINER_DATA = "/app/data"
CONTAINER_SCRATCH_PARENT = f"{_CONTAINER_DATA}/.e2e_scratch"

#: Tiers this script can isolate. `paint` (owns the 4070) and `discord` (needs a logged-in
#: client for /sync) are deliberately absent — see the module docstring.
DEFAULT_TIERS = ("safe", "chat", "image", "mutating")
ALL_TIERS = ("safe", "chat", "image", "mutating", "heavy")
REFUSED_TIERS: dict[str, str] = {
    "paint": "a real /generate_image owns the 4070 and is run by a person with the card in "
             "image mode (AGENTS.md). The dry tier 'image' covers the rewrite.",
    "discord": "/sync re-uploads the global command set over the LIVE Discord API; a mock "
               "interaction has no logged-in client, so an automated row would report the "
               "failure reply as a pass. Run it with the real bot instead.",
}

#: Production state a scratch run must NOT move. (path relative to the repo root)
#: size+mtime is the comparison — a content hash of the 130 MB index would cost more than
#: the run it is guarding.
PRODUCTION_WATCH: tuple[str, ...] = (
    "data/history.json",
    "data/sessions.json",
    "data/reminders.json",
    "data/items/.rolled_state.json",
    "data/items/.roll_messages.json",
)

#: State the RUNNING bot writes on its own clock (the vault sync / contextual fill loops),
#: so a change here is not evidence about this run. Measured 2026-12-05: the first full run
#: reported `vector_index.db` changed with all 27 scenarios passing and the path override in
#: place — the live bot had re-indexed its own vault a minute earlier. Watching it would make
#: the isolation check lie in the noisy direction, which is worse than not watching it.
BOT_MAINTAINED_WATCH: tuple[str, ...] = (
    "data/knowledge/.vector_index_cache/vector_index.db",
    "data/knowledge/.vector_index_cache/context_lines.json",
)

#: What a WRITE tier must leave behind in the scratch tree. If the override held, these exist
#: there; if it silently pointed at production, the scratch tree stays empty and nothing else
#: in this report would say so (the isolated rows all PASS either way).
SCRATCH_EVIDENCE: tuple[str, ...] = (
    "sessions.json",
    "reminders.json",
    "items/.rolled_state.json",
    "kb/e2e-surface.txt",
)


# ───────────────────────────── the scratch tree ─────────────────────────────

@dataclass
class Scratch:
    root: pathlib.Path
    container_root: str
    env: dict[str, str] = field(default_factory=dict)
    copied: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {"root": str(self.root), "container_root": self.container_root,
                "env": self.env, "copied": self.copied, "notes": self.notes}


def _log(msg: str) -> None:
    print(msg, flush=True)


def _snapshot(files: Iterable[pathlib.Path]) -> dict[str, tuple[int, int] | None]:
    out: dict[str, tuple[int, int] | None] = {}
    for p in files:
        try:
            st = p.stat()
        except OSError:
            out[str(p)] = None
            continue
        out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def _sqlite_snapshot(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copy a live SQLite DB consistently (the bot holds it open and writes to it).

    A plain file copy of a database that another process is writing can land mid-commit;
    the index then fails its own validation and `/reindex_kb` rebuilds from documents —
    minutes of embedding for a copy defect. `Connection.backup` is the supported way to
    read a live database, and a read-only open is enough for it."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        dst_conn = sqlite3.connect(str(dst))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def _copy_file(src: pathlib.Path, dst: pathlib.Path) -> None:
    if src.suffix == ".db":
        try:
            _sqlite_snapshot(src, dst)
            return
        except sqlite3.Error:
            pass  # not a database we can open read-only: fall through to a plain copy
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: pathlib.Path, dst: pathlib.Path) -> int:
    """Copy *src* into *dst*, file by file, so a live SQLite DB gets a consistent snapshot."""
    n = 0
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        _copy_file(item, target)
        n += 1
    return n


def prepare_scratch(*, keep_kb: bool = True) -> Scratch:
    """Build ``data/.e2e_scratch/run-<ts>/`` and return the env that points the bot at it."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    root = SCRATCH_PARENT / f"run-{stamp}"
    root.mkdir(parents=True, exist_ok=False)
    container_root = f"{CONTAINER_SCRATCH_PARENT}/{root.name}"
    sc = Scratch(root=root, container_root=container_root)

    started = time.perf_counter()
    if keep_kb:
        kb_src = ROOT / "data" / "knowledge"
        if not kb_src.is_dir():
            raise SystemExit(f"ERROR: {kb_src} does not exist — the scratch run has no index to copy")
        n = _copy_tree(kb_src, root / "kb")
        sc.copied.append(f"knowledge/{n} files")
        if (root / "kb" / ".vector_index_cache" / "vector_index.db").is_file():
            sc.notes.append("vector index copied (a /reindex_kb write hits the copy, not production)")
        else:
            sc.notes.append("WARNING: no vector index in the copy — a dense query would rebuild it")

    items_src = ROOT / "data" / "items"
    if items_src.is_dir():
        n = _copy_tree(items_src, root / "items")
        sc.copied.append(f"items/{n} files")

    # Empty-but-present stores: a scenario asserts on the *fresh* answer ("no history"),
    # so the files must not exist yet. The directories do.
    for rel in ("ai_turns", "session_images", "kb/session_notes"):
        (root / rel).mkdir(parents=True, exist_ok=True)

    sc.env = scratch_env(root, container_root)
    _assert_isolated(sc)
    sc.notes.append(f"scratch tree built in {time.perf_counter() - started:.1f}s")
    return sc


def scratch_env(root: pathlib.Path, container_root: str) -> dict[str, str]:
    """Every setting that decides WHERE a command writes, pointed at the scratch tree.

    `docker compose exec -e` sets these before `import main` reads `config.settings`, which
    is the only moment that matters: `KB_PATH`, `ITEMS_DIR`, `SESSIONS_NOTES_DIR` and the
    four persistence paths are module constants read at import."""
    c = container_root
    return {
        "KB_PATH": f"{c}/kb",
        "SESSIONS_NOTES_DIR": f"{c}/kb/session_notes",
        "ITEMS_DIR": f"{c}/items",
        "HISTORY_PERSIST_FILE": f"{c}/history.json",
        "SESSIONS_PERSIST_FILE": f"{c}/sessions.json",
        "REMINDERS_PERSIST_FILE": f"{c}/reminders.json",
        "AI_TURN_LOG_DIR": f"{c}/ai_turns",
        "SESSION_IMAGES_DIR": f"{c}/session_images",
        # A scratch run must not re-clone the Obsidian vaults (network + token) or start
        # the background fill: neither is a command's job, both can outlive the run.
        "OBSIDIAN_VAULT_PULL_INTERVAL": "0",
        "CONTEXTUAL_BACKGROUND_FILL": "0",
    }


def _assert_isolated(sc: Scratch) -> None:
    """Every overridden path must resolve under the scratch root. A typo here would point a
    mutating command at production, so it is a hard failure, not a note."""
    inside = sc.root.resolve()
    for key, value in sc.env.items():
        if not value.startswith("/"):
            continue  # not a path-shaped override (intervals/flags)
        prefix = sc.container_root + "/"
        if not value.startswith(prefix):
            raise SystemExit(f"ERROR: {key}={value} is outside {sc.container_root} — "
                             f"refusing to run a mutating tier against a production path")
        host = sc.root / value[len(prefix):]
        try:
            host.resolve().relative_to(inside)
        except (ValueError, OSError):
            raise SystemExit(f"ERROR: {key}={value} does not resolve under {inside} — refusing to run")


# ───────────────────────────── running the tiers ─────────────────────────────

def _docker_ps_bot() -> tuple[bool, str]:
    proc = subprocess.run(["docker", "compose", "ps", "--status", "running", "--format", "json"],
                          cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                          errors="backslashreplace")
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "docker compose ps failed").strip()[:300]
    text = proc.stdout.strip()
    return ("humbelchat-bot" in text or '"bot"' in text), text[:300]


def run_tiers(sc: Scratch, tiers: Sequence[str], *, timeout: int) -> tuple[int, dict[str, Any]]:
    """Run the emulator in the container with the scratch env, and return (exit, surface_json)."""
    argv = ["docker", "compose", "exec", "-T"]
    for key, value in sc.env.items():
        argv += ["-e", f"{key}={value}"]
    argv += ["bot", "python", "scripts/e2e_emulate.py", "--all", "--tiers", ",".join(tiers),
             "--json"]
    _log(f"  $ {' '.join(argv[:3])} … --tiers {','.join(tiers)}")
    started = time.perf_counter()
    proc = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="backslashreplace")
    elapsed = time.perf_counter() - started
    payload: dict[str, Any] = {"elapsed_s": round(elapsed, 1), "exit": proc.returncode,
                               "results": [], "passed": 0, "failed": 0, "stderr_tail": ""}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("SURFACE_JSON="):
            try:
                payload.update(json.loads(line[len("SURFACE_JSON="):]))
            except json.JSONDecodeError:
                payload["notes"] = ["SURFACE_JSON line was not parseable"]
    if not payload["results"]:
        tail = [l for l in (proc.stdout + proc.stderr).splitlines() if l.strip()][-8:]
        payload["stderr_tail"] = " | ".join(tail)[:600]
    return proc.returncode, payload


def scratch_evidence(root: pathlib.Path) -> list[str]:
    """The scratch files a write tier should have produced (see SCRATCH_EVIDENCE)."""
    return [rel for rel in SCRATCH_EVIDENCE if (root / rel).is_file()]


def _changed_production(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    changed = []
    for key, was in before.items():
        if after.get(key) != was:
            changed.append(pathlib.Path(key).name + ("" if after.get(key) else " (vanished)"))
    return changed


# ───────────────────────────── reporting ─────────────────────────────

def _print_results(payload: dict[str, Any], tiers: Sequence[str]) -> None:
    rows = payload.get("results") or []
    if not rows:
        _log(f"  no scenario rows came back (exit {payload.get('exit')}): "
             f"{payload.get('stderr_tail') or 'no output'}")
        return
    for row in rows:
        status = row.get("status", "?")
        line = f"  {status:4}  {row.get('command', '?'):22} [{row.get('tier', '?'):8}]"
        if row.get("secs"):
            line += f" {row['secs']:>6.1f}s"
        if row.get("reason"):
            line += f"  — {row['reason']}"
        _log(line)
    _log(f"  {payload.get('passed', 0)}/{len(rows)} scenario(s) passed — tiers {','.join(tiers)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiers", default=",".join(DEFAULT_TIERS),
                        help=f"comma-separated tiers; 'all' = {','.join(ALL_TIERS)} "
                             f"(default: {','.join(DEFAULT_TIERS)})")
    parser.add_argument("--keep", action="store_true", help="keep the scratch tree after the run")
    parser.add_argument("--timeout", type=int, default=5400,
                        help="seconds the whole emulator run may take (default 5400; /reindex_kb "
                             "embeds the corpus)")
    parser.add_argument("--json", action="store_true",
                        help="only the E2E_FULL_JSON summary line on stdout (progress on stderr)")
    args = parser.parse_args(argv)

    tiers = ALL_TIERS if args.tiers.strip() == "all" else tuple(
        t.strip() for t in args.tiers.split(",") if t.strip())
    refused = [t for t in tiers if t in REFUSED_TIERS]
    if refused:
        for tier in refused:
            _log(f"REFUSED tier {tier!r}: {REFUSED_TIERS[tier]}")
        return 2

    stream = sys.stderr if args.json else sys.stdout
    def say(msg: str) -> None:
        print(msg, file=stream, flush=True)

    up, detail = _docker_ps_bot()
    if not up:
        say(f"FAIL: the bot container is not running ({detail}) — `docker compose up -d --build` "
            f"first: the emulator imports the bot INSIDE the container.")
        _emit_summary({"ok": False, "reason": "bot container not running", "tiers": list(tiers)})
        return 1

    say(f"e2e_full — scratch-isolated surface run ({','.join(tiers)})")
    try:
        sc = prepare_scratch()
    except SystemExit as exc:
        say(str(exc))
        _emit_summary({"ok": False, "reason": str(exc), "tiers": list(tiers)})
        return 1
    say(f"  scratch {sc.root}")
    for note in sc.notes:
        say(f"  {note}")
    say(f"  overrides: {', '.join(k for k in sc.env if 'PERSIST' in k or k in ('KB_PATH', 'ITEMS_DIR', 'SESSIONS_NOTES_DIR'))}")

    watched = [ROOT / rel for rel in PRODUCTION_WATCH]
    before = _snapshot(watched)
    maintained_before = _snapshot([ROOT / rel for rel in BOT_MAINTAINED_WATCH])
    scratch_index = [sc.root / "kb" / ".vector_index_cache" / "vector_index.db"]
    index_before = _snapshot(scratch_index)

    exit_code, payload = run_tiers(sc, tiers, timeout=args.timeout)

    changed = _changed_production(before, _snapshot(watched))
    maintained = _changed_production(maintained_before,
                                     _snapshot([ROOT / rel for rel in BOT_MAINTAINED_WATCH]))
    evidence = scratch_evidence(sc.root)
    index_written = _changed_production(index_before, _snapshot(scratch_index))
    writes_expected = bool(set(tiers) & {"mutating", "heavy"})
    evidence_ok = (not writes_expected) or bool(evidence) or bool(index_written)

    _print_results(payload, tiers)
    if changed:
        say(f"  FAIL isolation: production state moved during the run: {changed} — the scratch "
            f"override did not hold. Do not trust this run.")
    else:
        say("  isolation held: no production store changed (history/sessions/reminders/item state, "
            "size+mtime before vs after)")
    if writes_expected:
        if evidence_ok:
            landed = list(evidence) + (["kb/.vector_index_cache/vector_index.db (rewritten)"]
                                       if index_written else [])
            say(f"  writes landed in scratch: {', '.join(landed)}")
        else:
            say("  FAIL isolation: a write tier ran and the scratch tree holds NO state "
                f"({', '.join(SCRATCH_EVIDENCE)}) — the writes went somewhere else")
    if maintained:
        say(f"  note: the running bot itself rewrote {maintained} during the run (vault sync / "
            f"contextual fill) — not a witness for or against this run, so not compared")

    report = {
        "tiers": list(tiers),
        "scratch": sc.as_json(),
        "surface": payload,
        "production_changed": changed,
        "bot_maintained": maintained,
        "scratch_evidence": evidence,
        "scratch_index_written": index_written,
        "passed": payload.get("passed", 0),
        "failed": payload.get("failed", 0),
        "ok": exit_code == 0 and not changed and evidence_ok,
    }
    report_path = sc.root / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    say(f"  report {report_path}")

    if not args.keep:
        shutil.rmtree(sc.root, ignore_errors=True)
    else:
        say(f"  kept (--keep): {sc.root}")

    _emit_summary({
        "ok": report["ok"], "tiers": list(tiers), "passed": report["passed"],
        "failed": report["failed"], "production_changed": changed,
        "scratch_evidence": evidence,
        "elapsed_s": payload.get("elapsed_s"),
        "failures": [f"{r.get('command')} [{r.get('tier')}]: {r.get('reason')}"
                     for r in payload.get("results", []) if r.get("status") == "FAIL"],
    })
    return 0 if report["ok"] else 1


def _emit_summary(summary: dict[str, Any]) -> None:
    print("E2E_FULL_JSON=" + json.dumps(summary, separators=(",", ":")), file=sys.stdout, flush=True)


if __name__ == "__main__":
    sys.exit(main())
