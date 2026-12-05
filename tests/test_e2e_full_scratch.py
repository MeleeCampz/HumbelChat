"""The scratch isolation behind ``scripts/e2e_full.py`` (the mutating/heavy tiers).

The whole value of the script is one property: **a mutating scenario cannot reach a
production path**. That property is pure code — an env map, a guard and a before/after
comparison — so it is tested here rather than trusted, because the failure mode is silent
(``/upload_kb`` would simply land in the real KB).
"""
from __future__ import annotations

import pathlib
import sqlite3
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import e2e_full  # noqa: E402
import e2e_scenarios as sc  # noqa: E402


def _scratch(root: pathlib.Path, container_root: str) -> e2e_full.Scratch:
    return e2e_full.Scratch(root=root, container_root=container_root)


def test_every_env_override_lands_inside_the_scratch_tree(tmp_path):
    container_root = f"{e2e_full.CONTAINER_SCRATCH_PARENT}/{tmp_path.name}"
    scratch = _scratch(tmp_path, container_root)
    scratch.env = e2e_full.scratch_env(tmp_path, container_root)
    e2e_full._assert_isolated(scratch)  # raises SystemExit if any path escapes
    paths = {k: v for k, v in scratch.env.items() if v.startswith(container_root)}
    assert {"KB_PATH", "SESSIONS_NOTES_DIR", "ITEMS_DIR", "HISTORY_PERSIST_FILE",
            "SESSIONS_PERSIST_FILE", "REMINDERS_PERSIST_FILE", "AI_TURN_LOG_DIR",
            "SESSION_IMAGES_DIR"} <= set(paths)


def test_the_mutating_writes_all_have_an_override():
    """Every path a mutating scenario writes to is named in `scratch_env`.

    `/upload_kb` → KB_PATH, session commands → SESSIONS_PERSIST_FILE + SESSIONS_NOTES_DIR
    (whose default is under KB_PATH), `/remind` → REMINDERS_PERSIST_FILE, `/clear_history`
    → HISTORY_PERSIST_FILE, roll/item state → ITEMS_DIR.
    """
    env = e2e_full.scratch_env(pathlib.Path("/tmp/x"), "/app/data/.e2e_scratch/x")
    required = ("KB_PATH", "SESSIONS_NOTES_DIR", "ITEMS_DIR", "HISTORY_PERSIST_FILE",
                "SESSIONS_PERSIST_FILE", "REMINDERS_PERSIST_FILE")
    assert [k for k in required if k not in env] == []


def test_a_production_path_is_refused_loudly(tmp_path):
    container_root = f"{e2e_full.CONTAINER_SCRATCH_PARENT}/{tmp_path.name}"
    scratch = _scratch(tmp_path, container_root)
    scratch.env = {"KB_PATH": "/app/data/knowledge"}
    with pytest.raises(SystemExit, match="outside"):
        e2e_full._assert_isolated(scratch)


def test_a_typo_that_escapes_the_run_directory_is_refused(tmp_path):
    """`/app/data/.e2e_scratch/other-run/kb` is under the scratch PARENT but not this run."""
    container_root = f"{e2e_full.CONTAINER_SCRATCH_PARENT}/{tmp_path.name}"
    scratch = _scratch(tmp_path, container_root)
    sibling = f"{e2e_full.CONTAINER_SCRATCH_PARENT}/run-somebody-else"
    scratch.env = {"KB_PATH": f"{sibling}/kb"}
    with pytest.raises(SystemExit):
        e2e_full._assert_isolated(scratch)


def test_scratch_evidence_lists_only_what_a_write_tier_left(tmp_path):
    """An empty scratch tree is the signal that a write escaped; the check must say so."""
    assert e2e_full.scratch_evidence(tmp_path) == []
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / ".rolled_state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sessions.json").write_text("{}", encoding="utf-8")
    assert e2e_full.scratch_evidence(tmp_path) == ["sessions.json", "items/.rolled_state.json"]


def test_the_index_is_not_a_production_witness():
    """The live bot rewrites its own index on a timer — watching it made the isolation
    check fail a run in which all 27 scenarios passed with the override in place."""
    assert "data/knowledge/.vector_index_cache/vector_index.db" in e2e_full.BOT_MAINTAINED_WATCH
    assert not any("vector_index" in p for p in e2e_full.PRODUCTION_WATCH)


def test_changed_production_names_the_file_and_a_vanish(tmp_path):
    one, two = tmp_path / "history.json", tmp_path / "reminders.json"
    one.write_text("{}", encoding="utf-8")
    two.write_text("{}", encoding="utf-8")
    before = e2e_full._snapshot([one, two])
    one.write_text("{\"a\": 1}", encoding="utf-8")
    two.unlink()
    changed = e2e_full._changed_production(before, e2e_full._snapshot([one, two]))
    assert "history.json" in changed
    assert "reminders.json (vanished)" in changed


def test_unchanged_production_is_silent(tmp_path):
    f = tmp_path / "sessions.json"
    f.write_text("{}", encoding="utf-8")
    assert e2e_full._changed_production(e2e_full._snapshot([f]),
                                        e2e_full._snapshot([f])) == []


def test_a_live_sqlite_db_is_snapshotted_readable(tmp_path):
    """The bot holds the index DB open; the copy must be a consistent database, not bytes."""
    src = tmp_path / "vector_index.db"
    conn = sqlite3.connect(src)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body TEXT)")
    conn.executemany("INSERT INTO t (body) VALUES (?)", [(f"chunk {i}",) for i in range(50)])
    conn.commit()
    conn.close()
    dst = tmp_path / "copy.db"
    e2e_full._sqlite_snapshot(src, dst)
    copy = sqlite3.connect(dst)
    try:
        assert copy.execute("SELECT count(*) FROM t").fetchone()[0] == 50
    finally:
        copy.close()


def test_the_automated_tiers_cover_the_isolatable_surface():
    """`--tiers all` must be every tier this script may run, and the refused ones stay out."""
    assert set(e2e_full.ALL_TIERS) <= set(sc.TIERS)
    assert "safe" in e2e_full.DEFAULT_TIERS and "mutating" in e2e_full.ALL_TIERS
    for refused in ("paint", "discord"):
        assert refused in e2e_full.REFUSED_TIERS
        assert refused not in e2e_full.ALL_TIERS
        assert any(s.tier == refused for s in sc.SCENARIOS), f"{refused} tier lost its scenario"


def test_the_discord_tier_holds_the_live_api_command():
    """`/sync` must not sit in a tier an automated run executes."""
    sync = [s for s in sc.SCENARIOS if s.command == "/sync"]
    assert sync and sync[0].tier == "discord"
    assert "/sync" not in {s.command for t in e2e_full.ALL_TIERS for s in sc.scenarios_for((t,))}
