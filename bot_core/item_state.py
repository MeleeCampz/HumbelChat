"""Consumed-item tracking for /roll_items (the ``consume`` flag).

Tracks which items have already been rolled out by consuming rolls so they
don't come up again until the tracking is cleared with ``/reset_rolls``.
Plain (non-consuming) rolls neither read nor write this state. State lives in
a hidden JSON file next to the tables — ``<ITEMS_DIR>/
.rolled_state.json`` — shaped as ``{"<table>": ["Item Name", ...]}``.

Identity is **(table, name)**: items keep their table of origin (see
:class:`bot_core.item_tables.Item`), so an item name that exists in two
different tables is tracked separately for each.

All read-modify-write cycles run under a process-wide lock (rolls happen in
``asyncio.to_thread``) and writes are atomic (temp file + ``os.replace``).
A missing or corrupt state file degrades to "nothing consumed" with a
warning — it must never break rolling.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from bot_core.item_tables import Item

log = logging.getLogger("bot.item_state")

#: Hidden filename (dot-prefixed, not ``.csv``) so table discovery, seeding,
#: and the "no tables" check never see it.
STATE_FILENAME = ".rolled_state.json"

_lock = threading.Lock()


def _state_path() -> Path:
    # Read at call time (not import time) so tests can monkeypatch settings.
    from config import settings
    return Path(settings.ITEMS_DIR) / STATE_FILENAME


def normalize_table(table: str | None) -> str:
    """The state-file key for a table name: ``"Gems"``, ``"gems.csv"``, ``" gems "``.

    The state file keys tables by CSV stem. Every writer here used to use the
    table string it was handed, so ``/item_exclude Gems`` (a free-text query
    fallback recorded the QUERY, not the table) wrote a key nothing else read:
    the item was excluded from one name while the pool checked another, and the
    command still said "Marked … as used" (P8 §6). One key, said once.
    """
    return str(table or "").strip().lower().removesuffix(".csv")


def identity(item: Item) -> tuple[str, str]:
    """Pool identity of an item: ``(table, name)``, with the table canonical."""
    return (normalize_table(item.table), item.name)


def load_state() -> dict[str, list[str]]:
    """Load consumed-item state. Missing/corrupt file → ``{}`` (corrupt warns)."""
    path = _state_path()
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("item_state: unreadable state file %s (%s) — starting fresh", path, exc)
        return {}
    if not isinstance(raw, dict):
        log.warning("item_state: state file %s is not an object — starting fresh", path)
        return {}
    # Tolerate slightly malformed shapes; keep only string lists. Keys are
    # canonicalized on the way in, so a state file written by the old
    # case-preserving writers (or by hand) is read as the tables it names and
    # rewritten canonically by the next write.
    canonical: dict[str, list[str]] = {}
    renamed = 0
    merged = 0
    for table, names in raw.items():
        if not isinstance(table, str) or not isinstance(names, list):
            continue
        key = normalize_table(table)
        if key != table:
            renamed += 1
        kept = [n for n in names if isinstance(n, str)]
        if key in canonical:
            merged += 1
            for n in kept:
                if n not in canonical[key]:
                    canonical[key].append(n)
        else:
            canonical[key] = kept
    if renamed or merged:
        log.info(
            "item_state: %d state key(s) renamed to the table names the pool uses%s",
            renamed,
            f" ({merged} duplicate table key(s) merged)" if merged else "",
        )
    return canonical


def _save_state(state: dict[str, list[str]]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=1)
        os.replace(tmp_name, path)
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def exclude_consumed(items: list[Item]) -> tuple[list[Item], int]:
    """Split ``items`` into ``(available, total_in_scope)``.

    An item is *consumed* when its (table, name) identity is recorded in the
    state file. Stale identities (rows deleted from the CSVs) are simply
    never matched — :func:`prune` removes them on the next roll.
    """
    with _lock:
        state = load_state()
    consumed: set[tuple[str, str]] = {
        (normalize_table(table), name) for table, names in state.items() for name in names
    }
    available = [i for i in items if identity(i) not in consumed]
    return available, len(items)


def consumed_for(state: dict[str, list[str]], table: str | None) -> list[str]:
    """The consumed names of one table, from a state dict already loaded.

    The caller has usually loaded the state once for a whole reply; this is the
    read that goes with it, so no caller indexes the dict by a table spelling it
    chose itself (P8 §6).
    """
    return list(state.get(normalize_table(table), ()))


def is_consumed(table: str, name: str, state: dict[str, list[str]] | None = None) -> bool:
    """Is this (table, name) marked consumed? Loads the state when not given one."""
    if state is None:
        with _lock:
            state = load_state()
    return name in state.get(normalize_table(table), ())


def consume(items: list[Item]) -> None:
    """Record ``items`` as rolled out (idempotent; stale entries via :func:`prune`)."""
    with _lock:
        state = load_state()
        changed = False
        for item in items:
            table, name = identity(item)
            bucket = state.setdefault(table, [])
            if name not in bucket:
                bucket.append(name)
                changed = True
        if changed:
            _save_state(state)


def prune(items: list[Item]) -> bool:
    """Drop state entries whose (table, name) is no longer in ``items``.

    Only the buckets of tables present in ``items`` are touched, so a
    single-table roll never disturbs other tables' state. Call after loading
    the pool so deleted CSV rows don't linger forever. Returns True when
    anything was removed (and the file was rewritten).
    """
    with _lock:
        state = load_state()
        live = {identity(i) for i in items}
        present_tables = {t for t, _ in live}
        changed = False
        kept: dict[str, list[str]] = {}
        for table, names in state.items():
            if table not in present_tables:
                kept[table] = names  # outside this pool view — leave alone
                continue
            pruned = [n for n in names if (table, n) in live]
            if pruned != names:
                changed = True
            if pruned:
                kept[table] = pruned
        if not changed:
            return False
        _save_state(kept)
        return True


def release_item(table: str, name: str) -> bool:
    """Remove a single ``(table, name)`` mark from the consumed state.

    Table match is case-insensitive (a trailing ``.csv`` is ignored); the
    name must match exactly. Returns True when a mark was removed. Used by
    ``/item_include`` to put one item back without resetting the table.
    """
    wanted = normalize_table(table)
    with _lock:
        state = load_state()
        if wanted not in state:
            return False
        names = state[wanted]
        if name not in names:
            return False
        state[wanted] = [n for n in names if n != name]
        if not state[wanted]:
            del state[wanted]
        _save_state(state)
        return True


def toggle_item(table: str, name: str) -> bool:
    """Toggle a single ``(table, name)`` mark (the roll-button click path).

    Returns True when the item is consumed *after* the toggle. The written key
    is the canonical one, so a toggle and the pool read cannot disagree.
    """
    key = normalize_table(table)
    with _lock:
        state = load_state()
        bucket = state.setdefault(key, [])
        if name in bucket:
            bucket.remove(name)
            if not bucket:
                del state[key]
            _save_state(state)
            return False
        bucket.append(name)
        _save_state(state)
        return True


def reset(table: str | None = None) -> int:
    """Clear consumed entries for one table (case-insensitive) or all.

    Returns how many items were released.
    """
    with _lock:
        state = load_state()
        if table is None:
            released = sum(len(v) for v in state.values())
            if released:
                _save_state({})
            return released
        wanted = normalize_table(table)
        released = len(state.pop(wanted, []))
        if released:
            _save_state(state)
        return released
