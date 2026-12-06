"""A painted guess should be the same guess twice: persist the bot's invented NPC looks.

The rewrite invents an NPC's appearance when the vault says nothing about that character, and
the ruling is that the invention is PAINTED and reported (`FINDING_POLICY`: `look_invented`),
because refusing it only moved it into the renderer. What the ruling never answered is
IDENTITY: each request invented a fresh bandit, so one session painted "Rat-folk Bandit One",
"Sneak", "Snarl" and "Snip" as four different creatures.

This module writes the invention down, in ONE note of its own:

    Characters/Improvised NPCs.md
    - **Rat-Folk Bandit** — crude iron knife, hunched grey-furred rat-folk bandit, ... (improvised 2026-12-06)

Then the note is indexed (`kb.retrievers.update_kb_document`), so the NEXT rewrite's search finds
it, opens it, copies the line, and the look is backed by a file — the vault's own words, not a
new guess. Five properties, all load-bearing:

* **One note**, never a character sheet: an invention is not canon and must not overwrite one.
* **Never overwrite a line.** A name already in the note keeps the look it has, so a character
  painted an hour ago looks the same now. Deleting a line is how the owner retires a guess.
* **Never invents a look**: only what the plan already wrote and the composer already painted.
* **Behind a switch** (`IMAGE_NPC_WRITEBACK`, default on): a table that wants every bandit
  fresh can have it.
* **Fails silent in the log**, never in the request: a full disk must not cost an image.
"""
from __future__ import annotations

import datetime as _dt
import logging
import pathlib
import re
from typing import Any

from bot_core import prompt_profile
from config import settings

log = logging.getLogger(__name__)

NOTE_NAME = "Improvised NPCs.md"
HEADER = (
    "# Improvised NPCs" + chr(10) + chr(10)
    + "Appearances the bot invented for characters the vault describes no look for, written down"
    + chr(10)
    + "so the same NPC is painted the same way twice. This note is NOT canon: a character sheet"
    + chr(10)
    + "always wins, and deleting a line is how a guess is retired." + chr(10) + chr(10)
)
#: A look is written as one line so the note stays greppable and a rewrite can copy it.
LINE = "- **{name}** — {look} _(improvised {date})_"
_LINE_RE = re.compile(r"^- \*\*(?P<name>[^*]+)\*\*", re.MULTILINE)
#: The contract's own ceiling for a look (`_MAX_LOOK_WORDS`); a longer one is cut here only so
#: the note stays a vault note rather than a transcript. The plan's own words, in order.
MAX_WORDS = 60


def _norm(name: str) -> str:
    """Same name, same line: case, spacing and punctuation are not identity."""
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def note_path(profile: Any = None) -> pathlib.Path:
    """Next to the party sheet when there is one, else `Characters/` under the KB root.

    Beside the party sheet on purpose: the note is about the same campaign's characters, and a
    vault that moved its sheets moves this with them.
    """
    if profile is None:
        try:
            profile = prompt_profile.load()
        except Exception:  # noqa: BLE001 — no profile means "use the KB root"
            profile = None
    sheet: pathlib.Path | None = None if profile is None else pathlib.Path(
        profile.sheet_path()) if profile.sheet_path() is not None else None
    if sheet is not None:
        return sheet.parent / NOTE_NAME
    return pathlib.Path(settings.KB_PATH) / "Characters" / NOTE_NAME


def existing_names(text: str) -> set[str]:
    return {_norm(m.group("name")) for m in _LINE_RE.finditer(text or "")}


def add_looks(text: str, looks: dict[str, str], date: str) -> tuple[str, list[str], list[str]]:
    """Append the looks the note does not have yet. Pure: same input, same output.

    Returns ``(new_text, written_names, skipped_names)``. A name already present is skipped —
    the vault (and the bot's own earlier guess) outranks a new invention.
    """
    known = existing_names(text)
    out = text or HEADER
    if not out.endswith(chr(10)):
        out += chr(10)
    written: list[str] = []
    skipped: list[str] = []
    for name, look in looks.items():
        clean = " ".join((look or "").split())
        if not clean or not name.strip():
            continue
        if _norm(name) in known:
            skipped.append(name)
            continue
        words = clean.split()
        if len(words) > MAX_WORDS:
            clean = " ".join(words[:MAX_WORDS]).rstrip(",;:") + "…"
        out += LINE.format(name=name.strip(), look=clean.rstrip(". "), date=date) + chr(10)
        known.add(_norm(name))
        written.append(name)
    return out, written, skipped


def looks_from_plan(plan: dict[str, Any] | None,
                    invented: list[str] | None) -> dict[str, str]:
    """The `look` of every figure the composer called invented — nothing else is written."""
    if not plan or not invented:
        return {}
    wanted = {_norm(n) for n in invented}
    out: dict[str, str] = {}
    for fig in plan.get("figures") or []:
        if not isinstance(fig, dict):
            continue
        name = str(fig.get("name") or "").strip()
        look = str(fig.get("look") or "").strip()
        if name and look and _norm(name) in wanted:
            out[name] = look
    return out


def persist(record: Any, profile: Any = None, today: str | None = None
            ) -> tuple[pathlib.Path, list[str], list[str]] | None:
    """Write this record's invented looks into the note. Sync; the caller indexes it."""
    if not settings.IMAGE_NPC_WRITEBACK:
        return None
    looks = looks_from_plan(getattr(record, "plan", None), getattr(record, "invented", None))
    if not looks:
        return None
    path = note_path(profile)
    date = today or _dt.date.today().isoformat()
    try:
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        new_text, written, skipped = add_looks(text, looks, date)
        if not written:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new_text, encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 — a full disk must not cost an image
        log.warning("improvised NPC note could not be written (%s): %s", path, exc)
        return None
    log.info("improvised NPC note: %d look(s) written, %d kept (%s)",
             len(written), len(skipped), path.name)
    return path, written, skipped


async def persist_and_index(record: Any, profile: Any = None) -> list[str]:
    """Persist, then index the note so the next rewrite's search can find it."""
    done = persist(record, profile=profile)
    if done is None:
        return []
    path, written, _skipped = done
    try:
        from kb.retrievers import update_kb_document

        await update_kb_document(path)
    except Exception as exc:  # noqa: BLE001 — the next `/reindex_kb` picks it up
        log.warning("improvised NPC note not indexed (it is on disk): %s", exc)
    return written
