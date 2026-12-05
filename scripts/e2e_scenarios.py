#!/usr/bin/env python3
"""The full slash-command surface as an automated scenario table.

Run: not run by hand — `scripts/e2e_emulate.py --all` imports this and drives every
command with a mock interaction, so "does the whole surface still answer?" is one
command instead of a person typing 28 slash commands in Discord.

Why a table and not a hand-run list: a test in ``tests/test_e2e_scenarios.py``
compares :data:`SCENARIOS` against the registered tree, so **a command added to
the bot without a scenario here fails the suite** — the surface cannot silently
grow untested.

Tiers exist because the commands are not equally safe to run unattended:

    safe      read-only. Dispatch, KB listing, item tables, the roster. No model
              call, no write. This is the default.
    chat      spends the chat model (``/ai``, ``/translate``, ``/summarize``) or
              the vision model (``/ocr``). No write, no GPU window.
    image     ``/generate_image dry=true`` — the rewrite runs, **nothing is
              painted** and the 4070 is never switched. Safe to automate.
    mutating  writes state: history, roll records, item include/exclude, the
              reminder store, session folders, a KB upload. Opt-in.
    heavy     resumes/rebuilds the vector index (``/reindex_kb``, ``/sync_kb``).
              Opt-in; slow and index-writing — ``scripts/e2e_full.py`` isolates it
              against a scratch KB copy.
    discord   needs the live Discord API, not just a mock interaction: ``/sync``
              deletes stale command registrations and re-uploads the global set.
              NEVER automated — an emulated run has no logged-in client to sync
              with, so the row would report the *failure* reply as a pass.
    paint     a real ``/generate_image``. Owns the 4070 — NEVER automated; the
              table carries it only so the surface is complete and the gate can
              name what it refuses.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: Tier order = run order. `safe` first so a broken dispatch is obvious before
#: anything spends a model call or writes state.
TIERS = ("safe", "chat", "image", "mutating", "heavy", "discord", "paint")

#: What `--all` runs when no `--tiers` is given: everything that neither writes
#: state nor owns the GPU.
DEFAULT_TIERS = ("safe", "chat", "image")


@dataclass(frozen=True)
class Scenario:
    command: str
    options: dict[str, str] = field(default_factory=dict)
    tier: str = "safe"
    #: substring that must appear in the captured output (content + embeds)
    expect: str | None = None
    #: parameter name to bind a synthetic attachment to (`None` = no attachment)
    attachment: str | None = None
    attachment_kind: str = "image"  # "image" (a tiny PNG) or "text"
    note: str = ""


_IMG = "a small storybook scene of a fox by a lantern"
_ITEM = "Potion of Healing"

SCENARIOS: tuple[Scenario, ...] = (
    # ── safe: dispatch + read-only reports ────────────────────────────────────
    Scenario("/help", tier="safe", expect="Available Commands"),
    Scenario("/help", {"command": "ai"}, tier="safe", expect="ai"),
    Scenario("/item_stats", tier="safe"),
    Scenario("/item_search", {"query": "potion"}, tier="safe"),
    Scenario("/list_kb_docs", tier="safe"),
    Scenario("/character", {"action": "list"}, tier="safe"),
    Scenario("/character", {"action": "show", "name": "Marvin"}, tier="safe"),
    Scenario("/session_info", tier="safe"),
    Scenario("/botperms", tier="safe"),
    Scenario("/ai_stop", tier="safe", note="nothing in flight -> the no-op answer"),
    # ── chat: spends a model call, writes nothing ─────────────────────────────
    # No `expect`: the reply to a bare "ping" is stochastic. The runner already
    # fails a scenario that produces no output at all.
    Scenario("/ai", {"message": "ping"}, tier="chat"),
    Scenario("/translate", {"target_language": "German: hello world"}, tier="chat"),
    Scenario("/summarize", tier="chat", note="no history -> the empty-history answer"),
    Scenario("/ocr", tier="chat", attachment="image", attachment_kind="image"),
    # ── image: the prompt pipeline, dry (nothing painted, no card switch) ─────
    Scenario("/generate_image", {"prompt": _IMG, "dry": "true"}, tier="image"),
    # ── mutating: writes state, opt-in ────────────────────────────────────────
    Scenario("/clear_history", tier="mutating"),
    Scenario("/roll_items", {"count": "1"}, tier="mutating"),
    Scenario("/reset_rolls", tier="mutating"),
    Scenario("/item_include", {"name": _ITEM}, tier="mutating"),
    Scenario("/item_exclude", {"name": _ITEM}, tier="mutating"),
    Scenario("/remind", {"time_value": "3600", "time_unit": "seconds",
                         "message": "e2e surface test"}, tier="mutating"),
    Scenario("/start_session", {"name": "e2e-surface"}, tier="mutating"),
    Scenario("/session_notes", {"note": "e2e surface test note"}, tier="mutating"),
    Scenario("/session_file", tier="mutating"),
    Scenario("/remind_next_session", {"message": "e2e next-session note"}, tier="mutating"),
    Scenario("/end_session", tier="mutating"),
    Scenario("/upload_kb", tier="mutating", attachment="file", attachment_kind="text"),
    # ── heavy: index work, opt-in (isolated by scripts/e2e_full.py) ───────────
    Scenario("/sync_kb", tier="heavy"),
    Scenario("/reindex_kb", tier="heavy"),
    # ── discord: the live API, not a mock — never automated ───────────────────
    Scenario("/sync", tier="discord",
             note="re-uploads the global command set over the live Discord API; a mock "
                  "interaction has no logged-in client, so an automated run would 'pass' "
                  "on the failure reply"),
    # ── paint: a real generation. Never automatic. ────────────────────────────
    Scenario("/generate_image", {"prompt": _IMG, "size": "512"}, tier="paint",
             note="owns the 4070 — run by a person, never by the harness"),
)


def scenarios_for(tiers: tuple[str, ...]) -> tuple[Scenario, ...]:
    """The table filtered to *tiers*, kept in tier order."""
    wanted = {t for t in tiers}
    return tuple(s for t in TIERS for s in SCENARIOS if s.tier == t and t in wanted)


def skipped_for(tiers: tuple[str, ...]) -> tuple[Scenario, ...]:
    wanted = {t for t in tiers}
    return tuple(s for s in SCENARIOS if s.tier not in wanted)


def covered_commands() -> set[str]:
    return {s.command.lstrip("/") for s in SCENARIOS}
