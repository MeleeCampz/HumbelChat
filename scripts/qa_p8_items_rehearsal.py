"""Offline rehearsal for the P8 items/rolls sweep (no Discord, no network, no GPU).

Drives every P8 finding against the REAL code with a throwaway ITEMS_DIR and a
stubbed Discord interaction, and prints a verdict per finding. Written before
the fixes as an observation log; kept in the repo so each finding can be
re-observed without pytest fixtures. Run:

    python3 scripts/qa_p8_items_rehearsal.py        # exits 1 if a fix regressed

Findings (docs/internal/quality/P8_items_rolls.md):

§1 price cells      §2 malformed table  §3 pasted CR text  §4 duplicate tier pair
§5 tier fallback    §6 pool identity    §7 record cap      §8 reply budgets
§9 component cap    §10 click identity  §11 mention escaping
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import discord  # noqa: E402
from bot_core import channel_delivery as cd  # noqa: E402
from bot_core import item_state, item_tables, roll_buttons  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"    [{'ok' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# ── scaffolding ─────────────────────────────────────────────────────────────


def _items_dir(tmp: Path, files: dict[str, str]) -> Path:
    d = tmp / "items"
    d.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (d / name).write_text(body, encoding="utf-8")
    return d


def _point_at(d: Path) -> None:
    from config import settings

    settings.ITEMS_DIR = str(d)
    roll_buttons.reset_records_for_tests()
    item_state.reset()


class FakeMessage:
    def __init__(self, pairs: list[tuple[str, str]], message_id: int = 1) -> None:
        self.id = message_id
        self.channel = type("C", (), {"id": 10})()
        buttons = [
            type("B", (), {"custom_id": roll_buttons.encode_custom_id(t, n)})()
            for t, n in pairs
        ]
        self.components = type("C", (), {"rows": [type("R", (), {"components": buttons})()]})()
        self.edits = 0

    async def edit(self, *, view=None) -> "FakeMessage":
        self.edits += 1
        return self


class FakeInteraction:
    def __init__(self, message: FakeMessage) -> None:
        self.message = message

    class _Response:
        async def send_message(self, content, *, ephemeral=False) -> None:
            pass

    response = _Response()


def _run_roll(table: str, **kwargs) -> list[dict]:
    """Run /roll_items against a fake interaction and return what it sent."""
    from commands.roll_items_command import handle_roll_items_command

    calls: list[dict] = []

    class Followup:
        async def send(self, content=None, *, embed=None, view=None, **kw) -> object:
            calls.append({"content": content, "embed": embed, "view": view})
            return type("M", (), {"id": len(calls), "channel": type("C", (), {"id": 10})()})()

    ix = type("IX", (), {})()
    ix.followup = Followup()

    class Response:
        async def defer(self) -> None:
            pass

    ix.response = Response()
    asyncio.run(handle_roll_items_command(ix, table=table, **kwargs))
    return calls


def _run_search(query: str, table: str | None = None) -> list[dict]:
    from commands.item_commands import handle_item_search_command

    calls: list[dict] = []

    class Followup:
        async def send(self, content=None, *, embed=None, view=None, **kw) -> object:
            calls.append({"content": content, "embed": embed, "view": view})
            return type("M", (), {"id": len(calls), "channel": type("C", (), {"id": 10})()})()

    ix = type("IX", (), {})()
    ix.followup = Followup()

    class Response:
        async def defer(self) -> None:
            pass

    ix.response = Response()
    asyncio.run(handle_item_search_command(ix, query=query, table=table))
    return calls


def _embed_chars(call: dict) -> int:
    e = call["embed"]
    return len(e.title or "") + sum(len(f.name) + len(f.value) for f in e.fields) + (
        len(e.footer.text) if e.footer else 0
    )


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="qa_p8_"))
    out = print

    # ---- §1 price cells that are numeric-looking but not finite -------------
    out("\n[§1] _parse_price on non-finite / fractional cells")
    for raw, want in (("100", 100), ("2,500 gp", 2500), ("10.7", 10), ("nan", None),
                      ("inf", None), ("1e400", None), ("-5", None), ("free", None), ("", None)):
        try:
            got = item_tables._parse_price(raw)
        except Exception as exc:  # noqa: BLE001
            got = f"RAISES {type(exc).__name__}"
        check(f"{raw!r} -> {want!r}", got == want, f"got {got!r}")

    # ---- §2 a table whose header has no 'name' column ----------------------
    out("\n[§2] table with a typo'd header (item_name instead of name)")
    d = _items_dir(tmp / "s2", {"weapons.csv": "item_name,rarity\nLongsword,common\n"})
    _point_at(d)
    try:
        item_tables.load_items("weapons")
        check("load_items names the header problem", False, "no error raised")
    except item_tables.ItemTableError as exc:
        check("ItemTableError names the columns found", "item_name" in str(exc), str(exc)[:90])
    calls = _run_search("longsword", table="weapons")
    check(
        "/item_search names the header problem for the table it was pointed at",
        calls and "Item table problem" in (calls[0]["content"] or ""),
        (calls[0]["content"] or "")[:90],
    )
    calls = _run_search("longsword")
    check(
        "a cross-table search skips the broken table instead of failing",
        bool(calls) and "Item table problem" not in (calls[0]["content"] or ""),
        (calls[0]["content"] or "")[:90],
    )

    # ---- §3 CR text a user pastes from a stat block ------------------------
    out("\n[§3] parse_cr on glyphs users copy-paste")
    for raw, want in (("1/2", 0.5), ("1⁄2", 0.5), ("½", 0.5), ("1½", 1.5),
                      ("1 1/2", 1.5), ("1 / 4", 0.25), ("0.5", 0.5)):
        try:
            got = item_tables.parse_cr(raw)
        except Exception as exc:  # noqa: BLE001
            got = f"RAISES {type(exc).__name__}"
        check(f"{raw!r} -> {want}", got == want, f"got {got!r}")
    for raw in ("1/0", "-1", "inf", "1 x/2"):
        try:
            got = item_tables.parse_cr(raw)
            check(f"{raw!r} still rejected", False, f"got {got}")
        except ValueError:
            check(f"{raw!r} still rejected", True)

    # ---- §4 duplicate rarity pairs in one tier row -------------------------
    out("\n[§4] tier row with the same rarity twice")
    d = _items_dir(
        tmp / "s4",
        {
            "cr_tiers.csv": (
                "min_cr,rarities\n0,common:2-2;common:2-2\n0,common:2-2;uncommon:2-2\n"
            ),
            "t.csv": "name,rarity\nA,common\nB,common\nC,common\nD,uncommon\nE,uncommon\nF,uncommon\n",
        },
    )
    _point_at(d)
    tiers = item_tables.load_cr_tiers("t")
    rolled, _tier, _ex = item_tables.roll_for_cr(
        0.0, item_tables.load_items("t"), tiers, rng=random.Random(7)
    )
    names = [i.name for i in rolled]
    check("the duplicate-pair row is skipped, the valid row survives",
          len(tiers) == 1 and len(tiers[0].ranges) == 2, f"tiers={tiers}")
    check("no item appears twice in one roll", len(names) == len(set(names)), f"{names}")

    # ---- §5 per-table tier file that parses to nothing ---------------------
    out("\n[§5] per-table <table>_tiers.csv with only bad rows")
    d = _items_dir(
        tmp / "s5",
        {
            "cr_tiers.csv": "min_cr,rarities\n0,common:1-1\n",
            "gems_tiers.csv": "min_cr,rarities\nnot-a-cr,common:1-1\n",
            "gems.csv": "name,rarity\nDiamond,common\n",
        },
    )
    _point_at(d)
    shared = item_tables.load_cr_tiers()
    per_table = item_tables.load_cr_tiers("gems")
    check("unusable per-table curve falls back to the shared one", bool(shared) and bool(per_table),
          f"shared={shared} per_table={per_table}")

    # ---- §6 pool identity --------------------------------------------------
    out("\n[§6] toggle_item('Gems') vs the pool's key for the same table")
    d = _items_dir(
        tmp / "s6",
        {"cr_tiers.csv": "min_cr,rarities\n0,common:1-1\n", "Gems.csv": "name,rarity\nRuby,common\n"},
    )
    _point_at(d)
    canon = item_tables.load_items("gems")[0]
    check("identity() canonicalizes the table", item_state.identity(canon) == ("gems", "Ruby"),
          str(item_state.identity(canon)))
    item_state.toggle_item("Gems", "Ruby")
    avail, total = item_state.exclude_consumed([canon])
    check("a mark written under 'Gems' excludes the item from the pool", avail == [] and total == 1,
          f"{len(avail)} of {total} available")
    check("release_item finds it under 'gems'", item_state.release_item("gems", "Ruby"))
    item_state.toggle_item("gems", "Ruby")
    check("reset('Gems') releases it", item_state.reset("Gems") == 1)
    state_file = Path(item_state._state_path())
    state_file.write_text(json.dumps({"Gems": ["Ruby"], "gems": ["Emerald"]}), encoding="utf-8")
    state = item_state.load_state()
    check("a legacy state file is read canonically",
          item_state.consumed_for(state, "GEMS.csv") == ["Ruby", "Emerald"],
          str({k: v for k, v in state.items()}))
    view = roll_buttons.build_view([("Gems", "Ruby")], consumed_override={("gems", "Ruby")})
    check("a rehydrated button decodes to the canonical table",
          roll_buttons.decode_custom_id(roll_buttons.encode_custom_id("Gems", "Ruby"))
          == ("gems", "Ruby") and len(view.children) == 1)

    # ---- §7 record cap -----------------------------------------------------
    out("\n[§7] record cap: recency and the eviction notice")
    d = _items_dir(tmp / "s7", {"cr_tiers.csv": "min_cr,rarities\n0,common:1-1\n"})
    _point_at(d)
    cap = roll_buttons.MAX_RECORDS
    for mid in range(1, cap + 6):
        roll_buttons.record_roll_message(10, mid, [("t", f"i{mid}")])
    order = list(roll_buttons._load_cache_locked())
    check("the cap is enforced", len(order) == cap, f"{len(order)} kept (cap {cap})")
    # P13 §G: this slot used to be `check("re-recording moves the message to the
    # fresh end", True, "(see check below)")` — a permanently-green line whose real
    # assertion is the one a few lines below. A rehearsal that prints a check it
    # cannot fail is a rehearsal that lies about how many checks it ran.
    roll_buttons.reset_records_for_tests()
    for mid in range(1, cap + 1):
        roll_buttons.record_roll_message(10, mid, [("t", f"i{mid}")])
    roll_buttons.record_roll_message(10, 1, [("t", "i1")])
    order = list(roll_buttons._load_cache_locked())
    check("the refreshed record is now the LAST to be dropped", order[-1] == 1, f"order tail={order[-3:]}")

    # ---- §8 reply budgets (Discord's own caps) -----------------------------
    out("\n[§8] how far user text reaches Discord's limits")
    d = _items_dir(
        tmp / "s8",
        {"loot.csv": "\n".join(
            ["name,url,rarity,notes"]
            + [f"Item {i},https://example.com/{i},common," + "n" * 4000 for i in range(25)]
        ) + "\n"},
    )
    _point_at(d)
    calls = _run_search("item")
    embeds = [c for c in calls if c["embed"] is not None]
    check("every sent embed fits 6000 characters",
          bool(embeds) and all(_embed_chars(c) <= cd.EMBED_TOTAL_CHARS for c in embeds),
          f"{[_embed_chars(c) for c in embeds]}")
    check("no field exceeds 1024 characters",
          all(len(f.value) <= cd.EMBED_FIELD_VALUE_CHARS for c in embeds for f in c["embed"].fields))
    check("truncation is said in the reply",
          any(c["embed"].footer and "not shown" in c["embed"].footer.text for c in embeds),
          str([c["embed"].footer.text if c["embed"].footer else None for c in embeds][:1]))
    check("the item link survives a clamped note",
          all("[Item page]" in f.value for c in embeds for f in c["embed"].fields))
    check("the buttons cover the items actually shown",
          all(c["view"] is None or len(list(c["view"].children)) == len(c["embed"].fields) for c in embeds),
          str([(len(c["embed"].fields), len(list(c["view"].children)) if c["view"] else 0) for c in embeds]))

    # ---- §9 component cap --------------------------------------------------
    out("\n[§9] View.add_item beyond 25 buttons")
    v = discord.ui.View(timeout=None)
    try:
        for i in range(26):
            v.add_item(discord.ui.Button(label=f"b{i}", custom_id=f"c{i}"))
        check("discord.py 2.7 still refuses the 26th child", False, "26 buttons accepted")
    except ValueError as exc:
        check("discord.py 2.7 refuses the 26th child (the cap is real)", True, str(exc))
    d = _items_dir(
        tmp / "s9",
        {
            "cr_tiers.csv": "min_cr,rarities\n10,common:25-25;uncommon:25-25;rare:25-25\n",
            "loot.csv": "\n".join(
                ["name,url,rarity,notes"]
                + [f"{r.title()} {i},,{r}," for r in ("common", "uncommon", "rare") for i in range(25)]
            ) + "\n",
        },
    )
    _point_at(d)
    calls = _run_roll("loot", cr="10")
    sent = [c for c in calls if c["embed"] is not None]
    check("a 75-item CR roll replies with embeds (not 'failed unexpectedly')",
          bool(sent) and not any("failed unexpectedly" in (c["content"] or "") for c in calls),
          str([c["content"] for c in calls if c["content"]][:1]))
    check("no embed carries more than 25 fields",
          all(len(c["embed"].fields) <= 25 for c in sent),
          str([len(c["embed"].fields) for c in sent]))
    check("no message carries more than 25 buttons",
          all(c["view"] is None or len(list(c["view"].children)) <= 25 for c in sent),
          str([len(list(c["view"].children)) if c["view"] else 0 for c in sent]))
    check("the roll says what got no button",
          any(c["embed"].footer and "without a button" in c["embed"].footer.text for c in sent),
          str([c["embed"].footer.text if c["embed"].footer else None for c in sent][:1]))

    # ---- §10 click identity ------------------------------------------------
    out("\n[§10] a click whose identity the record never named")
    d = _items_dir(tmp / "s10", {"cr_tiers.csv": "min_cr,rarities\n0,common:1-1\n"})
    _point_at(d)
    roll_buttons.record_roll_message(10, 1, [("gems", "Ring of Frost")])
    msg = FakeMessage([("weapons", "Longsword")], message_id=1)
    asyncio.run(roll_buttons._handle_toggle(FakeInteraction(msg), "weapons", "Longsword"))
    stored = [tuple(x) for x in (roll_buttons._message_pairs(1) or [])]
    check("the recorded item is not replaced by the click", ("gems", "Ring of Frost") in stored,
          str(stored))
    long_name = "Rod of Very Long Setting Name " * 4
    roll_buttons.reset_records_for_tests()
    item_state.reset()
    roll_buttons.record_roll_message(10, 2, [("gems", long_name)])
    truncated = roll_buttons.decode_custom_id(roll_buttons.encode_custom_id("gems", long_name))
    msg2 = FakeMessage([truncated], message_id=2)
    asyncio.run(roll_buttons._handle_toggle(FakeInteraction(msg2), "gems", long_name))
    stored = [tuple(x) for x in (roll_buttons._message_pairs(2) or [])]
    check("a truncated custom_id never becomes a stored name", stored == [("gems", long_name)],
          str(stored)[:120])
    msg3 = FakeMessage([], message_id=3)
    msg3.components = type("C", (), {"rows": []})()
    asyncio.run(roll_buttons._handle_toggle(FakeInteraction(msg3), "gems", "Ruby"))
    check("a legitimate click still toggles", item_state.is_consumed("gems", "Ruby"))

    # ---- §11 echoed user text ---------------------------------------------
    out("\n[§11] mentions in echoed text")
    d = _items_dir(tmp / "s11", {"loot.csv": "name,url,rarity,notes\n@everyone Bag,,common,\n"})
    _point_at(d)
    calls = _run_search("@everyone Bag")
    embed = calls[0]["embed"]
    check("the title cannot carry a live @everyone",
          embed is not None and "@everyone" not in (embed.title or ""),
          str(embed.title if embed else calls[0]["content"]))
    d = _items_dir(
        tmp / "s11b", {"loot.csv": "name,url,rarity,notes\nLongsword,,common,\n"}
    )
    _point_at(d)
    calls = _run_search("zzz` x` @everyone")
    check("a backtick in the query cannot break out of the code span",
          "@everyone" not in (calls[0]["content"] or ""),
          (calls[0]["content"] or "")[:110])
    d = _items_dir(tmp / "s11c", {"loot.csv": "name,url,rarity,notes\n<@123456789> Amulet,,common,x\n"})
    _point_at(d)
    calls = _run_search("Amulet")
    embed = calls[0]["embed"]
    check("a CSV name cannot carry a live <@id> ping",
          embed is not None and all("<@" not in f.name for f in embed.fields),
          str([f.name for f in embed.fields][:1]))

    # ---- observation: where a button click does its state I/O -------------
    out("\n[observation] where item_state I/O runs when a button is clicked")
    seen: list[str] = []
    real_load = item_state.load_state

    def spy_load(*a, **k):
        import threading

        seen.append(threading.current_thread().name)
        return real_load(*a, **k)

    item_state.load_state = spy_load
    msg = FakeMessage([("gems", "Ruby")], message_id=9)
    asyncio.run(roll_buttons._handle_toggle(FakeInteraction(msg), "gems", "Ruby"))
    item_state.load_state = real_load
    on_loop = all(n.startswith("MainThread") for n in seen)
    print(f"    load_state calls: {len(seen)} on threads {sorted(set(seen))}")
    print("    (a click runs on the event loop; its state I/O must not block it)")
    RESULTS.append(("click state I/O stays off the loop thread", not on_loop, "see above"))

    # ---- summary -----------------------------------------------------------
    failed = [name for name, ok, _ in RESULTS if not ok]
    out(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks pass")
    for name in failed:
        out(f"  OPEN: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
