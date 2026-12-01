"""P8 §I/§J — the component budget and the record cap, both said out loud.

§F: ``discord.ui.View.add_item`` raises on the 26th child (verified against the
installed discord.py 2.7: ``ValueError('maximum number of children exceeded')``)
while a CR tier may lawfully ask for more items than one message can carry
buttons for — the raise landed after a roll that had already worked, so the user
was told "Item rolling failed unexpectedly".
§G: button records were dropped at the cap silently, and re-recording a message
did not move it back to the fresh end, so the message that had just been
refreshed was the first one to lose its view.

Both fail on the commit before the fix. Repro: scripts/qa_p8_items_rehearsal.py.
"""
from __future__ import annotations

import asyncio
import csv
import pathlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot_core import channel_delivery as cd
from bot_core import roll_buttons as rb
from commands.roll_items_command import handle_roll_items_command


@pytest.fixture
def items_dir(tmp_path, monkeypatch) -> pathlib.Path:
    d = tmp_path / "items"
    d.mkdir()
    from config import settings

    monkeypatch.setattr(settings, "ITEMS_DIR", d)
    rb.reset_records_for_tests()
    return d


def write_table(
    root: pathlib.Path, name: str, rows: list[list[str]], header: list[str] | None = None
) -> None:
    header = header or ["name", "url", "rarity", "notes"]
    with (root / name).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_raw(root: pathlib.Path, name: str, body: str) -> None:
    (root / name).write_text(body, encoding="utf-8")

# ── §F component cap ───────────────────────────────────────────────────────


class TestComponentCapIsRespected:
    def test_the_cap_is_public_and_shared_with_the_delivery_budgets(self):
        assert rb.MAX_COMPONENTS == cd.MAX_COMPONENTS == 25

    def test_build_view_never_asks_discord_for_more_than_the_cap(self):
        view = rb.build_view([("t", f"i{n}") for n in range(40)])
        assert len(view.children) <= rb.MAX_COMPONENTS

    def test_the_cut_items_are_said_by_the_caller_that_made_it(self):
        pairs = [("t", f"i{n}") for n in range(40)]
        kept, cut = rb.cap_entries(pairs)
        assert len(kept) == rb.MAX_COMPONENTS
        assert cut == 15

    def test_a_cr_tier_that_demands_more_than_the_cap_rolls_and_says_the_cut(
        self, items_dir
    ):
        write_raw(
            items_dir,
            "cr_tiers.csv",
            "min_cr,rarities\n10,common:25-25;uncommon:25-25;rare:25-25\n",
        )
        rows = []
        for rarity in ("common", "uncommon", "rare"):
            for i in range(25):
                rows.append([f"{rarity} {i}", "", rarity, ""])
        write_table(items_dir, "loot.csv", rows)

        calls: list[dict] = []
        ix = MagicMock()
        ix.response.defer = AsyncMock()
        ix.followup = MagicMock()

        async def _send(**kw):
            calls.append(dict(kw))
            msg = MagicMock()
            msg.channel = MagicMock(id=10)
            msg.id = len(calls)
            return msg

        ix.followup.send = _send
        asyncio.run(handle_roll_items_command(ix, table="loot", cr="10"))

        sent = [c for c in calls if c.get("embed") is not None]
        assert sent, f"nothing was sent: {calls}"
        call = sent[0]
        content = call.get("content") or ""
        assert "failed unexpectedly" not in content, content
        embed = call["embed"]
        view = call.get("view")
        assert len(embed.fields) <= rb.MAX_COMPONENTS
        if view is not None:
            assert len(list(view.children)) <= rb.MAX_COMPONENTS
        # The user asked for 75; the reply says what could not become buttons.
        text = " ".join(
            [str(c["embed"].title or "") for c in sent]
            + [str(f.value) for c in sent for f in c["embed"].fields]
            + [str(c["embed"].footer.text) for c in sent if c["embed"].footer]
        )
        assert "75" in text or "75 item" in text, text[:300]

# ── §G record cap ──────────────────────────────────────────────────────────


class TestRecordBookkeepingIsSaid:
    def test_the_record_cap_is_public(self):
        assert isinstance(rb.MAX_RECORDS, int) and rb.MAX_RECORDS > 0

    def test_dropping_records_out_loud_says_so(self, items_dir, caplog):
        for mid in range(1, rb.MAX_RECORDS + 6):
            rb.record_roll_message(10, mid, [("t", f"i{mid}")])
        assert any(
            "record" in r.message.lower() and str(rb.MAX_RECORDS) in r.message
            for r in caplog.records
        ), [r.message for r in caplog.records]

    def test_re_recording_a_message_moves_it_back_to_the_fresh_end(self, items_dir):
        rb.reset_records_for_tests()
        for mid in range(1, rb.MAX_RECORDS + 1):
            rb.record_roll_message(10, mid, [("t", f"i{mid}")])
        rb.record_roll_message(10, 1, [("t", "i1")])  # a still-live message re-recorded
        order = list(rb._load_cache_locked())
        assert order[-1] == 1, "the just-refreshed record was still first to be dropped"
        # Recording again must not evict the refreshed record.
        rb.record_roll_message(10, rb.MAX_RECORDS + 7, [("t", "fresh")])
        order = list(rb._load_cache_locked())
        assert 1 in order
