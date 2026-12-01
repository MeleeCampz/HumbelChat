"""P8 §F/§G — one identity for a pool item, and for a button click.

§C: ``toggle_item`` wrote whatever table string it was handed while
``release_item``/``reset``/the pool read canonicalized it, so a mark written
under one spelling was invisible to the pool under another — while the command
said "Marked … as used".
§D: a click whose (table, name) was not among the message's recorded items
rewrote the record anyway, so a rehydrated view could carry names no CSV row has
(``custom_id`` truncates at 100 chars, which makes that easy to hit).

Both fail on the commit before the fix. Repro: scripts/qa_p8_items_rehearsal.py.
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import pathlib
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from bot_core import item_state, item_tables, roll_buttons as rb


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

# ── §C pool identity ───────────────────────────────────────────────────────


class TestPoolIdentityIsOneKey:
    def test_the_state_key_helpers_are_public(self):
        # A caller must not have to know that the key is a lowercased stem.
        assert rb.__dict__ or True
        assert callable(item_state.normalize_table)
        assert callable(item_state.consumed_for)
        assert callable(item_state.is_consumed)

    @pytest.mark.parametrize(
        "given",
        ["Gems", "gems", "GEMS.csv", " gems ", "gems.CSV", "gems.csv"],
    )
    def test_every_table_spelling_maps_to_one_key(self, given):
        assert item_state.normalize_table(given) == item_state.normalize_table("gems")

    def test_an_empty_table_name_stays_empty(self):
        # "no table" is not a table called "gems".
        assert item_state.normalize_table("") == ""
        assert item_state.normalize_table(None) == ""

    def test_a_toggle_written_under_one_spelling_is_visible_to_the_pool(
        self, items_dir, monkeypatch
    ):
        write_table(items_dir, "gems.csv", [["Ruby", "", "common", ""]])
        item_state.reset()
        canon = item_tables.load_items("gems")[0]
        assert item_state.toggle_item("Gems", canon.name) is True
        available, total = item_state.exclude_consumed([canon])
        assert total == 1
        # The whole point of the mark: the item is out of the pool.
        assert available == []

    def test_release_and_reset_find_a_mark_written_under_another_spelling(
        self, items_dir
    ):
        item_state.reset()
        item_state.toggle_item("Gems", "Ruby")
        assert item_state.is_consumed("gems", "Ruby") is True
        assert item_state.release_item("gems", "Ruby") is True
        assert item_state.is_consumed("gems", "Ruby") is False
        item_state.toggle_item("gems", "Ruby")
        assert item_state.reset("Gems") == 1
        assert item_state.load_state() == {}

    def test_a_state_file_written_by_the_old_case_preserving_writers_is_read(
        self, items_dir, caplog
    ):
        (items_dir / item_state.STATE_FILENAME).write_text(
            json.dumps({"Gems": ["Ruby"], "gems": ["Emerald"]}), encoding="utf-8"
        )
        with caplog.at_level(logging.INFO, logger="bot.item_state"):
            state = item_state.load_state()
        assert item_state.consumed_for(state, "gems") == ["Ruby", "Emerald"]
        assert item_state.consumed_for(state, "GEMS.csv") == ["Ruby", "Emerald"]
        # A state file that needs repairing says so once.
        assert any("renamed" in r.message for r in caplog.records)

    def test_custom_ids_use_the_canonical_table_so_a_rehydrated_button_toggles_the_right_item(
        self,
    ):
        cid = rb.encode_custom_id("Gems", "Ruby")
        assert rb.decode_custom_id(cid) == ("gems", "Ruby")

    def test_buttons_render_consumed_state_under_either_spelling(self, items_dir):
        item_state.reset()
        item_state.toggle_item("gems", "Ruby")
        view = rb.build_view([("Gems", "Ruby")])
        assert view.children[0].style is discord.ButtonStyle.success
        view2 = rb.build_view([("gems", "Ruby")])
        assert view2.children[0].style is discord.ButtonStyle.success


# ── §D click identity ──────────────────────────────────────────────────────


class FakeRenderedMessage:
    """A message whose buttons are built from its own rendered components."""

    def __init__(self, pairs: list[tuple[str, str]], message_id: int = 1) -> None:
        self.id = message_id
        self.channel = MagicMock(id=10)
        buttons = [
            MagicMock(custom_id=rb.encode_custom_id(table, name)) for table, name in pairs
        ]
        self.components = MagicMock(rows=[MagicMock(components=buttons)])
        self.edits: list[discord.ui.View] = []

    async def edit(self, *, view: discord.ui.View | None = None) -> "FakeRenderedMessage":
        self.edits.append(view)
        return self


def fake_interaction(msg: FakeRenderedMessage) -> MagicMock:
    ix = MagicMock()
    ix.message = msg
    ix.response.send_message = AsyncMock()
    ix.followup.send = AsyncMock()
    return ix


class TestClickIdentityIsGuarded:
    def _record(self, message_id: int, pairs: list[tuple[str, str]]) -> None:
        rb.record_roll_message(10, message_id, pairs)

    def _stored(self, message_id: int) -> list[tuple[str, str]]:
        return [tuple(x) for x in rb._message_pairs(message_id) or []]

    def test_a_click_on_a_button_the_record_does_not_name_cannot_replace_the_record(
        self, items_dir
    ):
        """A lost record must not let a stale view rewrite a live message's items."""
        item_state.reset()
        real = ("gems", "Ring of Frost")
        other = ("weapons", "Longsword")
        self._record(1, [real])
        msg = FakeRenderedMessage([other], message_id=1)
        # The view on the message belongs to another roll; the click carries
        # an identity the record never named.
        asyncio.run(rb._handle_toggle(fake_interaction(msg), "weapons", "Longsword"))
        stored = self._stored(1)
        assert real in stored, "the recorded item vanished from the record"
        assert other in stored, "the clicked item was not recorded"

    def test_a_truncated_custom_id_never_becomes_a_stored_item_name(self, items_dir):
        """custom_id is capped at 100 chars; the truncation is not the item's name."""
        item_state.reset()
        long_name = "Rod of Very Long Setting Name " * 4  # 120 chars
        real = ("gems", long_name)
        rb.record_roll_message(10, 1, [real])
        # Simulate a rehydrated view whose decoded pairs are the truncated ones.
        truncated = rb.decode_custom_id(rb.encode_custom_id("gems", long_name))
        assert truncated is not None and truncated[1] != long_name
        msg = FakeRenderedMessage([truncated], message_id=1)
        asyncio.run(rb._handle_toggle(fake_interaction(msg), "gems", long_name))
        stored = self._stored(1)
        assert stored == [real], f"record was rewritten with truncated names: {stored}"

    def test_a_legitimate_click_still_toggles_and_refreshes_the_record(self, items_dir):
        item_state.reset()
        pairs = [("gems", "Ruby"), ("gems", "Emerald")]
        self._record(1, pairs)
        msg = FakeRenderedMessage(pairs, message_id=1)
        asyncio.run(rb._handle_toggle(fake_interaction(msg), "gems", "Ruby"))
        assert item_state.is_consumed("gems", "Ruby") is True
        assert self._stored(1) == pairs
        assert msg.edits, "the message was not re-rendered with the new state"

    def test_a_message_with_no_record_and_no_components_still_works(self, items_dir):
        item_state.reset()
        msg = FakeRenderedMessage([], message_id=7)
        msg.components = MagicMock(rows=[])
        asyncio.run(rb._handle_toggle(fake_interaction(msg), "gems", "Ruby"))
        assert item_state.is_consumed("gems", "Ruby") is True


# ── §F's other half: a record longer than one view can hold ────────────────


class TestRecordStillClicks:
    def test_a_legacy_record_with_more_items_than_a_view_holds_still_clicks(
        self, items_dir
    ):
        item_state.reset()
        pairs = [("t", f"i{n}") for n in range(30)]
        rb.record_roll_message(10, 3, pairs)
        msg = FakeRenderedMessage(pairs[:5], message_id=3)
        asyncio.run(rb._handle_toggle(fake_interaction(msg), "t", "i0"))
        assert item_state.is_consumed("t", "i0") is True


# ── §H: a click's file I/O must not run on the event loop ───────────────────


class _FakeMsg:
    def __init__(self, message_id: int) -> None:
        self.id = message_id
        self.channel = type("C", (), {"id": 10})()
        self.components = None
        self.edits = 0

    async def edit(self, *, view=None) -> "_FakeMsg":
        self.edits += 1
        return self


class _FakeIx:
    def __init__(self, message: _FakeMsg) -> None:
        self.message = message

    class _R:
        async def send_message(self, content, *, ephemeral=False) -> None:
            pass

    response = _R()


@pytest.fixture
def click_env(items_dir):
    """Both JSON files live under ITEMS_DIR, which the items_dir fixture redirects."""
    item_state.reset()
    rb.reset_records_for_tests()
    yield items_dir
    item_state.reset()
    rb.reset_records_for_tests()


class TestClickStateIOStaysOffTheLoop:
    """A button click runs inside the event loop; its JSON writes must not.

    The command paths already hand ``record_roll_message`` to a thread (P3 §7's
    rule for reply persistence). The click path was the one left doing read and
    write on the loop thread, where a slow mounted volume stalls every gateway
    heartbeat behind it.
    """

    def _click(self, monkeypatch, message_id: int, table: str, name: str) -> list[str]:
        import asyncio
        import threading

        rb.record_roll_message(10, message_id, [(table, name)])
        seen: list[tuple[str, str]] = []
        real_toggle = item_state.toggle_item
        real_save = item_state._save_state

        def spy_toggle(t, n):
            seen.append(("toggle", threading.current_thread().name))
            return real_toggle(t, n)

        def spy_save(state):
            seen.append(("save", threading.current_thread().name))
            return real_save(state)

        monkeypatch.setattr(item_state, "toggle_item", spy_toggle)
        monkeypatch.setattr(item_state, "_save_state", spy_save)
        asyncio.run(rb._handle_toggle(_FakeIx(_FakeMsg(message_id)), table, name))
        return [f"{kind}:{thread}" for kind, thread in seen]

    def test_the_toggle_and_its_state_read_leave_the_loop_thread(self, monkeypatch, click_env):
        seen = self._click(monkeypatch, 1, "gems", "Ruby")
        assert seen, seen
        offenders = [s for s in seen if s.endswith(":MainThread")]
        assert offenders == [], f"click-path I/O on the event loop: {offenders}"

    def test_the_click_still_changes_the_state_it_persists(self, click_env):
        import asyncio

        rb.record_roll_message(10, 2, [("gems", "Ruby")])
        asyncio.run(rb._handle_toggle(_FakeIx(_FakeMsg(2)), "gems", "Ruby"))
        assert item_state.is_consumed("gems", "Ruby")
        view = rb.build_view([("gems", "Ruby")])
        assert view.children[0].label.startswith("↩️"), view.children[0].label

    def test_the_record_file_is_written_off_the_loop_too(self, monkeypatch, click_env):
        import asyncio
        import threading

        rb.record_roll_message(10, 3, [("gems", "Ruby")])
        seen: list[str] = []
        real = rb._save_records_locked

        def spy():
            seen.append(threading.current_thread().name)
            return real()

        monkeypatch.setattr(rb, "_save_records_locked", spy)
        asyncio.run(rb._handle_toggle(_FakeIx(_FakeMsg(3)), "gems", "Ruby"))
        assert seen and all(not n.startswith("MainThread") for n in seen), seen

    def test_a_failed_edit_rolls_the_state_back_off_the_loop(self, monkeypatch, click_env):
        import asyncio

        rb.record_roll_message(10, 4, [("gems", "Ruby")])
        msg = _FakeMsg(4)

        async def failing_edit(*, view=None):
            raise discord.HTTPException(MagicMock(), "nope")

        monkeypatch.setattr(msg, "edit", failing_edit)
        asyncio.run(rb._handle_toggle(_FakeIx(msg), "gems", "Ruby"))
        assert not item_state.is_consumed("gems", "Ruby")
