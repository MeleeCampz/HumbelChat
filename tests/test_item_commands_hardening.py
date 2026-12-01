"""P8 sweep regression tests — the item commands' answers.

Covers §2 (a malformed table must be diagnosed as malformed) and §10 (nothing
this package posts may exceed Discord's own caps). Written against the pre-fix
code; each test fails on the commit before its fix. Repro:
``python3 scripts/qa_p8_items_rehearsal.py``.
"""
from __future__ import annotations

import asyncio
import csv
import pathlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from commands.item_commands import (
    handle_item_exclude_command,
    handle_item_search_command,
    handle_item_stats_command,
)
from commands.roll_items_command import handle_roll_items_command

#: Discord's own limits (api.discord.com/resources/Channel "Message" limits and
#: the embed limits); discord.py validates none of them client-side, so a
#: violation arrives as an HTTP 400 on the send.
TITLE_MAX = 256
FIELD_MAX = 1024
FIELDS_PER_EMBED = 25
CONTENT_MAX = 2000


@pytest.fixture
def items_dir(tmp_path, monkeypatch) -> pathlib.Path:
    d = tmp_path / "items"
    d.mkdir()
    from config import settings
    from bot_core import roll_buttons
    monkeypatch.setattr(settings, "ITEMS_DIR", d)
    roll_buttons.reset_records_for_tests()
    return d


def write_table(
    root: pathlib.Path, name: str, rows: list[list[str]], header: list[str] | None = None
) -> None:
    header = header or ["name", "url", "rarity", "notes"]
    with (root / name).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_csv(root: pathlib.Path, name: str, text: str) -> None:
    (root / name).write_text(text, encoding="utf-8")


def make_ix() -> MagicMock:
    calls: list[dict] = []

    async def on_send(content=None, *, embed=None, view=None, ephemeral=False, **kwargs):
        calls.append({"content": content, "embed": embed, "view": view})
        msg = MagicMock()
        msg.id = 1
        msg.channel.id = 1
        return msg

    ix = MagicMock()
    ix.followup.send.side_effect = on_send
    ix.response.defer = AsyncMock()
    ix._calls = calls
    return ix


def only_reply(ix: MagicMock) -> dict:
    """The first thing the command sent (a long answer continues in follow-ups)."""
    return ix._calls[0]


# ── §2 a malformed table is reported as malformed ─────────────────────────

BAD_HEADER = "item_name,rarity\nLongsword,common\n"


class TestMalformedTableAnswer:
    def test_roll_items_names_the_header_problem(self, items_dir):
        write_csv(items_dir, "weapons.csv", BAD_HEADER)
        ix = make_ix()
        asyncio.run(handle_roll_items_command(ix, table="weapons", count=2))
        text = only_reply(ix)["content"]
        assert "no 'name' column" in text
        assert "item_name" in text
        assert "No table named" not in text  # the table IS there

    def test_item_search_names_the_header_problem(self, items_dir):
        write_csv(items_dir, "weapons.csv", BAD_HEADER)
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="sword", table="weapons"))
        text = only_reply(ix)["content"]
        assert "no 'name' column" in text and "item_name" in text

    def test_item_stats_names_the_header_problem(self, items_dir):
        write_csv(items_dir, "weapons.csv", BAD_HEADER)
        ix = make_ix()
        asyncio.run(handle_item_stats_command(ix, table="weapons"))
        text = only_reply(ix)["content"]
        assert "no 'name' column" in text

    def test_item_exclude_names_the_header_problem(self, items_dir):
        write_csv(items_dir, "weapons.csv", BAD_HEADER)
        ix = make_ix()
        asyncio.run(handle_item_exclude_command(ix, name="Longsword", table="weapons"))
        text = only_reply(ix)["content"]
        assert "no 'name' column" in text
        assert "failed unexpectedly" not in text

    def test_broken_table_does_not_stop_a_cross_table_search(self, items_dir):
        write_csv(items_dir, "bad.csv", "item,rarity\nThing,common\n")
        write_table(items_dir, "good.csv", [["Longsword", "", "common", "sharp"]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="sword"))
        call = only_reply(ix)
        assert call["embed"] is not None
        assert any("Longsword" in f.name for f in call["embed"].fields)


class TestLoadScopeAnswersUnchanged:
    """§2 unified three copies of the load-scope block; these pin the texts."""

    def test_unknown_table_lists_alternatives(self, items_dir):
        write_table(items_dir, "loot.csv", [["Gem", "", "rare", ""]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="gem", table="nope"))
        text = only_reply(ix)["content"]
        assert text == "No table named `nope`. Available tables: `loot`."

    def test_no_tables_at_all_search_and_stats_hint(self, items_dir):
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="gem"))
        assert "No item tables found" in only_reply(ix)["content"]
        ix2 = make_ix()
        asyncio.run(handle_item_stats_command(ix2))
        assert "No item tables found" in only_reply(ix2)["content"]

    def test_mark_command_keeps_its_short_none_hint(self, items_dir):
        ix = make_ix()
        asyncio.run(handle_item_exclude_command(ix, name="x", table="nope"))
        text = only_reply(ix)["content"]
        assert text == "No table named `nope`. Available tables: *(none)*."


# ── §10 Discord's caps are respected on every user-text path ──────────────

class TestDiscordCaps:
    def test_search_title_fits_the_embed_cap(self, items_dir):
        # A query long enough to blow the title cap, and one table row whose
        # name matches it exactly, so the long text really is echoed.
        query = "sword of the " + "twelve golden virtues " * 20  # ~480 chars
        write_table(items_dir, "loot.csv", [[query, "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query=query))
        title = only_reply(ix)["embed"].title
        assert len(title) <= TITLE_MAX

    def test_no_match_reply_fits_the_content_cap(self, items_dir):
        write_table(items_dir, "loot.csv", [["Longsword", "", "common", ""]])
        query = "z" * 3000
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query=query))
        content = only_reply(ix)["content"]
        assert content is not None and len(content) <= CONTENT_MAX
        assert "failed unexpectedly" not in content

    def test_long_notes_do_not_blow_the_field_cap(self, items_dir):
        write_table(items_dir, "loot.csv", [["Big", "", "common", "n" * 1500]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="big"))
        fields = only_reply(ix)["embed"].fields
        assert all(len(f.value) <= FIELD_MAX for f in fields)
        assert all(len(f.name) <= FIELD_MAX for f in fields)

    def test_roll_embed_field_and_button_caps(self, items_dir):
        write_table(items_dir, "loot.csv", [[f"Item {i}", "", "common", "d" * 1200]
                                            for i in range(40)])
        ix = make_ix()
        asyncio.run(handle_roll_items_command(ix, table="loot", count=25))
        call = only_reply(ix)
        assert call["embed"] is not None
        assert len(call["embed"].fields) <= FIELDS_PER_EMBED
        assert all(len(f.value) <= FIELD_MAX for f in call["embed"].fields)
        assert call["view"] is None or len(list(call["view"].children)) <= 25

    def test_stats_survives_more_tables_than_one_embed_holds(self, items_dir):
        for i in range(30):
            write_table(items_dir, f"t{i:02d}.csv", [["Item", "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_item_stats_command(ix))
        call = only_reply(ix)
        assert call["content"] is None  # a real reply, not an error fallback
        # Every table still reported, spread over embeds instead of dropped.
        names = {f.name for f in call["embed"].fields}
        assert len(names) >= 25
        sent_embeds = [c["embed"] for c in ix._calls if c["embed"] is not None]
        total_fields = sum(len(e.fields) for e in sent_embeds)
        assert total_fields >= 30
        assert all(len(e.fields) <= FIELDS_PER_EMBED for e in sent_embeds)


# ── §11 echoed user text cannot inject a mention ───────────────────────────

MENTION_MARKS = ("@everyone", "@here", "<@")


def _carries_live_mention(text: object) -> bool:
    """True when Discord would still parse a mention out of *text*.

    ``escape_mentions`` inserts a zero-width space after the ``@``, and that is
    the only shape that survives all three ways this package echoes text: an
    embed title, a field value, and an inline-code span in an error reply.
    """
    s = str(text or "")
    return any(mark in s for mark in MENTION_MARKS)


class TestEchoedUserTextCannotInjectMentions:
    def test_a_query_that_matches_is_escaped_in_the_title(self, items_dir):
        write_table(items_dir, "loot.csv", [["@everyone Bag", "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="@everyone Bag"))
        embed = only_reply(ix)["embed"]
        assert embed is not None, only_reply(ix)["content"]
        assert not _carries_live_mention(embed.title), embed.title
        assert all(not _carries_live_mention(f.name) for f in embed.fields)

    def test_a_query_that_matches_nothing_is_escaped_in_the_error(self, items_dir):
        write_table(items_dir, "loot.csv", [["Longsword", "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="zzz @everyone"))
        content = only_reply(ix)["content"]
        assert content is not None and not _carries_live_mention(content), content

    def test_a_backtick_in_the_query_cannot_break_out_of_the_code_span(self, items_dir):
        """The error wraps the query in `…`; a query containing a backtick closes it."""
        write_table(items_dir, "loot.csv", [["Longsword", "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="zzz` x` @everyone"))
        content = only_reply(ix)["content"]
        assert content is not None and not _carries_live_mention(content), content

    def test_an_item_name_from_a_csv_is_escaped_too(self, items_dir):
        write_table(items_dir, "loot.csv", [["<@123456789> Amulet", "", "common", "blessed"]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="Amulet"))
        embed = only_reply(ix)["embed"]
        assert embed is not None, only_reply(ix)["content"]
        assert all(not _carries_live_mention(f.name) for f in embed.fields)
        assert all(not _carries_live_mention(f.value) for f in embed.fields)

    def test_an_unknown_table_name_is_escaped_in_the_alternatives_list(self, items_dir):
        write_table(items_dir, "loot.csv", [["Longsword", "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_item_search_command(ix, query="sword", table="@everyone"))
        content = only_reply(ix)["content"]
        assert content is not None and not _carries_live_mention(content), content

    def test_a_roll_error_that_echoes_the_cr_option_is_escaped(self, items_dir):
        write_table(items_dir, "loot.csv", [["Longsword", "", "common", ""]])
        ix = make_ix()
        asyncio.run(handle_roll_items_command(ix, table="loot", cr="@everyone"))
        content = only_reply(ix)["content"]
        assert content is not None and not _carries_live_mention(content), content
