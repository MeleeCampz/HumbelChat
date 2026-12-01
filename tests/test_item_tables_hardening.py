"""P8 sweep regression tests — ``bot_core/item_tables.py`` hardening.

Each test names one measured defect (see docs/internal/quality/P8_items_rolls.md)
and was written against the pre-fix code: every test here fails on the commit
before its fix. Run the repro behind them with
``python3 scripts/qa_p8_items_rehearsal.py``.
"""
from __future__ import annotations

import csv
import logging
import pathlib
import random

import pytest

from bot_core import item_tables


@pytest.fixture
def items_dir(tmp_path, monkeypatch) -> pathlib.Path:
    """Point settings.ITEMS_DIR at an empty temp dir."""
    d = tmp_path / "items"
    d.mkdir()
    from config import settings
    monkeypatch.setattr(settings, "ITEMS_DIR", d)
    return d


def write_csv(root: pathlib.Path, name: str, text: str) -> None:
    (root / name).write_text(text, encoding="utf-8")


def write_table(
    root: pathlib.Path, name: str, rows: list[list[str]], header: list[str] | None = None
) -> None:
    header = header or ["name", "url", "rarity", "notes"]
    with (root / name).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ── §1 price cells: a non-finite number must not crash the whole table ────

class TestPriceCellsNeverCrash:
    @pytest.mark.parametrize("raw", ["inf", "-inf", "1e400", "Infinity"])
    def test_non_finite_price_is_dropped_not_raised(self, raw):
        # int(float("inf")) raises OverflowError, which the old handler did
        # not catch: one such cell made every load_items() caller explode and
        # the command answered "failed unexpectedly — check the bot logs".
        assert item_tables._parse_price(raw) is None

    def test_a_bad_price_row_does_not_abort_the_load(self, items_dir, caplog):
        write_table(
            items_dir, "g.csv",
            [["Good", "", "common", "", "10"],
             ["Boom", "", "common", "", "1e400"],
             ["Also good", "", "rare", "", "2,500 gp"]],
            header=["name", "url", "rarity", "notes", "price_gp"],
        )
        with caplog.at_level(logging.WARNING, logger="bot.item_tables"):
            items = item_tables.load_items("g")
        assert [i.name for i in items] == ["Good", "Boom", "Also good"]
        assert [i.price_gp for i in items] == [10, None, 2500]
        assert any("unparseable price" in r.getMessage() for r in caplog.records)

    def test_fractional_price_truncates_toward_zero(self):
        # Pinned on purpose: price_gp is whole gold pieces.
        assert item_tables._parse_price("10.7") == 10
        assert item_tables._parse_price("0.9 gp") == 0


# ── §2 a table whose header has no 'name' column ──────────────────────────

class TestMissingNameColumn:
    def test_named_table_reports_the_real_problem(self, items_dir):
        # Before: load_items returned [] and every command said
        # "No item tables found — run /roll_items once", naming a table that
        # exists and pointing at the wrong fix.
        write_csv(items_dir, "weapons.csv", "item_name,rarity\nLongsword,common\nAxe,rare\n")
        with pytest.raises(item_tables.ItemTableError) as exc:
            item_tables.load_items("weapons")
        msg = str(exc.value)
        assert "weapons" in msg and "name" in msg
        assert "item_name" in msg  # says which columns ARE there

    def test_header_only_file_is_not_an_error(self, items_dir):
        # An empty table (header, no rows) is a legitimate empty pool.
        write_csv(items_dir, "empty.csv", "name,rarity\n")
        assert item_tables.load_items("empty") == []

    def test_all_tables_load_skips_the_broken_one(self, items_dir, caplog):
        # One malformed table must not take down a cross-table search.
        write_csv(items_dir, "bad.csv", "item,rarity\nThing,common\n")
        write_table(items_dir, "good.csv", [["Gem", "", "rare", "sparkles"]])
        with caplog.at_level(logging.WARNING, logger="bot.item_tables"):
            items = item_tables.load_items()
        assert [i.name for i in items] == ["Gem"]
        assert any("bad" in r.getMessage() and "name" in r.getMessage() for r in caplog.records)

    def test_case_insensitive_header_is_fine(self, items_dir):
        write_csv(items_dir, "t.csv", "NAME ,Rarity\nGem,rare\n")
        assert item_tables.load_items("t")[0].name == "Gem"

    def test_item_table_error_is_not_a_lookup_error(self):
        # The commands already map LookupError to "no such table"; a malformed
        # table must not be reported as a missing one.
        assert not issubclass(item_tables.ItemTableError, LookupError)


# ── §3 CR text users actually paste ───────────────────────────────────────

class TestCrText:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("1/2", 0.5),
            (" 1 / 4 ", 0.25),
            ("1⁄2", 0.5),          # U+2044 FRACTION SLASH, as pasted from PDFs
            ("½", 0.5),
            ("1½", 1.5),
            ("3/4", 0.75),
            ("1 1/2", 1.5),
            ("2 1/4", 2.25),
            ("⅛", 0.125),
            ("10", 10.0),
        ],
    )
    def test_pasted_fractions_parse(self, raw, expected):
        assert item_tables.parse_cr(raw) == expected

    @pytest.mark.parametrize("raw", ["", "  ", "abc", "1/0", "-1", "inf", "nan", "1/2/3", "1 2 3"])
    def test_garbage_still_rejected(self, raw):
        with pytest.raises(ValueError) as exc:
            item_tables.parse_cr(raw)
        assert "CR" in str(exc.value)  # roll_items_command keys its message on this

    def test_rejects_mixed_number_with_garbage_second_part(self, raw="1 x/2"):
        with pytest.raises(ValueError):
            item_tables.parse_cr(raw)


# ── §4 duplicate rarity pairs in one tier row ─────────────────────────────


    def test_a_mixed_number_with_a_junk_whole_part_is_rejected(self):
        with pytest.raises(ValueError):
            item_tables.parse_cr("x 1/2")

    def test_three_space_separated_parts_are_not_a_mixed_number(self):
        with pytest.raises(ValueError):
            item_tables.parse_cr("1 1/2 3")

class TestRowsWithStrayColumns:
    """A hand-edited row with more cells than the header.

    DictReader parks the overflow under a ``None`` key as a list. The header row
    defines what a field is, so the overflow is dropped rather than read.
    """

    def test_the_overflow_cells_are_dropped(self, items_dir):
        write_csv(items_dir, "loot.csv", "name,rarity\nRuby,common,surplus,junk\n")
        items = item_tables.load_items("loot")
        assert [i.name for i in items] == ["Ruby"]
        assert items[0].rarity == "common"


class TestTierRowIntegrity:
    def test_duplicate_rarity_pair_is_rejected(self):
        with pytest.raises(ValueError):
            item_tables._parse_rarity_ranges("common:2-2;common:2-2")

    def test_duplicate_pair_row_is_skipped_with_warning(self, items_dir, caplog):
        write_csv(items_dir, "cr_tiers.csv", "min_cr,rarities\n0,common:2-2;common:1-2\n0,common:1-1\n")
        with caplog.at_level(logging.WARNING, logger="bot.item_tables"):
            tiers = item_tables.load_cr_tiers()
        assert [t.ranges for t in tiers] == [(item_tables.RarityRange("common", 1, 1),)]
        assert any("cr_tiers" in r.getMessage() for r in caplog.records)

    def test_a_roll_never_returns_the_same_item_twice(self, items_dir):
        # Measured on the pre-fix code: the row above produced ['A','B','A','C'].
        write_csv(items_dir, "cr_tiers.csv", "min_cr,rarities\n0,common:4-4\n")
        write_table(items_dir, "t.csv", [["A", "", "common", ""], ["B", "", "common", ""],
                                         ["C", "", "common", ""]])
        rolled, _tier, exhausted = item_tables.roll_for_cr(
            0.0, item_tables.load_items("t"), item_tables.load_cr_tiers(),
            rng=random.Random(7),
        )
        names = [i.name for i in rolled]
        assert len(names) == len(set(names))
        assert exhausted is True


# ── §5 an unusable per-table curve must not black out the shared one ──────

class TestTierFallback:
    def test_unusable_per_table_curve_falls_back_to_shared(self, items_dir, caplog):
        # The command's own error text promises "falls back to cr_tiers.csv";
        # the code did not, so a typo in gems_tiers.csv meant no CR roll at all.
        write_csv(items_dir, "cr_tiers.csv", "min_cr,rarities\n0,common:1-1\n")
        write_csv(items_dir, "gems_tiers.csv", "min_cr,rarities\nnot-a-cr,common:1-1\n")
        write_table(items_dir, "gems.csv", [["Ruby", "", "common", ""]])
        with caplog.at_level(logging.WARNING, logger="bot.item_tables"):
            tiers = item_tables.load_cr_tiers("gems")
        assert [(t.min_cr, t.ranges) for t in tiers] == [
            (0.0, (item_tables.RarityRange("common", 1, 1),))
        ]
        assert any("gems_tiers" in r.getMessage() for r in caplog.records)

    def test_valid_per_table_curve_still_wins(self, items_dir):
        write_csv(items_dir, "cr_tiers.csv", "min_cr,rarities\n0,common:1-1\n")
        write_csv(items_dir, "gems_tiers.csv", "min_cr,rarities\n0,10 gp:2-2\n")
        tiers = item_tables.load_cr_tiers("gems")
        assert tiers[0].ranges[0].rarity == "10 gp"

    def test_no_curve_at_all_still_raises(self, items_dir):
        # Nothing usable anywhere: the load is empty and the roll says so.
        assert item_tables.load_cr_tiers("gems") == []
        pool = [item_tables.Item(name="Ruby", rarity="common", table="gems")]
        with pytest.raises(item_tables.NoCrTiersError):
            item_tables.roll_for_cr(5, pool, [])
