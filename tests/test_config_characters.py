"""Tests for ``config/characters.py`` — the persona registry, its field guards,
and the display-name map (one file for one module).

Added by QA sweep P2 (``config/``).  The module docstring promises
"loading, **validation**, and display-name mapping"; these tests pin the two
halves that had no coverage: what a hand-edited ``characters.json`` can and
cannot do to the bot, and what a persona's numbers can become.
"""
from __future__ import annotations

import json
import logging
import pathlib

import pytest

from config import characters as cc


@pytest.fixture(autouse=True)
def _restore_registry():
    """``load_characters`` mutates module globals — restore them per test."""
    saved = (list(cc._CHARACTERS), cc._DEFAULT_KEY, dict(cc._CHAR_DISPLAY_MAP))
    yield
    cc._CHARACTERS, cc._DEFAULT_KEY, cc._CHAR_DISPLAY_MAP = saved


def _write(tmp_path, payload) -> pathlib.Path:
    p = tmp_path / "characters.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


class TestMalformedFileShape:
    """A hand-edit mistake must land on the module's own safe fallback.

    ``main.py`` calls ``load_characters(CHARACTERS_FILE)`` at module import, so
    anything that raises here does not degrade one feature — the bot does not
    start, with a traceback that names neither the file nor the mistake.
    """

    def test_characters_written_as_a_list_does_not_raise(self, tmp_path, caplog):
        path = _write(tmp_path, {"default": "a", "characters": [{"key": "a", "display": "A"}]})
        with caplog.at_level(logging.ERROR, logger="bot.config.characters"):
            cc.load_characters(path)
        assert [c.key for c in cc.all_characters()] == ["default"], "must fall back, not crash"
        assert any("must be an object" in r.message for r in caplog.records)

    def test_top_level_list_does_not_raise(self, tmp_path, caplog):
        path = _write(tmp_path, [{"key": "a"}])
        with caplog.at_level(logging.ERROR, logger="bot.config.characters"):
            cc.load_characters(path)
        assert [c.key for c in cc.all_characters()] == ["default"]
        assert any("must be a JSON object" in r.message for r in caplog.records)

    def test_an_entry_that_is_a_string_is_skipped_and_said(self, tmp_path, caplog):
        """The other 15 entries still load; the broken one is named."""
        path = _write(tmp_path, {"characters": {
            "marvin": "Marvin the cat",
            "colum": {"display": "Colum", "model": "c"},
        }})
        with caplog.at_level(logging.ERROR, logger="bot.config.characters"):
            cc.load_characters(path)
        keys = [c.key for c in cc.all_characters()]
        assert "marvin" not in keys and "colum" in keys
        assert any("'marvin'" in r.message or "\"marvin\"" in r.message for r in caplog.records)

    def test_a_missing_file_still_yields_the_default_persona(self, tmp_path):
        cc.load_characters(tmp_path / "does-not-exist.json")
        assert cc.default_character().key == "default"

    def test_default_key_naming_a_missing_entry_falls_to_the_first(self, tmp_path):
        path = _write(tmp_path, {"default": "nope", "characters": {
            "first": {"display": "First", "model": "m1"},
            "second": {"display": "Second", "model": "m2"},
        }})
        cc.load_characters(path)
        assert cc.default_character().key == "first"


# ──────────────────────────────────────────────────────────────────────────────
# Merged by P12 from tests/test_config_character_fields.py (the same module had
# two test files, each with its own copy of the registry-restore fixture and the
# _write helper). Nothing was dropped: the file split was history, not design.
# ──────────────────────────────────────────────────────────────────────────────

class TestPersonaFields:
    """The numbers in a persona go straight into the completion request."""

    def test_quoted_temperature_reaches_the_request_as_a_string(self, tmp_path, caplog):
        """Pre-fix evidence: temperature='0.7' (str) was what the builder sent."""
        path = _write(tmp_path, {"characters": {"m": {
            "display": "M", "model": "x", "temperature": "0.7", "max_tokens": "800",
        }}})
        with caplog.at_level(logging.WARNING, logger="bot.config.characters"):
            cc.load_characters(path)
        char = cc.get_character("m")
        assert char.temperature == 0.7 and isinstance(char.temperature, float)
        assert char.max_tokens == 800 and isinstance(char.max_tokens, int)
        # The coercion is not silent: a quoted number is a file mistake.
        assert any("STRING" in r.message for r in caplog.records)

    def test_garbage_temperature_is_dropped_with_a_warning(self, tmp_path, caplog):
        path = _write(tmp_path, {"characters": {"m": {"display": "M", "temperature": "hot"}}})
        with caplog.at_level(logging.WARNING, logger="bot.config.characters"):
            cc.load_characters(path)
        assert cc.get_character("m").temperature is None
        assert any("non-numeric" in r.message for r in caplog.records)

    def test_out_of_range_temperature_is_dropped(self, tmp_path, caplog):
        """The API accepts 0.0-2.0; 5.0 would fail EVERY request for this persona."""
        path = _write(tmp_path, {"characters": {"m": {"display": "M", "temperature": 5.0}}})
        with caplog.at_level(logging.WARNING, logger="bot.config.characters"):
            cc.load_characters(path)
        assert cc.get_character("m").temperature is None
        assert any("0.0-2.0" in r.message for r in caplog.records)

    def test_max_tokens_of_zero_is_dropped(self, tmp_path, caplog):
        path = _write(tmp_path, {"characters": {"m": {"display": "M", "max_tokens": 0}}})
        with caplog.at_level(logging.WARNING, logger="bot.config.characters"):
            cc.load_characters(path)
        assert cc.get_character("m").max_tokens is None

    def test_valid_numbers_are_kept_exactly(self, tmp_path):
        path = _write(tmp_path, {"characters": {"m": {"display": "M", "temperature": 0.2,
                                                      "max_tokens": 1200}}})
        cc.load_characters(path)
        char = cc.get_character("m")
        assert (char.temperature, char.max_tokens) == (0.2, 1200)

    def test_system_prompt_left_unset_stays_None(self, tmp_path):
        path = _write(tmp_path, {"characters": {"m": {"display": "M", "model": "x"}}})
        cc.load_characters(path)
        assert cc.get_character("m").system_prompt is None


class TestDisplayNames:
    """Display names are slash-command choice names and lookup keys."""

    def test_empty_display_name_never_reaches_the_choice_list(self, tmp_path, caplog):
        path = _write(tmp_path, {"characters": {"marvin_prime": {"display": "", "model": "m"}}})
        with caplog.at_level(logging.WARNING, logger="bot.config.characters"):
            cc.load_characters(path)
        choices = cc.get_character_choices()
        assert all(c["name"] for c in choices), f"empty choice name: {choices}"
        # The fallback is the existing one (key.title()) — the point of the
        # test is that the choice list never carries an empty name.
        assert choices[0]["name"] == "Marvin_Prime"

    def test_display_written_as_a_number_becomes_a_string(self, tmp_path):
        path = _write(tmp_path, {"characters": {"m": {"display": 7, "model": "m"}}})
        cc.load_characters(path)
        assert cc.get_character_choices()[0]["name"] == "7"

    def test_duplicate_display_names_are_warned_and_keyed_case_insensitively(
        self, tmp_path, caplog,
    ):
        """The lookup is case-insensitive, so the collision check must be too.

        Pre-fix, "Marvin" and "marvin" both entered the map (the duplicate
        warning only compared exact strings), and `/character set marvin` picked
        whichever came first in dict order — the arbitrary pick audit L9 was
        about, still reachable by case.
        """
        path = _write(tmp_path, {"characters": {
            "k1": {"display": "Marvin", "model": "one"},
            "k2": {"display": "marvin", "model": "two"},
        }})
        with caplog.at_level(logging.WARNING, logger="bot.config.characters"):
            cc.load_characters(path)
        assert any("Duplicate character display" in r.message for r in caplog.records)
        # And the ambiguity is resolved to the LAST one, same as exact duplicates.
        assert cc.get_character("marvin").key == "k2"
        assert cc.get_character("MARVIN").key == "k2"

    def test_lookup_by_key_wins_over_a_display_of_the_same_text(self, tmp_path):
        path = _write(tmp_path, {"characters": {
            "k1": {"display": "Other", "model": "one"},
            "k2": {"display": "k1", "model": "two"},
        }})
        cc.load_characters(path)
        assert cc.get_character("k1").model == "one"

    def test_display_lookup_is_case_insensitive(self, tmp_path):
        path = _write(tmp_path, {"characters": {"k1": {"display": "Colum", "model": "one"}}})
        cc.load_characters(path)
        assert cc.get_character("cOLUM").key == "k1"

    def test_unknown_name_returns_None(self, tmp_path):
        path = _write(tmp_path, {"characters": {"k1": {"display": "Colum"}}})
        cc.load_characters(path)
        assert cc.get_character("nobody") is None
        assert cc.get_character(None) is None


# ─────────── P12 coverage: the guards themselves, not just a fixture ───────────
# `characters.json` is hand-edited, and these are the branches that decide what a
# bad value becomes. They had no visitor in the suite, so P2's floor was recorded
# on a file whose failure paths were unasserted (scripts/coverage_floors.py named
# config/characters.py when the ratchet first ran).
class TestFieldGuardsDirectly:
    def test_repr_names_the_character_and_its_model(self):
        c = cc.Character("colum", "Colum", "llama3.1:8b")
        assert repr(c) == "Character('Colum' → 'llama3.1:8b')"

    def test_a_non_numeric_int_field_is_unset_with_a_warning(self, logs):
        assert cc._int_field("k1", "max_tokens", "plenty") is None
        assert any("non-numeric max_tokens" in r.getMessage() for r in logs), \
            [r.getMessage() for r in logs]

    def test_a_zero_or_negative_int_field_is_unset_with_a_warning(self, logs):
        # 0 used to reach the API as max_tokens=0, which refused every request.
        assert cc._int_field("k1", "max_tokens", 0) is None
        assert cc._int_field("k1", "max_tokens", -5) is None
        assert any("max_tokens" in r.getMessage() for r in logs), \
            [r.getMessage() for r in logs]

    def test_a_quoted_int_field_is_read_as_a_number_and_reported(self, logs):
        assert cc._int_field("k1", "max_tokens", "800") == 800
        assert any("written as a STRING" in r.getMessage() for r in logs), \
            [r.getMessage() for r in logs]

    def test_a_non_numeric_float_field_is_unset_with_a_warning(self, logs):
        assert cc._float_field("k1", "temperature", "warm") is None
        assert any("non-numeric temperature" in r.getMessage() for r in logs)

    def test_a_float_outside_the_accepted_range_is_unset(self, logs):
        assert cc._float_field("k1", "temperature", 7.5) is None
        assert any("outside the 0.0-2.0 range" in r.getMessage() for r in logs)

    def test_a_corrupt_characters_json_falls_back_instead_of_raising(self, tmp_path, logs):
        path = tmp_path / "characters.json"
        path.write_text('{"characters": {', encoding="utf-8")     # truncated file
        default_key, chars = cc._load_char_json(path)
        assert default_key == "default"
        assert [c.key for c in chars] == ["default"]
        assert any("Error loading characters.json" in r.getMessage() for r in logs)


@pytest.fixture()
def logs():
    """The characters logger's own records (it is a bot.* child)."""
    recs: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            recs.append(record)

    handler = _Capture()
    previous = cc.log.level
    cc.log.addHandler(handler)
    cc.log.setLevel(logging.DEBUG)
    yield recs
    cc.log.removeHandler(handler)
    cc.log.setLevel(previous)
