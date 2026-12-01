"""Tests for ``config/characters.py`` — persona FIELD and display-name validation.

QA sweep P2: ``Character.from_dict`` used to hand whatever ``characters.json``
held straight to the completion request (a quoted ``"temperature": "0.7"``
reached the API as a string) and put an empty display name into the slash
command's choice list.
"""
from __future__ import annotations

import json
import logging

import pytest

from config import characters as cc


@pytest.fixture(autouse=True)
def _restore_registry():
    saved = (list(cc._CHARACTERS), cc._DEFAULT_KEY, dict(cc._CHAR_DISPLAY_MAP))
    yield
    cc._CHARACTERS, cc._DEFAULT_KEY, cc._CHAR_DISPLAY_MAP = saved


def _write(tmp_path, payload) -> "pathlib.Path":
    import pathlib
    p = tmp_path / "characters.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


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
