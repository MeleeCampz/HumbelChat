"""Tests for ``config/characters.py`` — the persona registry loader.

Added by QA sweep P2 (``config/``).  The module docstring promises
"loading, **validation**, and display-name mapping"; these tests pin the two
halves that had no coverage: what a hand-edited ``characters.json`` can and
cannot do to the bot, and what a persona's numbers can become.
"""
from __future__ import annotations

import json
import logging

import pytest

from config import characters as cc


@pytest.fixture(autouse=True)
def _restore_registry():
    """``load_characters`` mutates module globals — restore them per test."""
    saved = (list(cc._CHARACTERS), cc._DEFAULT_KEY, dict(cc._CHAR_DISPLAY_MAP))
    yield
    cc._CHARACTERS, cc._DEFAULT_KEY, cc._CHAR_DISPLAY_MAP = saved


def _write(tmp_path, payload) -> "pathlib.Path":
    import pathlib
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
