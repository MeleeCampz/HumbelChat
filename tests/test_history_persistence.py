"""Tests for disk persistence of conversation history (bot_core.history)."""
from __future__ import annotations

import json

import pytest

from bot_core import history as H


@pytest.fixture
def persist_path(tmp_path, monkeypatch):
    p = tmp_path / "history.json"
    monkeypatch.setenv("HISTORY_PERSIST_FILE", str(p))
    monkeypatch.setattr(H, "_persist_path", None, raising=False)
    H._chat_history.clear()
    H._active_characters.clear()
    yield p
    monkeypatch.setattr(H, "_persist_path", None, raising=False)


class TestHistoryPersistence:
    def test_set_history_writes_file(self, persist_path):
        H.set_history(111, 222, [{"role": "user", "content": "hi"}])
        assert persist_path.exists()
        payload = json.loads(persist_path.read_text())
        assert payload["history"]["111"]["222"] == [{"role": "user", "content": "hi"}]

    def test_roundtrip_load(self, persist_path, monkeypatch):
        H.set_history(111, 222, [{"role": "user", "content": "hi"}])
        H.set_active_char_key(111, 222, "Trixy")

        # Simulate a fresh process: wipe memory, keep the file
        H._chat_history.clear()
        H._active_characters.clear()
        assert H.get_history(111, 222) == []

        H.load_persisted()
        assert H.get_history(111, 222) == [{"role": "user", "content": "hi"}]
        assert H.get_active_char_key(111, 222) == "Trixy"

    def test_clear_history_removes_from_disk(self, persist_path):
        H.set_history(111, 222, [{"role": "user", "content": "hi"}])
        H.clear_history(111, 222)
        payload = json.loads(persist_path.read_text())
        assert "222" not in payload["history"].get("111", {})

    def test_corrupt_file_does_not_raise(self, persist_path):
        persist_path.write_text("not json{{{")
        H.load_persisted()  # should log a warning, not raise
        assert H.get_history(1, 1) == []

    def test_persistence_disabled_via_empty_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HISTORY_PERSIST_FILE", "")
        monkeypatch.setattr(H, "_persist_path", None, raising=False)
        H._chat_history.clear()
        H.set_history(111, 222, [{"role": "user", "content": "hi"}])
        assert H.get_history(111, 222) == [{"role": "user", "content": "hi"}]


class TestLoadIsNotALoadFailure:
    """main.py calls load_persisted() at module level (main.py:170), so an
    exception here is not a degraded feature — it is a bot that never starts.
    The loader guarded its JSON parse but not the SHAPE of what it parsed."""

    def test_a_top_level_array_does_not_take_the_bot_down(self, persist_path, caplog):
        """What a partially-written / truncated file looks like."""
        persist_path.write_text('["a", "b"]', encoding="utf-8")
        with caplog.at_level("WARNING", logger="bot.history"):
            H.load_persisted()          # used to raise AttributeError out of the import
        assert H._chat_history == {}
        assert "expected an object, got list" in caplog.text
        assert "instead of failing to start" in caplog.text

    def test_a_hand_edited_channel_is_dropped_not_looked_up(self, persist_path):
        """'hand edited' used to load as the channel's message list: get_message_count
        reported the length of the STRING and the characters went to the model."""
        persist_path.write_text(json.dumps({"history": {"123": {"456": "hand edited"}}}),
                                encoding="utf-8")
        H.load_persisted()
        assert H.get_history(123, 456) == []
        assert H.get_message_count(123, 456) == 0

    def test_malformed_turns_are_dropped_and_good_turns_survive(self, persist_path, caplog):
        persist_path.write_text(json.dumps({"history": {"123": {"456": [
            {"role": "user", "content": "good turn"},
            {"role": None, "content": 7},          # reaches the completion request as-is
            {"role": "assistant"},                   # no content at all
            "just a word",
            {"role": "user", "content": "also good"},
        ]}}}), encoding="utf-8")
        with caplog.at_level("WARNING", logger="bot.history"):
            H.load_persisted()

        assert H.get_history(123, 456) == [
            {"role": "user", "content": "good turn"},
            {"role": "user", "content": "also good"},
        ]
        assert all(isinstance(m, dict) and isinstance(m["content"], str)
                   for m in H.get_history(123, 456))
        assert "dropped 3 malformed turn(s) of 5" in caplog.text

    def test_a_bad_guild_container_does_not_stop_the_other_guilds(self, persist_path):
        persist_path.write_text(json.dumps({"history": {
            "111": "not per-channel objects",
            "222": {"333": [{"role": "user", "content": "survives"}]},
        }}), encoding="utf-8")
        H.load_persisted()
        assert H.get_history(111, 333) == []
        assert H.get_history(222, 333) == [{"role": "user", "content": "survives"}]

    def test_an_active_character_that_is_not_a_name_is_skipped(self, persist_path, caplog):
        persist_path.write_text(json.dumps({
            "active_characters": {"111:222": 42, "333:444": "Trixy"},
        }), encoding="utf-8")
        with caplog.at_level("WARNING", logger="bot.history"):
            H.load_persisted()
        assert (111, 222) not in H._active_characters
        assert H._active_characters[(333, 444)] == "Trixy"
        assert "value is int" in caplog.text
