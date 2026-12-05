"""The Discord driver's READING of a reply (`scripts/e2e_discord_turn.py`).

The driver's job is a verdict: did the live bot answer, and did the answer contain what was
asked for? Its first host run returned a green verdict off a 61-character intro line for a
5 000-character rules answer — the body was in embed FIELDS, and the reader only looked at
title+description. That is a measurement bug in the measuring tool, so it is tested here.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import e2e_discord_turn as dt  # noqa: E402


def test_the_progress_post_is_not_an_answer():
    assert dt._PLACEHOLDER.match("🧠 Thinking… (45s)")
    assert dt._PLACEHOLDER.match("✍️ Writing… (1m 02s)")
    assert not dt._PLACEHOLDER.match("**Marvin #14**: Online. Systems nominal.")


def test_a_long_answer_in_embed_fields_is_read_whole():
    """The shape the live bot actually sent for a rules answer (message 1578604406738264078)."""
    embed = {"title": "Marvin #14",
             "description": "**Marvin #14**: Processing query...",
             "fields": [{"name": "", "value": "Sneak Attack is a core feature..."},
                        {"name": "Basic Mechanics (Level 1)",
                         "value": "*   **Damage:** starts at **1d6**"}]}
    text = dt._embed_text(embed)
    assert "Marvin #14" in text
    assert "Sneak Attack is a core feature" in text, "an unnamed field carries a paragraph"
    assert "starts at **1d6**" in text
    assert "Basic Mechanics (Level 1)" in text, "a named field keeps its heading"


def test_describe_counts_content_and_every_embed():
    messages = [
        {"content": "", "embeds": [{"description": "first part"}]},
        {"content": "", "embeds": [{"description": "second part"},
                                   {"fields": [{"name": "", "value": "third part"}]}]},
    ]
    body, embeds, had_parts = dt._describe(messages)
    joined = body + "\n" + "\n".join(embeds)
    assert all(part in joined for part in ("first part", "second part", "third part"))
    assert len(embeds) == 3
    assert had_parts is False


def test_part_markers_are_detected_in_content_and_embeds():
    body, embeds, had_parts = dt._describe([{"content": "[2/3] continued…", "embeds": []}])
    assert had_parts is True
    _, embeds2, had_parts2 = dt._describe([{"content": "", "embeds": [{"description": "[1/2] long answer"}]}])
    assert had_parts2 is True


def test_the_driver_only_accepts_the_private_channel_by_default():
    """The owner's rule is a code path, not a habit: a driver turn must not post elsewhere."""
    assert dt.DEFAULT_CHANNEL == "private-bot"
