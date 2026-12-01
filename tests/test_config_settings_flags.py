"""Tests for ``config/settings.py`` — the boolean flag, the output caps and the
package surface (QA sweep P2; the numeric contracts are in test_config_settings.py).
"""
from __future__ import annotations

import contextlib
import importlib
import os
import pathlib

import pytest

import config
import config.settings as settings


@contextlib.contextmanager
def _settings_with(**overrides: str | None):
    """Set env vars, re-import settings, then put the environment back."""
    saved = {k: os.environ.get(k) for k in overrides}
    for key, value in overrides.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    importlib.reload(settings)
    try:
        yield settings
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        importlib.reload(settings)


class TestOneBooleanParser:

    """CHAT_HISTORY_RESET used to be read by a SECOND parser with a smaller
    truthy token set than _safe_bool — 'on' left the history in place while
    every other flag in the file switched on."""

    @pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", "On", "y", "t", "clear", "CLEAR"])
    def test_truthy_tokens_mean_clear(self, raw):
        with _settings_with(CHAT_HISTORY_RESET=raw):
            assert settings.CHAT_HISTORY_RESET is True

    @pytest.mark.parametrize("raw", ["0", "false", "no", "off", "n", "", "maybe", None])
    def test_everything_else_keeps_the_history(self, raw):
        with _settings_with(CHAT_HISTORY_RESET=raw):
            assert settings.CHAT_HISTORY_RESET is False

    @pytest.mark.parametrize("raw", ["1", "true", "yes", "on", "y", "t"])
    def test_agrees_with_the_file_s_one_bool_parser(self, raw):
        """_safe_bool's docstring: 'this single helper is the one place that
        decides how bool-ish strings are read'."""
        with _settings_with(CHAT_HISTORY_RESET=raw):
            flag = settings.CHAT_HISTORY_RESET
        assert flag == settings._safe_bool(raw, False)


class TestOutputCaps:
    def test_a_negative_rewrite_cap_cannot_reach_the_api(self):
        """IMAGE_REWRITE_MAX_TOKENS=-1 used to be sent to the backend as -1."""
        with _settings_with(IMAGE_REWRITE_MAX_TOKENS="-1", IMAGE_REASONING_EFFORT="medium"):
            assert settings.IMAGE_REWRITE_MAX_TOKENS == 6144, "0 means 'derive from the effort'"

    def test_zero_still_derives_from_the_reasoning_effort(self):
        with _settings_with(IMAGE_REWRITE_MAX_TOKENS="0", IMAGE_REASONING_EFFORT="low"):
            assert settings.IMAGE_REWRITE_MAX_TOKENS == 4096

    def test_an_explicit_cap_is_respected(self):
        with _settings_with(IMAGE_REWRITE_MAX_TOKENS="2048", IMAGE_REASONING_EFFORT="high"):
            assert settings.IMAGE_REWRITE_MAX_TOKENS == 2048


class TestPackageSurface:
    """config/__init__.py re-exported ~19 setting VALUES nothing imported.

    It made ``import config` depend on names in settings.py (deleting the two
    unused output caps produced ImportError: cannot import name 'MAX_TOKENS'),
    and a re-exported value is a stale copy of a knob tests patch on
    config.settings.
    """

    def test_importing_the_package_still_works(self):
        assert config.settings is settings
        assert callable(config.get_character)
        assert callable(config.get_character_choices)
        assert callable(config.default_character)
        assert callable(config.load_characters)

    def test_the_package_no_longer_copies_setting_values(self):
        copied = [n for n in ("KB_PATH", "MAX_TOKENS", "MAX_TOKENS_HARD_CAP",
                              "DISCORD_TOKEN", "RAG_MAX_DOCS", "AI_TIMEOUT_S")
                  if hasattr(config, n)]
        assert copied == [], f"stale value re-exports: {copied}"

    def test_the_two_inert_output_caps_are_gone(self):
        assert not hasattr(settings, "MAX_TOKENS")
        assert not hasattr(settings, "MAX_TOKENS_HARD_CAP")


# ──────────────────────────────────────────────────────────────────────
# .env.example IS the operator-facing contract of config/settings.py.
# Until this sweep 16 knobs the code reads had no line in it (EMBED_URL,
# EMBED_API_KEY, EMBED_QUERY_INSTRUCT, INDEX_EMBED_FALLBACK_LOCAL,
# IMAGE_GEN_TIMEOUT_S, IMAGE_LOAD_TIMEOUT_S, RAG_REWRITE_LOAD_BUDGET_SECONDS,
# CONTEXTUAL_REEMBED_WINDOW, ITEMS_DIR, DEFAULT_ITEM_TABLE, SESSION_IMAGES_DIR,
# SESSION_MERGE_PROMPT, STAT_BLOCK_FORMAT_RULES, SESSION_LOG_CHRONOLOGY_RULES,
# AI_REQUEST_TIMEOUT, IMAGE_ANIMAL_FLOOR) — a knob nobody can see is a knob
# nobody tunes.  These tests keep the two files from drifting apart again.
# ──────────────────────────────────────────────────────────────────────
SETTINGS_FILE = "config/settings.py"
ENV_EXAMPLE_FILE = ".env.example"

# Names settings.py reads as a FALLBACK for another name (documented in
# .env.example as prose, not as their own line, on purpose — setting both at
# once would be a mistake).
DOCUMENTED_ALIASES = {
    "AI_REQUEST_TIMEOUT": "AI_TIMEOUT_S",
    "IMAGE_ANIMAL_FLOOR": "IMAGE_WORLD_RULE",
}


def _env_names_read_by_settings() -> set[str]:
    import pathlib
    import re
    src = pathlib.Path(SETTINGS_FILE).read_text(encoding="utf-8")
    return set(re.findall(r'os\.getenv\(\s*"([A-Z0-9_]+)"', src))


def _names_documented() -> set[str]:
    import pathlib
    import re
    text = pathlib.Path(ENV_EXAMPLE_FILE).read_text(encoding="utf-8")
    return set(re.findall(r"^\s*#?\s*([A-Z][A-Z0-9_]+)=", text, re.M))


class TestEnvExampleMatchesWhatSettingsReads:
    def test_every_knob_settings_reads_appears_in_env_example(self):
        missing = _env_names_read_by_settings() - _names_documented() - set(DOCUMENTED_ALIASES)
        assert not missing, f"{sorted(missing)} are read by config/settings.py but have no line in .env.example"

    def test_the_alias_allowlist_names_only_real_aliases(self):
        """An alias kept off the docs must stay a fallback of a documented knob."""
        for alias, primary in DOCUMENTED_ALIASES.items():
            assert alias in _env_names_read_by_settings()
            assert primary in _env_names_read_by_settings()
            assert primary in _names_documented()

    def test_the_alias_fallbacks_are_still_wired_in_code(self):
        """AI_REQUEST_TIMEOUT / IMAGE_ANIMAL_FLOOR must keep working: existing
        .env files use them."""
        with _settings_with(AI_REQUEST_TIMEOUT="41", AI_TIMEOUT_S=None):
            assert settings.AI_TIMEOUT_S == 41
        with _settings_with(IMAGE_ANIMAL_FLOOR="every figure is animal-folk",
                            IMAGE_WORLD_RULE=None):
            assert settings.IMAGE_WORLD_RULE == "every figure is animal-folk"

    def test_env_example_does_not_advertise_a_knob_settings_no_longer_reads(self):
        """MAX_TOKENS/MAX_TOKENS_HARD_CAP are the example of this failure: the
        file said they were no longer applied and settings.py still read them."""
        gone = {"MAX_TOKENS", "MAX_TOKENS_HARD_CAP"}
        assert not (gone & _env_names_read_by_settings())
        for name in gone:
            assert not any(line.strip().startswith(f"{name}=")
                           for line in pathlib.Path(ENV_EXAMPLE_FILE).read_text(encoding="utf-8").splitlines())
