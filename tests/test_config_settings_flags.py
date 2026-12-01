"""Tests for ``config/settings.py`` — the boolean flag, the output caps and the
package surface (QA sweep P2; the numeric contracts are in test_config_settings.py).
"""
from __future__ import annotations

import contextlib
import importlib
import os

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
