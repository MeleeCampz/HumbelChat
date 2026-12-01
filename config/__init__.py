"""Configuration package.

Exposes the character registry (through accessor functions) and the two config
modules.  It no longer re-exports individual setting VALUES: nothing in the repo
imported them — every caller does ``from config import settings`` (or
``from config.settings import NAME``) — while the re-export block made ``import
config`` depend on ~19 names in settings.py, so renaming or removing a knob
broke ``import config`` itself.  (Deleting the two unused output caps
demonstrated exactly that: ``ImportError: cannot import name 'MAX_TOKENS'``.)

Re-exporting values is also the staleness trap the NOTE below is about: an
imported value is a COPY, so code holding ``KB_PATH`` keeps the path the import
saw even after a caller or test calls ``config.settings.relocate_runtime_paths()``.
Tests patch ``config.settings.KB_PATH`` for that reason; a re-export is a second,
older copy of the same name.

For the character registry, import the FUNCTIONS, not the raw lists:

    from config import get_character, default_character, get_character_choices

…which re-read the live module globals on every call.  ``from config.characters
import _CHARACTERS`` binds the initial empty list at import time and stays empty
after ``load_characters()`` has run — a silent "no characters configured" bug.
"""
from __future__ import annotations

from config import characters, settings
from config.characters import (
    Character,
    default_character,
    get_character,
    get_character_choices,
    load_characters,
)

__all__ = [
    "Character",
    "default_character",
    "get_character",
    "get_character_choices",
    "load_characters",
    "characters",
    "settings",
]
