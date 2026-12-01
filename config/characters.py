"""Character/persona loading, validation, and display-name mapping."""
from __future__ import annotations
import json
import pathlib
import logging
from typing import Any

log = logging.getLogger("bot.config.characters")


class Character:
    """Immutable character config from characters.json."""
    key: str
    display: str
    model: str
    system_prompt: str | None
    max_tokens: int | None
    temperature: float | None

    def __init__(
        self,
        key:str,
        display:str,
        model:str,
        system_prompt:str | None = None,
        max_tokens:int | None = None,
        temperature:float | None = None,
    ):
        self.key = key
        self.display = display
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    @staticmethod
    def from_dict(key: str, data: dict[str, Any]) -> Character:
        display = data.get("display", data.get("name", key.title()))
        model = data.get("model", "") 
        return Character(
            key=key,
            display=display,
            model=model,
            system_prompt=data.get("system_prompt"),
            max_tokens=data.get("max_tokens"),
            temperature=data.get("temperature"),
        )

    def __repr__(self) -> str:
        return f"Character({self.display!r} → {self.model!r})"


# Global state (populated on import and via load_characters).
# NOTE: callers must read these through the accessor functions below
# (get_character / default_character / get_character_choices) — importing the
# raw lists binds them at import time, before load_characters() has run.
_CHARACTERS: list[Character] = []
_DEFAULT_KEY: str = "default"
_CHAR_DISPLAY_MAP: dict[str, Character] = {}


def _load_char_json(path: pathlib.Path) -> tuple[str, list[Character]]:
    """Return (default_key, list of characters)."""
    try:
        if not path.exists():
            return "default", [Character("default", "Default", "")]
        raw = path.read_text(encoding="utf-8")
        cfg = json.loads(raw)
    except Exception as e:
        log.error("Error loading characters.json: %s", e)
        return "default", [Character("default", "Default", "")]

    # The shape checks are deliberately NOT inside the try/except above: they
    # are not read failures, they are file-content failures, and each one used
    # to raise out of load_characters() — `AttributeError: 'list' object has no
    # attribute 'items'` out of main.py's module-level
    # `load_characters(CHARACTERS_FILE)`, i.e. the bot died at startup on a
    # hand-edit mistake instead of running on the safe fallback this module
    # already promises for a broken file.
    if not isinstance(cfg, dict):
        log.error(
            "characters.json must be a JSON object, got %s — using the built-in "
            "default persona.", type(cfg).__name__)
        return "default", [Character("default", "Default", "")]

    chars_cfg = cfg.get("characters", {})
    if not isinstance(chars_cfg, dict):
        log.error(
            'characters.json "characters" must be an object mapping each key to '
            'its persona, got %s — using the built-in default persona.',
            type(chars_cfg).__name__)
        return "default", [Character("default", "Default", "")]

    default_key = cfg.get("default", "default")

    characters: list[Character] = []
    for key, data in chars_cfg.items():
        if not isinstance(data, dict):
            log.error(
                'characters.json entry %r must be an object, got %s — skipping it.',
                key, type(data).__name__)
            continue
        characters.append(Character.from_dict(str(key), data))

    if not any(c.key == default_key for c in characters):
        if characters:
            default_key = characters[0].key
        else:
            default_key = "default"
            characters.append(Character("default", "Default", ""))

    return default_key, characters


def load_characters(path: pathlib.Path) -> None:
    """Load characters.json and populate globals."""
    global _CHARACTERS, _DEFAULT_KEY, _CHAR_DISPLAY_MAP

    _DEFAULT_KEY, _CHARACTERS = _load_char_json(path)
    _CHAR_DISPLAY_MAP = {}
    for c in _CHARACTERS:
        prev = _CHAR_DISPLAY_MAP.get(c.display)
        if prev is not None:
            # Silent last-wins made /character set <display> pick an arbitrary
            # character when two shared a display name (audit L9) — warn.
            log.warning(
                "Duplicate character display name %r: key %r overrides %r; "
                "`/character set %s` will always select %r. Give each "
                "character a unique display name.",
                c.display, c.key, prev.key, c.display, c.key,
            )
        _CHAR_DISPLAY_MAP[c.display] = c


def all_characters() -> list[Character]:
    """Return the currently loaded characters (read via accessor, not by
    importing ``_CHARACTERS`` directly)."""
    return list(_CHARACTERS)


def get_character_choices() -> list[dict[str, str]]:
    """Return the current ``[{name, value}]`` choices for UI/slash commands.

    Reading through a function avoids the classic import-by-value trap where
    callers bind the initial empty list before ``load_characters`` has run.
    """
    return [
        {"name": c.display, "value": c.key}
        for c in _CHARACTERS
    ]


def get_character(key_or_display: str | None) -> Character | None:
    """Look up by internal key OR display name. Returns None if not found."""
    if key_or_display is None:
        return None

    # Direct key match first
    for c in _CHARACTERS:
        if c.key == key_or_display:
            return c
            
    # Display match (case-insensitive)
    target = key_or_display.lower()
    for name, char in _CHAR_DISPLAY_MAP.items():
        if name.lower() == target:
            return char
            
    return None


def default_character() -> Character:
    """Return the default character, or default to first available."""
    try:
        for c in _CHARACTERS:
            if c.key == _DEFAULT_KEY:
                return c
        return _CHARACTERS[0] if _CHARACTERS else Character("default", "Default", "")
    except (IndexError, AttributeError):
        return Character("default", "Default", "")


