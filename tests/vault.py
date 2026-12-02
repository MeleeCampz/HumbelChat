"""Fixtures for the tests that measure the REAL campaign vault.

`data/` is gitignored. The campaign vault — `Campaign Prompt Profile.md`, the
party sheet with every Visual Anchor, the vault's *Image Generation Policy* note
— exists on the host and in the container, and nowhere in a fresh clone. A
handful of tests assert things about **that** text: that the campaign's own style
sentence passes the narration guard, that the party's real spellings fit the
composer's budget without a single cut, that the roster really arrives inside the
plan contract. They cannot be answered from a made-up fixture — that is the point
of them.

Until now they answered the missing-vault case in three different ways, none of
them honest:

* nine of them raised (`AttributeError: 'NoneType' object has no attribute
  'exists'`, `IndexError: list index out of range`, `DID NOT RAISE ImageGenError`)
  so a fresh clone reported 11 broken tests;
* two of them checked `party_sheet_path().exists()` as a guard, which is the very
  call that raises when the vault is absent — the guard could not run;
* the empty-vault case (a file present with nothing in it) failed differently
  again, and would have passed vacuously anywhere a loop simply did not iterate.

All three now go through one fixture that says which file it wanted, why, and
that the file was not merely present but non-empty. A skipped test with a named
reason is a measurement that did not happen; a red test in a fresh clone is
indistinguishable from a real regression, and a green one that asserted nothing
is worse than both.
"""
from __future__ import annotations

import pathlib
from typing import NamedTuple

import pytest

from bot_core import images as _images
from bot_core import prompt_profile


class Vault(NamedTuple):
    """The vault files a test needs, each one verified present and non-empty."""

    profile: pathlib.Path
    sheet: pathlib.Path
    policy_note: pathlib.Path


def _require(path: pathlib.Path | None, what: str) -> pathlib.Path:
    if path is None:
        pytest.skip(f"vault {what}: no path resolved (profile or sheet missing)")
    if not path.is_file():
        pytest.skip(
            f"vault {what} not present: {path} (data/ is gitignored — "
            "this test measures the real campaign vault, run it on the host)"
        )
    if not path.read_text(encoding="utf-8").strip():
        pytest.skip(
            f"vault {what} is present but EMPTY: {path} — asserting against an "
            "empty sheet proves nothing, so this test is not run"
        )
    return path


# Pre-split shape has no accessor; the fixture is used to audit older code too.
def _policy_note() -> pathlib.Path:
    accessor = getattr(_images, "char_rules_path", None)
    return accessor() if accessor is not None else _images._CHAR_RULES_FILE


def _party_sheet() -> pathlib.Path | None:
    return prompt_profile.party_sheet_path()


@pytest.fixture
def vault_profile() -> pathlib.Path:
    """The campaign profile (`> style:`, `> world_rule:`, the budget numbers)."""
    source = prompt_profile.load().source
    if source == "<defaults>":
        pytest.skip(
            "vault profile not present: no Campaign Prompt Profile.md under "
            f"{prompt_profile.settings.KB_PATH} (data/ is gitignored — run on the host)"
        )
    return _require(pathlib.Path(source), "profile")


@pytest.fixture
def vault_sheet() -> pathlib.Path:
    """`Characters/Player Characters.md` — every Visual Anchor the composer paints."""
    return _require(_party_sheet(), "party sheet")


@pytest.fixture
def vault_policy_note() -> pathlib.Path:
    """The vault's *Image Generation Policy* note (the species rules the model is sent)."""
    return _require(_policy_note(), "Image Generation Policy note")


@pytest.fixture
def vault() -> Vault:
    """All three vault texts at once — for tests that read the campaign end to end."""
    source = prompt_profile.load().source
    if source == "<defaults>":
        pytest.skip(
            "vault profile not present: no Campaign Prompt Profile.md under "
            f"{prompt_profile.settings.KB_PATH} (data/ is gitignored — run on the host)"
        )
    profile = _require(pathlib.Path(source), "profile")
    sheet = _require(_party_sheet(), "party sheet")
    note = _require(_policy_note(), "Image Generation Policy note")
    return Vault(profile=profile, sheet=sheet, policy_note=note)
