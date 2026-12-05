"""The full-surface scenario table (`scripts/e2e_scenarios.py`).

These keep "test everything automated" true as the surface grows: **a command
added to the bot without a scenario here fails the suite**, and every scenario's
options are checked against the real command signature so a wrong option name is
caught in the sandbox rather than on the host.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import e2e_scenarios as sc  # noqa: E402


def _registered() -> set[str]:
    import main

    return {c.name for c in main.bot.tree.get_commands()}



#: Commands that write state or own the 4070 — a `safe`/`chat`/`image` scenario must
#: never name one of these (the standing sweep constraint).
_DESTRUCTIVE = ("generate_image", "reindex_kb", "sync_kb", "upload_kb", "end_session",
                "start_session", "clear_history", "reset_rolls", "roll_items", "remind",
                "sync", "item_include", "item_exclude")


def test_every_registered_command_has_a_scenario():
    missing = sorted(_registered() - sc.covered_commands())
    assert missing == [], f"commands with no e2e scenario: {missing}"


def test_no_scenario_names_a_command_that_is_not_registered():
    ghost = sorted(sc.covered_commands() - _registered())
    assert ghost == [], f"scenarios for commands that do not exist: {ghost}"


def test_tiers_are_known_and_in_run_order():
    assert sc.scenarios_for(sc.TIERS) == sc.SCENARIOS
    assert all(s.tier in sc.TIERS for s in sc.SCENARIOS)


def _destructive(s: sc.Scenario) -> bool:
    # A DRY /generate_image runs the rewrite and paints nothing, so it is not
    # destructive even though the command is.
    if s.command == "/generate_image" and s.options.get("dry", "").lower() in ("true", "1", "yes"):
        return False
    return any(b in s.command for b in _DESTRUCTIVE)


def test_the_default_tiers_never_write_or_paint():
    default = sc.scenarios_for(sc.DEFAULT_TIERS)
    assert default, "the default tier set is empty"
    offenders = [s.command for s in default if _destructive(s)]
    assert offenders == [], f"a default scenario is destructive: {offenders}"
    assert "paint" not in sc.DEFAULT_TIERS
    assert any(s.tier == "paint" for s in sc.SCENARIOS), "the gated paint tier is missing"


def test_every_scenario_builds_options_the_real_command_accepts():
    """Call `_build_kwargs` against the registered callback: a missing required
    option or a renamed one fails HERE, not on the host."""
    from e2e_emulate import MockInteraction, _build_kwargs, attachment_for
    import main

    for s in sc.SCENARIOS:
        cmd = main.bot.tree.get_command(s.command.lstrip("/"))
        assert cmd is not None, s.command
        ix = MockInteraction(main.bot, 1, 1)
        attachments = {s.attachment: attachment_for(s.attachment_kind)} if s.attachment else {}
        try:
            kwargs = _build_kwargs(cmd.callback, s.options, ix, attachments)
        except SystemExit as exc:  # _build_kwargs exits 2 on a missing required option
            pytest.fail(f"{s.command}: options do not satisfy the signature ({exc})")
        assert kwargs["interaction"] is ix


def test_the_chat_and_image_tiers_spend_a_model_but_write_nothing():
    for s in sc.scenarios_for(("chat", "image")):
        assert not _destructive(s), s.command
    # the image tier's only command is the DRY generate_image
    image = [s for s in sc.scenarios_for(("image",))]
    assert image and all(s.options.get("dry", "").lower() == "true" for s in image), \
        "the image tier must be dry runs only"

async def test_the_mocks_send_something_you_can_edit():
    """A command that says "post a progress message, then edit it" has TWO delivery paths,
    and returning None from the mock silently measured the fallback one: on the host
    2026-12-05 `/generate_image` logged `final in-place edit failed ('NoneType' object has
    no attribute 'edit')` after a real 125 s generation. The mock returns a message now."""
    from e2e_emulate import MockInteraction

    ix = MockInteraction(object(), 1, 1)
    msg = await ix.followup.send("🎨 Preparing prompt…")
    assert msg is not None and hasattr(msg, "edit")
    await msg.edit(content="🖌️ Painting… (1024 px)")
    await msg.edit(content="🎨 done", attachments=[object()])
    await msg.delete()
    kinds = [e["kind"] for e in ix.sent]
    assert kinds == ["followup", "followup-edit", "followup-edit", "followup-deleted"], kinds
    assert ix.sent[1]["content"].startswith("🖌️")
    assert ix.sent[2]["attachments"] == 1, "the in-place final edit carries the PNG"
