"""P11 — the composer's own reporting (bot_core/image_prompt.py).

Nothing here changes a prompt shape, a budget, a clause order or a figure-count
rule. It tests what the composer SAYS about a plan, because a finding the model
is never told about is a defect the pipeline walks straight into again.
"""
from __future__ import annotations

import logging
import typing
from typing import Any

import pytest

import bot_core.image_prompt as ip

_STYLE = "a painted storybook illustration in warm lamplight"

# Two sheets whose names share a first word — the campaign has several of these.
TWO_COLUMS = {
    "Colum Diamond": ip.Anchor(name="Colum Diamond", fields={
        "species": "a crow folk in a long grey coat", "body": "tall, long-beaked",
        "face": "bright eyes under a heavy brow", "outfit": "a long grey travelling coat",
        "signature": "a silver hand-mirror", "quirks": "tilts its head when lying"}),
    "Colum Bubo": ip.Anchor(name="Colum Bubo", fields={
        "species": "an owl folk in a leather apron", "body": "round, feathered",
        "face": "a flat white face", "outfit": "a brown leather apron",
        "signature": "a brass lantern", "quirks": "sleeps standing up"}),
}


@pytest.fixture()
def loglines():
    recs: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            recs.append(record)

    handler = _Capture()
    previous = ip.log.level
    ip.log.addHandler(handler)
    ip.log.setLevel(logging.DEBUG)
    yield recs
    ip.log.removeHandler(handler)
    ip.log.setLevel(previous)


def _compose(plan: ip.ImagePlan, anchors: dict[str, ip.Anchor], **kw: Any) -> ip.Composed:
    return ip.compose_prompt(plan, anchors, _STYLE, max_chars=2400, **kw)


class TestAmbiguousNameIsReported:
    def test_a_name_that_matches_two_sheets_is_said_to_the_model(self):
        plan = ip.ImagePlan(scene="two clerks argue at the counter",
                            figures=[ip.Figure(name="Colum", pose="pointing at the ledger")])
        got = _compose(plan, TWO_COLUMS)
        codes = [(f.code, f.subject) for f in got.findings]
        assert ("name_ambiguous", "Colum") in codes, codes
        finding = next(f for f in got.findings if f.code == "name_ambiguous")
        assert finding.fixable, "the model can fix this with one word — it must be sent back"
        assert "Visual Anchor" in finding.detail and "full" in finding.detail

    def test_the_ambiguity_is_said_once_per_name(self, loglines):
        """match_anchor used to run five times per plan, so one ambiguous name
        filled the log with the same line five times and read as five problems."""
        plan = ip.ImagePlan(scene="two clerks argue at the counter",
                            figures=[ip.Figure(name="Colum", pose="pointing at the ledger"),
                                     ip.Figure(name="Colum", pose="holding the ledger")])
        _compose(plan, TWO_COLUMS)
        lines = [r.getMessage() for r in loglines if "no anchor chosen" in r.getMessage()]
        assert len(lines) == 1, lines
        codes = [f.code for f in _compose(plan, TWO_COLUMS).findings]
        assert codes.count("name_ambiguous") == 1, codes

    def test_a_unique_prefix_still_resolves(self):
        plan = ip.ImagePlan(scene="a clerk counts coins",
                            figures=[ip.Figure(name="Diamond", pose="counting coins")])
        got = _compose(plan, TWO_COLUMS)
        # The composer resolves the anchor for the APPEARANCE (a unique prefix is
        # enough) while the figure line keeps the plan's own spelling (v2 step 8).
        assert [f.name for f in got.cast] == ["Diamond"]
        assert not [f for f in got.findings if f.code == "name_ambiguous"]
        assert "a silver hand-mirror" in got.prompt, got.prompt

    def test_an_unanchored_name_with_no_look_is_still_reported(self):
        plan = ip.ImagePlan(scene="a stranger waits",
                            figures=[ip.Figure(name="Nobody At All", pose="waiting")])
        got = _compose(plan, TWO_COLUMS)
        assert got.ungrounded == ["Nobody At All"]
        assert any(f.code == "figure_ungrounded" for f in got.findings)


FOX = {"Seta Onix": ip.Anchor(name="Seta Onix", fields={
    "species": "a fox folk", "body": "small, red-furred",
    "face": "a black mask of fur", "outfit": "a patched travelling coat",
    "signature": "a bone flute", "quirks": "hums when nervous"})}


class TestEntityAlreadyPainted:
    """`entity_named_not_painted` asks for a figure line. It must not ask when
    the plan already wrote one — the pipeline's own rule is that a cast member
    named twice is a character painted twice."""

    def test_a_figure_written_with_a_short_name_counts_as_painted(self):
        plan = ip.ImagePlan(scene="a market square at dusk",
                            figures=[ip.Figure(name="Seta", pose="leaning on the fountain")],
                            entities=["Seta Onix"])
        got = ip.lint_plan(plan, FOX, request_text="paint Seta Onix at the fountain")
        codes = [(f.code, f.subject) for f in got]
        assert ("entity_named_not_painted", "Seta Onix") not in codes, codes

    def test_a_character_filed_under_objects_with_no_figure_line_is_still_reported(self):
        plan = ip.ImagePlan(scene="a market square at dusk",
                            figures=[ip.Figure(name="Marvin", pose="holding the rope")],
                            entities=["Seta Onix"])
        got = ip.lint_plan(plan, FOX, request_text="paint Seta Onix at the fountain")
        assert any(f.code == "entity_named_not_painted" for f in got), [f.code for f in got]

    def test_a_name_with_no_sheet_is_still_matched_against_itself(self):
        plan = ip.ImagePlan(scene="a road at night",
                            figures=[ip.Figure(name="Nobody At All", pose="walking")],
                            entities=["Nobody At All"])
        got = ip.lint_plan(plan, FOX, request_text="paint Nobody At All on the road")
        assert not [f for f in got if f.code == "entity_named_not_painted"], [f.code for f in got]


class TestTypeSurfaceIsReal:
    """The annotations in this module are documentation a caller can rely on.
    `from __future__ import annotations` only hides that Sequence and Iterable
    were never imported — the first typing.get_type_hints() call on any of these
    signatures raises NameError."""

    @pytest.mark.parametrize("fn", [
        ip.compose_prompt, ip.lint_plan, ip.verify_look, ip.match_anchor,
        ip.prompt_budget,
    ])
    def test_a_public_annotation_resolves(self, fn):
        typing.get_type_hints(fn)


class TestWhoTheRequestNamed:
    """`_rewrite_composed` decides which ungrounded names deserve a lookup pass
    by asking whether the REQUEST named them ("a bystander the model invented is
    worth dropping, not searching"). The test was whether a name's letters appear
    ANYWHERE in the request text — and the party's own spellings are short enough
    to hide inside ordinary words."""

    @pytest.mark.parametrize("name,ask,want", [
        ("Colum Bidae", "paint the old column by the crossroads", False),
        ("Bubo Krallensturm", "a bubonic plague doctor looms in the alley", False),
        ("Boss Frey", "paint the embossed door of the keep", False),
        # A name written in lowercase still counts (the comparison is case-insensitive).
        ("Colum Bidae", "colum und seta am brunnen", True),
        # The genitive a German request writes on a name.
        ("Colum Bidae", "malst du Colums Gesicht am Brunnen", True),
        ("Marvin", "malst du Marvins Hammer", True),
        # Named in full, in short form, by the distinctive word alone.
        ("Seta Onix", "Seta Onix draws her bow", True),
        ("Boss Frey", "die ganze Gruppe stellt sich Boss Frey", True),
        ("Trixy Smoldersome", "Trixy lights the fuse", True),
        # The length floor this used to apply (>=4 characters) dropped short names
        # from the lookup entirely.
        ("Bob", "paint Bob at the forge", True),
        ("Boss Frey", "", False),
    ])
    def test_the_request_names_it_or_it_does_not(self, name, ask, want):
        assert ip.request_names_this_character(name, ask) is want

    @staticmethod
    def _users(client) -> list[str]:
        return [m["content"] if isinstance(m, dict) else m.content
                for call in client.chat.completions.create.call_args_list
                for m in call.kwargs["messages"] if m["role"] == "user"]

    async def test_a_word_that_only_contains_the_name_is_not_a_lookup_request(
            self, monkeypatch):
        """The cost of a false match is not cosmetic: the lookup nudge sends the
        model off to search the vault and runs a whole corrective turn at
        IMAGE_REASONING_EFFORT (~52 s live), and while the card paints that turn
        waits behind the generation window — for a character nobody asked for."""
        from bot_core import images
        from unittest.mock import AsyncMock, MagicMock

        def resp(content: str):
            return MagicMock(choices=[MagicMock(message=MagicMock(content=content))])

        plan = ('<image_plan>\n{"scene": "An embossed door stands in the keep", '
                '"figures": [{"name": "Boss Frey", "pose": "standing in the doorway"}], '
                '"lighting": "cold daylight"}\n</image_plan>')
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=resp(plan))
        monkeypatch.setattr(images, "_chat_client", lambda: client)
        out = (await images.rewrite_prompt("paint the embossed door of the keep"))[0]
        users = self._users(client)
        assert not any("Search the vault for each one NOW" in u for u in users), \
            "the lookup pass was asked for a name hidden inside 'embossed'"
        assert "Boss Frey" in out

    async def test_a_request_that_really_names_him_still_gets_the_lookup_pass(
            self, monkeypatch):
        from bot_core import images
        from unittest.mock import AsyncMock, MagicMock

        def resp(content: str):
            return MagicMock(choices=[MagicMock(message=MagicMock(content=content))])

        plan = ('<image_plan>\n{"scene": "Boss Frey blocks the path", "figures": '
                '[{"name": "Boss Frey", "pose": "brandishing an axe"}], '
                '"lighting": "cold moonlight"}\n</image_plan>')
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=resp(plan))
        monkeypatch.setattr(images, "_chat_client", lambda: client)
        await images.rewrite_prompt("Boss Frey blocks the path")
        users = self._users(client)
        assert any("Search the vault for each one NOW" in u for u in users), \
            "a named NPC with no verified appearance must still be chased"

class TestALegacyAnchorBlobIsSplitAsText:
    """P14 §E: `Anchor.clauses_for()` handed `_split` a LIST for a legacy (untyped)
    Visual Anchor — `[self.blob]` instead of `self.blob`. `_split` walks its argument
    character by character, so a list is iterated by ITEMS: the whole anchor came back
    as ONE clause. With `scrub` on, `has_negation()` then saw the entire description as
    a single clause, and any sheet line containing "no …" or "without …" had its whole
    description reported as a negation and dropped — the shape the 2026-11-24 incident
    recorded as "the WHOLE description cut", reached here by a type error instead of by
    a rule. A legacy anchor still parses as an opaque blob (P12), so this is a live
    shape, not a hypothetical one.
    """

    BLOB = "no cloak, a wide brim hat and a revolver"

    def test_only_the_negated_clause_is_dropped(self):
        a = ip.Anchor(name="Boss Frey", blob=self.BLOB)
        out, dropped = a.clauses_for({}, scrub=True)
        assert dropped == ["no cloak"], dropped
        assert out["outfit"] == ["a wide brim hat and a revolver"], out

    def test_the_painted_line_is_not_the_whole_blob_as_one_clause(self):
        a = ip.Anchor(name="Boss Frey", blob=self.BLOB)
        out, _dropped = a.clauses_for({}, scrub=True)
        # Before the fix: one clause of 36 chars, negation-detected, whole line gone.
        assert all("," not in c for c in out["outfit"]), out["outfit"]

    def test_a_typed_anchor_is_unchanged_by_the_fix(self):
        a = ip.Anchor(name="Colum", fields={"outfit": "no cloak; a waxed coat"})
        out, dropped = a.clauses_for({}, scrub=True)
        assert dropped == ["no cloak"], dropped
        assert out["outfit"] == ["a waxed coat"], out

    def test_split_now_refuses_a_list_instead_of_gluing_it(self):
        # The guard is the point: the mis-split was silent.
        with pytest.raises(TypeError) as caught:
            ip._split(["a cloak", "a hat"])
        msg = str(caught.value)
        assert "expects a string" in msg and "list of 2 item" in msg, msg

    def test_empty_and_none_are_still_empty(self):
        assert ip._split("") == [] and ip._split(None) == []
