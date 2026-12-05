"""What a composed prompt must ALWAYS be — the half of the old assertions worth keeping.

The composer had ~100 assertions of the shape `assert "a line I saw once" in
prompt`. Each pinned a prompt's WORDING, so any legitimate change to the sentence
had to be re-baselined by hand, and a change that only re-ordered clauses could
pass a hundred tests while breaking the one invariant the batch behind it measured
(analysis §18: identity clause first — 4/4 painted against 5/5 lost).

These are the invariants. They hold for every plan, they are cheap to state, and
each one inherits a measurement quoted where it is asserted. The wording itself is
frozen separately and deliberately, in `tests/golden/` (a handful of whole prompts,
compared byte for byte, so a prompt-shape change is an explicit diff and never an
accident).
"""
from __future__ import annotations

import json
import pathlib

import pytest

import bot_core.image_prompt as ip

STYLE = "Semi-realistic fantasy illustration — detailed fur and feather texture"
WORLD_RULE = ("Every figure in this image is an anthropomorphic animal-folk character "
              "of this world")
TAIL = "No text, lettering, logos or watermarks."


def _anchors():
    return {a.name: a for a in ip.parse_party_sheet(_SHEET)}


def _compose(plan, *, budget=100000):
    return ip.compose_prompt(plan, _anchors(), STYLE, foreground=4,
                             budget_kwargs={"base": 1100, "per_figure": 420,
                                            "hard_cap": budget, "min_figure": 0},
                             world_rule=WORLD_RULE)


_SHEET = """# Seta Onix
Quokka-like mammal (Jerbeen), Ranger.

## Visual Anchor

> species: A small quokka-like forest ranger
> body: sandy-tan fur, low to the ground
> face: a short broad muzzle, wide-set dark eyes
> outfit: an olive hooded cloak with a ragged hem
> signature: a long recurve bow with a leaf charm
> quirks: always squinting into the middle distance

# Marvin
A small brass automaton.

## Visual Anchor

> species: A small brass-and-steel steampunk automaton
> body: a teacup-shaped metal body on four small wheels
> face: two large glowing blue eyes
> outfit: a leather apron
> signature: a folding crafting table built into the body
"""


def _typed_plan(figures, beats, **over):
    data = {"setting": {"place": "on a mossy forest path", "time": "at dusk",
                        "props": ["a fallen log"]},
            "beats": beats,
            "figures": figures,
            "lighting": "warm amber dusk", "palette": "moss green",
            "mood": "tense"}
    data.update(over)
    plan = ip.extract_plan("<image_plan>" + json.dumps(data) + "</image_plan>")
    assert plan is not None
    return plan


TWO = _typed_plan(
    [{"name": "Seta Onix", "pose": "drawing her bow"},
     {"name": "Marvin", "pose": "rolling forward"}],
    [{"who": "Seta Onix", "verb": "draws", "object": "her bow"},
     {"who": "Marvin", "verb": "rolls", "object": "forward", "manner": "wheels whirring"}],
)
ALONE = _typed_plan([{"name": "Seta Onix", "pose": "kneeling by the stream"}],
                    [{"who": "Seta Onix", "verb": "kneels", "object": "by the stream"}])
NOBODY = _typed_plan([], [])

@pytest.mark.parametrize("plan", [TWO, ALONE, NOBODY], ids=["two", "alone", "empty"])
def test_the_style_sentence_and_the_world_rule_open_every_prompt(plan):
    c = _compose(plan)
    assert c.prompt.startswith(STYLE.rstrip(". ") + ".")
    assert WORLD_RULE in c.prompt
    # The world line rides in the STYLE sentence, never the scene: a scene-level
    # species sentence reads as something to paint (analysis §20).
    assert c.prompt.index(WORLD_RULE) < c.prompt.index(" Exactly ")


@pytest.mark.parametrize("plan,count", [(TWO, 2), (ALONE, 1), (NOBODY, 0)])
def test_the_count_line_is_written_by_code_and_matches_the_cast(plan, count):
    c = _compose(plan)
    assert f"Exactly {count} named figure" in c.prompt
    assert c.figures == count


def test_every_named_figure_is_described_exactly_once():
    c = _compose(TWO)
    assert c.prompt.count("Seta Onix:") == 1
    assert c.prompt.count("Marvin:") == 1
    # One line per figure: a newline is the only thing that could make two.
    assert chr(10) not in c.prompt


def test_each_figure_block_opens_with_its_identity_not_its_pose():
    """Analysis §18: 4/4 painted with the identity clause first, 5/5 lost with the
    pose first (p = 0.008) — a renderer decides WHAT to draw before what it is busy
    with."""
    c = _compose(TWO)
    line = c.prompt[c.prompt.index("Seta Onix:"):c.prompt.index("Marvin:")]
    assert line.index("quokka-like forest ranger") < line.index("drawing her bow")


def test_a_negation_the_plan_wrote_is_reported_and_never_added_by_the_composer():
    """A renderer paints the thing a negation names (analysis §17), so the model is
    told to say it positively. Since v2 step 8 the composer does not SCRUB it (that
    was one of the switch's correcting paths): it paints what the plan wrote, names
    the finding, and leaves the wording to the one correction turn."""
    clean = _compose(ALONE)
    assert "without" not in clean.prompt.casefold(), "the composer writes no negation"
    plan = _typed_plan(
        [{"name": "Seta Onix", "pose": "drawing her bow"}],
        [{"who": "Seta Onix", "verb": "draws", "object": "her bow"}],
        setting={"place": "on a bridge without railing"})
    c = _compose(plan)
    assert any(f.code == "negation_clause" for f in c.findings),         [f.as_line() for f in c.findings]
    assert ip.FINDING_POLICY["negation_clause"] == "model"


def test_a_typed_scene_never_names_the_cast_collectively():
    """A crowd noun is painted as extra unnamed figures; typed beats make it
    unrepresentable, and a typed FIELD that still says it is reported."""
    assert "party" not in _compose(TWO).prompt.casefold()
    plan = _typed_plan(
        [{"name": "Seta Onix", "pose": "drawing her bow"}],
        [{"who": "the party", "verb": "charges"}])
    c = _compose(plan)
    assert any(f.code == "collective_subject" for f in c.findings),         [f.as_line() for f in c.findings]


def test_the_prompt_ends_with_the_lettering_tail_in_every_case():
    for plan in (TWO, ALONE):
        assert _compose(plan).prompt.rstrip().endswith(TAIL)


def test_the_figure_count_line_precedes_every_figure_line():
    c = _compose(TWO)
    assert c.prompt.index("Exactly 2 named figures") < c.prompt.index("Seta Onix:")

# ── the golden set: the wording, frozen on purpose, in ONE place ──────────
#
# Nine invariants above say what a prompt must always be. These two files say what
# two of them ARE, byte for byte, so a prompt-shape change is an explicit diff in
# review instead of one of a hundred assertions failing in a different test.
#
#   python -m pytest tests/test_image_invariants.py --update-goldens
#
# to accept a new wording — and a diff of `tests/golden/*.txt` in the commit.

_GOLDEN = pathlib.Path(__file__).parent / "golden"


@pytest.mark.parametrize("name,plan", [("two_figures", TWO), ("one_figure", ALONE)])
def test_the_golden_prompt_is_the_prompt_the_composer_writes(name, plan, request):
    want = (_GOLDEN / f"{name}.txt").read_text(encoding="utf-8")
    got = _compose(plan).prompt
    if request.config.getoption("--update-goldens", default=False):
        (_GOLDEN / f"{name}.txt").write_text(got, encoding="utf-8")
        pytest.skip("golden updated")
    assert got == want, (
        "the composed prompt changed shape. Read the diff; if it is intended, accept "
        "it with --update-goldens and commit tests/golden/ with it.")

