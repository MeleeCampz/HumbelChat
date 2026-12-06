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

# ── the typed-scene cleanups: a prop a figure already wears, a chain of places ──
#
# Both come from the 2026-12-05 A/B (the boss request): the plan listed "a plumed hat,
# a heavy coin purse on a belt and a gnarled cudgel" as SCENERY while Boss Frey's look
# said the same three things — two hats in one frame and ~90 wasted characters — and
# the place read "at the edge of a dense forest, on a narrow dirt road between the tree
# trunks, in the late afternoon, in dappled green shade", four locations in one field.

_TWO_PEOPLE = """# Boss Frey
A bandit chief.

## Visual Anchor

> species: A red-furred fox-folk bandit chief
> outfit: a sleek burgundy coat with gold trim, a plumed hat
> signature: a gnarled cudgel, a heavy coin purse on a belt
"""


def _two_people_anchors():
    return {a.name: a for a in ip.parse_party_sheet(_TWO_PEOPLE)}


def test_a_prop_a_figure_already_wears_is_dropped_and_reported():
    plan = _typed_plan(
        [{"name": "Boss Frey", "pose": "blocking the road"}],
        [{"who": "Boss Frey", "verb": "plants", "object": "his cudgel",
          "manner": "at the barricade"}],
        setting={"place": "on a narrow dirt road",
                 "props": ["a crude rope-and-branch barricade",
                           "a gnarled cudgel", "iron lanterns"]})
    c = ip.compose_prompt(plan, _two_people_anchors(), "Semi-realistic fantasy",
                          budget_kwargs={"base": 1100, "per_figure": 420,
                                         "hard_cap": 100000, "min_figure": 0})
    # The barricade is scenery and stays; the cudgel is worn by Boss Frey and goes
    # from the scene (his own anchor still paints it, once).
    assert "a crude rope-and-branch barricade and iron lanterns" in c.prompt, c.prompt
    assert "with a crude rope-and-branch barricade and iron lanterns, a gnarled"         not in c.prompt
    assert any(cut.startswith("scene: dropped the prop") for cut in c.cuts), c.cuts
    assert any(f.code == "prop_owned_by_figure" for f in c.findings),         [f.as_line() for f in c.findings]


def test_a_scenery_prop_that_no_figure_wears_is_kept():
    plan = _typed_plan(
        [{"name": "Boss Frey", "pose": "blocking the road"}],
        [{"who": "Boss Frey", "verb": "plants", "object": "his cudgel"}],
        setting={"place": "on a narrow dirt road",
                 "props": ["a crude rope-and-branch barricade", "iron lanterns"]})
    c = ip.compose_prompt(plan, _two_people_anchors(), "Semi-realistic fantasy",
                          budget_kwargs={"base": 1100, "per_figure": 420,
                                         "hard_cap": 100000, "min_figure": 0})
    assert "rope-and-branch barricade" in c.prompt and "iron lanterns" in c.prompt
    assert not any(f.code == "prop_owned_by_figure" for f in c.findings)


def test_a_chain_of_places_is_reported_not_edited():
    plan = _typed_plan(
        [{"name": "Boss Frey", "pose": "blocking the road"}],
        [{"who": "Boss Frey", "verb": "plants", "object": "his cudgel"}],
        setting={"place": "at the edge of a dense forest, on a narrow dirt road "
                          "between the tree trunks, in the late afternoon"})
    c = ip.compose_prompt(plan, _two_people_anchors(), "Semi-realistic fantasy",
                          budget_kwargs={"base": 1100, "per_figure": 420,
                                         "hard_cap": 100000, "min_figure": 0})
    f = [x for x in c.findings if x.code == "setting_place_chain"]
    assert f and f[0].owner == "model", [x.as_line() for x in c.findings]
    assert "at the edge of a dense forest" in c.prompt.casefold(),         "reported, never rewritten"


def test_a_single_prepositional_place_is_not_reported():
    c = _compose(ALONE)       # "on a mossy forest path"
    assert not any(f.code == "setting_place_chain" for f in c.findings)


def test_an_over_long_look_is_reported_as_a_cost_not_cut():
    look = " ".join(["a tall", "one" * 0]) + " a lean rat-folk bandit in a patched "         "leather coat with a rusted short sword, a scarf, one torn ear, a chipped "         "tooth, a battered buckler, a crooked silver crown and a lantern"
    plan = _typed_plan([{"name": "Boss Frey", "pose": "blocking the road",
                         "look": look, "source": ""}],
                       [{"who": "Boss Frey", "verb": "blocks", "object": "the road"}])
    c = ip.compose_prompt(plan, {}, "Semi-realistic fantasy",
                          budget_kwargs={"base": 1100, "per_figure": 420,
                                         "hard_cap": 100000, "min_figure": 0},
                          retrieved="", read_paths=[])
    f = [x for x in c.findings if x.code == "look_too_long"]
    assert len(look.split()) > ip._MAX_LOOK_WORDS
    assert f and f[0].owner == "report", [x.as_line() for x in c.findings]
    assert "crooked silver crown" in c.prompt, "painted as written"

# ── E: a prop is dropped before a beat, and the cap fits an eight-figure party ──
#
# Measured on the 2026-12-05 batch: the town-square scene kept four props and dropped
# three of six beats ("Trixy gestures toward the courthouse steps" went, the fourth
# ornament stayed) — a beat is what a character is DOING, a prop is decoration. And at
# eight figures the old 3 600 cap compressed 18 clauses, two of them Marvin's machine
# body, so the repeat painted him as a furry animal.

def test_props_are_capped_by_count_not_by_the_scene_word_budget():
    """Measured twice on 2026-12-05, in both directions.

    First the batch showed the old order was wrong: a six-figure town square kept four
    props and dropped three of six beats, so the action went while the fourth ornament
    stayed. Then the "props before beats" fix over-corrected: the same scene dropped
    ALL FOUR props — statue, walkways, stalls, civic hall — leaving an empty square and
    six beats in it. The rule that survived is a COUNT: at most three props, tail first,
    and the word cap applies to place/time/weather + beats alone.
    """
    names = ["Seta Onix", "Marvin", "Romi Stachelpfote", "Bubo Krallensturm",
             "Colum Bidae", "Trixy Smoldersome"]
    beats = [{"who": n, "verb": "holds", "object": "the line",
              "manner": "watching the far end of the street"} for n in names]
    figures = [{"name": n, "pose": "holding the line"} for n in names]
    props = [f"a long ornament number {i} standing on the steps" for i in range(4)]
    plan = _typed_plan(figures, beats,
                       setting={"place": "on the wide timber steps", "props": props})
    c = _compose(plan)
    prop_cuts = [x for x in c.cuts if "dropped the prop" in x]
    assert prop_cuts, c.cuts
    assert "ornament number 0" in c.prompt, "the FIRST props are kept"
    assert "ornament number 3" not in c.prompt, "only the tail prop goes"
    assert all(f"{n}" in c.prompt for n in names), "every figure is still painted"


def test_every_figure_keeps_its_species_and_body_at_eight_figures():
    """The E measurement: the 4 800 ceiling means no clause compression here."""
    names = ["Seta Onix", "Marvin", "Romi Stachelpfote", "Bubo Krallensturm",
             "Colum Bidae", "Trixy Smoldersome"]
    plan = _typed_plan(
        [{"name": n, "pose": ""} for n in names],
        [{"who": n, "verb": "stands", "object": "by the fire"} for n in names])
    c = ip.compose_prompt(plan, _anchors(), STYLE, foreground=4,
                          budget_kwargs={"base": 1100, "per_figure": 420,
                                         "hard_cap": 4800, "min_figure": 300},
                          world_rule=WORLD_RULE)
    assert not [x for x in c.cuts if "compressed" in x], c.cuts
    for phrase in ("teacup-shaped metal body", "brass-and-steel"):
        assert phrase in c.prompt, (phrase, c.prompt[:200])


# ── F: `role:` is read, never painted; a role word in `species` is reported ──

_ROLE_SHEET = """# Sela Thorne
A red-squirrel scout.

## Visual Anchor

> role: Ranger (Trail Warden) — not a species word
> species: a red-squirrel scout
> body: a wiry frame, russet fur
"""


def test_a_role_line_is_read_by_the_roster_and_never_painted():
    anchor = ip.parse_party_sheet(_ROLE_SHEET)[0]
    assert anchor.role == "Ranger (Trail Warden) — not a species word"
    assert "role" not in anchor.fields, "a role is not a paintable field"
    assert anchor.fields["species"] == "a red-squirrel scout"
    c = _compose(_typed_plan([{"name": "Sela Thorne", "pose": "scouting"}],
                             [{"who": "Sela Thorne", "verb": "scouts",
                               "object": "the ridge"}]))
    # _compose uses the party sheet's anchors; this one is separate, so check the
    # painting rule directly: the role text must not reach a prompt.
    anchor2 = next(iter(ip.parse_party_sheet(_ROLE_SHEET)))
    c2 = ip.compose_prompt(
        _typed_plan([{"name": "Sela Thorne", "pose": "scouting"}],
                    [{"who": "Sela Thorne", "verb": "scouts", "object": "the ridge"}]),
        {anchor2.name: anchor2}, STYLE,
        budget_kwargs={"base": 1100, "per_figure": 420, "hard_cap": 4800,
                       "min_figure": 0}, world_rule=WORLD_RULE)
    assert "Trail Warden" not in c2.prompt, c2.prompt
    assert "red-squirrel scout" in c2.prompt
    assert c.prompt     # the shared fixture still composes


def test_a_species_field_that_is_only_a_job_is_reported():
    plan = _typed_plan(
        [{"name": "The lone merchant", "pose": "arranging pumpkins",
          "look": "the lone merchant", "source": ""}],
        [{"who": "The lone merchant", "verb": "arranges", "object": "pumpkins"}])
    c = _compose(plan)
    f = [x for x in c.findings if x.code == "species_is_role"]
    assert f and f[0].owner == "model", [x.as_line() for x in c.findings]


def test_a_species_field_with_a_being_in_it_is_not_reported():
    plan = _typed_plan(
        [{"name": "Boss Frey", "pose": "blocking", "look": "a red-furred fox-folk bandit",
          "source": ""}],
        [{"who": "Boss Frey", "verb": "blocks", "object": "the road"}])
    c = _compose(plan)
    assert not [x for x in c.findings if x.code == "species_is_role"]

def test_dropping_one_tail_prop_is_enough_when_it_clears_the_cap():
    """The bug the first run shipped: the loop measured the TRIMMED plan, then broke
    without keeping it — so the prop stayed, and a beat paid for it instead."""
    plan = _typed_plan(
        [{"name": "Seta Onix", "pose": "waiting"},
         {"name": "Marvin", "pose": "waiting"}],
        [{"who": "Seta Onix", "verb": "waits", "object": "by the steps",
          "manner": "hood up, watching the market crowd drift past"},
         {"who": "Marvin", "verb": "waits", "object": "by the steps",
          "manner": "quietly humming to himself, pincers folded"}],
        setting={"place": "on the wide timber steps",
                 "props": ["a carved banner above the doors",
                           "hanging lanterns along the eaves",
                           "woven branches sweeping overhead",
                           "a weathered notice board on a post"]})
    c = _compose(plan)
    prop_cuts = [x for x in c.cuts if "dropped the prop" in x]
    assert prop_cuts, c.cuts
    assert not [x for x in c.cuts if "dropped the beat" in x], c.cuts
    # The prop that was dropped is GONE from the scene it renders.
    dropped = prop_cuts[0].split("'")[1]
    assert dropped not in c.prompt, (dropped, c.prompt[:200])

# ── the measurement hooks, which the batch scripts rely on ──────────────
#
# `order` and `scene_words` exist so a seeded A/B can ask two questions without a code
# change; they must stay inert by default (the live path passes neither).


def test_the_default_order_is_style_first_and_the_hook_can_move_it():
    c = _compose(TWO)
    assert c.prompt.startswith(STYLE.rstrip(". ") + ".")
    scene_first = ip.compose_prompt(TWO, _anchors(), STYLE, foreground=4,
                                   budget_kwargs={"base": 1100, "per_figure": 420,
                                                  "hard_cap": 100000, "min_figure": 0},
                                   world_rule=WORLD_RULE, order="scene-first")
    assert "On a mossy forest path" in scene_first.prompt
    assert scene_first.prompt.index("On a mossy forest path") < scene_first.prompt.index(STYLE)


def test_the_spatial_anchor_hook_is_off_by_default_and_says_where_a_figure_stands():
    """`spatial=True` is a measured lever (2/2 pairs painted the whole cast with it,
    1/2 without); the live default is profile data, never this keyword."""
    default = _compose(TWO)
    assert "On the left" not in default.prompt, default.prompt[:200]
    kwargs = {"base": 1100, "per_figure": 420, "hard_cap": 100000, "min_figure": 0}
    anchored = ip.compose_prompt(TWO, _anchors(), STYLE, foreground=4,
                                 budget_kwargs=kwargs, world_rule=WORLD_RULE,
                                 spatial=True)
    assert "On the left, " in anchored.prompt
    assert "On the right, " in anchored.prompt
    assert anchored.figures == default.figures == 2
    # The anchors are words, not a reorder: the figures are still in plan order.
    left = anchored.prompt.index("On the left, ")
    right = anchored.prompt.index("On the right, ")
    assert left < right


def test_the_scene_cap_hook_defaults_to_the_scaled_cap():
    wide = ip.compose_prompt(TWO, _anchors(), STYLE, foreground=4,
                             budget_kwargs={"base": 1100, "per_figure": 420,
                                            "hard_cap": 100000, "min_figure": 0},
                             world_rule=WORLD_RULE, scene_words=10 ** 4)
    default = _compose(TWO)
    assert wide.prompt  # a cap of 10 000 words never drops a beat
    assert "dropped the beat" not in " ".join(wide.cuts)
    assert default.figures == wide.figures == 2

