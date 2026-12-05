# Image pipeline — architecture review (2026-12-05)

**Status:** the pipeline is **unfrozen** by the table owner (2026-12-05). This is the review
requested with that decision: the whole path front to back, the measured shape, what is sound,
what is not, and what a rewrite should be. Nothing here is implemented yet.

Evidence base: the code (`bot_core/images.py`, `image_prompt.py`, `image_backend.py`,
`commands/generate_image_command.py`, `bot_core/session_images.py`, `prompts/*`,
`bot_core/prompt_profile.py`, `config/settings.py`), the analysis doc
`docs/internal/IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md` (§1–§25), and two measurement passes run
for this review: a static measurement of the prompt layers (below) and a 7-frame paint batch
(`data/image_probes/2026-12-05_audit/`, `…_final/`).

---

## 1. The pipeline as it runs today

```
Discord /image  ──►  generate_image_command.handle_generate_image_command
                        │  defer, progress message (edited in place)
                        ▼
                    images.prepare_prompt(text, raw=False)
                        │
                        ▼
                 images.rewrite_prompt(text, memory_key=(guild, channel))
                        │
        ┌───────────────┴─────────────────────────────────────────────┐
        │ PRIMARY: plan path                                          │
        │  system = image_plan_system.md + vault policy + roster preview
        │  run_agent_loop (KB tools; ≤2 decision turns, ≤6 calls, 120 s)
        │      model answers <image_plan> {scene, figures[], entities[],
        │                                   lighting, palette, mood}
        │  image_prompt.compose_prompt(plan, anchors, style, …)
        │      ↳ lint_plan → Findings (16 codes, text NOT changed)
        │      ↳ figure lines rendered from typed vault ANCHOR FIELDS
        │      ↳ optional correction turn (enforce=IMAGE_CODE_CORRECTIONS)
        │  returns ONE prompt string                                  │
        └───────────────┬─────────────────────────────────────────────┘
                        │ no plan / exception
                        ▼
                 FALLBACK: prose path
                   image_rewrite_system.md (its own contract, own roster)
                   model writes the whole prompt text
                        │
                        ▼
                 image_backend.generate_image(s)
                   _gen_lock → helper POST /mode image (sidecars stop)
                   Studio load → images.generate → /mode rag (hold logic)
                        │
                        ▼
                 command: edit progress message with PNG (fallbacks)
```

Auto path: `/end_session` → `session_images`: one selection call (chat model) → `prepare_prompt`
per moment → `generate_images` in ONE image-mode window → captions + archive + notes embed.

Two clocks run the whole thing: **rewrite** on the chat card (Strata, GPU 1) while RAG is live;
**paint** on the 4070 (GPU 0) after a swap that stops the reranker+embedder. The rewrite's vault
lookups need the reranker, which is why a lookup that arrives mid-paint queues on the generation
lock (`_LookupWindow`, 180 s), and why the rewrite's agent budget is its own 120 s.

## 2. Measured shape (2026-12-05)

| quantity | value |
|---|---|
| `bot_core/image_prompt.py` | 2 309 lines, 55 functions, **274 `if`/`elif`**, 16 finding codes |
| `compose_prompt` parameters | 13 (4 of them different evidence channels, 1 global `enforce`) |
| `enforce` branch sites | **18** (a global switch that changes the meaning of a third of the composer) |
| `bot_core/images.py` | 1 216 lines, 31 functions, two prompt paths, one 12-entry plan memory |
| `bot_core/image_backend.py` | 660 lines, module-level card state (`_bot_switched`, `_hold_started_at`, …) |
| plan system prompt | **12 895 chars** = contract 5 548 + vault rules 2 347 + roster preview **5 035** |
| roster preview | 5 035 chars ≈ **39 %** of the system prompt, describing data the model must NOT copy |
| vault anchors | 6 characters, 2 328 typed chars (species 244 · body 583 · face 416 · outfit 707 · signature 378) |
| budget | 1 100 + 420/figure, hard cap 3 600 → **at the cap from 6 figures on** |
| synthetic 7-figure prompt | 3 382 chars; per-figure blocks **498, 467, 465, 414, 456, 327, 64** → thin NPC |
| 21 bot-side compositions (today's log) | median **1 416** chars, p90 **3 591**, max 3 599 |
| tool calls in those 21 rewrites | **15 had zero**, 3 had 3, 2 had 1, 1 had 5 |
| findings per rewrite | 1–3; 4 × `figure_thin_line`, 3 × `look_invented` (this window) |
| budget cuts | mood/palette/quirks/entity cuts fired **9× each** in 21 rewrites; clause compression 7× |
| rewrite latency (measured) | 11.5 s solo · 17–19 s NPC/monster/party · **94.5–101.8 s** party + unanchored NPC (one refinement) |
| paint latency | 11.7–41.4 s/frame; switch 32.7–54.3 s; restore 50.3–105.3 s |
| image tests | **283** (composer 97, images 124, p11 prompt 16, backend 46) of 2 640 in the suite |
| prompt data sources | repo contract file · vault policy note · campaign profile file · party sheet · **23** `IMAGE_*` env knobs · 11 profile keys with env twins |

## 3. What is genuinely right (keep it)

1. **Plan + deterministic composer is the right shape.** The model chooses *what* is in the
   frame; code writes the prompt. Measured consequence: identity-first blocks (§18, 4/4 vs 5/5
   lost figures), one line per character, a figure-count line, no collective subject, no
   negations. These are guarantees rather than requests to a small model — rare and valuable.
2. **Typed anchors with field overrides.** `> outfit:` replaced wholesale is the only way to
   express "metal armour instead of her cloak" without a negation (§9.2). The field model is
   sound; the pipeline should lean on it more, not less.
3. **The vault is the source of truth and is re-read per request.** No restart to change a look;
   campaign prose lives in files, not in Python (§20). The composer holds no campaign words.
4. **The card window is serialized and measured** (`_gen_lock`, hold, deferred restore, helper
   refusal as the single switch authority). Two high-risk bugs in it were fixed; the design is
   sound, the *implementation* is module globals.
5. **Failure degradation is honest**: no plan → prose path → raw request; a refused switch → a
   user-safe sentence; a failed image in a batch → one entry, rest still delivered.
6. **The measurement culture.** §1–§25 plus the paint albums mean almost every structural rule
   here has a batch behind it. A rewrite must inherit that, not replace it with taste.

## 4. Structural problems (with the evidence)

### 4.1 There are two prompt generators, and only one is real

The prose fallback (`prompts/image_rewrite_system.md`, 63 lines) is a *second* contract with its
own rules, its own roster renderer (`_load_party_dossier`: full anchors) and its own style
assembly (`_opening_style`). It cannot satisfy the composer's guarantees (count line, per-figure
ordering, budget ladder) and its output is unverified. Measured: **0 of 21** compositions in
today's log came from it, and the rehearsal can only stub it.

Worse, the two paths disagree about the *same data*: `images._parse_party_sheet` (prose dossier)
and `image_prompt.parse_party_sheet` (anchors) are two parsers of one vault sheet, agreeing by
convention; the roster text exists in two shapes (full anchors vs 5 035-char previews). A single
sheet edit has to work in both.

**Rewrite:** delete the prose path. Keep `raw=True` (verbatim passthrough) and, if a plan is
missing, *retry the plan once* (already done) and then paint the raw request. A second prose
contract buys nothing measurable and costs a second implementation plus its share of the 283
tests.

### 4.2 The model still writes the parts that the code then has to police

The split is *figure lines are code, everything else is model prose*. That leaves the model
writing: the scene sentence, `look` prose, `pose`, entity lines, lighting/palette/mood — and the
composer then needs:

* `_trim_scene` (word cap, apposition protection, dangling-name preservation) — because the model
  writes free prose with crowd nouns, negations, duplicates and appositions;
* six findings about the scene alone (`collective_subject`, `duplicate_mention`,
  `scene_dangling_name`, `negation_clause`, `meta_comment`, `name_spelling`);
* `verify_look` + `backed_clauses` + `look_contradiction` for `look` prose;
* `_MAX_LOOK_WORDS`/`_MAX_POSE_WORDS` warnings that nothing consumes.

The composer is therefore a **prose linter for text it then throws away or re-reads** — 16
finding codes, and, in `IMAGE_CODE_CORRECTIONS=0`, no corrector except a second model turn.

**The scene is the clearest example.** One measured request wrote *"Boss Frey bars the crossing"*;
the renderer painted a red-and-white **road barrier** (`2026-12-05_audit/01_party_npc.png`). No
finding can catch that: "bars" is the model's word, and the composer has no scene grammar to
notice a verb read as an object. If the plan said `{"setting": "wooden footbridge", "beats":
[{"who": "Boss Frey", "what": "block the crossing"}]}`, the sentence would be written by code and
the ambiguity would not exist.

**Rewrite:** type the scene (`setting/place/time/weather/props`, `beats[]`), type the pose
(`verb + object + manner`, already capped at 12 words), and keep free prose only where a human
wrote it — the vault anchors.

### 4.3 Verification reads prose, which §19–§20 retired once and looks re-introduced

`_vault_evidence`/`_snippet_paths_from` parse the agent loop's **transcript string**:
`[search_kb {"query": …}]` lines and `hit(s):[{…}]` JSON, then `_name_evidence` splits on
`,;.:!?` and heading blocks, and `_animal_claims` matches a 60-word animal vocabulary. That is
language interpretation by regex — exactly the shape that produced §19's "Boss Frey is owl, reh and
tit" and the reason §20 deleted the species layer. It came back for `look`, narrower, but the
mechanism is the same: *the code reads retrieved prose to decide what it means*.

Evidence should be **data**: the tool layer knows which file a hit came from, whether it was
opened or only matched, and what the retrieved text is. The composer should receive a list of
`Evidence(file, section, text, kind)` — not re-derive it from a formatted transcript.

**Rewrite:** `Evidence` objects from `kb/tools.py`; keep the Tier A checks (path provenance,
sheet spelling, bare-name), and make any semantic check explicit, opt-in and *typed* (a claim
about `species`, not an animal word found anywhere).

### 4.4 The system prompt spends 39 % on data the model is forbidden to use

5 035 of the 12 895 characters are a *preview of every field of every character* — with the
instruction "the composer paints them, do not copy". The model needs: names, a one-line identity
(species + role), and the field names it may override. It does not need 110 chars of every
`outfit`.

**Rewrite:** roster block = name + species + role + which fields exist (a table of ~6×90 chars),
and the override contract. Expected: plan system ~6 k chars → cheaper, fewer tokens to drift.

### 4.5 The budget ladder is a hill-climber that fights the finding it generates

`score = 3·words + 8·(unique palette) − 2·(shared palette) + field_weight − 6·background`, then
cuts mood → palette → quirks → entities → clauses → lighting → hard truncate. It optimises *prose
length*, and the measured variable for a missing figure is **the thinness of its block relative to
the others** (§22.1: 43 vs 99 token median), which the ladder itself creates: our synthetic
7-figure plan produced blocks 498, 467, 465, 414, 456, 327, **64** — a 64-char NPC block flagged by
`figure_thin_line`, which then spends a whole refinement turn (~50 s + a possible lookup wait)
whose measured effect on presence is *zero* (§22.1's four arms).

So the system: cuts a figure thin → reports the thinness → asks the model to un-thin it → the
answer is painted without arbitration (`enforce=0`) → sometimes it thins another. That loop is
the single clearest piece of bad design in the pipeline.

**Rewrite:** replace the global ladder with a *per-figure floor + count target*:
`per_figure ≈ 90–120 tokens` (measured clean: 50–70 tokens/figure painted 8/8 and 12/12; 93–124
lost figures), a lead allowance, and — when the cast does not fit — **split the frame** (two
images or hero + silhouettes) instead of thinning anyone. The analysis already proposed this as
"item E" and never landed it because a frame split changes what `/image` means for group
requests. That is a product decision to make now, while the code is being rewritten.

### 4.6 A global switch (`IMAGE_CODE_CORRECTIONS`) instead of ownership per finding

18 `enforce` branch sites make the composer mean two different functions. Most of what the switch
turned off (reorder, spelling substitution, label strip, negation scrub) has *no measured effect on
figures* (§24–§25), and one part (the contradiction cut) must not be switchable because it is the
appearance ruling. A global switch is the wrong granularity: each finding code should have one
owner — *composer*, *model*, or *report only* — in one table.

**Rewrite:** a `FINDING_POLICY: code → owner` table; delete the switch and its branches.

### 4.7 State and concurrency live in module globals

`_PLAN_MEMORY` (12 entries, keyed by channel, injected into every request of that channel),
`_bot_switched`, `_hold_started_at`, `_mode_switched_at`, `_background_tasks`. The plan memory
was measured harmless on an unrelated scene and correct on an edit, but the rule it encodes — "the
last frame in this channel is the edit target" — is a *guess about intent*, applied unconditionally.

**Rewrite:** an `ImageSession` object per channel (LRU + TTL) with an explicit `is_edit(request)`
gate; a `CardWindow` object owning mode/hold state instead of five module floats.

### 4.8 One function carries 13 parameters from 5 different concerns

`compose_prompt(plan, anchors, base_style, max_chars, foreground, budget_kwargs, read_paths,
snippet_paths, retrieved, request_text, world_rule, max_clauses_per_figure, enforce)` — plan,
profile, evidence, request text, knobs. Any caller must know all five. The 97 composer tests are
the shadow of this surface.

**Rewrite:** `render(plan: Plan, ctx: RenderContext) -> Rendered`, where `RenderContext` is the
profile + anchors + evidence + request; knobs live in the profile.

### 4.9 Delivery has two progress implementations (and they already diverged)

`generate_image_command` builds its own progress/`_fail` ladder; `session_images._paint_batch` has
another (a `_on_phase` that formats `painting i/n`); `ai_command` has `_TurnProgress`. The
`/generate_image` measurement just found the emulator mocking them incompletely, which hid the
in-place-edit branch of the *production* path. One `ProgressReporter` (send/edit/delete/`fail`)
would remove a class of "the mock measured the fallback" bugs — and let the harness exercise the
real branch for every command.

### 4.10 Dead and near-dead code

`IMAGE_PROMPT_MAX_CLAUSES_PER_FIGURE` code path (default 0; measured as harmful: the capped arm
lost a party member), `refinement_request` vs `finding_feedback` (two correction dialects for one
switch), `look_supported_by`/`backed_clauses` feeding mostly reports now, `_MAX_LOOK_WORDS`
warning nobody consumes, `_named_in_request`'s stem heuristic (only for entity pruning),
`char_rules_path()` (the one campaign path still in code), `IMAGE_PROMPT_STYLE`/env vs profile vs
party-sheet, `_wrap_request`, `_opening_style` vs the composer's own style join.

### 4.11 Tests are golden strings, which is the hidden cost of a rewrite

Composer tests assert exact prompt text (`"Exactly 2 named figures in this image"`,
`"…the figure is still counted"`, per-field joins). ~100 of the 283 image tests will need
rewriting alongside any prompt-shape change, and they will fight the change until updated. That
is not an argument against the rewrite; it is a cost to budget and a reason to move to
**invariant tests** (style first, N figure lines, one per name, no negation, budget satisfied,
each name present) plus a small set of *golden prompts* for regression.

### 4.12 No per-request artifact

Findings, evidence, plan, composed prompt and timings go to log lines only. Every architecture
decision in the analysis doc cost manual batches to reconstruct what happened. One
`ImageRecord` JSONL per request (`request`, `plan`, `evidence`, `findings`, `cuts`, `prompt`,
`timings`, `model turns`) makes the *next* decision an analysis instead of an experiment — and it
is the harness a rewrite needs.

## 5. What I would build instead (v2)

One path, one data model, one renderer, one repair turn.

```python
# 1) What the model decides
@dataclass
class Plan:                      # response to one contract
    intent: str                  # "scene" | "edit"
    setting: Setting             # place, time, weather, props[] (typed)
    beats: list[Beat]            # who + verb + object + manner (typed, ≤12 words)
    figures: list[FigureSpec]    # name, pose (from beats), modify{}, species claim?, look?, source?
    entities: list[Entity]       # not-a-character objects/monsters (+ species claim)
    lighting: Phrase; palette: Phrase; mood: Phrase

# 2) What the code knows
Evidence = list[Evidence(file, section, text, kind: read|hit)]     # from kb/tools, not a transcript
RenderContext = profile + anchors(typed) + evidence + request + session(prev frame?)

# 3) What the renderer writes (pure, deterministic)
Rendered = render(plan, ctx)     # prompt + prompt_tokens + per_figure_tokens + findings + cuts
```

Rules, stated as guarantees (each with the measurement it inherits):

* **style + world rule first** (verbatim, never cut);
* **one line per figure, identity-first** (§18);
* **typed scene sentence written by code** — no crowd nouns, no negations, no dangling names *by
  construction*, no "bars"-style verb ambiguity surfaced in prose the code cannot see;
* **per-figure token floor** (~90–120) and a lead allowance; if the cast cannot fit, **split the
  frame** (product decision) — never thin a figure;
* **evidence is data**; provenance is Tier A (path/segment), and the only semantic cut stays the
  ruling's contradiction check, typed on a `species` claim and a *single* evidence unit;
* **findings have owners** (renderer / model / report-only), one table, no global switch;
* **one repair turn**, only for findings the model can fix mechanically; never a plan-vs-plan
  arbitration;
* **`ImageRecord` per request** (JSONL) + `scripts/image_replay.py <record.jsonl>` to re-render
  and re-paint N recorded requests for A/B; that is the measurement harness the rewrite lives on;
* **`ImageSession`** per channel (LRU+TTL) with an explicit edit gate; `CardWindow` object for
  the 4070;
* **`ProgressReporter`** shared by `/image` and session batches.

What this deletes: the prose fallback, `IMAGE_CODE_CORRECTIONS` and 18 branches, the clause-cap
path, `refinement_request`, transcript scraping (`_vault_evidence`, `_snippet_paths_from`), the
second party-sheet parser, `_opening_style`, the two roster renderers, the `look`-length warning,
`char_rules_path`, and ~8 of the 16 finding codes (their causes become structural).

Estimated shape: composer 2 309 → **~700–900 lines**, `images.py` 1 216 → ~700, one prompt
contract file, one profile file, one evidence type. Test suite: rewrite ~120 composer assertions
as invariants, keep the 46 backend tests and the rehearsal.

## 6. Suggested order (each step lands and is measurable)

| # | step | why first | size |
|---|---|---|---|
| 0 | `ImageRecord` JSONL + replay script + one recorded-A/B batch of 10 requests | every later decision is measured on *recorded* requests instead of live guesses; also the rewrite's regression harness | S |
| 1 | delete the prose path (keep raw + one plan retry) | removes a second contract/renderer/parser; 0/21 usage measured | S |
| 2 | evidence as data; delete transcript scraping; keep Tier A + typed contradiction | closes the §19-class bug surface; makes verification explainable | M |
| 3 | typed scene/beats → code-written scene sentence | kills crowd/negation/dangling/verb-ambiguity findings and the scene trimmer | M |
| 4 | per-figure token floor + frame-split rule; delete the global ladder & thin-line repair loop | the one loop measured to buy nothing and to create the failure it reports | M–L (product decision on split) |
| 5 | `FINDING_POLICY` table; delete `enforce` | makes the composer one function again | S–M |
| 6 | roster prompt: name/species/role/fields (12 895 → ~6 k chars) | halves the system prompt, less drift | S |
| 7 | `ImageSession` + `CardWindow` + `ProgressReporter` | removes module globals and the duplicated delivery/mocks class of bug | M |
| 8 | invariant tests + golden prompts; delete the golden-string assertions | makes 7 landable | M |

Steps 0–2 are safe and independent. Step 3–4 change prompt *shape*, so each needs a painted
batch (offline replay + one real batch), exactly like §18/§22.1 did.

## 7. Open questions that are the owner's, not the code's

1. **Frame split**: when a cast does not fit the measured reliable ceiling (4? 5?), is two images
   (or one hero frame + a second silhouettes frame) acceptable for `/image`? Everything in 4.5
   follows from this answer.
2. **NPC appearance**: keep the 2026-11-26 ruling (paint the model's guess, report it) or invest in
   *retrieval-first* NPCs (a typed `species`/`body`/`outfit` block in the vault for recurring NPCs,
   so the guess becomes unnecessary)? The vault is the only place the invention can be removed.
3. **Scene authorship**: is a code-written scene sentence acceptable when the model's phrasing was
   occasionally good (measured: also occasionally a road barrier)? Typed beats trade prose quality
   for the absence of a whole bug class.
4. **`/image` latency budget**: a rewrite (12–100 s) + switch (33–54 s) + paint (12–41 s) +
   restore (50–105 s). Is the switch/restore cost acceptable, or should the bot hold image mode
   longer (a product/latency decision, not code)?
5. **Do we still need the plan memory?** It is a guess about intent; with `ImageSession` it can
   become an explicit "edit last frame" affordance (a `/image` option) instead of a silent
   heuristic.

## 8. Next step

I would start with **step 0** (instrument + replay) because it converts every later argument into a
measurement, and because it is small and independent of the rewrite. Then steps 1–2, which delete
code without changing what is painted, and only then the typed-scene/typed-budget rewrite with its
paint batches.

---

## 8. What shipped (2026-12-05, steps 1–12)

The rewrite was implemented in twelve commits on `main`, each with the suite + type gate +
lint green and the rehearsal run. What follows is what actually happened, in the same
order as §6, with the numbers the measurement put where the plan had a guess.

| step | shipped | what the measurement said |
|---|---|---|
| 1 | 10 requests recorded as the A/B reference batch (`data/image_probes/2026-12-05_v2_baseline/`) | compose 5.9–134 s, paint 11.7–34 s, prompts 828–3 590 chars |
| 2 | `bot_core/image_records.py` — two JSONL lines per request (rewrite + paint), same id | a live `/image` wrote both lines; records are the replay input |
| 3 | `scripts/image_replay.py` — re-renders the recorded PLAN through the live composition seam | 10/10 `same` on the baseline: a faithful re-render, not a second composer |
| 4 | the prose fallback deleted (`prompts/image_rewrite_system.md`, `_rewrite_prose`, the second sheet parser, `_opening_style`) | it had been used 0 times in 21 compositions |
| 5 | `kb/tools` returns `ToolResult(text, evidence=[Evidence(file, section, text, kind)])`; the composer's provenance comes from it | a search QUERY can no longer become "campaign evidence" about a character (§19's Boss Frey mess) |
| 6 | typed `setting` + `beats[]`; the renderer writes the scene sentence | the crowd / negation / dangling-name / verb-as-object class is unrepresentable, not reported |
| 7 | per-figure floor (`IMAGE_PROMPT_MIN_FIGURE_CHARS=300`), clause cap + thin-line finding deleted, frames for big casts | 6/6 and 7/7 painted unsplit, twice each → **split threshold ships at 0 (off)**; the split path itself proven at 4 (2 195 + 1 904-char frames) |
| 8 | `FINDING_POLICY: code → owner (renderer|model|report)`; `IMAGE_CODE_CORRECTIONS` and its 18 sites deleted | the shipped behaviour was already "off"; there is now one behaviour, and the refinement turn is the only corrector |
| 9 | the roster block carries name + species + field NAMES (5 091 → 1 445 chars) | system prompt 14 501 → 10 855; the rest is the contract and the campaign's own vault rules, not copied campaign text |
| 10 | `CardWindow`, `PlanMemory` (bounded, TTL, edit gate), `ProgressReporter` | seven module globals → three objects with reset seams |
| 11 | `tests/test_image_invariants.py` (14 invariants, each with its measurement) + `tests/golden/*.txt` (2 prompts, `--update-goldens`) | the wording is frozen in two files instead of ~100 per-test assertions |
| 12 | A/B painted: 28 paints in one window, party arms repeated | both arms painted every named figure in all three repeated party requests; the new arm also paints the named entities (wolves, tents) |

## 9. What remains open (owner decisions, unchanged by the rewrite)

The three questions in §7 are still the owner's:

* **NPC appearance** — paint the guess (current ruling) or invest in retrieval-first typed
  NPC blocks in the vault so the guess is unnecessary;
* **latency** — a swap is 33–54 s and the restore 50–105 s; the frames path paints all
  panels in ONE window, so the cost is per request, not per frame;
* **plan memory** — now gated by `looks_like_edit` ("nochmal", "ohne", "again but", …),
  which is the explicit gate the question asked for; an `/image edit_last` affordance is
  still an open product call.
