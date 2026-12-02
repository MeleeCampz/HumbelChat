# P11 — Image pipeline package

Scope: `bot_core/images.py`, `bot_core/image_backend.py` (new),
`bot_core/image_prompt.py`, `commands/generate_image_command.py`. Branch
`qa/p11-image`, 12 commits off `refactor/quality-sweep` (`9663740`).

Two kinds of work, deliberately in separate commits. The first commit is a **split**:
`bot_core/images.py` was 1661 lines holding two jobs that have nothing to do with
each other — deciding *what* to paint (request → plan → composer → prose fallback, on
the chat card) and driving the *card that paints it* (Studio status/load/unload, the
gpu-switch helper, the exclusive generation window, the `IMAGE_MODE_HOLD_S` hold and
its deferred restore, the `images.generate` call). Everything after that commit is a
defect fix, ten of them, seven in the new card module and three in the prompt pipeline.

The split is not cosmetic and it is not neutral either: `AGENTS.md` says prompt
rewriting always happens *before* the switch because the rewrite's KB tools include
the reranker the switch takes offline. With both jobs in one file that ordering lived
only in comments and in the reader's head. It is now a dependency direction —
`images.py` (prompt) calls into `image_backend.py` (card) and never the reverse.

---

## The split (`1f3a467`)

Moved **verbatim** (checked by diff — only the renames below differ): `ImageGenError`,
`image_gen_configured`, `_STUDIO_BASE`/`_STUDIO_HEADERS`, `_studio`, `_image_status`,
`_ensure_image_loaded`, the mode state (`_mode_switched_at`, `_last_bot_switch_at`,
`_hold_started_at`, `_bot_switched`), `_switcher_enabled`, `_hold_active`,
`_stamp_painting_window`, `_background_tasks`, `_spawn_restore_after_hold`,
`_restore_rag_after_painting`, `emit_phase`, `generate_image`, `generate_images`.
`images.py` 1661 → 1187 lines; `image_backend.py` 632 (with the fixes below).

Three names became accessors, and those are the only interface changes:

- **`card_lock()`** instead of reading `_gen_lock` across modules. A caller that
  rebinds the name would end up holding one lock while another waits on a different
  one; an accessor makes that impossible to write.
- **`_LookupWindow` carries the lock it acquired** into its late-release callback for
  the same reason. No observable change — the lock object never changes at runtime —
  but the failure mode is now unreachable.
- **`emit_phase` / `restore_rag_mode` are public** because `images.py` calls them.

Callers that kept importing `generate_image`, `generate_images`,
`image_gen_configured`, `ImageGenError` and `OpenAIError` from `bot_core.images`
still work: those names are re-exported. Test patch targets moved with the code (they
are part of the surface): `tests/test_images.py`, `tests/test_session_images.py`,
`tests/test_p5_session_layer.py` patch `bot_core.image_backend` for the moved names.

No behaviour change: 2146 tests pass before and after, same count.

---

## Findings and fixes

### §A — the stuck-state clear never reached Studio (`44a3fcb`)

`_ensure_image_loaded` documents its recovery from a stalled load: *"stalled attempt →
unload to clear the stuck state and retry once (speed is not a concern — reliability
is)"*. The unload was issued **one line after** the `async with` block that owned the
client. httpx refuses every request on a closed client (`RuntimeError: "Cannot send a
request, as the client has been closed."` — verified against httpx 0.28.1 in this
sandbox), so the call raised before touching the network, the `except` swallowed it,
and the only trace in `dev.log` was `stuck-state unload failed (retrying anyway)`.
Attempt 2 re-entered the same stuck diffusion slot the unload existed to clear.

**Fix**: the unload happens while the client is still open.
Test: `tests/test_p11_image_backend.py` drives the two-attempt path against a fake
client that *models httpx's closedness* and asserts a real
`POST /api/inference/images/unload` per failed attempt. Rehearsal check 3 is the same
claim end to end: at the baseline shape the call list contains no `/unload` at all.

### §B — the load retry paid a 15 s tail after its final failure (`c59f8a3`)

The documented contract is "waits 15 s **between** attempts". The sleep sat outside the
per-attempt guard, so a load that never became ready ended by sleeping 15 s and *then*
raising. The whole failed load runs inside `_gen_lock`, so those 15 s are 15 s the 4070
is held out of rag mode with the reranker and embedder stopped, before the rag restore
can even begin.

**Fix**: the wait is paid once, between attempt 1 and attempt 2. Pinned by a test that
asserts both halves — exactly one 15 s gap, and no 15 s tail on the failure path.
Rehearsal: `[15, 15]` at baseline, `[15]` now.

### §C — the gpu-switch verdict was read as a substring of prose (`4627888`)

`_switch_gpu_mode` decided "the helper refused" with `"refused" in detail`. The
helper's documented contract (`scripts/gpu_switch_helper.py`) is narrower and
structured: a refused switch is a 200 whose `detail` **starts with** `"refused:"`; a
hard failure is a 500, which `_helper` already raises on. Substring matching was wrong
in both directions:

- a **healthy rag restore** whose prose merely *mentioned* an earlier refusal — the
  helper's own wording can carry that history — raised `ImageGenError`, so the caller
  believed the card was not back in rag mode **and** the
  `_notify_retrievers_gpu_mode("rag")` call that a restore exists to make was skipped.
  Retrieval kept believing the card was painting while the reranker and embedder were
  live again: the dense leg skipped for nothing, every chat turn in the session.
- a real refusal still matched, so nothing was lost there.

**Fix**: `out.get("ok") is False or detail.startswith("refused:")`.

Second finding in the same function: a restore whose sidecar health check **failed**
(`"rag mode restored BUT health check failed (check docker logs)"`) logged the
identical INFO line a healthy restore writes. The mode claim sent to retrieval is
unchanged — the card really is in rag mode — but the line is now a WARNING that names
the check and the command to verify it, because a degraded RAG that reads like a
success is how it stays degraded for a session. The *proper* fix is a structured
`health` field on the helper's response: that is a gpu-switch-helper change, recorded
as P13-adjacent work rather than smuggled in here as prose parsing with higher
severity.

### §D — a 200 that is not JSON escaped every handler (`8fd6afb`)

`_studio` and `_helper` both ended in a bare `resp.json()`. A 200 whose body is not
JSON is a normal operational state on this host — a proxy in front of Studio, or a
container up but broken, answers `/api/inference/images/status` with an HTML error
page. `json.JSONDecodeError` is not an `ImageGenError`, so it walked straight past
every handler written to catch a backend failure:

- **single image**: `commands/generate_image_command.py` catches
  `(ImageGenError, OpenAIError, asyncio.TimeoutError)`. A JSON error is none of them —
  the user got the generic "That command failed" and the traceback went to the log only.
- **batch**: the error escaped `generate_images`' per-image handler, aborted the
  remaining moments, and the images already painted in that window were never
  delivered (delivery happens after the batch returns).

**Fix**: one `_json_reply` on both call sites, raising `ImageGenError` that names the
endpoint, the status and the first 120 chars of the body — and refusing a non-object
JSON body too (a `null` body used to parse happily and crash later on `.get`).
Connection-level failures were already converted; this was the last raw exception type
those two functions could produce. Rehearsal: `JSONDecodeError` at baseline,
`ImageGenError` now.

### §E — a transport failure was not a per-image failure, so one dead moment lost the batch (`f67e663`)

`generate_images` promises *"a single failure does NOT abort the rest"* and returns one
entry per prompt. Its per-image catch was `(ImageGenError, APIStatusError)`, and
`_generate_one` had no clause for the failures a down Studio actually produces:
`APIConnectionError`, `APITimeoutError` (the SDK's own read timeout, which usually
fires before `asyncio.wait_for`), or the bare `asyncio.TimeoutError` from `wait_for`.
Those escaped `_generate_one`, escaped the per-image catch, and escaped
`generate_images`, so:

- the remaining moments were never attempted;
- the images that *had* painted in that window were lost, because highlights deliver
  after the batch returns;
- the reason the user saw was a raw exception class name in the generic notice.

**Fix**: `_generate_one` reports every transport failure as `ImageGenError`,
deliberately **not** retried — a job that hung for the whole `IMAGE_GEN_TIMEOUT_S` is
not fixed by trying again immediately, and a retry would double the time the 4070 is
held out of rag mode. `generate_images`' per-image catch is `Exception`;
`CancelledError` is a `BaseException` and still propagates, so a cancelled `/ai` stop
stays a stop.

The return annotation was also lying: `list[bytes | ImageGenError]` while its own
docstring said a non-transient `APIStatusError` can be returned. It is
`list[bytes | Exception]` now, pinned by a test — the promise is what callers build on.
(`bot_core/session_images.py` had already annotated it honestly, which is how the
lie was visible.)

### §F — an ambiguous plan name was a log line, never a finding (`9bd6d3f`)

`match_anchor` resolves a plan name exactly, then by a **unique** prefix. When two
Visual Anchors match — `"Colum"` against both `Colum Diamond` and `Colum Bidae` — it
chose none and logged. The model was never told. What came back was
`figure_ungrounded`: *"no verified appearance, look it up"* — and the lookup pass
searches the same short name and finds the same two sheets. So the ambiguity produced
a prompt with a bare name, plus a correction turn (and possibly a wait behind the card)
chasing something the model could have fixed with one word: write the sheet's full
spelling.

**Fix**: `match_anchor` collects ambiguous names into a caller-supplied list,
`compose_prompt` shares it with `lint_plan`, and `lint_plan` turns it into a
`name_ambiguous` finding. Added to `FIXABLE_CODES`: it is fixable by the model that
wrote the name, and fixing it also clears the `figure_ungrounded` it dragged along.

Second finding in the same function: the name was being matched **five times per
composition** — four sites in `lint_plan`, twice inside one comprehension — so the
"no anchor chosen" line fired five times and one ambiguous name read in `dev.log` as
five separate problems. `lint_plan` now resolves each name once through `anchor_for()`
and the line is said once per name per composition.

### §G — `Sequence` and `Iterable` were used in 14 annotations and never imported (`b283422`)

`image_prompt.py` annotates its public surface — `verify_look`, `lint_plan`,
`compose_prompt`, `_render_text`, the budget helpers — with `Sequence`/`Iterable` and
imports neither. `from __future__ import annotations` keeps every one of them a string,
so nothing breaks *today*; the day it breaks is the first time anything resolves them
(`typing.get_type_hints`, a runtime annotation consumer, or simply deleting the future
import). mypy saw it: 14 `Name "Sequence"/"Iterable" is not defined` findings on this
one file. `from bot_core import prompt_profile` was also unused — the profile is read
by `images.py` and by the commands, not here.

**Fix**: import both, drop the unused one. mypy on the module 35 → 22 findings, ruff
17 → 2, no behaviour change. Pinned by a test that resolves the public annotations —
red against the pre-fix module (`NameError: 'Sequence' is not defined`).

### §H — `entity_named_not_painted` reported a character the plan had already painted (`c644bf0`)

The finding catches a named character filed under `entities` (scene dressing) instead
of given a figure line. Its "already painted?" test compared the requested name
against the plan's **own** spellings:

```python
any(hit in _norm(f.name) for f in plan.figures if isinstance(f, Figure))
```

while the two lines above it had already built the resolved set — plan spelling **and**
the sheet name the composer substitutes when a prefix matched — and then never used it
(ruff F841 on trunk: an unused local that was the whole point of the check).

Measured with the real composer: anchors `{Seta Onix}`, a figure line written `"Seta"`,
`entities: ["Seta Onix"]`, request *"paint Seta Onix at the fountain"* → the finding
fires on a character who **is** in the frame, under the sheet's own spelling. And the
correction turn's only way to satisfy it is to add a second figure line for the same
character — the exact shape `collective_in_figure` and `same_person_listed_twice`
exist to prevent, because a cast member named twice is a character painted twice.

**Fix**: the resolved set is the comparison, and it carries both spellings, so a plan
with no sheet for a name still matches itself. The genuine case (a name in `entities`
with no figure line at all) is pinned as unchanged.

### §I — two locals left behind by earlier moves (`3cc14ad`)

`_collective_phrase` carried `head = phrase.split()[-1]` from the version that trimmed
the phrase; the function quotes the whole phrase and never used it. `compose_prompt`
carried `plan_names` with the comment *"the scene sentence may enumerate a figure the
budget later drops"* — but the ladder below it never drops a figure line and never
drops a character's name, so the case it advertised does not exist in this function.
The comment now states what the code guarantees instead of announcing a check that is
not there. No behaviour change; `image_prompt.py` goes to 0 ruff findings.

### §J — "did the request name this character" matched letters, not words (`058202c`)

The enforced lookup pass fires for a figure the plan painted by name with no verified
appearance, but *only* "for names the request itself named: a bystander the model
invented is worth dropping, not searching". That test was:

```python
any(part.lower() in text.lower() for part in n.split() if len(part) >= 4)
```

— a ≥4-character letter run of the name appearing anywhere in the request text. This
campaign's spellings hide inside ordinary words: *"the old column by the crossroads"*
named **Colum** Bidae, *"a bubonic plague doctor"* named **Bubo** Krallensturm,
*"the embossed door"* named **Boss Frey**. A false match is not cosmetic. It sends the
model to search the vault for a character nobody asked to paint, spends a corrective
turn at `IMAGE_REASONING_EFFORT` (~52 s measured live on this backend), and — because a
vault fix queues behind `_gen_lock` — can wait out a whole painting window for it. The
length floor meanwhile dropped short names from the lookup entirely: a three-letter NPC
was never chased.

**Fix**: `image_prompt.request_names_this_character()` answers the question the comment
claims — word against word, case-insensitive, a trailing `s` allowed because that is
how a German request inflects a name (*"Colums Gesicht"*), no length floor. It is
deliberately **stricter** than the private `_named_in_request` next to it, which prunes
*entity entries* and needs loose stem overlap to keep "seinen Banditen" matched to
"bandits": there a miss costs the user their crowd, here a false hit costs a minute of
GPU time. Rehearsal check 8 runs both directions; the baseline buys a lookup turn for
"embossed".

---

## Verification

| | baseline `refactor/quality-sweep` | `qa/p11-image` |
|---|---|---|
| full suite | 2146 passed | 2188 passed |
| P11 test files at the baseline shape | 31 failed, 11 passed | 42 passed |
| rehearsal (`scripts/qa_p11_image_rehearsal.py`) | 28 passed, 7 failed | **35 passed, 0 failed** |
| package coverage (4 files) | 1779 stmts / 160 missing = 91.0 % | 1837 stmts / 131 missing = **92.9 %** |
| swept source coverage (whole run) | 12569 / 1359 = 89.1 % | 12627 / 1321 = **89.5 %** |
| ruff, whole repo | 30 findings | **10** (all in `scripts/` and tests, none in a P11 file) |
| mypy --strict on the package | 65 findings (images 25, image_prompt 34, command 6) | **38** (images 12, image_backend 9, image_prompt 12, command 5) |

Coverage per file after the work: `image_backend.py` 253/16 = 93.7 %,
`image_prompt.py` 1019/63 = 93.8 %, `images.py` 467/48 = 89.7 %,
`generate_image_command.py` 98/4 = 95.9 %.

Pre-fix red evidence was taken **per commit**: each §'s test was written against the
unfixed code first and confirmed red before the fix landed (the commit messages record
the shape of the failure). The 11 tests that are green in both shapes are invariants —
the split's own behaviour-preservation claims, the genuine
`entity_named_not_painted` case, and the lookup pass firing for a name the request
really does write.

The rehearsal (`scripts/qa_p11_image_rehearsal.py`, 35 checks) is the part of this that
unit tests cannot do: it runs the two modules *together* against the real
`_switch_gpu_mode`, `_ensure_image_loaded`, `_json_reply`, `generate_images`,
`_paint_batch`, `rewrite_prompt` and `_LookupWindow`, with the helper and Studio served
as **real `httpx.Response` objects** (so the verdict parsing under test is the shipped
code) and an httpx stand-in that closes its client when the block exits — which is the
only way to see the §A defect at all. It needs no GPU, no Docker and no network.

Bisectability: every commit was run green against the full suite in a clean worktree.
The 11 pre-existing failures that depend on untracked `data/knowledge` files are
present at every commit including the base, and none of them is in a P11 test file.

---

## Deliberately not changed

- **`IMAGE_CODE_CORRECTIONS` stays `0`** — the table owner's decision of 2026-11-26
  after 10 requests were painted in both arms. Nothing here restores a correcting
  composer; §F and §H change what is *reported*, not what is rewritten.
- **No species or "is this claim true" check reintroduced** (`AGENTS.md`, §19–§20).
  Where the vault is silent, the model's guess is painted and reported as
  `look_invented`. §F's `name_ambiguous` compares spellings against named sources —
  Tier A string comparison only.
- **Nothing compares the actors the REQUEST names against the cast the plan paints**
  (analysis §15–§16). Still the largest unmeasured gap in this pipeline; not a
  regression and not fixed here.
- **The gpu-switch helper's response has no structured `health` field.** §C reads the
  prose for log severity and says so in a comment. Adding a field is a helper-side
  change.
- **`_previous_plan_block` / `_PLAN_MEMORY`** (the last-plan injection that makes
  "again, but with torches" work) was reviewed and left alone: it is per-channel,
  bounded to 8 entries, and unmeasured. Measuring whether it leaks names into
  unrelated requests is a measurement job, not a fix.
- **`session_images.py`** belongs to P5; only its `_paint_batch` call path was
  exercised here (it is where §E's promise is either kept or broken).

## Decisions made while unattended

1. **Split before fixing.** Every §A–§E defect lives in card code that was being read
   1000 lines below unrelated prompt code. The move commit is verbatim (diff-verified)
   and behaviour-neutral (test count identical), so `git bisect` on a card bug now
   starts in `image_backend.py`.
2. **The lock became an accessor rather than a shared name.** `card_lock()` is a small
   new public surface; the alternative (`images.py` importing `_gen_lock`) would have
   made a rebind a latent bug.
3. **§E chose "report, do not retry"** for transport failures. A retry inside a
   painting window doubles the time the 4070 is out of rag mode for a job that already
   consumed the full timeout.
4. **§J changes when a lookup fires.** It tightens a trigger that `AGENTS.md` documents
   in prose ("only for names the request itself named"); the code now matches that
   wording rather than a looser one. The stricter direction was chosen because the cost
   of a false hit is measured (~52 s plus a possible card wait) and the cost of a miss
   is a plan that paints a name by name — which is what the pipeline already does for
   an invented bystander, by rule.
