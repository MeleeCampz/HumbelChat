# P5 — the session layer (sweep step 6)

Branch `qa/p5-sessions`, cut from the sweep trunk (`refactor/quality-sweep` @ `b248344`, the P4 tip).
Files: `bot_core/sessions.py` (1514 → 1773 LOC), `bot_core/vault_sync.py` (388 → 598),
`bot_core/session_images.py` (420 → 450), `commands/session_commands.py` (857 → 911),
`bot_core/turn_logger.py` (212 → 232), `tests/conftest.py` (+8), `scripts/qa_p5_session_rehearsal.py`
(279, new). Diff: **+1989 / −165 over 9 files.**

**11 defects fixed, 8 commits.** New tests: **59** in `tests/test_p5_session_layer.py`
(suite 1811 → **1870**), plus 3 fixture lines in `tests/test_vault_sync.py` (see §11).

**The new tests were run against the pre-fix code** (the five production files checked out from
`b248344`, the test files left at their new state, the file re-run): **48 failed + 1 error, 11
passed** — 49 of 59 red. The 11 that pass on both arms are not accidents:

| test | why it is green on both arms |
|---|---|
| `test_without_the_extra_scope_the_highlight_is_left_behind` | **pins the §11 bug itself**, on purpose: the embed reaches the remote and the image does not. It exists so a later change to the scope rules cannot re-break it quietly. |
| `test_guard_is_released_when_the_end_finishes` | the §1 guard must not make a *later* session unendable; the old code satisfied it by having no guard at all. |
| `test_a_failed_adoption_leaves_no_half_initialised_repo`, `test_each_adoption_failure_is_reported_and_leaves_no_broken_repo[fetch-clone failed]`, `test_a_vault_path_that_is_a_file_reports_a_clone_failure` | invariants the new adoption path must not break; the old path satisfied them by doing nothing at all. |
| `test_will_generate_false_when_nothing_is_recorded`, `test_no_prompt_surviving_preparation_reports_the_moments_that_failed`, `test_session_info_lists_documents_through_the_public_surface` | behaviour that must be **unchanged** by the fix (the false branch of the gate, the nothing-survived message, `/session_info`'s output text). |
| `test_every_recording_step_swallows_garbage`, `test_a_record_that_cannot_be_started_returns_none`, `test_rotation_failure_is_not_an_error` | `turn_logger`'s four `except Exception` guards existed but had **zero coverage**: a raise added to any of them would have shipped silently. They are coverage, not fixes. |

**Commit shape (bisectability).** The chain is defect-sequential: `d832d23` §1 · `91449c8` §2+§3 ·
`e7cc36c` §4+§5 · `2c81098` §6+§7 · `b1e7048` §8 · `62fa75f` §9+§10 · `3e9a9b7` §8 follow-through ·
`89e890e` §11. At every intermediate commit the **pre-existing** session suite
(`test_sessions`, `test_session_commands`, `test_vault_sync`, `test_turn_logger`,
`test_session_images`, `test_reminders`) was run in a clean worktree: **227 · 227 · 227 · 227 · 227 ·
259 · 280 · 286 passed** — nothing that existed before the package ever broke. The new file is red at
the early commits **by design** (22 · 18 · 12 · 8 · 5 failures): it already contains the tests for the
sections the later commits fix. §8 needed a second commit because the first left two things open — a
branch-resolution guess and six uncovered failure paths — and that commit raised the package back
above its floor on its own.

**Gates.** `pytest` **1870 passed** (trunk gate: 1811) · coverage of the five package files against
their recorded floors (`docs/internal/quality/coverage_floors.json`, `P5_sessions`):

| file | floor | now | Δ |
|---|---|---|---|
| `bot_core/turn_logger.py` | 82.1 | **100.0** | +17.9 |
| `bot_core/session_images.py` | 90.1 | **91.5** | +1.4 |
| `bot_core/vault_sync.py` | 86.6 | **86.9** | +0.3 |
| `commands/session_commands.py` | 85.6 | **86.8** | +1.2 |
| `bot_core/sessions.py` | 85.7 | **86.0** | +0.3 |
| **package** | **86.1** | **87.6** | **+1.5** |

(1885 statements, 234 missing.) · repo-wide `ruff check .` **unchanged at the baseline 31** findings
(in `image_prompt.py`, `images.py` and several test files — none in a file this package touched), and
the five production files plus the new test file are individually clean under it ·
`mypy` on the five files **unchanged at the baseline 63 errors**, verified by
diffing the error lists of `b248344` and `HEAD` line-by-line (one new error appeared while §9 was in
flight and was fixed before commit).

---

## The offline rehearsal (`scripts/qa_p5_session_rehearsal.py`)

Everything below is unit-tested, but unit tests pass each other. **Two findings — §11 and §12 — appeared
only once the pieces were run together, for real, on disk**: §11 is the defect that had been losing
images since the feature shipped, §12 is a log line only a run against a real (stubbed-backend) stack
produces. The script builds a temp install that reproduces the production shape (`.env` today:
`SESSIONS_NOTES_DIR=/app/data/knowledge/humblewood/HumbleWood/SessionLogs`, i.e. **inside** the
campaign vault that `OBSIDIAN_VAULTS` clones to `<KB_PATH>/humblewood`), then drives the real
`handle_start_session` → `handle_session_notes` (note **and** file upload) → two concurrent
`handle_end_session` → the real highlight pipeline → the real `campaign_sync`, against a **real git
binary and a real bare remote**. Only the model calls and Discord are stubbed. It prints 23 checks
and exits non-zero if any fails; it takes ~10 s. Run it with `python3 scripts/qa_p5_session_rehearsal.py`.

What it proves that the doubles do not: the vault is **adopted** rather than refused when the session
layer arrived first; a second `/end_session` is refused while the first is inside its AI calls; the
failed moment of a 3-moment batch is captioned **as itself** (`⚠️ Could not paint: **The bargain**`)
while the two painted ones post as `🎨 The bridge` / `🎨 The retreat`; both PNGs land in
`HumbleWood/Images/` and are embedded twice in `notes.md`; the push carries the session folder **and**
the images; the malformed reminder entry is dropped at load and the good one is delivered at the next
start; the end guard is released for the next session. It also surfaced §12: with no embedding backend
reachable, every session-file write ended in an asyncio internal-error traceback — after the fix the same
run logs one line per file and contains no `Exception in callback`.

---

## §1 — `/end_session` ran twice when a session took minutes to end

**The defect.** The P3 live checkpoint left this open on purpose: *"a second `/end_session` while the
first is running still runs twice — the per-session in-flight guard is scheduled for P5"*. A recap
measured 4 m 53 s and the log merge 15 m 26 s (SESSION_12, 2026-11-24): the session stayed **active**
for all of it, so a second `/end_session` — a re-typed command because nothing had appeared yet —
ended the same session a second time: two recaps, two merges, two highlight batches, two GPU windows,
two posts, and a session dict that had already been written being summarized again.

**The fix.** `sessions.py` owns the claim: `claim_session_end(session)` (atomic per session id,
`end_in_progress(session)` for readers, `release_session_end(session)` in a `finally`). A refused
claim answers in the channel — *"**X** is already being ended — the recap and session log are being
written right now … there is nothing to end twice"* — and logs the refusal. The command body now runs
under a guard that, on an exception, **leaves the session active**: nothing half-written is presented
as an ended session, the user is told the session is still active and can be ended again, and the
failure is logged with a traceback instead of dying inside an ephemeral follow-up. The stale auto-end
path (`main.py`'s idle sweep) honours the same guard.

Tests: 6 in `TestEndSessionReentrancy`, including the real race (two `handle_end_session` calls with a
stubbed AI call that sleeps between them) and the release on both exits.

## §2 — one unpaintable moment shifted every later image onto the wrong moment

**The defect.** `_run_highlights` built `prompts` by skipping any moment whose prompt rewrite came
back empty, then the delivery loop did `zip(moments, results)`. Skip one and the zip is off by one for
every entry after it: moment 2 got moment 3's picture, moment 3's caption and moment 3's archive
filename; the last moment fell out of the zip and was never posted; and the `⚠️ Could not paint` line
named the moment that had **succeeded**. Nothing in the session record says the pairing was wrong, so
the vault ends up with a caption describing a different moment.

**The fix.** The rewrite stage now produces a `prepared: list[tuple[int, dict, str]]` — every moment
keeps its own entry, an empty rewrite kept as an empty entry — and the delivery loop walks that list.
`prompts` is derived from it for the paint window only, so the batch stays ordered but pairing no
longer depends on which prompts survived.

Tests: 3 in `TestMomentResultPairing`, incl. the drop-keeps-its-own-index case and the
nothing-survived message.

## §3 — one bad archive threw away images that were already painted

**The defect.** `_archive` guarded `OSError` only. Inside it: `session["dir"]` and, on the fallback
path, `session["file"]` — and `embed_moment_image` raises `KeyError` for a session dict without a
notes file (a session ended before its file was written, an older store entry). A `KeyError` escaped
the guard, aborted the delivery loop mid-way, and lost the remaining images — after the GPU had
already spent a painting window on them.

**The fix.** The archive guards everything, resolves the folder from `dir` or the notes file's parent
(or says so and returns `None`), and separates the two facts it had conflated: *"the vault file
exists"* and *"the note took the embed"* — an embed failure is a warning naming the session, and the
posted file still matches the vault copy.

Tests: 2 in `TestArchiveFailureIsolation` (a `RuntimeError` from the archive, and a session dict with
no `dir` key at all) plus the pre-existing `OSError` cases.

## §4 — the highlight gate read every document in full to answer "is there anything?"

**The defect.** `session_images.will_generate()` asked `bool(session_documents_text(session)[1])` —
the whole document assembly, every attachment and transcript opened and concatenated up to the budget
(60 000 chars by default), to look at the *label list*. And it ran **twice** per `/end_session`: on
the command's own thread (`_end_session_body` → `will_generate`) and again inside the background task
(`generate_session_highlights` → `will_generate`), before a single GPU decision had been made.

**The fix.** The store answers the question from names and sizes:
`session_has_recorded_content(session)`, `session_document_refs()`, `session_documents()`, built on
`iterdir`/`stat` (`session_document_entries`) — no body is opened. `session_images` uses those.

Tests: 2 in `TestGateIsCheap` — one asserts `will_generate` produces the same verdict with a document
body that would blow the budget, one pins the false branch (nothing recorded).

## §5 — `SESSION_DOCS_BUDGET` bounded the text it returned, not the text it read

**The defect.** Two separate overshoots. (1) Each document was read whole (`read_text()` on a 5 MB
upload) and trimmed afterwards, so the budget never bounded the I/O. (2) Only the bodies were counted
against the budget: the `Source: …` header line for each included document and the
`…[additional documents not included…]` note were free, so the assembled text overshot the configured
budget by however many documents it held — which is the number the AI prompt builder then has to fit.

**The fix.** A capped read (`_read_doc_head`, reads `limit + 1` chars so "there is more" stays
detectable) that never reads past the room a document has left; headers are charged to the budget;
the omission note's room is reserved up front. The returned text fits the budget **by construction**,
and the documents that did not fit are named.

Tests: 5 in `TestSessionDocsBudget`, incl. `test_reading_a_document_never_reads_more_than_the_budget_can_hold`
(measured with a file whose size is asserted against what was read, not against what was returned).

## §6 — `turns_dir()` and the writer named two different folders

**The defect.** `turns_dir()` re-read `os.getenv("AI_TURN_LOG_DIR")`; `finish_turn` and `_rotate` used
the imported constant `AI_TURN_LOG_DIR`. `config` resolves env → default once (the P2 rule: one
source), so with the variable unset the accessor could name `<repo>/data/ai_turns` while a caller that
patched the constant wrote elsewhere — a tool asking "what is the last turn record?" reading an empty
folder.

**The fix.** `turns_dir()` returns the resolved constant the writer uses (which is also what every
existing test patches).

## §7 — two turns in the same second overwrote each other's record

**The defect.** A record's filename is a **second**-resolution timestamp plus a 40-character slug of
the user message. `/ai hello there` then `/ai hello there again` (or two retried commands) produced
the same path, and `tmp.replace(path)` **deleted** the first record — the log lost exactly the turn it
exists to debug. Measured in the test harness: 2 turns → 1 file, only the second response surviving.

**The fix.** `_record_path()` walks to a free name (`…_2.json`, `…_3.json`, …) while keeping the slug
readable, and `finish_turn` uses it.

Tests: §6+§7 = 4 in `TestTurnLoggerPaths`, plus 3 guard-coverage tests (§: the file now stands at
**100.0 %**).

## §8 — a campaign vault that already had content was never synced

**The defect.** The campaign vault is configured by pointing `SESSIONS_NOTES_DIR` *inside* it, and
`main.py` calls `load_persisted()` — which creates that folder — long before `start_vault_sync()`. The
first tick therefore found the target directory existing and non-empty, and `git clone <url> <dir>`
refuses exactly that:

```
Vault sync: humblewood: clone failed for …: fatal: destination path
'…/kb/campaign_vault' already exists and is not an empty directory   (every tick, forever)
```

A vault configured *after* the bot first wrote session notes never synced in either direction: the
user's Obsidian edits never arrived, the bot's notes never left the container. Measured with a real
git binary against a local bare repo.

**The fix.** `ensure_cloned` adopts instead of refusing (`_adopt_existing_dir`): read the remote's
branch **first** (an unreachable remote changes nothing locally), `init -b <that branch>` — so
`campaign_sync`'s branch lookup cannot land on `master` against a `main` remote — commit the local
content **as it is**, `fetch`, then `pull --rebase --autostash`, which lands the remote's history
underneath the local commit and materializes its files. Nothing local is deleted; a conflict aborts
the rebase and keeps the local commit on a correctly named branch for the next tick, with a warning
naming both sides. The tempting shortcut (clone into a temp dir, move its `.git` in, `checkout`) was
rejected on measurement: `git checkout` overwrites a local file with the remote's copy, and the newer
local session notes are the loser.

`campaign_sync` also lost a class of work: only a **dirty** worktree triggered a push, so a commit
whose push failed twice — or the adoption commit — left nothing dirty and was never pushed again while
the vault looked healthy. It now asks git how many commits `origin/<branch>` is missing
(`_unpushed_commits`) and pushes them.

**Follow-through (`3e9a9b7`).** The first version resolved the branch with a final `return names[0]`:
a remote whose `HEAD` points at a branch it does not have (so `ls-remote --symref` answers nothing) and
which has several branches was adopted onto whichever one `ls-remote` happened to list first. For a
campaign vault that is a coin flip between the vault's real branch and a stray one, and the wrong
branch pulls the wrong material into the knowledge base. `_resolve_remote_branch` now returns
`(branch, note)` and **refuses** when it cannot rank: symref `HEAD`, else the remote's only branch,
else `main`/`master` among its branches, else nothing — naming the candidates in the error so the user
can fix the remote's `HEAD`. A refusal creates nothing locally. The six adoption failure paths
(`init`, `remote add`, `status`, `add`/`commit`, `fetch`, `reset`) and the no-branch-at-all remote were
then covered by a parametrized test: each names itself in the error and removes the `.git` the
adoption made, because a half-made checkout makes every later tick skip `ensure_cloned` and fail on a
repo with no remote.

**Not a live production failure today** — checked against the real vault: `data/knowledge/humblewood`
is a healthy checkout on `main`, 48 `SessionLogs` files tracked, recent commits including
`session notes update` and a merge of an Obsidian `vault backup:` commit. §8 is what a **first run**
gets with that `.env`: the notes folder is created inside the vault before the clone exists, which is
exactly the refused shape.

Tests: 12 in `TestVaultAdoption` against a real git binary (adoption, remote-file survival, push of the
adopted commit, idempotence, branch choice from a broken `HEAD`, refusal between unrankable branches,
empty-remote refusal, every failure path rolled back).

## §9 — one malformed reminder entry poisoned every future delivery

**The defect.** `next_session_reminders` is the one session structure that is *persisted data*, and
every consumer assumed two keys were present. `load_persisted()` accepted any list;
`deliver_queued_reminders()` read `r["channel_id"]` **outside** its per-entry guard when counting
attempts — so one unusable entry (an interrupted write, a hand-edited store, an older format) raised a
`KeyError` that cancelled the whole delivery, and the valid reminders behind it were never sent, on
every `/start_session`, forever. `list_queued_reminders()` raised `TypeError` on a non-dict entry, and
`queue_next_session_reminder()` happily stored a blank message that would be delivered as
"⏰ Next-session reminder:" and nothing else.

**The fix.** One validator (`_valid_reminder_entry`) decides what an entry is, applied at load, at
queueing (a clean `ValueError` instead of a stored time bomb — said to the user by the command, in
words it can act on), in the listing, before delivery (unusable entries dropped with a loud log
instead of blocking the queue), and in `cancel_queued_reminder`, which now indexes the same filtered
view the user read. Delivery rebuilds the queue from the entries it actually used, so the `id()`
matching it needed in order to patch the store is gone.

Tests: 5 in `TestNextSessionReminderQueueHardened` (a store with four unusable shapes and one good
entry, a delivery whose bad entry used to kill the good one, the queueing rejections, and the two
rejections at the command boundary).

## §10 — the command layer reached into the store's private layout

**The defect.** `commands/session_commands.py` read `S._SUBDIR_ATTACHMENTS`, `S._SUBDIR_TRANSCRIPTS`,
`S._NOTES_FILE`, `S._session_docs` and `S._session_dir` — five private names of the store's layout,
any rename away from breaking the command layer (the P3 rule: a package talks to its neighbour through
that neighbour's public surface).

**The fix.** The store publishes `SUBDIR_ATTACHMENTS`, `SUBDIR_TRANSCRIPTS`, `NOTES_FILE`,
`session_folder()`, `session_document_entries()` (names + sizes, bodies never — see §4/§5), and the
command layer uses only those.

Tests: `TestSessionSurfaceIsPublic` — one test **scans the command module's source** for any
`S._<private>` reference and fails if one appears, so this cannot rot back.

## §11 — the vault sync never pushed the folder the bot paints into

**The defect**, found by the rehearsal and confirmed on the live vault:

```
data/knowledge/humblewood $ git status --porcelain HumbleWood/Images
?? HumbleWood/Images/Session_11_moment-1.png
?? HumbleWood/Images/Session_11_moment-2.png
?? HumbleWood/Images/Session_11_moment-3.png
…while 25 older images in that same folder ARE tracked (git ls-files → 25).
```

A session's key-moment images are archived to `<vault>/HumbleWood/Images` — one level **above**
`<vault>/HumbleWood/SessionLogs` — and `campaign_sync` scoped its `status` / `add -A` to the
session-log folder alone. So every highlight was painted, written to disk, and referenced from
`notes.md` by a `![[Session_11_moment-1.png]]` line that **was** pushed … while the image itself never
left the bot host. In Obsidian on any other machine the session log names a moment whose picture is a
broken embed. The bot's own sync had been skipping them since #69 shipped.

**The fix.** `campaign_sync` takes `extra_relpaths`, and `start_vault_sync` computes them from the two
folders the bot actually writes: `sessions_scope(SESSIONS_NOTES_DIR)` and
`sessions_scope(session_images_root(SESSIONS_NOTES_DIR))` — a new public helper in `sessions.py` that
answers the same `Images/` folder `session_images_dir()` resolves for a session inside it, without
inventing a session folder. A `SESSION_IMAGES_DIR` override that points outside the vault adds no
scope and now says so at startup instead of painting into silence.

**The widening nearly broke the tick it fixed.** A pathspec for a folder that does not exist **yet**
(a fresh vault: nothing written, nothing painted) makes git refuse the whole add:

```
fatal: pathspec 'HumbleWood/Images' did not match any files
```

which would have reported `commit failed` on every tick and stopped the session notes that *could* be
pushed. (`git status --porcelain -- <missing>` tolerates it; `git add -A -- <present> <missing>` does
not — measured.) Scopes are now filtered to folders that are on disk, and when none are, the commit
step is skipped: the bot has written nothing.

Tests: 6 in `TestVaultSyncCoversWhatTheBotWrites` — the highlights reaching the remote with the
session log, **the pre-fix shape pinned** (embed pushed, image left behind), a local edit elsewhere in
the vault still left uncommitted (the scope rule survives the widening), the missing-folder case, and
the two helpers answering the same folder. `tests/test_vault_sync.py`'s two `TestScopedCommits`
fixtures now create the scoped folder: with fake git they asserted the command *shape* while the
folder did not exist on disk, which real git refuses.

## §12 — a cancelled index task escaped the guard documented as "never raises"

**The defect**, found by the rehearsal's real run and not by any unit test: writing a session note calls
`_index_session_file`, whose docstring promises *"Never raises — if the embedding backend is down the
file is still picked up on the next index load or via `/reindex_kb`"*. It spawns a tracked task and
inspects its result in a done-callback under `except Exception`. A backend timeout **cancels** the
coroutine inside `kb/index.py`, and `CancelledError` is a `BaseException`, so it slipped past that guard
and asyncio reported it as an internal error with a full traceback:

```
Exception in callback _index_session_file.<locals>._on_done() at bot_core/sessions.py:841
handle: <Handle _index_session_file.<locals>._on_done()>
Traceback (most recent call last): … CancelledError
```

one per session-file write, on every run where the embedding backend is unreachable — which buries the
line the guard exists to produce ("the file was not indexed, run `/reindex_kb`") in traceback noise, and
makes a healthy-degradation path look like a crash in the logs an operator is reading to diagnose
something else.

**The fix.** The callback names the cancellation: `Auto-index of session file notes.md was cancelled —
run /reindex_kb.`, and the loop's exception handler has nothing left to report. Verified in the rehearsal:
the same run now logs one line per file and contains no `Exception in callback`.

Tests: 2 in `TestSessionFileIndexingNeverRaises` — the cancelled one asserts **the event loop's own
exception handler captured nothing** (it reproduces the exact production report, `{'message': 'Exception
in callback …', 'exception': CancelledError()}`, on the pre-fix code), the other pins the pre-existing
normal-exception guard, which until now had no coverage.

---

## Decisions made while unattended

1. **`_adopt_existing_dir` over clone-into-temp-then-move-`.git`.** Chosen on measurement (see §8):
   `checkout` overwrites the local file with the remote's copy, and in this vault the local file is the
   newer session note. Recorded as the rejected alternative in the code comment.
2. **Refuse rather than guess a vault branch.** `return names[0]` was a working behaviour with a real
   failure mode (the wrong branch's material entering the knowledge base). Refusing is a *worse*
   user experience in the rare case and a *safer* one, and the error names the candidates. If the
   vault's real branch is a non-`main`/`master` name and its `HEAD` is broken, the fix is on the remote
   side and the error says so.
3. **`campaign_sync` pushing unpushed commits** (§8) widens what the bot pushes: previously only a
   dirty worktree caused a push. A commit that was already local and already meant to be pushed now
   goes out. This is the behaviour the log line and the docstring promised before.
4. **Highlight images become part of the vault's pushed content** (§11). Chosen because the vault
   already tracks 25 images in that folder and because `notes.md` (which is pushed) references them;
   the alternative — moving highlights inside the session folder — changes the layout the user sees in
   Obsidian, and the alternative — leaving them unpushed — is the defect.
5. **Coverage floors.** `P5_sessions` 86.1 → **87.7**, all five files up. `turn_logger` is at 100.0
   because its four "never break the turn" guards existed but had no coverage at all.
6. **Live Checkpoint 2 is prepared, not run** (`docs/internal/quality/P5_live_checkpoint.md`): the
   sandbox cannot reach Docker or the host bot (AGENTS.md), so the Discord-side half needs a run on the
   host. The offline rehearsal covers everything the host run would cover **except** real Discord
   delivery, real GPU switching and the real model's summary quality.
7. **qa/p5-sessions was merged into `refactor/quality-sweep`** by fast-forward, the same unattended
   decision recorded for P3/P4 (reversible with `git push --force-with-lease`).
8. **§12 was fixed rather than reported.** It is a log-shape defect with no functional loss, found only
   in a real run, and the fix is four lines plus a test — the kind of finding that disappears if it is
   left as "noise from the rehearsal". `spawn_tracked_task`'s own done-handler already checks
   `task.cancelled()` first, so the correction is local to this callback and not a change to the shared
   helper (P1's file, left untouched).

## What is deliberately not fixed here

- **`sessions.py` is 1773 lines.** It is one module holding the store, the notes rendering, the
  document policy, the reminder queue, the vault-file embedding and the end guard. Splitting it is a
  package decision (P12), not a defect fix; §10 was the cheap part of it — the boundary is now
  enforced by a test even while the module stays whole.
- **`/end_session`'s two AI calls are still sequential.** The recap and the merged-log merge wait for
  each other even though only the recap feeds the reply. Running them concurrently would put two
  requests on one backend and one process-wide AI slot (`AI_MAX_CONCURRENCY`); it is a throughput
  question for the AI package, not a correctness one.
- **No test drives a real Discord post or a real GPU window.** That is what Live Checkpoint 2 is for.
- **Highlight selection quality** (which moments the model picks, what the images actually contain) is
  the image pipeline's subject (`docs/internal/IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md`), not this
  package's.
