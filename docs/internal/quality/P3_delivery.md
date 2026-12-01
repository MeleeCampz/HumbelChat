# P3 — delivery + persistence layer (sweep step 4)

Branch `qa/p3-delivery`, cut from the sweep trunk after `qa/p2-config`.
Files: `bot_core/channel_delivery.py` (313 → 425 LOC), `bot_core/reminders.py` (409 → 526),
`bot_core/perms_report.py` (340 → 351), `bot_core/history.py` (182 → 258), `main.py` (3 lines of wiring).
23 new tests (`tests/test_channel_delivery.py`, `tests/test_reminders.py`,
`tests/test_history_persistence.py`, `tests/test_botperms.py`), **22 of which fail against the
pre-fix code** — verified by stashing the five production files and re-running (the 23rd is a
"the good path still works" guard and passes on both arms).

**Gates.** `pytest` **1760 passed** (baseline gate: 1588) · coverage of the four package files
against their recorded floors:

| file | floor | now | Δ |
|---|---|---|---|
| `bot_core/channel_delivery.py` | 93.2 | **93.9** | +0.7 |
| `bot_core/history.py` | 84.5 | **86.2** | +1.7 |
| `bot_core/perms_report.py` | 89.4 | **89.5** | +0.1 |
| `bot_core/reminders.py` | 89.2 | **91.4** | +2.2 |

· repo-wide `ruff check .` unchanged at the baseline **31** errors, under the default rules and under
`--select E9,F` alike (they sit in the frozen image-pipeline files; the one error this package
introduced — `F821 Any` in `history.py` — was fixed inside the package before commit, and the four
production files plus the new test files are individually clean; `tests/test_botperms.py` keeps 2
pre-existing `F401` imports that are not this package's and were left alone rather than smuggled in) · `mypy bot_core commands kb utils config main.py`
**90 errors in 13 files → 89 in 12**: none of the four P3 files appears in the error list any
more · prod `except Exception` sites **185 → 182** · `getattr(` in the four files 28 → 29 (the
one addition is the guard in §1).

LOC went **up** by 316 across the package. That is deliberate and worth saying plainly: almost
all of it is the reason a handler exists or a boundary refuses, plus two validation layers. This
package's job was correctness of a delivery path, not shrinkage.

**Caveat carried from the baseline:** the sandbox runs **Python 3.14** while `pyproject.toml`
sets mypy `python_version = "3.12"` and the real dev env is the Windows `.venv`. Nothing here
depends on interpreter-version-specific typing, but the mypy delta should be re-run in the
`.venv` before the package is called strict-clean.

---

## 1. A channel that resolves is not a channel that can be posted to

`resolve_channel` returned whatever `bot.get_channel` / `bot.http.get_channel` handed back and
`send_to_channel` called `.send()` on it. Checked against the installed discord.py:

```
ForumChannel is GuildChannel subclass: True
ForumChannel has send(): False   |  Thread (a post) has send(): True
```

A forum or media **parent** is therefore a real guild channel with no message endpoint at all.
`/end_session` records the channel id the command ran in, so a session started from the forum
**list** hands the parent id to every background sender — session highlights
(`session_images.py:407` → `chan.send` at 258/283/371), next-session reminders, saved roll views.
The failure escaped a function whose documented contract is `ChannelNotDeliverableError` as a raw

```
AttributeError: 'ForumChannel' object has no attribute 'send'
```

so callers that catch the named error (`reminders._deliver_reminder`, `session_images`) fell into
their generic handler and logged *"ran into a problem (AttributeError)"* — a log line that names
nothing fixable — instead of the answer.

**Why the suite never saw it:** `tests/test_botperms.py`'s `FakeChannel` had no `send()` either.
The double was *more permissive than the library*, which is the same class of mistake as asserting
a method exists by calling it on a `MagicMock`. `FakeChannel` now models a messageable channel
(the way a `TextChannel`/`Thread`/`DMChannel` actually is), and the forum shape is a test of its own.

`resolve_channel` now refuses with the reason that can be acted on — *"the channel resolves to a
ForumChannel, which cannot hold messages … Run the command inside the post"* — and
`perms_report._verdict` separates the two failures that both land on `resolve_ok=False`: a channel
the bot cannot see (a permission fix helps) from a channel with no message endpoint (no permission
setting can help). Before, `/botperms` said **"✅ Background delivery works here"** about exactly
the channel shape where every background send was about to fail — a diagnostic answering its own
headline question wrongly.

Tests: `TestUnmessageableChannelNamed` (3) + `test_a_forum_parent_is_reported_undeliverable_not_healthy`.

## 2. The plain-channel fallback could not carry a long answer

`post_outside_interaction` — the fallback built *because* interaction tokens die — sent the whole
body as one message. A plain channel message has the same hard 2000-character ceiling as a
follow-up, and this is the delivery path for answers nobody typed into a box: a session recap, a
`/reindex_kb` report, a `/botperms` report. Over the limit Discord answers `400 Invalid Form Body`
and the finished answer is lost as a class. `commands/session_commands.py::_end_reply_text` already
*clips* at 1999 characters — the shape of a lost tail — and that clip exists because recaps do
overflow (SESSION_12's recap took 4 m 53 s to generate).

`message_parts()` splits, and the part counter is budgeted **inside** the limit for the same reason
`split_long_message` counts its header (the 2026-11-30 audit found three commands that sized a
chunk and then added a wrapper on top of it). A `file` rides on part 1 only, so an attachment is
never duplicated. A failure partway through now says how many parts already landed, because the
REST retry re-sends from part 1 and the channel will show a partial duplicate rather than a clean
retry — that fact used to be invisible.

The `/end_session` clip is left in place (P5 owns that file): with the surface able to split, P5's
open question is whether the recap should travel whole instead of being clipped at 1999.

Tests: `TestMessageParts` (4) — every part ≤ 2000 chars, no paragraph lost on reassembly, oversized
text reaches the channel as several messages, attachment sent exactly once.

## 3. `get_bot()` imported the entry script; that edge is gone

`get_bot`'s pass 3 was `import main`. That was the only edge in the runtime pointing from a library
module back into the entry script — the main ↔ `channel_delivery` cycle — **and the mechanism of the
incident the same docstring documents**: the 2026-08-28 "no bot object available", where a
mid-process re-import of `main.py` re-ran its module level and returned a fresh, never-logged-in
duplicate instead of the live client. The code carried the warning and the cause in the same function.

Now `main.py` declares the client the moment the object exists (`channel_delivery.register_bot(bot)`)
and `get_bot()` consults the registry first, under the existing usability rule (a client is a
delivery target once `bot.user` is set — *not* `is_ready()`, for the reason measured live in
2026-08-28 and recorded in the docstring). A registered-but-not-logged-in client is deliberately
**not** handed out: that would turn a clean "no bot" — which the reminder layer treats as transient
and retries in-session — into a doomed REST call against a client that has no session. Production
startup is unchanged: `python main.py` means the entry module IS `__main__`, and the startup-window
pass still trusts it without a login. Hosts that register nothing get `None` plus a log naming
`registered=0` and which modules were searched.

`main.py` also imports the package at module level instead of inside `_post_error_to_channel`.

Test guard worth keeping: `TestBotRegistration::test_no_library_module_imports_the_entry_module`
walks the AST of every `bot_core/*.py` and fails on `import main` / `from main import …`, so the
cycle cannot return as a one-line change.

## 4. The reminder store trusted its own file

`_load()` did `_reminders.update(raw)` with no shape check and `rearm_pending_reminders` read the
entries straight through:

```python
delay = max(int(info["fires_at"] - now), 0)
```

`data/reminders.json` is hand-editable and also carries entries written by older builds. One entry
missing `fires_at` — or holding a string, or a list — raised `KeyError`/`TypeError` out of
`on_ready`, and **no reminder was re-armed that boot, valid ones included**. The same raw entry
reaches `/reminders` formatting and the delete path.

`_validate_entry()` normalises at the load boundary and refuses loudly (a reminder the bot will not
arm is otherwise only findable in the log). Hand-typed numbers are accepted (`"1764000000.5"` is a
typo, `"soon"` is not a deadline); `bool` is rejected explicitly because `True` is an `int` in
Python and would otherwise arm a reminder for 1970. A top-level JSON array — what a truncated file
looks like — is rejected instead of iterated.

One field must **not** go through the same numeric helper, and that is a measurement rather than a
style choice: Discord snowflakes are ~1e18 and a double is exact only to 2^53 (~9e15), so coercing
`channel_id` through `float()` would silently rewrite the channel the reminder posts to. `int()` on
an int or a digit string is exact, so `channel_id` keeps its own path.

Tests: `TestStoreEntryValidation` (4).

## 5. The per-reminder lock was pruned while somebody was still standing on it

```python
if _deliver_locks.get(rid) is lock:      # old
    _deliver_locks.pop(rid, None)
```

This was a leak fix (one `asyncio.Lock` per reminder the process ever scheduled) that opened a worse
bug. With A delivering and B queued on the same lock, A finishing deleted the lock out from under
B; the next `_fire` for that reminder built a brand-new lock and started sending **beside B** —
two pings for one reminder at the same instant, which is exactly what the per-id lock exists to
prevent (a re-arm replacing a live task, a retry landing while a re-arm is in flight). Nothing in
the suite pinned the property, so nothing said which of the two behaviours was wanted.

A waiter count now travels with the lock, and the prune happens only when the last holder leaves.
The leak fix itself is kept — the leak was real.

Test: `TestDeliveryLockIsSharedState` measures the maximum number of concurrent sends for one
reminder id (must be 1) with A in flight, B queued, A finished, C arriving mid-B. The spin loop is
bounded on purpose: an unbounded `while …: await asyncio.sleep(0)` starves the very task it is
waiting for and hangs the suite — it did, once, in this test.

## 6. A cancelled retry looked like a completed one

`_schedule_retry`'s inner task caught `CancelledError`, logged it, and returned. Every other
background task here re-raises after logging (`utils/background_tasks`' typing loop, decided in P1
with the same reasoning); asyncio records the cancellation either way, but the swallow made
"cancelled" and "finished" indistinguishable to the done-callback and to the next re-arm.
Cancellation is routine here: `cancel_pending_tasks()` runs on shutdown and re-arm, and
`cancel_reminder()` cancels the task that owns the retry.

Test: `TestRetryCancellationContract` — a retry whose delivery raises `CancelledError` must end as a
cancelled task.

## 7. A corrupt history file could stop the bot from starting at all

`main.py:170` calls `load_persisted()` **at module level**, so an exception there is not a degraded
feature — it is a bot that never starts, with no command wired up. The loader guarded its JSON parse
but not the shape of what it parsed. Reproduced before the fix:

```
array file RAISES: AttributeError -> 'list' object has no attribute 'get'
message_count for a hand-edited channel: 11        # len("hand edited")
get_history(...) -> 'hand edited'                  # handed to the model as turns
then the AI path receives: {'role': None, 'content': 7}
```

`load_persisted` now never raises and validates what it loads: per-turn filtering (one bad turn
drops that turn), per-channel rejection (a container that is not a list drops that channel), per-guild
rejection, and a skipped active-character value that is not a name — each counted in the log, so a
silently-shrunk conversation is still findable. The malformed-key guards this file already had (the
DM `"None"` bug recorded in `_parse_id_key`) stay.

Also dropped: the write-only `_persist_warned` flag and the `except (ValueError)` parentheses that
set it.

Tests: `TestLoadIsNotALoadFailure` (5).

## 8. Two store handlers now name the failures they can mean

`reminders._save` → `(OSError, TypeError, ValueError)`; `reminders._load` → `(OSError, ValueError)`
(`JSONDecodeError` and `UnicodeDecodeError` are both `ValueError`). Anything else is a bug in this
module and raises instead of being logged as a storage warning. Repo-wide prod count 185 → 182.

The broad handlers left in `channel_delivery` and `perms_report` are **deliberate** and each carries
its reason comment: they sit on a delivery boundary where "never raise" is the feature
(`post_outside_interaction` is the last resort for an answer, and a helper that itself blows up is
how an answer gets lost twice). Cutting those needs the P9 reply surface, because what makes them
load-bearing is the callers' own handlers — see "Deferred".

---

## Deferred, with owners

| finding | why it is not fixed here | owner |
|---|---|---|
| The **96 send call sites** in `commands/` still use `interaction.followup.send` / `chan.send` directly | The surface primitives now exist (`message_parts`, `post_outside_interaction`, `ChannelNotDeliverableError`, `register_bot`). Migrating 96 call sites is the shared reply surface itself — doing it before the command layer is understood would mean rewriting it twice | P9 |
| `allowed_mentions` policy (a user-typed name echoed into a reply can ping) | A command-layer policy; `session_commands` already sanitises its one echo | P9 |
| `/end_session` clips its recap at 1999 instead of letting the surface split it | `commands/session_commands.py` is P5's file; the surface can now split, so the clip is a choice rather than a necessity | P5 |
| No re-entrancy guard for `/end_session` (a second call while the first runs) | recorded at checkpoint 1 so P5's guard has a live baseline | P5 |
| `history.set_active_char_key` / `get_active_char_key` silently no-op when `guild_id is None` (DMs) | Latent, not live: `/char` guards both paths at the call site (`character_commands.py:43,61`). Left alone rather than "fixed" into a signature change nothing needs yet | P5/P9 |
| `load_persisted` merges rather than replaces | Correct today (called once, at import). A second call after in-session writes would overwrite live history with stale disk values — a landmine for whoever adds a reload command | P5 |
| `_get_persist_path` re-reads the environment on every call when persistence is disabled (`_persist_path is None` means both "disabled" and "unresolved") | Measured: a wasted dict lookup per save, no behavioural cost. Fixing it means a second module flag that the test fixtures would then have to reset too | P13 (cosmetic) |
| The suite imports `main`, and `main.py:170` then reads the **real** `data/history.json` during test collection (seen in captured stdout: *"Loaded persisted history from /c/Repos/…/data/history.json (3 channel(s))"*) | A hermeticity defect in the test infrastructure, not in this package — the fixture that redirects the file runs per-test, after import | P12 |

## Corrections to my own earlier analysis

1. **"Resolved" was doing the work of "deliverable".** My own `post_outside_interaction` (written in
   the delivery-fix pass) checked for a missing `send` only on the *interaction's* channel object and
   fell back to REST for anything else. That guard was right about the interaction and blind about the
   object REST hands back — the forum-parent case in §1 is the blind half.
2. **A fake that is more permissive than the library hides the bug it should find.** `FakeChannel`
   had no `send()`, so every test of a "messageable channel" was really a test of a `MagicMock`.
3. **A leak fix can move a bug rather than remove it.** §5 is a `finally` that was written to stop a
   dict growing forever and silently turned a serialisation lock into a suggestion.
4. **Numeric coercion is not one helper.** The `channel_id`/float precision trap in §4 was found
   while writing the helper, not while reviewing it: the same coercion that is right for a deadline is
   wrong for a snowflake.

## Live checkpoint 1 — what this package adds

`docs/internal/quality/P3_live_checkpoint.md` covers the bot rebuild, `/end_session`,
`/generate_image --dry`, `/ocr` and `/reindex_kb`/`/sync_kb`. Added by this package:

```
/botperms channel:<a forum parent id>
/botperms channel:<a post (thread) inside that forum>
```

First must read *"Background delivery will fail in this channel … cannot hold messages"* with the
"run the command inside the post" fix; second must read a normal verdict. Then, after a restart:

```bash
docker compose logs --since 10m bot | grep -Ei "register_bot|dropped|malformed|not a snowflake|no bot found"
```

Expect nothing on a clean store. If a line appears it names the entry — that is §4 and §7 doing their
job, and it is the only place a dropped reminder or turn is visible.

## Decisions made while unattended

- One commit per defect rather than one per file, by splitting the package diff by hunk — a bisect
  should land on a defect, and three of these share a file.
- `message_parts` lives in the delivery layer, not in `utils/response_splitter`: the counter and the
  attachment rule are properties of *posting*, not of text.
- `/end_session`'s 1999-char clip was left in place (P5's file) instead of loosened here, so P5 decides
  clip-vs-split with the surface already able to split.
- `FakeChannel.send` was added to the double rather than exempting the old tests — the old assertions
  were passing on an unrealistic object, and "unrealistic" was the defect.
- No production behaviour was changed for forum parents beyond *refusing with a reason*: no automatic
  "post into the last thread instead" was invented, because guessing which post a recap belongs to is
  a campaign decision, not a delivery one.
