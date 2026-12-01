# P10 — Main lifecycle package

Scope: `main.py`, `bot_core/__init__.py`, `bot_core/command_sync.py`. Branch
`qa/p10-main`, 11 commits off `refactor/quality-sweep` (`c8c3f1d`).

Why this package is shaped differently from the others: almost every defect here was
a *placement* defect, not a wrong computation. The entry point had grown a second
program — 347 lines of command handlers, 242 lines of a background maintenance loop,
140 lines of error-report policy — and the behaviours inside it were mostly correct.
So P10 spends seven commits moving code to where its owner can find it, and four
fixing what the move exposed: things that were invisible while they were 700 lines
down the same file as the `Bot` object.

---

## Findings and fixes

### §A — the bot had no mention policy of its own (`d0cddf4`)

`bot.allowed_mentions` was never set, so it was `None`. `AllowedMentions()` is the
default for sends **that go through `bot_core.channel_delivery`** (P9 §B) —
`send_to_channel`, `post_outside_interaction`, `reply_to_interaction` pass it
explicitly. Every other path inherited `None` from `Client._get_http():415` →
`HTTPClient.request():653`, and Discord treats "no policy" as "mentions are allowed".

Measured against the installed tree (a `commands.Bot` with no policy, one send through
the delivery layer, one bare `Message.send`, one `Message.reply`, one
`interaction.followup.send`, `validate_file_hierarchy=True` to skip the network):

```
bot.allowed_mentions        None
channel_delivery default    AllowedMentions(everyone=False, users=False, roles=False, replied_user=False)
delivery-layer send         AllowedMentions(everyone=False, users=False, roles=False, replied_user=False)
bare Message.send           AllowedMentions(everyone=True, users=True, roles=True, replied_user=True)
Message.reply               AllowedMentions(everyone=True, users=True, roles=True, replied_user=True)
followup.send               AllowedMentions(everyone=True, users=True, roles=True, replied_user=True)
```

P8 escaped user text before it reached a message, so nothing *today* injects a
mention on those paths. That is a property of the call sites, not of the client: the
client would have relayed `<@123>` or `@everyone` from any of them.

**Fix**: `commands.Bot(..., allowed_mentions=channel_delivery.DEFAULT_ALLOWED_MENTIONS)`
— the same object the delivery layer uses, so there is one policy in the process.
Test: `TestBotMentionPolicy` (the bot-wide policy *is* the delivery-layer object; a
bare `Message.send` through the real HTTP stack no longer pings).

### §B — a command fingerprint that missed options (`4ff4e60`)

`_command_fingerprint` hashed `name:description` plus the tree signature. A real
change to a command's **options** produced no fingerprint change, so the startup gate
skipped `tree.sync()` and Discord kept the stale parameter list. Verified with the
library's own `Command.signature()`: two commands identical in name and description,
differing only in an option (`note` → `note_text`, a `channel_type`, a choice), hashed
identically.

**Fix**: `_command_signature(command)` hashes each parameter's name, type, required
flag, description, `choices`, `max_value`/`min_value` and `channel_types`, then
combines them with the tree signature. `_command_fingerprint` remains as a thin
wrapper so anything that calls it still works.
Test: `TestCommandSignature` (renaming an option changes the fingerprint; so do a
choice, a required flip and a channel type; the old function demonstrably did not).

### §C — a sync lock left by a dead process blocked every later sync (`4ff4e60`)

`_ensure_commands_synced` wrote `.commands_sync.lock` with the PID and removed it in
`finally`. `SIGKILL`/OOM means no `finally`: the lock survives, the next process sees
it, logs "another process is syncing" and **never syncs commands again** — until
someone deletes a dotfile in a volume.

**Fix**: `_sync_lock_owner` reads the PID and treats a lock as stale unless the PID
parses, is positive, and is alive (repo rule from `bot_core/ai_runs.py::_pid_alive`:
`pid == 0` is never a process; an unreadable or empty lock counts as dead). A stale
lock is removed and the sync proceeds.
Tests: `TestSyncLockStale` (dead PID → reclaimed; empty lock → reclaimed; live PID →
respected, and the *other* process's lock is never deleted). The existing
`TestCommandSyncLock` covers the happy path and the `finally` release.

### §D — a stale command path answered with the generic failure sentence (`159b153`)

`CommandNotFound` (a user typed `/roll-intem`, or Discord kept a command the code
deleted) fell into the catch-all and the user read "⚠️ That command failed. Try
again." — which is not actionable, and the log line said only "Command not found".

**Fix**: a branch before the generic path names the command
(`⚠️ `/xyz` is not a command this bot has registered — it may have been renamed or
removed; run `/sync` to refresh the command list.`), ephemeral, and `log.info` rather
than `log.warning` (a typo is not an incident).
Test: `TestCommandNotFound` names the command in the reply and asserts the generic
sentence is unchanged for a real failure.

### §E — shutdown cancelled background work and never waited for it (`542a46e`)

`on_shutdown` cancelled every tracked task and did **not await** any of them. A task
stranded at a cancellation checkpoint finishes no work, and nothing was said: the
process exited with background writes half-done and no record of which tasks were
mid-flight. (The sibling `_cancel_ai_turn_tasks` *does* await — but its own comment
warns that only tasks already at a checkpoint are guaranteed to finish.)

**Fix**: collect the cancelled tasks and `asyncio.wait(..., timeout=BOT_SHUTDOWN_DRAIN_S)`
(new setting, default 5 s), then log each straggler by name. Cancellation is still not
a guarantee — it is a bounded attempt plus a report, which is what a shutdown hook can
honestly do.
Tests: `TestShutdownDrain` — a task that dies cleanly, a task blocked in
`shield`+`sleep` (never finishes → named in the log, shutdown still completes inside
the bound), and the drain bound being a real timeout rather than a bare gather.

### §F — two `_chat_history` dicts (`67faebf`)

`bot_core/__init__.py` carried its own `_chat_history: dict[str, list]` with
`get_chat_history` / `add_user_message` / `trim_history`, importing `trim_history`
from `bot_core.history` under the alias `_trim_history_in_place`. Nothing in the tree
read the shadow dict: the live registry is `bot_core/history.py`'s module global
(which `_load_chat_history()` rebinds at startup — exactly the import-by-value trap the
alias exists for). Two dicts, one of them frozen empty, is a bug waiting for someone to
import the wrong one.

**Fix**: delete the shadow dict and its three functions. `bot_core.history` is the one
registry.
Test: `TestOneHistoryRegistry` — `bot_core` exposes no `_chat_history`, its
`get_chat_history` is literally `bot_core.history.get_chat_history`, and a message
added through `bot_core` is visible through `bot_core.history` (which the shadow dict
made impossible).

### §G — importing `main` restored — or wiped — live state (`01fe79a`)

At **module import time** main ran `_load_chat_history()`, `restore_history_from_db()`
and `load_sessions()`. The effect: `import main` from a REPL, a test, or a script could
truncate `data/history.json` to `CHAT_HISTORY_MAX` or clear it entirely when
`CHAT_HISTORY_RESET` is set. The import also did I/O (SQLite reads) before any event
loop existed.

**Fix**: `bootstrap_state()` holds the restore sequence and `run_bot()` calls it before
the log banner and before `bot.run()`. Importing main is now side-effect-free with
respect to stored state. The two `load_persisted` calls keep their own documented "NEVER
raises" contract (P3 wrote that guarantee into `bot_core.history`); the **reset** is the
one call there that writes to disk, so it is wrapped — a wipe that fails on a full volume
is logged with its traceback and startup continues, instead of the bot refusing to start
because a cleanup step failed. Rehearsal §G proved the original defect against the real
file (`CHAT_HISTORY_RESET=clear` plus `import main` rewrote `data/history.json`) and the
guard by making the wipe raise `OSError(ENOSPC)`.
Tests: `TestBootstrapState` (importing main performs no restore; `bootstrap_state` runs
both restores; a failing wipe still loads session state and reports the cause).

### §H — the last-resort error post relayed the invoking user's display name (`159b153`)

`_post_error_to_channel` interpolated `interaction.user.display_name` into a public
channel message. Display names are user-controlled text, and P8 §M established that
`escape_mentions` alone does not stop `<@id>` / `<#id>`. A name of
`<@123456789> Humbel` pinged that user in the error post. Verified end-to-end through
the real handler with a 50027 (dead webhook) forcing the fallback: the raw name went
into the channel, escaped form in `allowed_mentions` (P9 §B) but *unescaped in the
body*, which is what Discord parses.

**Fix**: the whole reply is built with `channel_delivery.echo()` (escape + clamp to
1800) — display name and command path both.
Test: `TestErrorPostEscapesUserText` (the mention is neutralised; the post still names
the command and the user, which is the point of it).

### §I — a typo in `BOT_DISCORD_LOG_LEVEL` silenced the whole idea (`810630c`)

`getattr(logging, env_value.upper(), logging.INFO)` accepted anything: `infd`, `INFO`,
`deburg` all produced INFO with no word said, so an operator who set DEBUG and saw
nothing had no clue the name was misspelled. The variable is read in exactly one place —
`_configure_discord_logger`, which P3 #34 had already made the single site that honours
it in both file-logging and console-only modes — so the check belongs there.

**Fix**: the resolved attribute must be an `int`, otherwise INFO is used and the
rejection is logged naming the value:
`BOT_DISCORD_LOG_LEVEL='infd' is not a logging level (DEBUG/INFO/WARNING/...); using INFO
for the discord.py logger.` The `isinstance(..., int)` test is not decoration —
`getattr(logging, "getLogger", None)` returns a *function*, and `Logger.setLevel` accepts
anything, so a wrong-value typo would have stored nonsense as the level.
Test: `TestDiscordLogLevel` (after the typo the discord logger really is INFO and the
rejection names `infd`); rehearsal §I adds the `getLogger` case.

---

## The restructure (three commits)

`main.py` was 1483 lines: ~245 wiring/handlers/lifecycle, 347 command delegation, 242
contextual-fill loop, 140 error-report policy, 73 command-sync, 49 startup guards.

The delegation pattern was defended in a comment as *lazy imports that avoid a circular
import at module load*. Checked against the tree: **no module under `commands/`,
`bot_core/`, `kb/`, `utils/` or `config/` imports `main`** — `bot_core/channel_delivery.py`
says so in two places — so there was no cycle. What the pattern actually bought: the
command a user invoked was the first time the process loaded its handler module (an
import error arrived as "⚠️ That command failed" instead of a startup failure), and the
entry point was the only place to read to know what the bot offers.

| Move | New home | Lines | Note |
|---|---|---:|---|
| 28 `@bot.tree.command` handlers | `commands/registration.py` | 347 → 424 | 28 function-level imports became module-level; `register_slash_commands(bot)` is the one wiring line |
| Contextual sidecar fill loop | `bot_core/contextual_fill.py` | 242 → 274 | heartbeat + 3 readiness gates + round loop; knobs no longer imported by main |
| Slash-command error handling | `bot_core/app_command_errors.py` | 140 → 173 | `_WEBHOOK_DEAD_CODES`, the dead-webhook test, the last-resort post, `install(bot)` |

`main.py` after P10: **753 lines**. Behaviour verified before and after: 28 commands on
`bot.tree` (name-for-name), the `/ai` character choices still built from
`get_character_choices()` **after** `load_characters()` (the import-by-value trap
`tests/test_bot_startup.py` exists for; it now asserts on the registered command's
choices instead of `main._CHAR_CHOICES`), the tree error handler still installed, and
the fill worker still spawned from `on_ready` by name (`contextual-fill`).

Two deliberate non-changes:

* **Logging stays on the `"bot"` logger** in both new modules. `main.py` sets
  `propagate=False` on it, so a child name (`bot.contextual_fill`) would deliver
  nothing to the handlers main configures — and the tests capture `logger="bot"` for
  the same reason. Said in each module's docstring so it is not "fixed" later.
* **No behaviour edits inside the moves.** If a move and a fix are the same commit, the
  bisect can't tell a regression from a relocation; the four fixes above are separate
  commits, each with its own tests.

---

## Coverage

Measured in the working tree (ignored `data/` present), `--cov-branch`, whole suite
green at every commit.

| File | Before (`c8c3f1d`) | After |
|---|---|---|
| `main.py` | 562 stmts, 157 miss (73%) | 337 stmts, 88 miss (73%) |
| `bot_core/__init__.py` | 5 / 0 (100%) | 4 / 0 (100%) |
| `bot_core/command_sync.py` | 56 / 8 (86%) | 56 / 8 (86%) |
| `commands/registration.py` | — (inside `main.py`) | 127 / 29 (77%) |
| `bot_core/contextual_fill.py` | — (inside `main.py`) | 106 / 3 (96%) |
| `bot_core/app_command_errors.py` | — (inside `main.py`) | 61 / 2 (96%) |
| **package** | **623 stmts, 165 miss (73.5%)** | **691 stmts, 130 miss (81.2%)** |

Package floor 73.5% → **81.2%**. Swept source total 88.7% → **88.9%**
(12906 stmts, 1439 missed). Test count 2115 → **2145** (+30).

The `main.py` line-rate did not move and that is the honest result: the untested
remainder is startup (`run_bot`, `_enforce_single_instance`, the log configuration) and
the Discord event handlers, which need a gateway rather than a unit test — that is what
`P10_live_checkpoint.md` is for.

`ruff check .` stays at the recorded baseline (30 findings: 15 F821, 9 F841, 6 F401 —
all in files this package did not touch). `mypy` was not re-run at package scope;
`main.py` is outside the repo's `check`, `bot_core` scope is unchanged.

---

## Deferred, with the reason

1. **`main.py`'s own event handlers** (`on_ready` 95 lines, `on_message`,
   `on_shutdown`) are still in the entry point. They are the adapter between discord.py's
   callbacks and `bot_core`, and unlike the three moved blocks they have no independent
   contract to move *to*. Splitting `on_ready` into a startup-orchestration module is
   worth doing when a P15 cross-cutting pass has evidence about ordering (what must be
   up before what); doing it now would be rearrangement without a measured reason.
2. **Startup guards** (`_pid_is_alive`, `_enforce_single_instance`, 49 lines) stayed:
   they are genuinely entry-point policy — the pidfile is about *this process*, and
   moving it to `bot_core` would make `bot_core` responsible for a question only the
   entry point can answer.
3. **`command_sync.py`** was fixed in place (a separate module already) rather than
   moved. Its 86% is the fingerprint/sync/lock paths; the uncovered part is the real
   `tree.sync()` call, which needs a gateway.
4. **A live two-instance test** (two containers on one volume → the second must refuse
   to start) is listed in the live checkpoint. It cannot be hermetic: it needs two
   processes on a shared volume.

---

## Verification

* `python3 -m pytest tests/ -q -p no:randomly` → **2145 passed** at the tip, and at every
  one of the 11 commits (the restructure commits each ran the whole suite).
* Pre-fix red run (`git stash` of the P10 fix commits, tests kept): 30 tests fail,
  15 fail on the restructure-side assertions only where a test reached into `main` for
  a moved name — each of §A–§I confirmed red against `c8c3f1d` before its fix.
* `import main` in a clean process: 28 commands registered, `bot.allowed_mentions` is
  the delivery-layer object, `bot.tree._dispatch_error` routes to
  `app_command_errors.on_app_command_error`.
* Offline rehearsal: `python3 scripts/qa_p10_main_rehearsal.py` → **48/48 checks** on the
  branch. Run against `c8c3f1d` it reports **2/13 with 11 open findings**, and the short
  check count is itself part of the evidence: §B, §R1, §D/§H and §E/§F/§G cannot be
  probed there at all, because `_command_signature`, `_sync_lock_owner`,
  `commands.registration`, `bot_core.app_command_errors` and `bootstrap_state` do not
  exist on the trunk. What it does reach there: `bot.allowed_mentions` is `None`, and §G
  shows `import main` consuming `CHAT_HISTORY_RESET=clear` against the real history file.
