# P10 live checkpoint — main lifecycle on the host

Nine checks that cannot be made hermetically: they need the gateway, the volume, a real
Discord client, or a process that can be killed. Run them on the host against the running
bot (`docker compose`), in a scratch channel where pings are visible.

Everything here is read-only except checks 3, 7 and 8, which touch config; each says what
to put back.

---

## 1. The bot-wide mention policy (P10 §A)

**Why**: `bot.allowed_mentions` used to be `None`, so every send that did not go through
`bot_core.channel_delivery` — a `Message.reply`, a `Messageable.send`, an interaction
follow-up — inherited Discord's "everything in the text pings" default.

**Do**: confirm the process-level policy, then trigger a path that bypasses the delivery
layer.

```bash
docker compose exec bot python -c "
import main
print('policy:', main.bot.allowed_mentions)
print('same object as delivery layer:',
      main.bot.allowed_mentions is main.channel_delivery.DEFAULT_ALLOWED_MENTIONS)
"
```

Then in Discord: give a test account the nickname `<@YOUR_OWN_USER_ID>` and run a command
that is *guaranteed* to fail (e.g. `/session_info` with no active session, twice, so the
fallback post fires).

**Expect**: `policy: AllowedMentions(everyone=False, users=False, roles=False,
replied_user=False)`; and in the channel the error post shows `<@​…>` with an invisible
character between `<` and `@`, and **nobody is pinged**. A green ping here means the bot's
policy is not installed.

## 2. A sync lock left by a killed process is reclaimed (P10 §C)

**Why**: `SIGKILL`/OOM skips the `finally` that deletes `.commands_sync.lock`, and every
later start used to log "another process is syncing" and never register commands again.

**Do**:

```bash
docker compose stop bot
docker compose run --rm bot sh -c 'echo 999999 > /app/.commands_sync.lock; ls -l /app/.commands_sync.lock'
docker compose up -d bot
docker compose logs -f bot 2>&1 | grep -m3 -E "Reclaiming the command-sync lock|Syncing slash commands|Command set unchanged"
```

**Expect**: `Reclaiming the command-sync lock left behind by a dead process (PID 999999 is
not a running process).` followed by a real sync, and the lock file gone:

```bash
docker compose exec bot sh -c 'ls -l /app/.commands_sync.lock 2>&1'   # No such file
```

Open Discord afterwards: the slash-command list is complete (28 commands). If the lock were
still honoured, the log would say "Command sync already in progress" and the menu would
keep whatever Discord already had.

## 3. An option change triggers a re-sync (P10 §B)

**Why**: the old fingerprint hashed `name:description`, so changing an *option* — renaming
it, adding a character to `/ai`'s choices, making it required — was invisible and Discord
kept the stale parameter list.

**Do**: edit one option name in `commands/registration.py` (`/roll_items`' `cr` →
`cr_test`), rebuild, watch the log, then put it back.

```bash
sed -i 's/name="cr"/name="cr_test"/' commands/registration.py
docker compose up -d --build bot
docker compose logs bot 2>&1 | grep -m2 -E "Syncing slash commands|Command set unchanged"
# revert
sed -i 's/name="cr_test"/name="cr"/' commands/registration.py
docker compose up -d --build bot
```

**Expect**: the first restart logs `Syncing slash commands (and purging stale
registrations)...`, the second logs it **again** (the reverted set differs from the
marker). The old code would have logged `Command set unchanged` for both. In Discord the
option label follows the code both times — that is the user-visible half.

## 4. A stale command in Discord's menu is named (P10 §D)

**Why**: `CommandNotFound` used to get the generic "That command failed" sentence.

**Do**: register a temporary command name in Discord's eyes and then remove it — simplest
is to run `/sync` after renaming a command in `commands/registration.py`, then pick the
**old** name from Discord's still-refreshing autocomplete.

**Expect**: an ephemeral reply naming it — ``⚠️ `/old_name` is not a command this bot has
any more — its entry in the menu is stale. An owner can run /sync to rebuild the list.``
A real failure (a command that exists but raises) still gets `⚠️ That command failed.
Please try again.` and the traceback in `logs/bot.log`.

## 5. Shutdown drains, and says what it could not (P10 §E)

**Why**: `on_shutdown` cancelled background tasks without awaiting any, so a half-finished
write looked identical to a finished one in the logs.

**Do**: start a contextual fill round (or a `/image` generation) and SIGTERM the container
mid-work:

```bash
docker compose exec bot sh -c 'touch /app/.fill_should_be_running'   # optional nudge
docker compose restart -t 30 bot
docker compose logs bot 2>&1 | grep -E "Bot shutting down|still running after|Bot shutdown complete"
```

**Expect**: either a clean `Bot shutdown complete` (every task landed inside
`BOT_SHUTDOWN_DRAIN_S`, default 5 s) or the loud version —

```
WARNING bot: Bot shutdown: 1 background task(s) still running after 5.0s of drain (contextual-fill) — the loop is closing now, so their work is unfinished.
```

Both are correct; the point is that the log says which. Silence after `Bot shutting down`
is the regression. To check the bound reacts to config:

```bash
BOT_SHUTDOWN_DRAIN_S=1 docker compose up -d bot   # the drain line must read 1.0s
```

## 6. Importing main is inert (P10 §G)

**Why**: the restore sequence ran at import time, so `import main` from a shell, a debug
REPL, or the test suite consumed `CHAT_HISTORY_RESET` and rewrote `data/history.json`.

**Do** (this is safe: the check *expects* the file not to change):

```bash
docker compose exec bot sh -c 'md5sum /app/data/history.json'
docker compose exec bot sh -c 'CHAT_HISTORY_RESET=clear python -c "import main" && md5sum /app/data/history.json'
docker compose exec bot sh -c 'md5sum /app/data/history.json'
```

**Expect**: three identical checksums, and the second command prints no
`Loaded persisted history` / `Loaded persisted session state` line. Then prove the reset
still works when it is *meant* to:

```bash
docker compose exec -e CHAT_HISTORY_RESET=clear bot sh -c 'python -c "import main; main.bootstrap_state()"'
docker compose exec bot sh -c 'cat /app/data/history.json'    # now {"history": {}}
```

Restart the bot normally afterwards (`docker compose restart bot`).

## 7. A rejected `BOT_DISCORD_LOG_LEVEL` is loud (P10 §I)

**Do**:

```bash
BOT_DISCORD_LOG_LEVEL=infd docker compose up -d --force-recreate bot
docker compose logs bot 2>&1 | grep -m1 "is not a logging level"
BOT_DISCORD_LOG_LEVEL=debug docker compose up -d --force-recreate bot
docker compose logs bot 2>&1 | grep -c "\[DEBUG\] discord"
```

**Expect**: the first produces

```
WARNING bot: BOT_DISCORD_LOG_LEVEL='infd' is not a logging level (DEBUG/INFO/WARNING/...); using INFO for the discord.py logger.
```

and the second produces discord.py library DEBUG lines (a non-zero count). Put the value
back afterwards. Before P10 §I the first command produced nothing at all — the typo and
the default were indistinguishable.

## 8. The restructure did not change what users see (R1)

**Do**:

```bash
docker compose exec bot python -c "
import main
cmds = sorted(c.name for c in main.bot.tree.get_commands())
print(len(cmds)); print(cmds)
ai = next(c for c in main.bot.tree.get_commands() if c.name == 'ai')
print([p.name for p in ai.parameters])
print([c.name for c in (next(p for p in ai.parameters if p.name=='character').choices or [])])
"
```

**Expect**: 28 commands, the same names as before the move, `/ai` still carries
`message` + `character`, and the character list matches the roster (the choices are built
after `load_characters()`, through `get_character_choices()` — the import-by-value trap
`tests/test_bot_startup.py` exists for). Then in Discord: `/help`, `/roll_items`, `/ai` with
the character picker, and `/session_notes` all behave as before.

## 9. The fill loop still fills (R2)

**Why**: the contextual sidecar worker moved to `bot_core/contextual_fill.py`, and it is
the one background task whose failure mode is silence.

**Do**:

```bash
docker compose logs bot 2>&1 | grep -m5 -E "Contextual fill round|Contextual sidecar worker failed|covers [0-9]+/[0-9]+"
docker compose exec bot python -c "
from bot_core.contextual_fill import fill_heartbeat_path
print(fill_heartbeat_path())"
```

**Expect**: a `Contextual fill round: …` line (or, on a complete index, no line at all —
which is the designed quiet path), no `Contextual sidecar worker failed`, and the heartbeat
path identical to the one `scripts/contextual_reindex.py` writes. If the operator runs the
offline script while the bot is up, the bot must yield: the round log reads nothing for the
duration, and the script finishes without a `fill_heartbeat` fight.

---

## Cross-package regression (do these too, they share this surface)

* **P8**: `/roll_items cr=1/8` still renders ≤25 buttons with the footer naming any cut.
* **P9**: `/summarize` on a long URL still splits inside 2000 chars; `/upload_kb` with a
  >`KB_INDEX_MAX_FILE_BYTES` file is refused with a readable sentence.
* **P4**: `/ai` with the backend down still answers with the taxonomy sentence and
  `/ai_stop` still cancels — the error handler moved, the taxonomy did not.
