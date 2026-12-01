# P9 live checkpoint — the reply surface on the real bot

Everything in `P9_commands.md` was verified offline (66 tests in
`tests/test_p9_reply_surface.py`, plus the migrated pre-existing command suites).
These are the checks that need the host: a real Discord channel, a real mention
notification, a real interaction window, real permissions. Run them in a **scratch
channel** you can ping safely — several checks deliberately try to make the bot
ping people.

Setup (host):

```bash
docker compose up -d --build bot
docker compose logs -f bot | grep -E "channel_delivery|/image|kb_commands|perms" &   # keep a tail open
```

### 1. The mention policy is real, not just the escaping

In the scratch channel run each of these, and confirm **no notification arrives for
anyone** (ask one other member to watch their inbox — this is the part a unit test
cannot see):

```
/character name:<@<a-real-user-id>> action:look
/character name:Colum action:@everyone
/botperms channel:@everyone
/remind_next_session reminder:"finish the tunnel @everyone" hours:1
/ai prompt:"who is <@<a-real-user-id>>?"
```

Expected: the text is echoed back **readable but broken** (`<​@123…>` — a zero-width
space inside the bracket), and Discord renders it as plain text. If a user gets
pinged by any of these, §B is not fixed in production — check the container is
running this branch (`docker compose logs bot | head -5` for the build id).

### 2. A file named after a ping

Drop into the channel (no slash command — the message-attachment upload path):

```
@everyone.md      # contents: a sentence, any contents
```

Expected reply: `Upload rejected: … "@everyone.md" …` with **no** server ping, and
the name visible inside quotes. Before the fix that reply was the ping. Then upload
a file whose name is 255 characters long and confirm the "too large" answer arrives
at all (§C: the notice about an oversized file used to be oversized).

### 3. A long answer, first page present

Make a long history (20+ `/ai` exchanges in one channel) and run `/summarize`.
Expected: several messages, each **under 2 000 characters**, the **first** one
starting `📄 **Summary** (…)(part 1):`, and the last one finishing the text — no
message missing, no `400 Invalid Form Body` in the log tail. Repeat with `/translate`
on a long pasted text (`/translate text:<6 000 characters>`).

`/ocr` on a real image whose scan lands near 1 980 characters: exactly **one**
message, header present, **no** `[1/1]` counter (§G: a reply that needs no split is
not numbered).

### 4. `/reindex_kb` when the report is longer than one message

Point it at the real KB folder (or a copy with a few hundred files) so the report
exceeds 1 985 characters. Expected: the progress message is edited to part 1, the
rest arrive as follow-ups, and **the log contains no "truncated, full details in
log" line** (§H — that line was the only view of the report before). If the fan-out
cap is reached you should see the logged line naming the dropped content, which is
the difference between a cap and a silent loss.

### 5. `/sync` with an option at Discord's own limit

```
/sync subfolder:<6 000 characters>
```

Expected: the command **answers** (a clamp plus the refusal), and the log tail has
no `Invalid Form Body`. Before the fix the refusal of the too-long option was
itself too long to send, so the user saw nothing.

### 6. A failed `/image` still says it failed

Two-part check, both in the scratch channel:

**6a — the last-resort edit.** Start a `/image`, and while the "🖌️ Painting…"
placeholder is visible, remove the bot's **Send Messages** permission on that
channel (keep **Manage Messages**). Expected: the finished/failed answer cannot be
posted, and the placeholder is **edited** into the failure notice; the log shows

```
/image: the failure notice was written onto the progress message instead
```

Restore the permission afterwards. Before the fix this path raised `NotFound` and
the placeholder was deleted with nothing in its place.

**6b — the window actually expires.** Force a long command: set
`IMAGE_REWRITE_LOOKUP_WAIT_S=900` and `IMAGE_REWRITE_AGENT_BUDGET_SECONDS=600`,
start one `/image` that paints, then immediately start a second one whose prompt
needs a vault lookup. The second command should sit in

```
📖 Waiting for the image now painting to finish — …
```

long enough to pass 15 minutes (or fail while waiting). Expected: whatever happens,
the channel ends with a **notice** — either an ordinary channel message or an edited
progress message — never an empty gap where the placeholder was.

### 7. `/botperms` failure wording

Break the command's own definitions temporarily (comment out a `@app_commands`
registration in a scratch copy and reload), then run any `/botperms` variant.
Expected in the reply: the clamped complaint about the command tree; expected in
the log: the whole text. Expected **not** to appear anywhere in the reply: a
traceback, a request body, or a token. Same probe on `/ai stop` in a channel with no
running generation — it must say there is nothing to stop rather than claim a stop.

### 8. Nothing regressed in the commands this package rewrote

The pre-existing suites are the cheap version of this, but on the live bot confirm
the answers a player recognises: `/help`, `/character list`, `/clear_history`,
`/session_notes`, `/list_kb_docs` (root and a subfolder), `/item_search`,
`/roll_items`. Each should read as it did before P9 — the package moved **how** they
are sent, not **what** they say. If an answer is missing a part it had, that is a
§A/§H regression, not a feature.
