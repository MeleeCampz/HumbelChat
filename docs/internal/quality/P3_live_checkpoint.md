# Live checkpoint 1 of 3 — delivery fixes on the real bot

Prepared for `qa/p1-utils` + `qa/p2-config` (both stacked on the sweep trunk
`refactor/quality-sweep` @ `c10e613`). Run on the **host** — the sandbox cannot reach Docker
(AGENTS.md: the bot, the RAG sidecars, gpu-switch and Unsloth Studio all live on the host).

Everything below is also covered by offline tests (`tests/test_session_commands.py`,
`tests/test_main_lifecycle.py`, `tests/test_channel_delivery.py`, `tests/test_response_splitter.py`,
`tests/test_embed_formatter.py`, `tests/test_utility_commands.py`, `tests/test_kb_commands.py`);
what a live run proves that doubles cannot is **Discord's own behaviour** — webhook-token
validity, chunk ordering, whether a follow-up is visible to everyone, and whether a fence
survives the channel.

## 0. Update the running bot

```bash
cd <repo>                       # the checkout that holds this branch
git fetch origin && git checkout qa/p2-config     # = qa/p1-utils + qa/p2-config, stacked in sweep order
docker compose up -d --build bot
docker compose ps bot
docker compose logs --since 1m bot | grep -Ei "config|persona|display name|reset"   # P2 startup warnings, expect none on a clean .env
```

`P2` deliberately does not change any effective value under a normal `.env`, so step 0 should
produce **no** new startup warnings. If one appears, it is a finding, not noise — it names the
variable.

## 1. `/end_session` — the original failure (401 / 50027)

Run it on a session with real material (a session with documents + notes; the SESSION_12 recap
took 4 m 53 s and the merge 15 m 26 s, which is what expired the token).

```
/end_session name:<something-descriptive>
```

Expected, in order:

1. A **public follow-up** appears within a couple of seconds ("…writing the recap…" style) —
   it must be visible to other members, not only to you.
2. Highlights are painted **before** the final text post (GPU switch to `image` mode happens
   while the follow-up is still fresh):
   `docker compose logs --since 10m bot | grep -Ei "gpu-switch|image mode|moment"`
3. The recap arrives as a **normal channel message** (not a webhook edit), even if the whole run
   passes 15 minutes.
4. No expired-token error anywhere:
   `docker compose logs --since 20m bot | grep -Ei "50027|10015|Invalid Webhook Token"` → empty.
5. If the recap post itself fails, the failure is **said** (a channel message naming the command
   and the user) instead of dying inside an ephemeral follow-up.

Known gap, deliberately not fixed here: a **second `/end_session` while the first is running**
still runs twice — the per-session in-flight guard is scheduled for P5 (`sessions.py`). Record
what happens (duplicate recap messages? duplicate images?) so P5's guard has a real baseline.

## 2. `/generate_image --dry` — oversized composed prompt

Needs a scene long enough to make the composed prompt exceed one Discord chunk
(> ~1900 chars after composition — 4+ named figures does it):

```
/generate_image dry:true prompt:<a scene naming 4+ party members, each with an action>
```

Expected: **one** message whose first line is the composed-prompt header and whose prompt body
is inside a code fence that is **closed** — no `--- Composed` header counted twice, no truncated
fence, no second message that lost its header. If the prompt needs more than one message, every
piece must carry its piece marker and the fence must stay balanced across the split.

## 3. `/ocr` — the 1901–1971 character band

Attach an image whose extracted text is roughly 1900–2000 characters (a dense page):

```
/ocr
```

Expected: the `🔍 Extracted text:` header is **present** even when the reply fits in one message,
and present in **every** piece when it splits. (P1 fixed exactly this band; before it the header
was dropped for one narrow range of lengths.)

## 4. `/reindex_kb` and `/sync_kb` — long reports

```
/reindex_kb
/sync_kb
```

Expected: `/reindex_kb`'s finished report lands as a normal channel message (the interaction
token may already be dead by then — that is the point of the change); `/sync_kb`'s per-category
name lists are capped (20 names per category) and the report is chunked without a failed send.

## 5. What to send back

For each checkpoint: what you saw (or a screenshot), plus

```bash
docker compose logs --since 30m bot > /tmp/bot.log
grep -Ei "50027|10015|Invalid Webhook|HTTPException|400 Bad Request|Chunk|too long" /tmp/bot.log
```

A checkpoint that cannot be reproduced on demand is still worth running once: the offline tests
already pin the code path, and the live run is what proves the *Discord-side* assumption
(15-minute window measured from interaction creation, `followup.send` valid right after
`defer()`, forum parents having no `send()`).

## 6. Added by P3 (delivery + persistence layer)

**A forum parent is named, not crashed on.** Two runs of the same command, in a forum:

```
/botperms channel:<the forum itself>
/botperms channel:<one post (thread) inside that forum>
```

Expected: the first says **"Background delivery will fail in this channel … cannot hold messages"**
and its fix line says to run the command **inside the post** — not "allow View Channel", because no
permission setting makes a forum parent deliverable. The second reads a normal verdict. Before P3 the
first read `✅ Background delivery works here`, which is the answer that this command exists to give.

Worth trying after that, in the same forum post: start a session, `/end_session` it, and check the
highlight posts land in the post rather than failing with `AttributeError` in the log:

```bash
docker compose logs --since 20m bot | grep -Ei "ForumChannel|cannot hold messages|AttributeError"
```

**The stores now say what they refused.** After a restart (no action needed to trigger this — it is a
log-visibility check):

```bash
docker compose logs --since 10m bot | grep -Ei "dropped|malformed|not a snowflake|expected an object|no bot found"
```

Expected on a healthy install: **nothing**. If a line appears, it names the reminder entry, the
history entry, or the file that was the wrong shape — which is the only place those are visible, and
the difference between "a reminder quietly never fired" and an operator being able to see why.

**The bot no longer needs `import main` to find itself.** A startup should show no
`get_bot(): no bot found` line. If it ever appears it will now read
`registered=0, cached modules=…`, which says whether main.py got as far as registering its client.
