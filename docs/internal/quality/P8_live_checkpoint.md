# P8 live checkpoint — items & rolls on the real bot

Everything in `P8_items_rolls.md` was verified offline
(`scripts/qa_p8_items_rehearsal.py`, 51 checks — 52 before P13 §G dropped a permanently-green placeholder — plus 101 tests). These are the
checks that need the host: a real Discord message, the real `data/item_collection`
tables, and the real state files on the mounted volume. Run them on a scratch
channel; nothing here writes to the vault.

Setup (host):

```bash
docker compose up -d --build bot
docker compose logs -f bot | grep -E "item_tables|roll_buttons" &   # keep a tail open
```

### 1. `/roll_items` against a tier that wants more items than Discord gives buttons

Rehearsal expectation: 75 items → 3 embeds of 25 fields, buttons only on the first
message, footer reading

```
… 75 items rolled, 50 without a button (Discord allows 25 per message)
```

Before the fix the same request answered **"Item rolling failed unexpectedly"**.
If the live tables have no tier that wide, add one to a scratch table:

```
# data/items/qa_cr_tiers.csv
min_cr,rarities
10,common:25-25;uncommon:25-25;rare:25-25
```

then `/roll_items table=qa cr=10`. Also confirm: **rows 1–25 are clickable, rows
26–75 are visible and not** — that is §L, and it is the difference between a cap
and a lie.

### 2. `/item_search` with a long-notes item

Before the fix this was an HTTP 400 reported as "Item search failed unexpectedly".
Find (or invent) an item with a ~4000-character `notes` cell, search for it, and
check: the reply arrives; the field ends with `…` inside 1024 characters; the
`[Item page]` link is still there at the end of the clamped note (§K's
`clamp_with_tail`). Then search something with many matches and read the footer:
"…N more match(es) not shown (Discord embed size limit)" plus
"showing N of M matching items" — the numbers must add up to M.

### 3. A table with a bad header must be diagnosable

```bash
docker compose exec bot sh -c "printf 'item_name,rarity\nLongsword,common\n' > /app/data/items/qa_broken.csv"
```

`/item_search table=qa_broken` must answer

```
Item table problem — table 'qa_broken' has no 'name' column — columns found: item_name, rarity.
```

and a plain `/item_search longsword` (no table) must **not** mention `qa_broken` at
all — the broken file is skipped with a log line, and the log line must appear in
the tail you left open: `item_tables: skipping table qa_broken — …`. Remove the
file afterwards.

### 4. The state key is one key (§F)

On a table whose file is `Gems.csv`:

```
/item_exclude Ruby gems
/roll_items table=gems        → Ruby must not appear
/item_exclude Ruby Gems       → same answer, and STILL excluded on the next roll
/item_release Ruby gems
```

Before the fix the second spelling wrote a state key the pool never read while the
reply promised it was excluded. Check the state file directly between steps:

```bash
docker compose exec bot cat /app/data/items/.item_state.json
```

Every key in it must be a lowercase stem (`gems`, not `Gems`).

### 5. Buttons survive a restart with their real names (§G, §J)

`/roll_items` on a table containing a name longer than 100 characters (or add one
to a scratch table), click that item's button, then restart the bot and click the
rehydrated button on the same message. Expect: the same item toggles both times, no
"click for … is not among message …'s recorded items" warning, and the state file
holds the full name rather than the 100-character fragment.

Then check the eviction notice exists when it should. With more than 200 recorded
roll messages the log says

```
roll_buttons: dropped N button record(s) over the 200-record cap (…)
```

If your records file is smaller than the cap this line must NOT appear — a silent
drop here is the bug.

### 6. A click does not run its file I/O on the event loop (§H)

Click a roll button while the state file is slow (the volume is mounted from the
host). There is no clean measurement from Discord; what to look for is the absence
of gateway stalls: no `WebView`/heartbeat warnings in the log tail around a click,
and the ephemeral "✅ Marked as used" reply arriving while other channels keep
responding. The offline evidence is `TestClickStateIOStaysOffTheLoop` — this
checkpoint only confirms it did not break the click in the real path.

### 7. Mentions in echoed text are inert (§M)

```bash
docker compose exec bot sh -c "printf 'name,url,rarity,notes\n<@297672164079136768> Amulet,,common,x\n@everyone Bag,,common,y\n' > /app/data/items/qa_mentions.csv"
```

`/item_search Amulet` — the field name must render `<@…>` as text with **no ping**
to that user (watch the user's notifications, not just the message).
`/item_search everyone` must not ping `@everyone`. Type a query containing a
backtick and a mention (`zzz\` x\` @everyone`) and confirm the bot's own reply does
not ping. Delete the file afterwards.

### 8. What must NOT have changed

`/item_search` and `/item_stats` replies still show the same items as before the
package (same pools, same order) — the caps changed how much of a reply is *shown*,
not what is found. `/roll_items` with a normal tier still gives a button for every
rolled item, with the ↩️/🚫 labels reflecting the shared consumption state.
