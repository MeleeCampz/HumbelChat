# P8 — Items & Rolls (`bot_core/item_tables.py`, `item_state.py`, `roll_buttons.py`, `commands/item_commands.py`, `commands/roll_items_command.py`)

Sweep package 8 of 16 (`docs/internal/quality/PLAN.md`), branch
`qa/p8-items-rolls`, merged into `refactor/quality-sweep`.

**Files in scope:** the table layer that reads hand-edited CSVs, the consumption
state file, the roll-button layer, and the two commands that answer `/item_search`,
`/item_stats`, `/roll_items` and every button click.
**Also touched:** `bot_core/channel_delivery.py` — the reply-surface budgets the
commands had no place to read them from (§K–§M).

Everything below was **observed before it was fixed**: the findings come from
`scripts/qa_p8_items_rehearsal.py` (51 checks driving the real code against a
throwaway `ITEMS_DIR` and a stubbed interaction — no Discord, no network, no GPU)
plus a probe of the installed `discord.py`. Each finding has a regression test that
fails on the commit before its fix.

---

## Findings

### §A — a price cell that looks numeric but is not finite aborted the whole table

`_parse_price` ran `float()` on a cleaned cell. A CSV hand-edited to `nan`, `inf`
or `1e400` (a spreadsheet's idea of "big") raised `ValueError`/`OverflowError`
**out of `load_items`**, so one bad cell removed every item of that table from
every roll and every search — with a traceback in the logs and "no items found"
in the reply. A fractional price (`10.7`) raised too, although `price_gp` is an
`int` column by design.

**Fix:** non-finite and negative prices are dropped with a warning naming the
item and the cell; a fractional price truncates toward zero. A dropped price
never removes the row.
**Tests:** `TestPriceCellsNeverCrash` (3 tests, parametrized over 9 cells).

### §B — a table whose header is wrong is invisible, and the reply said the wrong thing

`load_items` required `name` in the header and raised `LookupError` — the same
error it raises for *no such table*. Consequences measured in the rehearsal:

- `/item_search table=weapons` answered **"No such item table 'weapons'. Available:
  gems"** about a table that exists with a typo'd header (`item_name`), sending
  the user to fix a filename that is spelled correctly.
- `/roll_items` reported **"No item tables found — run `/roll_items` once"** —
  blaming an empty directory for a malformed file.
- `known_rarities()` returned only what a *successful* load produced, so a table
  that failed silently narrowed the rarity vocabulary of the sample seeder.

**Fix:** `ItemTableError(LookupError)` — a distinct subclass for "this table exists
and is broken" — carrying the columns that *were* found. Named-table reads raise
it; the whole-directory scan skips that file with a warning and keeps going. The
commands answer "Item table problem — table 'weapons' has no 'name' column —
columns found: item_name, rarity."
**Kept as reported (deliberate):** a cross-table search over *only* broken tables
still says "No item tables found". It is true of the search, and a search is not
the place to audit every file the user did not ask about.
**Tests:** `TestMissingNameColumn` (5 tests, incl. `ItemTableError` is not confused
with a missing table, and a header-only file is not an error).

### §C — CR text a user pastes out of a stat block was rejected

`parse_cr` accepted `1/2` and `0.5` but not `½`, `⅓`, `1 1/2`, `1⁄2` — the forms
that survive a copy from a PDF or a D&D Beyond block. Each came back as
"Invalid Challenge Rating".

**Fix:** vulgar-fraction glyphs and mixed numbers are normalized before parsing;
junk stays junk (`1/0`, `-1`, `inf`, `1 x/2`, `1 1/2 3` all still raise).
**Tests:** `TestCrText` (7 accepted shapes + 5 rejected shapes, parametrized).

### §D — a tier row naming the same rarity twice rolled that pool twice

`cr_tiers.csv` `0,common:2-2;common:2-2` parsed happily and `roll_for_cr` sampled
the common pool twice, so a CR-0 roll returned 4 commons from a pool the tier
file said should give 2. `Item.name` is not `__hash__`-distinct, so nothing
noticed until the items repeated in the reply.

**Fix:** duplicate rarity pairs are rejected on load, the bad row is skipped with
a warning naming it, and a roll is checked for repeated items.
**Tests:** `TestTierRowIntegrity` (3 tests).

### §E — an unusable per-table tier file raised instead of falling back

`load_cr_tiers("gems")` preferred `gems_tiers.csv`; if that file existed but every
row was bad, it returned `[]` → `NoCrTiersError("no CR tiers configured")`, even
though a valid shared `cr_tiers.csv` was sitting in the same directory. A user who
half-edited a per-table curve lost rolls for that table entirely.

**Fix:** the shared curve is used when the per-table file yields nothing usable
(the fallback is logged); a *valid* per-table curve still wins; no curve at all
still raises.
**Tests:** `TestTierFallback` (3 tests).

### §F — two spellings of one table name, and the pool read one of them

The pool canonicalizes a table to the lowercased CSV stem everywhere it *reads*
(`release_item`, `reset`, `consumed_for`, the roll command's own table label) but
`toggle_item` wrote **the string it was handed**. `item_exclude`/`item_include` pass
the `table` option through unchanged, so:

```
/item_exclude Ruby  gems      → state key "gems"     (pool: gems ✓)
/item_exclude Ruby  Gems      → state key "Gems"     (pool: gems ✗)
```

and the reply still said "Marked **Ruby** as used (4 left)" while the next
`/roll_items` rolled Ruby again. A rehydrated button label likewise disagreed with
the state file. There was no public way to ask what the canonical key is.

**Fix:** `normalize_table()` is the one key helper (lowercase, strip, drop a `.csv`
suffix), used by every writer and reader; `consumed_for()` reads canonically so a
state file written by an older build still counts; `identity(item)` says a pool
item's key in one place. `encode_custom_id` / `decode_custom_id` / `build_view`
carry the same identity into the button path.
**Tests:** `TestPoolIdentityIsOneKey` (6 tests) + `TestStateKeysAreCanonical`.

### §G — a button click could rewrite a message's record with names no CSV row has

`custom_id` truncates at 100 characters. `_handle_toggle` preferred the *decoded
rendered buttons* over the message's own record when they existed, so a click on a
long-named item stored the truncated fragment as the item identity. The next
restart rehydrated the view from that record and rendered a button that toggled a
name no CSV row has — while the real item stayed consumed (or stayed available)
forever.

**Fix:** the canonical record wins; a click that is not among the recorded items is
*added* to them, never allowed to replace them, and the substitution is logged.
Truncated siblings are never used as identities.
**Tests:** `TestClickIdentityCannotRewriteRecord` (3 tests: record preserved,
truncated name never stored, a legitimate click still toggles).

### §H — the click path did its JSON I/O on the event loop

The command paths already hand `record_roll_message` to a thread (P3 §7's rule for
reply persistence). The click path was the one left behind: `_handle_toggle` read
and wrote `item_state`'s JSON and rewrote the records file **on the loop thread**,
so one slow disk on a mounted volume stalled every gateway heartbeat behind it. The
rehearsal prints the thread names; before the fix they were `MainThread`.

**Fix:** `_toggle_and_state()` does the toggle and the state read in one
`asyncio.to_thread` hop (the labels are then built from the state the toggle just
wrote, with no second read on the loop), and the records rewrite goes through
`_update_record_items()` off the loop. The View itself is still built on the loop
thread — a View built where no loop runs is never dispatched — which is why the
state travels as `consumed_override` rather than being re-read there.
**Tests:** `TestClickStateIOStaysOffTheLoop` (4 tests, incl. a failed edit rolling
the state back off the loop).

### §I — the 26th button raised inside a roll that had already worked

`discord.ui.View.add_item` raises `ValueError: maximum number of children exceeded`
on the 26th child (verified against the installed discord.py in a test).
`build_roll_view` built one button per rolled item, and `roll_items_command` built
the view **after** the roll succeeded — so a CR tier asking for 30 items answered
**"Item rolling failed unexpectedly"** about a roll that had worked, and a
`/item_search` over 30 matches answered the same.

**Fix:** `MAX_COMPONENTS = 25` is declared in `channel_delivery` next to the embed
numbers; `roll_buttons.cap_entries` applies it and logs the cut. Nothing is
silently dropped: the command decides what to say (§L).
**Tests:** `TestComponentCapIsDeclaredAndHonoured` (3 tests, one of which pins
discord.py's own refusal of the 26th child).

### §J — the record cap dropped the most recently refreshed message, silently

Button views survive restarts through a records file capped at 200 messages. Two
defects: the eviction order kept a re-recorded message at its **original** position
(a dict does not move a re-assigned key), so the message that had just been
refreshed was the first one dropped; and dropping records was silent, while it is
the bot's own bookkeeping (those messages lose their buttons after the next
restart).

**Fix:** `MAX_RECORDS` is public; re-recording moves a message to the fresh end of
the eviction queue; every drop is logged with the cap named.
**Tests:** `TestCapEnforced` (rewritten: a *stale* record is the one that goes, the
refreshed one stays) + the cap-recency check in the rehearsal.

### §K — a working search or roll was killed by Discord's embed limits

`/item_search` built one embed with up to 25 fields of up to 4000-character notes
and sent it. Discord caps an embed at 6000 characters total, a field value at
1024, a title at 256, 25 fields, 10 embeds and 20 MB per message. The HTTP 400
arrived as **"Item search failed unexpectedly"** — for a search that had worked —
and `/item_stats`' 25-table embed was one long-notes table away from the same
outcome. Nothing in the code said what any of these limits were.

**Fix:** `channel_delivery` now declares them (`EMBED_TITLE_CHARS`,
`EMBED_FIELD_NAME_CHARS`, `EMBED_FIELD_VALUE_CHARS`, `EMBED_MAX_FIELDS`,
`EMBED_TOTAL_CHARS`, `MAX_COMPONENTS`) with clamps that keep the ellipsis *inside*
the cap: `fit_text`, `clamp_field`, `clamp_with_tail` (never cuts the part the user
is meant to click — the `[Item page]` link survives a clamped note), and
`fit_fields`, which drops **whole** fields from the tail and returns the count so
the reply can say it. Long match sets are paginated into a second embed rather
than cut in half.
**Tests:** `TestReplySurfaceBudgets` (12 tests in `tests/test_channel_delivery.py`,
incl. one that pins discord.py's own component limit) + 19 in
`tests/test_item_commands_hardening.py`.

### §L — what a roll shows and what it gives buttons for were different lists

With §I in place a 75-item CR roll now sends everything in paginated embeds and
buttons for the first 25 — but the user could not tell which rows were clickable.

**Fix:** fields and buttons are built from the same entries; the footer names the
cut — measured live in the rehearsal:

```
CR 10 → tier (min CR 10): common ×25, rare ×25, uncommon ×25 — 75 items rolled,
50 without a button (Discord allows 25 per message)
```

A truncated match list likewise says "showing 6 of 9 matching items" rather than
passing off 6 as the whole answer.
**Tests:** `TestComponentCapIsDeclaredAndHonoured::test_a_roll_over_the_cap_shows_every_item_and_buttons_the_first_cut`
(rehearsal numbers: embeds `[25, 25, 25]`, buttons `[25, 0, 0]`).

### §M — echoed user text could carry a live mention

The commands defused mentions with `str.replace("@", "@")`, which only catches
`@everyone`/`@here`. A table named `@everyone_loot` came back as a live
`@everyone` in the reply title; a query containing a backtick closed its own inline
code span and left the mention after it live; and — found by a test that initially
looked like a false alarm — `discord.utils.escape_mentions` **does not escape the
bracketed forms**: the installed 2.7 rewrites `@everyone`, `@here`, `@!id`, `@&id`
and `@id`, but leaves `<@id>`, `<@&id>` and `<#id>` exactly as they were. A CSV row
named `<@123456789> Amulet` pinged that user on every search of that item.

**Fix:** `channel_delivery.safe_text()` = `escape_mentions` plus a zero-width space
between `<` and `@`/`#` (the same trick discord.py uses, applied where its pattern
does not look). It is used for every piece of text the bot did not write: queries,
table names, item names, notes, CR options, and error text that quotes an option
back. `@everyone` inside embed *fields* is still escaped — a field cannot ping, but
the token renders as a mention and reads like one.
**Tests:** `test_every_mention_shape_discord_parses_is_made_inert` (5 shapes, each
asserting the escaped text is the original once the zero-width space is removed) +
8 command-level mention tests.

---

## Verification

| Check | Before this package (1424e78) | After |
|---|---|---|
| Full suite | 1932 passed | **2045 passed**, 5 warnings |
| New P8 test files vs the baseline | **59 failed, 26 passed** | 88 passed |
| `tests/test_channel_delivery.py::TestReplySurfaceBudgets` at baseline | import error (the caps were not public) | 12 passed |
| `scripts/qa_p8_items_rehearsal.py` | reaches §6, dies at `item_state.consumed_for` (no such attribute), reports §1–§5 open | **51 / 51 checks pass** (was 52: P13 §G removed a permanently-green placeholder line) |
| Pre-existing items suite (`test_item_pool`, `test_roll_buttons`, `test_roll_items`) | 161 passed | 161 passed (1 test rewritten: see below) |
| Package coverage (7 files, 1248 statements) | 90.3% | **92.7%** |
| Repo-wide source coverage | 88.3% | 88.7% |
| `ruff check .` | 32 errors | **30 errors** — the 3 unused imports the new files brought in were removed, and replacing the code §F/§I touched took 2 pre-existing ones with it |
| `mypy` on the six P8 files | 8 errors printed, none in them | 10 errors printed, **none in the six P8 files** — all transitive (`kb/vector_db`, `kb/query_rewriter`, `kb/tools`, `bot_core/sessions`, `kb/retrievers`, `bot_core/ai_client`) and all pre-existing; the count differs only because these files import more of the tree |

Coverage per file (before → after): `item_tables` 97.3 → **97.4**, `item_state` 93.5
→ **94.0**, `roll_buttons` 88.3 → **90.7**, `item_search` 96.8 (unchanged),
`channel_delivery` 93.9 → **95.2**, `item_commands` 79.9 → **87.4**,
`roll_items_command` 88.6 → **90.6**.

**One pre-existing test was rewritten, not deleted.**
`tests/test_roll_buttons.py::TestCapEnforced` asserted `next(iter(cache)) == 1` —
that the *oldest* record was the one evicted. That is the behavior §J found wrong
(a re-recorded message stayed at its original position and was dropped first); the
test now records 200 messages, re-records the oldest, and asserts it survives as
the last eviction candidate. `tests/test_item_pool.py`'s `/item_stats` tests were
raised to the paginated reply shape (§K) without changing what they prove — one
embed per 25 tables, capped notes.

## Bisectability

Six commits, each green on the tests that exist at that commit (the items/delivery
surface: `test_item_pool`, `test_roll_buttons`, `test_roll_items`,
`test_item_tables_hardening`, the three new P8 files, `test_channel_delivery`):

| Commit | Findings | Surface |
|---|---|---|
| `726b4f1` | §A §B §C §D §E (`item_tables` + its tests + the three command handlers' new error answer) | 37 new |
| `879ac68` | §K §L §M as capabilities (`channel_delivery`: caps, clamps, `safe_text`) | 12 new |
| `a3ce957` | §F §G §H §I §J (`item_state`, `roll_buttons` + their tests) | 23 new |
| `a26499e` | §K §L §M wired into the commands (pagination, button cut, escaping) | 26 new |
| `3881e9a` | §C coverage: the parse branches the first round missed | 3 new |
| `c79a405` | the rehearsal script itself (own commit: no fix depends on it) | — |

Findings §K/§L/§M span two commits because the limits live in the delivery layer
and the decision about what to *say* lives in the command. A single-commit split
would have produced an intermediate state no caller had.

## Deliberately not fixed here

- **Item names are matched by substring, and `Item` has no id.** A rename in a CSV
  silently orphans that item's consumption mark. `item_state` keys on
  `(table, name)` because the tables have no stable identity — giving them one is a
  data-model decision for the backlog, not a P8 fix.
- **`build_view` still reads state through `item_state.load_state()`** when a caller
  does not pass `consumed_override`. The click path no longer does; `/item_search`
  and `/roll_items` read once per reply, which is the same class of I/O P3 §7
  settled for reminders and is left alone until a package owns the command paths.
- **`/item_search` has no relevance floor.** A single-character query returns up to
  25 rows ranked from a 0.8/0.6/0.5 substring ladder. Reported, not changed: the
  ranking is a product decision (the user chose these weights).
- **`Item.url` is echoed as a markdown link without scheme validation.** Reported:
  a hand-edited CSV is trusted input, and a `javascript:` URL in an embed link is a
  Discord-side problem, not a bot-side one — but it is a finding worth a decision.
