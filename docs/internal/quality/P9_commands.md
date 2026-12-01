# P9 — Commands package (`commands/*.py`, with `bot_core/channel_delivery.py` as the layer they answer through)

Sweep package 9 of 16 (`docs/internal/quality/PLAN.md`), branch `qa/p9-commands`,
merged into `refactor/quality-sweep`.

**Files in scope:** every slash-command module — `/ai`, `/ai stop`, `/character`,
`/clear_history`, `/help`, `/botperms`, `/sync`, `/ocr`, `/summarize`,
`/translate`, and (already floored in P5/P6/P8/P11 but touched here) `/session_*`,
`/upload_kb`, `/reindex_kb`, `/list_kb_docs`, `/image`, `/item_search`,
`/roll_items`.
**Also touched:** `bot_core/channel_delivery.py` (the reply surface and the Discord
limits the commands had nowhere to read them from) and `bot_core/perms_report.py`
(its private 1900).

Everything below was **observed before it was fixed**. The findings come from two
probe scripts that drove the real handlers with a mocked interaction and asserted
on what the bot asked Discord to post (`/tmp/p9/probe.py`, `/tmp/p9/probe2.py`),
plus a read of the installed `discord.py` 2.7 to check what the library actually
does with `allowed_mentions`, `followup.send` and a 2001-character body. Each
finding has a regression test that fails on the commit before its fix.

---

## Findings

### §A — a reply that is split by hand overshoots, and the overshoot eats the FIRST page

`/summarize` and `/translate` each carried a private `MAX_LEN = 1900`, cut the body
at it, and then **prepended** a `[1/N] ` counter and a header on top of the cut.
The number they measured was never the number they sent. Measured against the real
handlers:

- a 59 100-character summary produced a first message of **2 023 characters** —
  Discord answers `400 Invalid Form Body` to the first part, so the beginning of a
  long answer is missing while its tail arrives;
- a 32 000-character translation produced **2 048**;
- 60 000 characters became **32 follow-ups** in one command with no cap on fan-out.

**Fix:** `cd.reply_to_interaction()` is the only way a command answers a slash
command now. It splits through `message_parts()`, which counts the `[i/n]` counter
**inside** the 2 000 (10 parts × `"[10/10]"` is 70 characters of budget, not a
rounding error), caps fan-out at `MAX_REPLY_PARTS`, says `ephemeral` on every part
(an interaction response is ephemeral by default; a fallback channel message is
not, and a split reply must not change who can see it), and when the 15-minute
interaction window has already closed it delivers as an ordinary channel message
instead of raising.
**Tests:** `TestReplyParts`, `TestReplyDelivery`, `TestCommandReplyShapes`,
`TestOcrReplyBudget`.

### §B — the bot has no mention policy, and every command echoes user text into a channel message

Nothing in the repo passed `allowed_mentions`, so Discord's default applies:
`@everyone`, `@here`, every role mention and every `<@id>` / `<@&id>` / `<#id>`
bracket form in any message the bot posts is **expanded**. `discord.utils.escape_mentions`
does not help for the bracket forms (it escapes `@everyone`/`@here` and role/user
mentions written as words, not the `<…>` tokens — checked against the installed
2.7 source). Measured, typing into a live handler:

| site | what the user typed | what the bot posted |
|---|---|---|
| `/character name` | `<@123456789>` | a live ping of that user |
| `/character action` | `@everyone` | a ping of the whole server |
| `/botperms channel` | `@everyone` (quoted back in the refusal) | a ping of the server |
| `/ai` unknown-character reply | `<@id>` in the name | a live ping |
| `/session_notes` (4 sites) | an attachment filename | whatever the filename contains |
| `/start_session` refusal | a session name in the way | a live ping |
| `/remind_next_session` confirmation | a reminder containing `@everyone` | a ping at queue time |
| `/upload_kb` (message-attachment path) | a file named `@everyone.md` | a ping inside the rejection |
| `/image size` | `<@id>` in an invalid size | a live ping |

**Fix:** two layers. `DEFAULT_ALLOWED_MENTIONS` (everyone/roles/users/replied_user
all False) is passed on every send path the delivery layer owns —
`send_to_channel`, the initial interaction response, every followup, the
webhook-fallback post — so a leaked mention cannot become a notification even if an
echo is missed. `cd.echo()` escapes text before it is put in a reply, including the
bracket forms, by breaking `<` from `@`/`#` with a zero-width space (the id stays
readable to a human, unreadable to Discord).
**Kept as reported:** `/botperms` still shows `channel.mention`. It is a link to a
channel, not a notification, and the policy denies the notification anyway; the
escape is applied to the text around it.
**Tests:** `TestMentionPolicy`, `TestEcho`, `TestCharacterEcho`,
`TestAiUnknownCharacter`, `TestSessionEchoSites`,
`tests/test_botperms.py` (+3), and the listing/upload paths in
`TestKbReportAndListing`.

### §C — an echo is never measured, so the refusal of a bad option is itself too long to send

Discord caps a slash-option string at 6 000 characters. Every command that quotes
an option back assumed the echo was short. Measured: a 6 000-character `/character
name` produced a **6 048-character** reply; a 6 000-character `/botperms` option
produced 6 045 (`{option!r}` adds the quotes); `/sync` quoted a subfolder option
the same way. The KB paths add their own shape: `/upload_kb` quoted the folder path
with the bot's **150 MB upload** constant (`_MAX_UPLOAD_MB`) in a reply about an
on-disk folder, and its "index cleared" line was 15 characters longer than the
1 985-character budget the report is trimmed to — so that line disappeared exactly
when the report was long enough to need trimming; a 255-character attachment name
(Discord allows 255) in a "too large" reply made a **291-character** message, and
the notice about an oversized file was itself oversized. `/summarize` echoed its URL
twice (the `UnsafeUrlError` sentence quotes it) and put a hand-truncated
`file_url[:80]` in the `src` line.

**Fix:** `cd.echo(value, limit=180)` — escape, then clamp — at every echo site;
`cd.fit_text` for the long report bodies; the KB reply budgets are read from
`cd.MAX_MESSAGE_CHARS`, and the 150 MB sentence states the limit once, in the
sentence. `/sync` keeps Discord's own complaint about this bot's command
definitions (an operator needs it) — clamped, escaped, logged whole.
**Tests:** `TestOneLengthRule::test_a_max_length_option_cannot_make_an_oversized_reply`,
`TestSyncCommandReport`, `TestKbReportAndListing`, `TestSummarizeUrlEcho`.

### §D — failure replies quote the exception, and a library exception quotes the request

`repr(e)` in `/botperms`, `{e}` in `/sync`, `{e}` in the `/image` OpenAI branch,
`{exc}` in the KB upload rejections. `discord.py`'s `HTTPException` text and the
OpenAI SDK's error text both **quote the request they were built from** — body,
headers, url. Probes: an `OpenAIError` built from `{'api_key': 'sekret'}` produced
a public reply containing `sekret`; a Discord `HTTPException` carrying
`{'token': 'sekret'}` produced a **private** reply containing the token, and the
test asserting the leak failed on the shipped line.

**Fix:** `cd.error_phrase(exc)` — a sentence from this repo's own exception classes
is shown in full (they are written for the reader); a foreign exception contributes
its **class name** only, and its full text goes to the log at WARNING.
`ERROR_PHRASE_CHARS = 160` bounds even our own sentences, because an error message
that echoes a 255-character filename is still an echo. Where the operator genuinely
needs detail, the handler logs it whole and shows the clamp.
**Tests:** `TestErrorPhrase`, `TestSyncCommandReport`,
`TestDownloadFailureDoesNotQuoteTransport`, `TestAiStopCommand`.

### §E — a failed `/image` deleted its own progress message and posted nothing

`/image` is the command whose window can die mid-command: a rewrite that waits on
the previous paint window (`IMAGE_REWRITE_LOOKUP_WAIT_S`) plus the queue behind
`_gen_lock` can spend the interaction's 15-minute webhook token. The **success**
path knows this and degrades to an ordinary channel message for the finished PNG.
The two **failure** paths did not: they called `followup.send` directly, which
raises `NotFound` on a dead token, and the exception escaped the handler **before
`await _cleanup()`** on the next line. Net effect for the user: the "🖌️ Painting…"
placeholder was deleted and nothing replaced it — silence about a failure that was
sitting in the log.

**Fix:** `_fail()` — deliver first, retire the placeholder only once something
landed. Tier 1 `cd.reply_to_interaction` (which itself falls back to a channel
post when the window is gone); tier 2 an **edit** of the progress message, which is
not bound by the window because the message already exists; tier 3 leave the
placeholder in place as the only trace and log that nothing could be delivered.
The dry-run answer (`/image dry_run:true`) and the "not configured" notice also
stopped bypassing the surface, so a preview is shaped by the same budgets as a real
answer.
**Tests:** `TestImageFailureDelivery`, `TestImageFailureDeliveryLastResort` (the
edit-as-notice, a last resort that also fails, a previewed dry-run, and the two
shapes of a PNG the window cannot carry).

### §F — `/upload_kb` read the file twice and printed a number that was not the work

After the storage layer had already read and chunked the file, the command read it
**again** to estimate a chunk count from its character length — 150 MB in and 150 MB
again for a maximum-size file, and the number printed was an estimate that did not
match the chunking the indexer had actually done.

**Fix:** the count comes from the same chunker the indexer uses
(`ComputedDoc.chunk_count` from `kb.storage`), and a file that cannot be re-chunked
for the estimate says so instead of showing 0.
**Tests:** `TestUploadKbReply`.

### §G — four numbers for one Discord rule

`MAX_LEN = 1900` existed three times (in `/ocr`, `/summarize`, `/translate`);
`session_commands` carried 1 800 / 1 900 / 2 000; `perms_report` a 1 900;
`help_command` a 1 000 against a 1 024 the delivery layer publishes;
`channel_delivery` restated `utils.response_splitter`'s 2 000 under a second name.
Each copy was the number its owner measured a **body** against, which is exactly how
`/ocr` earned a 400: a 1 989-character chunk left the splitter happy and became a
2 007-character message once `🔍 Extracted text:` was prefixed on top.

**Fix:** `MAX_MESSAGE_CHARS = DISCORD_MSG_LIMIT` is stated once in the delivery
layer; `MESSAGE_TEXT_CHARS` stays as the alias the older callers already use (P3
shipped it; renaming it out from under them is a second change for no finding);
`MAX_TOTAL_REPLY_CHARS`, `MAX_REPLY_PARTS`, `EMBED_*` and every command budget are
derived. `TestOneLengthRule` greps the package for a command declaring its own cap
and fails if one appears.

### §H — the `/reindex_kb` report was the one long reply that could not be delivered

Every other long answer fan-out; the reindex report trimmed itself to 1 985
characters and edited that onto the progress message, ending with
"… (truncated, full details in log)". So the operator's only view of a 3 211-character
report was its first 1 985 characters, and the characters that named which folders
failed were the ones cut.

**Fix:** the first part edits the progress message, the rest are posted as followups,
each under the cap, with the fan-out cap and a logged line when a cap drops content.
**Tests:** `TestKbReportAndListing` (a 3 211-character report leaves as 1 edit + 2
posts, none over 2 000, nothing dropped).

### Two smaller ones found while reading the call sites

- `/sync` indexed `report["guild_names"]` and `report["global_deleted"]` where every
  other key of that same report is read with `.get()` — a report built without one
  of them raised `KeyError` **inside** the handler, i.e. an unknown command error
  instead of the sync report.
- `channel_delivery` passed `allowed_mentions=None` and `file=None` into `discord.py`
  call sites whose own annotations reject `None`. Behaviour was correct ("omitted =
  client default"); the kwargs are now assembled, which matches the signature and
  the test stubs.
- `/ai stop` — the only way a user cancels a stuck generation — had **no test that
  ever called its handler**. Its 10 module-level statements counted as 0 % covered
  and were "covered" only by the import. `TestAiStopCommand` covers the live-run
  cancellation, the no-run answer, and the DM channel key.

## Verification

- **Suite:** 2 115 passed (2 045 before this package). 4 commits, each green on the
  full suite in a clean worktree (the 11 failures every worktree shows are the
  tests that read the untracked vault/prompt data files, identical at every commit
  including the trunk tip).
- **Red run:** `tests/test_p9_reply_surface.py` against the trunk tip before this
  package: **53 failed, 13 passed**. The 13 that were already true are the
  invariants this package had to not break (the `/ai stop` answers, the empty-folder
  answer, a short dry-run staying one message, a PNG that can be posted when the
  edit cannot, the transport-failure wording) plus the header-placement rule
  `test_1980_chars_delivers_within_the_cap` proves for the splitter that already
  did it right.
- **Coverage** (`--cov`, statement metric, whole suite):

  | file | before | after |
  |---|---|---|
  | `commands/ai_stop_command.py` | 0.0 | **100.0** |
  | `commands/sync_command.py` | 55.6 | **97.6** |
  | `commands/perms_command.py` | 65.9 | **85.0** |
  | `commands/character_commands.py` | 82.5 | **85.4** |
  | `commands/ai_command.py` | 81.8 | **81.9** |
  | `commands/utility_commands.py` | 89.1 | **93.5** |
  | `commands/help_command.py` | 93.2 | 93.3 |
  | `commands/clear_history_command.py` | 100.0 | 100.0 |
  | **package** | **81.5** | **88.9** (604 statements, 67 missing) |

  Attribution was measured by running the coverage over **this working tree** at the
  P8 tip and again at the P9 tip (same untracked data files both times — a fresh
  worktree cannot be used for this comparison because 11 tests there read data that
  is not in git). Every file the branch moved went up, nothing moved down:
  `channel_delivery` 95.2 → 95.7, `generate_image_command` 89.9 → 95.9,
  `session_commands` 86.8 → 87.8, `kb_commands` 85.8 → 88.8,
  `utils/response_splitter` 96.0 → 98.0, `perms_report` 89.5 unchanged.
  Swept total (`bot_core commands kb utils config`): 88.7 → **89.3 %**
  (1 317 missing of 12 275).

  `coverage_floors.json` also corrected entries that were stale rather than
  regressed: `embed_formatter`, `typing_loop` and `url_fetch` had been recorded
  below what the tree measures (raised to the measured value, not claimed as P9's
  gain), and `config/characters.py` **holds** at its recorded 90.0 while the current
  tree measures 89.8 — unchanged since before P8, so the ratchet keeps the number
  instead of lowering it.
- **Lint/type:** `ruff check .` unchanged at 32 findings (the pre-existing set; one
  `F401` this branch introduced in its own test file was removed). `mypy` on
  `channel_delivery.py perms_report.py commands/`: 79 → **77** errors.
- **Live checkpoint:** `docs/internal/quality/P9_live_checkpoint.md` (host-side
  checks that need the real gateway — mention policy on a real channel, a real
  expired interaction, a real oversized upload rejection).

## Bisectability

Four commits, each green on the whole suite:

| Commit | Findings | New tests |
|---|---|---|
| `3f40cd3` | §A §G §D §B in the delivery layer + `/ocr`, `/summarize`, `/translate`, `/help`, `perms_report` migrated | 32 |
| `9a3c3a2` | §B §C §D at the command call sites (`/ai`, `/character`, `/botperms`, `/session_*`, `/sync`) | 24 |
| `f6f5f1a` | §C §F §H §D in the KB commands | 10 |
| `a182446` | §E (+§B/§C/§D) in `/image` | 8 |

§B, §C and §D span all four commits by design: the capability lives in the delivery
layer and the decision about what to *say* lives in the command. The chain was
rebuilt once during this package because two tests had landed in the commit before
the source change they check (`TestCommandReplyShapes` against `/botperms`, and
`test_no_command_in_the_package_declares_its_own_message_cap` against `/ocr`); at
the first cut, commits 2 and 3 of the chain were red on pre-existing tests. Each
commit now carries the tests for the code it changes.

## Decisions made while unattended

- **Merging into the trunk branch.** `qa/p9-commands` was fast-forwarded into
  `refactor/quality-sweep` and pushed, as with P1–P8, because packages 10–16 need a
  settled base. Reversible: `git push --force-with-lease origin refactor/quality-sweep:<old-sha>`.
- **`MESSAGE_TEXT_CHARS` kept as an alias** instead of renamed to
  `MAX_MESSAGE_CHARS` everywhere. P3 shipped the name and four modules read it; a
  rename across them is churn with no finding behind it. A test pins that the alias
  is the same number, so the two names cannot drift.
- **`MAX_REPLY_PARTS = 10`.** Not derived from anything — it is the smallest cap
  that a 2 000 × 10 fan-out covers every answer these commands can produce
  (`/summarize` of a full history, `/ocr` of a long scan) while keeping one command
  from posting 32 messages at once. It is a knob, written as a constant, and a
  dropped fan-out is logged rather than silent.
- **`cd.echo`'s 180-character clamp.** Short enough that an echo plus a fixed
  sentence cannot approach 2 000 from any call site, long enough that the option a
  user is being told about is still recognizable. Individual sites clamp tighter
  where they have their own budget.

## Deliberately not fixed here

- **`/ai`'s own chunking of a streamed answer.** `ai_command` builds its parts with
  `cd.message_parts` now, but it still decides *where* to cut for a typing-indicator
  reason (edit-in-place while streaming). That is a delivery-timing decision owned by
  P3's findings, and changing it would change what a user sees mid-generation.
- **Nothing checks a command's arguments semantically.** `/image size` accepts
  `1024x1024`; `/character name` accepts anything Discord accepts. The package now
  guarantees that whatever comes back fits and cannot ping; validating the *content*
  of slash options is a product decision (which values are legal) rather than a
  defect, and P11 (image pipeline) owns the one place a bad value has consequences
  downstream.
- **`perms_report` still builds a 1 900-character budget internally** for its
  per-category lines, derived from `cd.MAX_MESSAGE_CHARS`. It is inside the module
  that formats the report, not a second measurement of the Discord rule.
- **The P3 tests that locate "the connected bot" by scanning live objects** remain
  order-sensitive: `tests/test_channel_delivery.py::TestGetBot` finds a bot among
  objects the garbage collector can still see, so a fake bot held in another test's
  locals can satisfy it. The P9 test file now puts `channel_delivery`'s module-level
  bot slot back after every test (that part was fixable here); the gc scan itself is
  a P3 design decision reported to P12/P13, where the bot-registry shape belongs.
