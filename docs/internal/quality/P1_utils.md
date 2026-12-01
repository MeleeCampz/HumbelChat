# QA P1 — `utils/` (9 modules, 1 879 LOC)

**Branch:** `qa/p1-utils`, cut from the sweep trunk `refactor/quality-sweep` @ `c10e613`.
**Commits:** `d6c95bf` `b7db69c` `bedb093` `b0c6a12` `d8f2884` (defects) + `2bb11bf` (restructure).
**Result:** 8 defects fixed, 8 new tests (each shown red on the pre-fix code), 1 restructure commit,
suite **1604 passed** (baseline 1588), `utils/` coverage **89.3 % → 91.2 %** (floor held, +1.9 pt).

**Tool caveat (from `00_baseline.md`, applies here):** these numbers were produced in the sandbox on
**Python 3.14** with pinned ruff 0.16.8 / mypy 2.3.1. The project's dev env is the Windows `.venv`
(3.12). Anything below that depends on interpreter behaviour (nothing in `utils/` is
version-sensitive today — no match/typing constructs of that kind) must be re-confirmed in the `.venv`
before this package is called strict-clean there.

---

## 1. Map

| module | LOC | public surface (what other modules import) | importers |
|---|---|---|---|
| `embed_formatter.py` | 1042 | `build_embed`, `build_embeds_for_channel`, `sanitize_html` (new), `MAX_FIELD_VALUE`, `MAX_EMBEDS`, `MAX_EMBED_TOTAL_CHARS`, `MAX_FIELDS_TOTAL` | `commands/ai_command.py` |
| `url_fetch.py` | 285 | `fetch_url`, `UrlFetchError`, `UrlTooLargeError`, `UrlTypeRejected` | `commands/utility_commands.py`, `commands/kb_commands.py` |
| `response_splitter.py` | 244 | `split_long_message` (new), `send_long_response`, `send_long_response_embedded`, `DISCORD_MSG_LIMIT`, `DISCORD_SAFE_CHUNK` | `commands/ai_command.py`, `commands/generate_image_command.py`, `commands/kb_commands.py`, `commands/utility_commands.py`, `bot_core/*` |
| `channel_queue.py` | 139 | `acquire_channel_slot`, `slot_is_free`, `_queue_for` (test-only) | `bot_core/ai_client.py`, `bot_core/sessions.py`, `bot_core/vault_sync.py` |
| `typing_loop.py` | 58 | `typing_loop_task` | `commands/ai_command.py`, `main.py` |
| `background_tasks.py` | 38 | `spawn_tracked_task`, `drain_background_tasks` | `bot_core/*`, `main.py` |
| `timefmt.py` | 34 | `format_duration` | 3 commands |
| `kb_utils.py` | 33 | `log_kb_operation` | `commands/kb_commands.py` |
| `__init__.py` | 6 | re-exports 2 of the above (every caller imports the submodule directly) | — |

Import edges **out of** `utils/`: `discord`, `httpx`, `config.settings`, and (TYPE_CHECKING-only)
`bot_core.channel_delivery`. **`utils/` imports no `bot_core` or `kb` module at runtime** — it is a
true leaf, which is why it goes first. No cycles, no function-level imports of consequence
(only `response_splitter` does it: `sanitize_html` at line 154 and `build_embeds_for_channel` at 212,
inside `send_long_response*`; `discord` is TYPE_CHECKING-only).
Names the tests patch: `tl._TYPING_INTERVAL_S`, `uf._MAX_BYTES/_MAX_REDIRECTS`,
`cq._QUEUES/_QUEUE_OWNERS`, `cq._running_loop_identity`, `ef.MAX_*`, `ef._FENCE_RE`.

## 2. Defects fixed (8), each with a test that fails on the pre-fix code

| # | module | rank | what was wrong | test (red on pre-fix) |
|---|---|---|---|---|
| 1 | `channel_queue` | **broken today** | `asyncio.Queue` binds to the loop that first awaits it. `_queue_for()` kept one queue per channel **for the process**, so a channel whose slot had been contended under an earlier loop handed that queue to the next request in a new loop: `RuntimeError: <Queue …> is bound to a different event loop`, raised out of the live request, with the AI token sitting in the dead queue | `test_slot_survives_an_event_loop_change` |
| 2 | `embed_formatter._split_into_chunks` | latent, fires on real replies | the chunker hard-cut a paragraph straight **through a code fence**: a fenced block longer than `_CHUNK_TARGET` produced a chunk that opens ` ``` ` and never closes it (Discord then renders everything after it as code, headings included) followed by a chunk opening a fence that never existed. Measured: `unterminated fence in a 3500-char chunk` | `TestMultiEmbed::test_split_chunks_never_opens_a_fence_it_does_not_close` |
| 3 | `embed_formatter._group_lines` | latent | violated its own docstring: after hard-splitting an over-limit line it **appended the tail to the last full piece**, returning a group of `limit+1+tail`. A 2500-char line yielded a **1477-char group against the 1024 field cap**, which the caller then re-split mid-item | `TestGroupLines::test_every_group_obeys_the_limit` |
| 4 | `embed_formatter._render_table` | latent, silent data loss | a header cell long enough to wrap into tens of lines makes the repeated in-body header block ≈1064 chars, so the row budget goes **negative** (`1024-1064-8 = -48`); `step = max(1, budget)` then emitted **one piece per character** — measured 92 pieces of 1380 chars, every one over the field cap, so `add_field` rejected all of them and the **rows disappeared** while the header survived. The dead `if budget < 20: continue` branch was the same bug | `TestRenderTable::test_huge_header_cell_still_delivers_its_rows` |
| 5 | `url_fetch.fetch_url` | latent | `timeout` went to `httpx.AsyncClient`, where it is **per connect/read**, and the fetcher follows up to 5 redirects manually: every hop got a fresh allowance and a body dripping a chunk every few seconds never trips a read timeout at all. `/upload_kb` could hold the connection and a 20 MB buffer for as long as the server liked | `test_slow_drip_hits_the_total_budget` (got `UrlTooLargeError` instead), `test_redirect_hops_share_one_budget` |
| 6 | `response_splitter` + `/ocr` | **broken today**, narrow band | `split_long_message` reserves room for its header but only **writes** it when it splits; the docstring promised it in every chunk. `/ocr` handles ≤1900 chars itself and the splitter handles >1971, so a scan of **1901–1971 chars — only that band** came back as `[1/1] …` with no header | `TestOCRChunking::test_ocr_header_survives_the_single_chunk_band` |
| 7 | `typing_loop` | cosmetic-looking, measurable | the re-send interval was **exactly `_TYPING_SEND_EXPIRY_S` (10 s)**, i.e. after the indicator had already lapsed plus HTTP round-trip latency, so the "is typing…" indicator dropped out between sends — precisely during the long AI wait the loop exists to cover. discord.py's own context-manager form re-sends every 5 s | `TestRetryAndCancellation::test_interval_stays_inside_discords_expiry_window` (red when the constant is set back to 10.0) |
| 8 | `typing_loop` | latent | `except asyncio.CancelledError: break` swallowed cancellation: a cancelled task ended "successfully", so the one caller that must stop the loop cleanly could not tell a stop from a cancellation. The old suite could only end the open-ended loop by having a **test double raise a fake `CancelledError`**, which is not how cancellation reaches a task | `TestRetryAndCancellation::test_cancelling_the_loop_ends_it_cancelled` |

**Revert check actually run** (module file reverted to the parent commit of its fix, HEAD's tests kept):

| reverted file | result |
|---|---|
| `channel_queue.py` → `d6c95bf^` | `test_slot_survives_an_event_loop_change` **FAILED** |
| `embed_formatter.py` → `b7db69c^` | `test_huge_header_cell_still_delivers_its_rows`, `test_every_group_obeys_the_limit`, `test_split_chunks_never_opens_a_fence_it_does_not_close` **FAILED**; 3 more failed with `ImportError: cannot import name 'sanitize_html'` — that is the §4 rename coupling showing, **not** defect evidence |
| `url_fetch.py` → `bedb093^` | `test_slow_drip_hits_the_total_budget`, `test_redirect_hops_share_one_budget` **FAILED** |
| `typing_loop.py` (constant 8.0 → 10.0) | `test_interval_stays_inside_discords_expiry_window` **FAILED** |
| `response_splitter.py` + `commands/utility_commands.py` (defect 6) | `TestOCRChunking::test_ocr_header_survives_the_single_chunk_band` **FAILED** with both files reverted (the failure the test prints is `2008-char message Discord would reject`); the earlier `TestChunkBudget` group was proven red by the delivery pass's own revert check at `49b648a` |

Discord-side facts used as evidence, verified against the installed `discord.py` (`utils/time.py`,
`app_commands/command.py`, `ext/commands/help.py`): the typing indicator expires 10 s after
`POST /typing` (`_get_interactions_from_response` re-sends at `time.utcnow() + 10`), `typing()` is
"valid for about 10 seconds", and discord.py's own `BaseContext.typing` re-POSTs every 5 s.

## 3. Audited with no defect found

* **`timefmt.py` (34 LOC)** — every branch is a pure string decision; the `ms < 1000` fast path
  matches the slow path (`1000 ms → 1 s`, `1500 → 1.5 s`, `0 → 0 ms`); 100 % covered.
* **`kb_utils.py` (33 LOC)** — logging helper only, cannot affect a reply. The 5 uncovered lines are
  the `except Exception` log-swallow, which is correct for a logger.
* **`background_tasks.py` (38 LOC)** — strong cancellation contract already (outer shield + inner
  shielded cancel + timeout), and a done-callback that removes the task and logs exceptions. The one
  thing worth knowing, not a defect: a task that never finishes stays in `_ACTIVE_BACKGROUND_TASKS`
  forever; `drain_background_tasks` caps its own wait at 10 s and reports how many are still running.

## 4. Restructure (behaviour-preserving, `2bb11bf`)

Three command modules imported `utils.response_splitter._split_long_message` and
`response_splitter` imported `utils.embed_formatter._sanitize_html`: an underscore name says
"implementation detail" while four modules depended on it. Renamed to **`split_long_message`** and
**`sanitize_html`**, every call site and test import updated in the same commit, `__all__` added to
`response_splitter` saying what the rest of the bot may call, and `split_long_message`'s docstring
rewritten to state the real header rule (defect 6's cause). `utils/__init__.py` is left as it is (2
re-exports nobody uses — removing them is churn, not decoupling).

## 5. Deferred to later packages (found here, not half-fixed here)

| finding | owner |
|---|---|
| `typing_loop_task` is fire-and-forget in `ai_command`: the only stop path is the `/ai stop` registry; the loop has no cancellation token of its own | **P4** (AI call layer, with `ai_runs`) |
| `url_fetch.MAX_DOWNLOAD_SIZE` is used **only** by `/upload_kb`; `ocr_image_from_url` caps at `OCR_MAX_IMAGE_BYTES` by reading the whole body into memory first, so the streaming cap and the OCR cap are two policies for one job | **P9** (commands) |
| `DISCORD_SAFE_CHUNK = 1990` vs the `[N/M] ` prefix that `send_long_response` adds **after** chunking is a second place where the same budget is expressed; the delivery layer should own both | **P3** (delivery + persistence) |
| `_FENCE_RE` is redefined inside a function every call (`_para_units`) — cosmetic; will be lifted when the module is next touched | P1 follow-up if it recurs |

## 6. Gates

```
ruff check utils/ commands/ --select E9,F                  → All checks passed!
ruff check . --select E9,F                                 → 31 errors (= baseline; none in utils)
mypy utils/                                                → Success: no issues found in 9 source files
mypy --strict --follow-imports=skip utils/typing_loop.py   → Success (the strict trio stays strict)
mypy bot_core commands kb utils config main.py             → 90 errors (= baseline; none in utils)
coverage --cov=utils                                       → 941 stmts, 83 missing = 91.2 % (floor 89.3 %)
python3 -m pytest -q -p no:cacheprovider                   → 1604 passed, 5 warnings, ~24 s
```

`utils/` was already ruff- and mypy-clean at the baseline; every line this package added or touched is
inside those clean numbers. The 31 repo-wide ruff errors and 90 mypy errors are the baseline's, owned
by P11 (image pipeline, behavior-frozen), P12 (tests) and P13 (scripts).

## 7. Not verified / assumptions recorded

1. **`split_long_message`'s single-chunk bare return is kept.** Uniform headers would have added
   `--- Name ---` to every short `/ai` reply — a visible behaviour change. `/ocr` got a local
   two-line guarantee instead, and the shared docstring now says what the function really does.
2. **8 s typing interval**, not discord.py's 5 s: inside the expiry window with the fewest extra sends.
3. **`CancelledError` now propagates** from `typing_loop_task`; the old test that faked it was
   rewritten to cancel the task for real (patch target changed: the test now drives the task, not a double).
4. **No new exception class** in `url_fetch`: `httpx.TimeoutException` is already an `httpx.HTTPError`
   and both call sites already catch that, so the total-budget fix needed no command change.
5. **`_MIN_TABLE_PIECE_BODY = 120` is a judgment number** ("a table piece that is all header
   decoration"), not a measured one. It is pinned by tests, and it only ever fires on tables whose
   header block has already eaten the field.
6. `_MIN_TABLE_PIECE_BODY`'s counterpart — whether a **very wide table should render at all** rather
   than drop its in-body header — is a display decision left to the table's owner in P9/P10 if the
   huge-header case ever shows up in a real reply.
