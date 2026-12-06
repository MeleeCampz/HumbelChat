# P12 — the test infrastructure (findings, fixes, what was measured)

Package: `tests/` — 93 test files plus 6 support modules (`conftest.py`,
`_shared.py`, `vault.py`, `kb_mocks.py`, `ai_mocks.py`, `doubles.py`), **36 769 lines** plus the small amount of production code the
suite needed in order to be honest about itself (`tests/conftest.py` pins,
`bot_core/images.py::char_rules_path`, `kb/embedder.py` retry ladder,
`config/settings.py::RAG_SIDECAR_RETRY_BACKOFF_S`, `pyproject.toml`).

Step 13 of the sweep. Two jobs, and they pull against each other:

1. **Make the suite trustworthy as evidence.** A test that reaches the network, reads a
   gitignored data file, inherits the operator's `.env`, or sleeps for a production
   timeout is not measuring the code — and a failure in such a test is indistinguishable
   from a real regression.
2. **Make it cheap enough to actually run.** The sweep's own verification loop (full
   suite at every commit) was paying 57 s per run before this package.

Everything below was measured against the trunk tip `e20176b` in a clean `git archive`
extract (a fresh clone: no `data/`, no `.venv` caches, nothing untracked) and against
this working tree with the real vault present.

---

## §A — tests that read gitignored campaign data answered "missing vault" three ways

**What was wrong.** `data/` is gitignored: the campaign vault (Campaign Prompt Profile,
the party sheet with the Visual Anchors, the *Image Generation Policy* note) exists on
the host and in the container, and nowhere in a fresh clone. Twelve tests assert things
about **that** text — that the campaign's own style sentence survives the narration
guard, that the party's real spellings fit the composer's budget with no cut, that the
roster arrives inside the plan contract. They cannot be answered from an invented
fixture; that is the point of them. Against a tree without `data/` they failed like this:

| shape | tests | what a fresh clone saw |
|---|---|---|
| raised | 9 | `AttributeError: 'NoneType' object has no attribute 'exists'`, `IndexError: list index out of range`, one `DID NOT RAISE ImageGenError` |
| guarded by the call that itself raises | 2 | the guard `party_sheet_path().exists()` could not run |
| present-but-empty file | 4 | a vacuous pass: a loop over an empty sheet iterates zero times and asserts nothing |

These were the **11 pre-existing failures** that showed up in every bisectability check
from P9 onward ("present at every commit, unrelated to this package's logic"). They were
not unrelated — they were this package's defect, filed under the wrong package.

**Fix.** `tests/vault.py` — one fixture set (`vault`, `vault_profile`, `vault_sheet`,
`vault_policy_note`) with a single `_require()` that distinguishes *no path resolved* /
*file absent* / *file present but EMPTY*, and skips with the file, the reason, and the
remedy named. A skipped test with a named reason is a measurement that did not happen;
a red test in a fresh clone is indistinguishable from a regression; a green test that
asserted nothing against an empty sheet is worse than both.

Supporting change in production code: `bot_core/images.py::char_rules_path()` is now a
public accessor for the policy-note path, so a test can ask for it instead of reaching
into `_CHAR_RULES_FILE`. **Open finding, deliberately not fixed:** that note is the last
piece of campaign data whose *path* lives in code (the party sheet path comes from the
Campaign Prompt Profile). Moving it is a data-contract change for the table owner, not a
defect fix — recorded in §Open items.

**Measured.**

| tree | result |
|---|---|
| fresh clone at `e20176b` | **11 failed**, 2176 passed, 1 skipped |
| fresh clone of `91273c0` (this package's first commit) | **0 failed**, 2183 passed, **12 skipped with named reasons** |
| fresh clone of the finished branch | **0 failed**, 2226 passed, 12 skipped |
| host tree (vault present) | **0 failed**, 2238 passed, 0 skipped |
| vault files present but emptied | the four sheet-content tests skip as "present but EMPTY" |

---

## §B — `os.environ.setdefault` let the operator's `.env` into the tests

**What was wrong.** `conftest.py` pinned the test environment with `setdefault`. That
only wins if the variable was unset — and `main.py` calls `load_dotenv()` at import
time, which several test modules trigger. So on a machine where `.env` exists, the tests
ran on deployment settings: `RAG_SIDECAR_MODE=http`, `RAG_AGENT_MODE=always`,
`RAG_RETRIEVAL_METHOD`, `KB_PATH`, retry backoffs, GPU-switch URLs.

**Measured.** Exporting the 76 variables from the real `.env` and running the suite:

| tree | result |
|---|---|
| `e20176b` | **37 failed + 1 error** |
| this branch | **0 failed**, 2238 passed (32 s) |

**Fix.** Direct assignment (`os.environ[...] = …`) for every pin conftest makes, plus new
pins for `INFER_URL`, `EMBED_URL`, `IMAGE_INFER_URL` and `RAG_SIDECAR_RETRY_BACKOFF_S=0`,
each with a comment saying *why the pin exists* — the ones added because a test was
discovered talking to a real backend are named in §C and §E.

---

## §C — a tripwire on the network, and the four tests it caught

**What was wrong.** Nothing in the suite asserted "no test leaves the sandbox". Two
kinds of leak were found by hand earlier in the sweep; with no guard they could return.

**Fix.** An autouse fixture (`_no_outside_network`) guards:

* `httpx.AsyncHTTPTransport.handle_async_request` and `httpx.HTTPTransport.handle_request`
  — the transport, not the client, so `httpx.MockTransport`, `httpx.ASGITransport` and
  in-process ASGI apps keep working untouched;
* `socket.getaddrinfo` — for code that resolves a name before it connects.

Anything whose target is not loopback raises `AssertionError` naming the offending test.
Loopback is allowed because the sandbox reaches the host's containers that way.

**What it caught (four tests that were doing real work on the internet):**

| test | leak | fix |
|---|---|---|
| `test_command_regressions.py::TestUploadKBUrl::test_url_upload_defers_first` | the SSRF guard `_checked_connect_ip` resolved `example.com` through real DNS even though the httpx client was stubbed | `_stub_resolver()` — a fake `getaddrinfo` returning the RFC 5737 TEST-NET-3 address `203.0.113.7` |
| `test_command_regressions.py::TestUploadKBUrl::test_url_upload_oversized_rejected` | same | same |
| `test_command_regressions.py::TestSummarizeUrl::test_summarize_url_fetches_and_succeeds` | same | same |
| `test_images.py::TestGenerateImage::test_on_phase_reports_loading_then_painting` | opened a real client to resolve the `gpu-switch` compose hostname | stub `backend._helper` to answer `{"mode": "rag"}`, so the asserted phase order is driven without a live helper |

`allow_network` is registered as a marker in `pyproject.toml` so a future test that
genuinely needs the network has to say so in its decorator rather than quietly pass.

---

## §D — four tests spent 15 s of suite time waiting on a production timeout

**What was wrong.** The shutdown-drain tests (P10) assert the *shape* of the drain: it is
bounded, and the tasks it abandons are named. Each paid the full production bound
`BOT_SHUTDOWN_DRAIN_S = 5.0 s`. Three of them ran back to back.

**Fix.** `monkeypatch.setattr(main, "BOT_SHUTDOWN_DRAIN_S", 0.3)` in those four tests,
each with a comment pointing at the separate test that asserts the production default is
a named setting and not a magic number. The bound's *value* is asserted once, on purpose.

**Measured.** Each of these tests waits for the whole bound, so at the production default
four of them cost 4 × 5.0 s = **20 s** of wall clock for assertions about shape rather
than duration. With the override, `pytest -k "shutdown or drain"` over both lifecycle files
runs **7 tests in 1.6 s**.

---

## §E — a fake embedder that a real one shadowed, and 12.6 s of live retries

**What was wrong.** `test_kb_vector_index.py::TestQueryWithEmbeddings::test_query_with_embeddings_failsoft`
spent **12.6 s** making four real HTTP attempts. Two things were true at once:

* the test patched a fake onto `KBVectorIndex._embedder` (a class attribute), and
* `kb.index.KBIndexStore` had **constructed a real `Embedder` on the instance**, which
  shadows the class attribute for every query the index makes.

The retry ladder was a module constant, so a test that only asserts "backend down →
lexical fallback" paid the whole ladder's sleeps for a policy it was not measuring.

**Fix.**

* `RAG_SIDECAR_RETRY_BACKOFF_S` became a setting (`config/settings.py`, default **1.5 s**,
  documented in `.env.example`), read at call time through `kb/embedder.py::_retry_backoff_seconds()`.
  Conftest pins it to `0`. A test that measures the ladder sets it itself.
* `tests/kb_mocks.py::install_fake_embedder()` patches the embedder on the store **and**
  on every `KBVectorIndex` instance — the second half is what the failing test was
  missing, and it is now impossible to forget.

**Measured.** 12.6 s → 0.03 s for that test run alone; the file's whole suite runs in
under 1.1 s. Production behaviour unchanged: the default is the same 1.5 s ladder, and
`test_the_retry_ladder_is_a_named_setting` pins it.

---

## §F — one interaction double instead of four factories

**What was wrong.** `make_ix` (in `test_p9_reply_surface.py`), `_ix`, a bare
`Interaction()` constructor and `_build_ix` (in `conftest.py`) each built a Discord
interaction, and each modelled a different subset of Discord's rules. Consequences that
were invisible until the doubles disagreed with each other: a command could send a
2100-character message and stay green; a command could answer an interaction it had
already answered; nothing recorded `allowed_mentions`, so P9's mention policy was
asserted in one file and unasserted in three.

**Fix — `tests/_shared.py`.** `Response`, `Followup` and `MockChannel` share one `_sent`
list, so a test sees the output whichever way the command delivered it. They enforce:

* Discord's 2000-character limit (`TEXT_CHARS`) on every send, raising a correctly
  constructed `discord.HTTPException` for discord.py 2.7 (`(response, message)` args);
* the already-answered state — `send_message` after `defer()` raises, and
  `kill_token()` models an expired webhook for the last-resort delivery tests;
* `allowed_mentions` recorded on every send.

`mock_interaction()` wraps the same core in a `MagicMock` shell so tests that want
`assert_awaited()` still get it, without losing the limit checks. `conftest._build_ix` and
`test_p9_reply_surface.make_ix` now delegate to it; `_fresh_response()` models Discord's
"one interaction per command" rule for the tests that run a handler twice.

**What this changed in behaviour, not just plumbing.** Three tests that had been green by
ignoring Discord's rules now fail if the commands regress: two in
`test_kb_commands.py` (they had inserted placeholder sends that answered the interaction
before the command did) and one in `test_p9_reply_surface.py` (its factory defaulted
`response_done=True`, i.e. it started every test with an already-answered interaction).
The doubles were **not** relaxed to accommodate those setups; the setups were corrected.

---

## §G — nine fake embedders, each with a different vocabulary

**What was wrong.** `FakeEmbedder` existed in five files, `_FakeEmbedder` in two, one more
nested inside a test class, and `DownEmbedder`/`_DeadEmbedder`/`ExplodingEmbedder` beside
them. They had drifted into incompatible shapes:

| file | recorded as |
|---|---|
| `test_contextual_retrieval.py` | `.embedded` (flat list of texts) |
| `test_kb_sync.py` | `.calls` as a **list of batches** |
| `test_kb_vector_index.py` | `.call_count` + `.encoded_texts` + `.batch_calls` |
| `test_p2_file_hash_skip.py`, `test_p2_incremental_persist.py` | `.calls` as an **int** |
| `test_p6_kb_index.py` | `.encodes` + a class-level `.instances` registry |
| `test_p7_kb_retrieval.py` | a fixed vector handed to the constructor |
| `test_cross_cutting_regressions.py` | hash-derived vectors, `fail=` flag |

That is how a suite rots: a fix is made against the copy in the file being edited, and
the copy in the file that was not edited still asserts the old shape. Two of the copies
returned **identical vectors for different texts**, which hides dedupe and similarity
behaviour from the tests that most depend on it.

**Fix — `tests/kb_mocks.py`.** One double, one vocabulary:

```
encodes      list[list[str]]   the batches asked for
embedded     list[str]         every text asked for, flat
call_count   int  (alias: calls)
batch_calls  list[tuple[int, int]]   what the on_batch progress hook received
instances    one base-class registry, so a store that builds the client itself is visible
```

`encode` mirrors the real contract where tests depend on it: the #70 `on_batch` hook is
called and awaited if it returns an awaitable; a failing backend raises instead of
returning empty vectors. Vectors are **content-derived by default** (`text_vector`,
deterministic, no model) and a fixed vector is an explicit choice (`vector=[…]`) — the
default cannot collapse two different texts onto one point. `DownEmbedder(error=…)` covers
the stopped-sidecar case, `embedder_class(**defaults)` covers the places production code
constructs the client itself.

Nine copies removed; `grep -c "class FakeEmbedder" tests/*.py` now reports exactly one,
in `kb_mocks.py`.

**Measured.** The migrated files run green together (`test_kb_vector_index`,
`test_kb_sync`, `test_cross_cutting_regressions`, `test_p2_*`, `test_contextual_retrieval`,
`test_p6_kb_index`, `test_p7_kb_retrieval`, `test_session_notes_dedup` — 174 tests) and the
whole suite is green. `install_fake_embedder` also removed a real-backend leak in
`test_kb_sync`'s query path.

---

## §H — file names that recorded a date, and one module with two test files

Renames (`git mv`, each with the reason written into the module docstring, so the audit
trail survives the name):

| was | now | why |
|---|---|---|
| `test_audit_regressions.py` | `test_cross_cutting_regressions.py` | "audit" says who found the bug; the bugs cross sessions, history, kb storage, error taxonomy, reminders and dependency pins |
| `test_scan_fixes.py` | `test_command_regressions.py` | "scan" says where it came from; these are command-layer regressions |
| `test_rag_review_fixes_2026_11.py` | `test_rag_review_regressions.py` | the date in the name aged and the subject did not |

Two docs that pointed at the old names (`docs/internal/BUG_REPORT.md`,
`docs/internal/RAG_CODE_REVIEW_2026-11.md`) were updated in place with a parenthetical,
so the history reads correctly and a reader does not hit a missing file.

Merge: `config/characters.py` had **two** test files (`test_config_characters.py` 77 lines,
`test_config_character_fields.py` 139) each carrying its own copy of the same
registry-restore fixture and the same `_write` helper. They are one file now; nothing was
dropped, and the merge note says so at the top of the file.

---

## §I — the coverage ratchet is wired, and it found five things on its first run

`scripts/coverage_floors.py` reads `docs/internal/quality/coverage_floors.json`, measures
the tree with the same command the floors were recorded with, and exits non-zero naming
every package and file below its floor:

```
python3 -m pytest -q                    # the suite
python3 scripts/coverage_floors.py      # the ratchet  (0 held · 1 fell · 2 unusable)
```

It refuses to lower a floor unless `--lower REASON` is passed, and the reason is written
into the floors file next to the floor. `--update` re-measures and raises floors;
`--note` replaces a package's written evidence deliberately, because a routine
re-measure must not overwrite it.

**What it found when it first ran against the recorded file:**

1. **Four packages below their own recorded floors** — `P2_config`, `P5_sessions`,
   `P6_kb_index`, `P11_image_pipeline`. The recorded numbers had been measured on
   working trees that no longer matched the file sets (a module moved, a floor carried on
   from an earlier package). Three were closed by writing the tests the floors claimed
   existed: `config/characters.py` 90.0 → **95.8** (field guards asserted directly: a
   non-numeric `max_tokens`, `max_tokens=0`, a number written as a string, a truncated
   `characters.json`), `bot_core/sessions.py` +`index_current_session` (no session,
   failed reindex said out loud, success), `kb/embedder.py::probe_remote` (any HTTP answer
   means up and clears the breaker; only a connect failure opens it; a non-connect failure
   does not — and while it is open, an `encode` costs zero requests).
2. **One file counted in two floors.** `bot_core/channel_delivery.py` was listed in both
   `P3_delivery` and `P8_items_rolls`: its statements were measured twice, two floors
   moved whenever it changed, and P8's floor was inflated by 0.6 points by a module it
   only *calls*. P3 owns it; P8's floor is now measured on the six files it actually
   changed (92.9 → 92.3, recorded with that reason).
3. **One measured file in no package floor at all.** `scripts/gpu_switch_helper.py`, 57.3 %.
   The ratchet prints unassigned files rather than failing; P13 (scripts/ triage) gives it
   a floor.
4. **Three floors with no written evidence** (`P4_ai`, `P7_kb_retrieval`, `P9_commands`):
   no `re_measured_by`, i.e. nobody could say how the number was set. Filled from the
   package docs / backlog entries that established them.
5. **`--update` overwrote the evidence.** The first version stamped `re_measured_by` on
   every run, which erased the audit trail that makes a floor worth trusting. Now the
   routine stamp is `last_verified` and the evidence only changes through `--note`.
   `commands/kb_commands.py` (88.8 %, 242 statements) was measured and unowned; adding it
   to `P9_commands`, where its reply-surface migration landed, moved that package 89.10 →
   89.01 — recorded with `--lower` and the reason, because no file got less covered and
   the recorded statement count (604) was stale (846).

6. **A recorded floor that no commit reproduced.** At `83a252b` the ratchet measured
   `P11_image_pipeline` at **92.67 %** against its recorded 92.80, with
   `bot_core/image_backend.py` at 92.89 against a recorded 94.10 — the first time this
   sweep caught a floor that the commit carrying it did not satisfy. Two things were
   true at once: §C's stub of the gpu-switch helper removed the incidental exercise a
   **live** network call had been paying for, and this module's error guards had never
   been driven. Measured on `e20176b`'s own tree with the image suite (263 tests):
   image_backend 93.68, images 89.72, image_prompt 93.82, generate_image_command 95.9 —
   in the right region, not reproducible from the commit the file named. **The floor was
   raised, not lowered:** 11 new tests over the 18 unvisited lines take `image_backend.py`
   to **100.0 %** and the package to **93.6 %**, and the whole story is written into that
   package's `re_measured_by` rather than smoothed over.

`tests/test_coverage_ratchet.py` (17 tests) checks the checker, hermetically, against
hand-written coverage reports — including the ownership rules the floors file must obey:

* every module in the coverage source belongs to **exactly one** package floor;
* no floor names a module that no longer exists;
* no module is claimed by two packages;
* a floor whose file vanished from the report is an error, not a 100 % pass;
* a statement-count change is printed (`statements 100 -> 140`), so a refactor that moved
  code is visible rather than looking like an improvement;
* a lowering without a reason is refused and writes nothing; a lowering with a reason is
  applied, recorded, and attached only to the package that actually dropped;
* the `SOURCE_DIRS` in the test, the package map in the floors file, and
  `[tool.coverage.run] source` in `pyproject.toml` are the same list;
* **since 2026-12-06:** floors are stored at the precision they are measured with
  (`--update` writes `round(pct, 2)`) and `TOLERANCE` is **0** — a floor is the
  measurement, not the measurement plus a half-step. The old pair (`round(pct, 1)` +
  0.05) let a package pass up to 0.04 of a point under its own recorded number, printed
  as `ok (rounding)`; a number nobody can act on is not a ratchet. Leashed by two tests:
  a floor met exactly passes, 0.01 of a point below it fails and a whole-point drop fails
  loudly.

**Floors after this package** (all held; `coverage_floors.json` carries the per-file numbers):

| package | before | after | note |
|---|---|---|---|
| P1 utils | 91.4 | 91.4 | |
| P2 config | 96.4 | **98.5** | §I item 1 |
| P3 delivery | 91.5 | **91.8** | |
| P4 ai | 92.8 | 92.8 | |
| P5 sessions | 87.9 | **88.4** | §I item 1 |
| P6 kb index | 85.5 | **86.3** | §I item 1 |
| P7 kb retrieval | 85.7 | 85.7 | |
| P8 items/rolls | 92.9 | **92.3** | scope correction (item 2), reason recorded |
| P9 commands | 89.1 | **89.0** | kb_commands assigned (item 5), reason recorded |
| P10 main | 80.8 | 80.8 | |
| P11 image | 92.8 | **93.6** | floor RAISED by covering image_backend.py's unvisited guards (that file 94.1 recorded → 100.0 measured) |
| **swept total** | 88.8 | **89.5** | 12 972 statements, 1 358 uncovered |

Every number above is statement coverage from `python3 -m pytest -q -p no:cacheprovider
--cov --cov-report=json:coverage.json` on the host tree (`data/` present), read by
`python3 scripts/coverage_floors.py --report coverage.json`. A tree without `data/` skips
12 vault measurements and measures slightly less, which is why the fresh-clone rows in §A
and in the wall-clock table are not the same totals as these.

---

## Suite wall clock, measured

Both runs: `python3 -m pytest -q -p no:cacheprovider`, no coverage, same machine.

| tree | tests | time |
|---|---|---|
| fresh clone at `e20176b` (trunk tip before this package) | 11 failed, 2176 passed, 1 skipped | **57.3 s** |
| fresh clone at `91273c0` — §A–§C, §F–§H in, the timeouts still paid | 2183 passed, 12 skipped | **49.7 s** |
| fresh clone at `83a252b` — after §D–§E | 2191 passed, 12 skipped | **30.6 s** |
| finished branch, host tree (vault present) | **2238 passed** | **32.3 s** |
| finished branch, fresh clone | 2226 passed, 12 skipped | 31.2 s |

The §D–§E step is those 19 seconds: the same suite on the same machine, 8 tests more,
and nothing removed but a production timeout and a live HTTP ladder. Coverage adds
about 2 s on top of any of these rows.

The savings are §D (15 s of production timeouts), §E (12.6 s of live retries plus a
12-second-per-call ladder elsewhere) and §C (real HTTP attempts that had to time out or
fail). Coverage adds ~1.7 s on top.

---

## How this package is committed

Four commits on `qa/p12-tests`, each verified green in a clean `git archive` extract (no
`data/`, so 12 named vault skips):

| commit | what it carries | clean-clone result |
|---|---|---|
| `91273c0` | §A, §B, §C, §F, §G, §H — everything the suite shares: `conftest.py`'s pins and tripwire, `tests/vault.py`, `tests/_shared.py`, `tests/kb_mocks.py`, the three renames, the merged `config` test files, the two docs that pointed at the old names | 2183 passed, 12 skipped, 49.7 s |
| `83a252b` | §D, §E — the timeout overrides and `RAG_SIDECAR_RETRY_BACKOFF_S` | 2191 passed, 12 skipped, 30.6 s |
| `cb90645` | §I — the ratchet, its 17 tests, the corrected floors file, and the coverage the ratchet named (`test_p6_embedder_probe.py`, `test_p5_resume_reindex.py`, 11 `image_backend` guards) | 2226 passed, 12 skipped, 31.2 s |
| (docs) | this file, the live checkpoint, the backlog entry | — |

The floors file lands in the SAME commit as the checker: on its own the checker is red at
the commit before it, because three of its checks are exactly "this floors file is
internally honest". That is the checker working, and it is why the two are one commit.

## Open items this package did not close

1. **`scripts/gpu_switch_helper.py` has no coverage floor** (57.3 %). P13's job; the
   ratchet names it on every run until then.
2. **`bot_core/images.py` still hardcodes the policy-note path** (`char_rules_path()` now
   makes it visible instead of private). Campaign wording is data, and AGENTS.md is
   explicit that the campaign's own sentences must not be interpreted by code — but this
   path is not a sentence, it is a location, and moving it to a profile field changes the
   vault's contract with the table owner. Not this package's call.
3. **`tests/ai_mocks.py` and `tests/doubles.py` were not folded into `tests/_shared.py` /
   `tests/kb_mocks.py`.** They are genuinely a third thing (AI completion doubles and
   channel/discord doubles) with their own vocabularies; merging them would have been a
   rename with no measurement value. The four interaction factories are gone; the AI mocks
   stay where they are.
4. **Branch coverage is still off** in `pyproject.toml`. Every number in this file is
   statement coverage. Enabling branch coverage changes every recorded floor at once,
   which is a decision for the close-out (step 16), not something to slip into a package.
