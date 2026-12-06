# P14 — cross-cutting sweep: the import graph, the silent excepts, the `getattr` census, the type gate

Package: **no package** — the properties that run across all twelve. Branch
`qa/p14-cross-cutting`, 17 commits off `refactor/quality-sweep` (`1ae86de`):

`c3afa2b` §A · `4a880a0` §B5 · `5550f97` §B2 · `3e5a290` §B1 · `2513c0b` §B4 · `baeaade` §B3 ·
`66b11bf` §B6 · `a18ef84` §D · `a14ee60` §E1 · `f90fc13` §E2 · `b1130bf` §E3 · `34f9442` §E4 ·
`9424fd5` §E5 · `307c38d` §E6 · `50419c3` §E7 · `a1c4154` §E8 · `be5f8b7` §E9 · docs + §E10

Host-side checks: `docs/internal/quality/P14_live_checkpoint.md` (**not run yet**).

**Label note.** §C is missing from the list on purpose: the plan's §C item (the upward-import
rule) shipped inside §A's commit, so it shares §A's tests and is described there.

**Suite at the end of the package**: 2385 passed in the working copy; **2333 passed, 14 skipped,
0 failed in a fresh clone** with no `data/` (the skips are the vault/private-data fixtures, and
they name their reasons). `ruff check .` green. `mypy bot_core commands kb utils config main.py`
→ *no issues found in 66 source files*. Coverage ratchet: all twelve floors held, swept source
**89.97 %** (13 314 statements, 1 335 uncovered).

**Bisectability was verified, not assumed**: each of the 17 commits was checked out in a clean
worktree and the suite run there (§E9 is what that exercise found).

---

## §A the import graph is measured, not remembered (`tests/test_import_cycles.py`, 20 tests)

Measured with `ast`, not by importing: importing the tree to ask what imports what runs module
bodies, which is the thing this package is watching.

Today's shape, printed by the test: **39 production modules, 110 import-time edges, 0
import-time cycles, 80 function-level ("deferred") edges.** (81 since 2026-12-06 — see
below.)

Four rules, each of which bites:

1. **No import-time cycle.** A module-level cycle in this repo is not a style problem — it is
   the shape P4 §1 spent a package removing (`bot_core.errors` importing `bot_core.ai_client`,
   whose import of the taxonomy then ran twice with a half-built module in `sys.modules`).
2. **The deleted edges stay deleted** (`DELETED_EDGES`, 4 entries, each naming the finding that
   removed it). The baseline is the pre-sweep commit `49b648a`, exported with `git archive` to
   a temp dir — deliberately not a worktree, because a second checkout inside the repo is what
   `tests/test_repo_hygiene.py` exists to forbid. A re-added edge is reported as a regression
   *of that finding*, not as a new cycle.
3. **§C — layer order**: `utils(0) → config(1) → kb / bot_core(2) → commands(3) → main(4)`. An
   upward module-level import (`kb` importing `commands`, `channel_delivery` importing `main`)
   fails, with the P3 finding quoted as the reason.
4. **Deferred edges are allowed and ratcheted at 81**, and the two CYCLES among them are
   named in `DEFERRED_CYCLES_OPEN` with what they are for. `ask_ai()` retrieves the RAG context
   for the prompt it is about to send, and the query rewriter needs a completion client to
   rewrite with; the agent's KB tools call retrieval, which rewrites through the AI layer that
   runs the agent loop. Both directions are function-level *on purpose* — the same seams at
   module level are the cycles rule 1 forbids. Adding a third is a decision with a reason in
   the test file, not a refactor detail.

   **2026-12-06 — one edge added, named here as rule 4 requires:**
   `bot_core/image_backend` → `bot_core/npc_notes` is module-level (it is a leaf that reads
   settings and the campaign profile), but `bot_core/npc_notes` → `kb/retrievers` stays
   function-level: the note is written after a paint, inside a GPU window, and importing the
   whole KB index (store, embedder, sqlite sidecar) into the paint path to re-index ONE small
   markdown file is exactly the coupling this ratchet is for. The other two edges this round
   first proposed (`npc_notes` → `prompt_profile`, `image_backend` → `npc_notes`) were moved
   to module level instead of being recorded.

---

## §B six blind excepts, each proven load-bearing before it was fixed (`tests/test_p14_silent_excepts.py`, 12 tests)

Method for all six: write the test against the current code first and confirm it **fails**, so
the swallow is shown to be doing work, then fix. A "logging improvement" that no test can
distinguish from the bug it replaces is not a fix.

**§B5 `kb/embedder.py::close_client`** — `_shared_client.aclose()` was wrapped in
`except Exception: pass` during shutdown, and `main.py` wraps the call in
`except Exception as e: log.warning("Embeddings client shutdown failed: %s", e)`. That handler is
**unreachable while the callee swallows**: the only line that could have reported a failed close
lived on the far side of a `pass`. `Bot shutdown complete` printed either way, so a leaked
connection pool on the one path (shutdown) where it matters was indistinguishable from a clean
close. The fix reports it **inside the callee** — a warning with `exc_info=True` — and keeps the
client reset, because a wedged pool is not worth aborting a shutdown for. main.py's handler stays
unreachable for a close failure and the test says so; what changed is that the fact is now
somewhere. The sibling `kb.reranker.close_client()` propagates (its handler in `main.py` is
reachable), and the asymmetry is pinned rather than harmonised — the embedder's client is shared
across retrieval paths, so raising mid-shutdown would abort the rest of the drain.

**§B2 `kb/index.py::_read_cache_rows`** — a chunk whose embedding blob could not be read was
`continue`d. The caller then reported the *incremental update* failing ("incremental update
failed, falling back to full reindex"), which is a different event with a different cure. Now
the drops are counted and named (doc + reason: "unreadable embedding") and the log says what
was lost and what heals it: the served index is short that many passages, and those chunks are
re-embedded only if the source file is still on disk **and** the backend answers. Test asserts
the phrase appears in the logs even with the backend down, which is the case the old message
hid.

**§B1 `kb/vector_db.py::query`** — an embedder failure returned `[]`, the same answer as "no
chunk matches". Now a warning naming the exception, so "the embedder is dead" and "nothing
matched" are different observations. Said honestly: **`query()` has no production caller
today** — every live path uses `query_with_embeddings()`, which already logs (P7 §A). This is
a landmine fix, not an outage fix, and the test says so.

**§B4 `kb/vector_db.py::_rank`** — the numpy fast path fell back to a pure-Python ranking in a
bare `except`. Two very different reasons (numpy missing · a runtime error on this vector set)
produced the same silent behaviour, and a changed result order is a retrieval-quality change
nobody would see. Now: numpy-missing stays quiet (it is a configuration fact, said once), a
runtime fallback is logged once per index. The flag is a class-level default because
`from_entries()` builds instances with `cls.__new__`, which skips `__init__` — a test double
would otherwise report on every call.

**§B3 `kb/index.py::_chunks_valid`** — when `_rechunk()` raised, the cache was accepted on the
weaker hash test with no word said. The verdict is unchanged (refusing would drop a working
index over a chunker crash); what is added is the warning that names the file and the exception
and states that this cache is being accepted without proof it matches the files on disk.

**§B6 `utils/typing_loop.py`** — a typing-indicator send that raised was swallowed in a loop
that retries forever, so "the bot never shows typing" had no observable cause at all. Now a
debug line with the exception type and the retry interval. Behaviour is unchanged, including
`CancelledError` still ending the task.

---

## §D the `getattr` census, and the one table it was hiding (`tests/test_botperms.py`, 4 new tests)

142 `getattr` calls in production: **138 duck-typed** (a Discord object, a settings object, a
store — the attribute is a real field of a real class and the default is a fallback shape),
**4 on `self`**, **4 with a computed name**. Duck-typed `getattr` is not a defect; it is how a
repo that mocks Discord in tests stays testable. The census was worth doing for the one case
where a typo is *silent*:

`bot_core/perms_report.py::CHECKS` is a table of `(attr, label, reason)` triples, and
`_read_perms()` reads each attr with `getattr(perms_obj, attr, None)`. A typo in a table entry
does not crash — it makes that permission permanently **"unknown"**, in the report a human
reads to decide whether the bot is configured correctly. Four tests: all 8 names must exist on
`discord.Permissions` (pinned to the installed 2.7.1); `REQUIRED ⊆ CHECKS`; labels/reasons
non-empty; and a planted `send_messagse` must make the suite fail. **No production change** —
the table is correct today; the guard is what keeps it correct.

---

## §E the type gate: strict became global, and the tree was already clean under it

**The measurement that opened this section.** `pyproject.toml` carried
`[tool.mypy] strict = true` plus a hand-written list of **three** "strict" modules, and CI ran
`mypy --strict --follow-imports=skip <new modules>`, and `docs/internal/quality/00_baseline.md`
documents that second command as *the* project gate. Running mypy on the actual production tree
— `mypy bot_core commands kb utils config main.py` under strict — reported **68 errors**.

`docs/internal/CODE_ANALYSIS_2026-09-27.md` item I1 is not wrong, which is the interesting part:
*"~~290 issues across 36 files~~ → **done (2026-10)**: `mypy bot_core commands kb utils config
main.py` now reports **0 errors** across all 50 source files … **Kept in default mode (no strict
promotion)**"*. The campaign cleaned the tree in **default** mode and said so. What the tree then
looked like to a reader was a config with `strict` pointed at three modules, a doc recording 0
errors, and no line anywhere saying which of the two bars was met. 41 of 61 production modules
were already strict-clean and **none** were enforced. The debt was not in the code; it was in
which invocation people ran and which one the config described.

**What shipped.** `strict = true` is global in `[tool.mypy]`; the exceptions are said instead of
assumed — `scripts.*` (offline rehearsals, probes, hand-run tools: 303 errors at default
settings, out of scope by written override) and `tests.*` (doubles; annotating them buys
`Any`-spam, not better tests) — with `scripts.gpu_switch_helper.py` re-strictened, because it
is the one script that runs in Docker 24/7 and it is clean (0 errors). 68 → **0**.

**`scripts/type_gate.py`** is the one command (`--explain` prints why invocations disagree). The
disagreement is worth recording because it is the kind that makes a repo give up on a gate: the
same targets with `--follow-imports=skip` report ~75 errors, ~50 of them `untyped-decorator` in
`commands/registration.py` alone. Skipping imports makes discord.py read as untyped, so a flag
that looks like a speed-up **manufactures the error class it then reports**. `tests/test_typing_gate.py`
(17 tests) pins the shape of the promise: strict is global, the relaxations are exactly
`scripts.*` and `tests.*`, the production script is strict, no leftover per-module strict list
remains, the gate's target list covers every production package on disk, and the
follow-imports finding stays written down.

**Six real defects came out of the typing pass**, which is the part that justifies it as a
sweep section rather than a lint chore:

- **§E1 `bot_core/image_prompt.py` — a legacy Visual Anchor was split as a LIST.**
  `Anchor.clauses_for()` passed `[self.blob]` to `_split()` for an untyped (single-paragraph)
  anchor. `_split` walks its argument **character by character**, so handed a list it iterates
  the *elements* and returns the whole anchor glued together as one clause. With `scrub` on,
  `has_negation()` then saw the entire Visual Anchor as a single clause and cut the description:
  measured as `dropped == ['no cloak, a wide brim hat and a revolver']` instead of
  `['no cloak']`. That is the 2026-11-24 incident's shape — *"the WHOLE description cut, 12 of
  19 distinctive words missed"* — reachable through a type error rather than through a rule. It
  stayed invisible because `IMAGE_CODE_CORRECTIONS` is off in production (scrub off) and a
  legacy anchor is a supported shape. `_split` now refuses a list with the alternative named.
  **5 tests.**
- **§E2 `scripts/gpu_switch_helper.py` — an unreadable answer became "no containers".**
  `_docker_req` returned whatever `json.loads` produced, so a `null` body reached
  `containers = _docker_req(...) or []` and read as **zero containers running**: a mode derived
  from a read that never happened — §B6's failure from the other side. Now a `DockerAPIError`
  naming what arrived. Plus non-object inspect answers, and `DAEMON` becoming a `NamedTuple`
  so the unreachable-daemon log prints the socket description instead of a field that reads as
  a path or a `ParseResult` depending on which branch failed. **10 new tests, 68 retargeted.**
- **§E3 `bot_core/sessions.py` — the migration matched every folder twice.** Filter with
  `_LEGACY_FOLDER_RE.match(p.name)`, then match AGAIN in the loop and twice more in the sort
  lambda; nothing connected the statements, so mypy's `.group()`-on-possible-None complaint was
  a fair reading of the code rather than a nit. The match is carried from the filter now, and
  the sort key is a module-level named function — a nested lambda cannot be tested, a named one
  can. **3 tests** (date-then-old-index; `10` sorts after `9`, not after `1`).
- **§E4 `kb/contextual_gen.py` — the production shape of a re-embed was never run.** `_reembed`
  closed over `reembed_fn` (both call sites already prove it non-None; a nested function does
  not inherit narrowing), which meant either an unreachable None-test or a mypy error. It takes
  the callable as a parameter now. The measurement underneath: `KBIndexStore.reembed_contextualized()`
  is **async** — `tests/test_contextual_reembed.py` awaits it directly — so the fill's
  `if inspect.isawaitable(result): result = await result` line is the production path, and
  every test in `tests/test_contextual_gen.py` handed the fill a **sync** duck-typed store. A
  swallowed await returns 0 for every batch and leaves the cache holding pre-context vectors
  while the log says the re-embed succeeded. **2 new tests.** `DEFAULT_MODEL` is also imported
  from `config.settings` (where it is defined) instead of riding `bot_core.ai_client`'s implicit
  re-export, which is the kind of name a type checker will not vouch for; the two fallback-choice
  tests follow the import site.
- **§E5 `bot_core/session_images.py` — `int(channel_id)` on a value protected by another
  function.** The entry point promises it never raises, and the only proof `channel_id` is not
  None is `will_generate()`'s own body. The guard is now in this function, and the test forces
  the gate open (`will_generate` patched True, `resolve_channel` patched to raise if reached) so
  a change to that gate is noticed. **1 test.**
- **§E6 `bot_core/image_backend.py` — a 200 with no payload crashed instead of failing.**
  The SDK types `images.generate(...).data` as `list[Image] | None`; the code indexed
  `resp.data[0]`. `TypeError: 'NoneType' object is not subscriptable` is **not** in
  `_generate_one`'s except list, so it escaped as a crash rather than the `ImageGenError` every
  caller turns into "the paint failed". **3 tests.**

**Coverage's own blind spot, found while re-measuring.** `pyproject.toml` had no
`[tool.coverage.report].exclude_lines`, while the repo already carried `# pragma: no cover` on
a dozen defensive lines (`bot_core/health.py` ×4, `bot_core/channel_delivery.py` ×3,
`bot_core/sessions.py`, `bot_core/ai_client.py`, `bot_core/command_sync.py`) — a marker in the
code the tool ignored, so "defensive and unreachable" sat on every floor as a gap. The section
now honours `# pragma: no cover` and `if TYPE_CHECKING:`. This moved several packages up without
a line of behaviour changing, which is exactly why §E8 records both causes in the JSON note.

**§E8 floors.** All twelve hold; several rose (P6_kb_index 86.30 → **87.60**, P13_ops_scripts
97.90 → **98.40**, P11_image_pipeline 93.60 → **93.63**, P5_sessions 88.40 → **88.44**, P1_utils
91.40 → **91.50**). Floors were rounded **up** to the new measurements, so **five packages now
pass inside the ratchet's 0.05-point rounding allowance** and the ratchet prints that state
rather than letting it look like a clean pass (§I of P13 is what makes it visible).

**§E9 a P13 check could not run in a fresh clone.** Bisect-checking this package's own commits
in a clean worktree failed the *same* test at *every* commit, including the base: P13 §F's
`test_the_pipeline_docs_say_where_they_live` read `data/book_collection/PIPELINE.md` —
gitignored — and its own docstring said "a fresh clone does not have it" and then read the file
anyway. Next to it, `test_every_python_under_data_is_a_documented_tool` walked `data/*.py`,
found nothing in a checkout without `data/`, and passed. Both are P12's rule ("no test may
depend on gitignored `data/` files") and P13 §G's rule (no permanently-green check). The
AGENTS.md wording half now checks tracked text only; the on-disk half skips with the reason
named. Found by running the suite where the data is actually absent — not by reading the test.

---

**§E10 the config file described machinery the repo never had.** Rewriting that comment block
is where the next finding came from: this same `pyproject.toml` claimed the remaining debt was
"listed with their error counts in `docs/internal/quality/mypy_debt.json` (re-measured by
`scripts/mypy_debt.py`); `tests/test_mypy_debt.py` checks that every production module appears
in exactly one of the two lists". **None of those three paths has ever existed** — `git log --all
--` on them is empty. The file also asserted a CI command in a repo `00_baseline.md` already
records as having no CI runner. `tests/test_repo_hygiene.py` now forbids the pattern: every repo
path a `pyproject.toml` comment names (`scripts/…`, `tests/…`, `docs/…`) has to exist, and the
gate the comment describes has to be the gate `scripts/type_gate.py` actually runs. Proven to
bite on a planted `scripts/coverage_gate_v3.py` reference. `docs/internal/quality/00_baseline.md`
carries a note on its own gate block saying which two commands this package replaced and why the
`--follow-imports=skip` one is the misleading of the two.

---

## What this package left open

1. **`KBVectorIndex.query()`** still has no production caller (§B1). It is logged now, not used.
2. **`scripts/*` typing** — 303 errors at default settings across rehearsals and hand-run tools.
   Excluded by written override, not by accident. `scripts/gpu_switch_helper.py` is the exception
   because it runs in production.
3. **Ruff's wider rules** are untouched: `B` 68, `C90` 77, `SIM` 78, `TRY` 243, `ANN` 5673 at the
   current `select = ["E9", "F"]`. Opening those is a decision about how much style debt the
   repo wants to own, not a mechanical switch — left for the table owner.
4. **Nothing compares the actors the REQUEST names against the cast the PLAN paints** (§15–§16 of
   the image-pipeline analysis). Still true after this package; it is a prompt-pipeline decision,
   not a typing one.
5. **The five rounding-allowance packages** can each lose 0.04 points and still pass. The ratchet
   says so out loud; a future pass that wants exactness should store two decimals.
