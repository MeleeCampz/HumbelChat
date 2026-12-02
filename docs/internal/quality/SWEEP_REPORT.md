# QA SWEEP — close-out report

**Trunk:** `refactor/quality-sweep`, cut from `refactor/message-delivery` @ `49b648a`; the last
code commit is `1592798` (P15 §2) on `qa/p15-closeout` — **131 commits**,
**175 files changed, +29 285 / −3 234**, of which 74 are production/script files.
**`main` (`d945f18`) was never touched:** it is an ancestor of this work
(`main..qa/p15-closeout` = 148 commits, `qa/p15-closeout..main` = 0), so it can be
fast-forwarded or PR'd as one piece. Step 16 is the decision about which.
**Baseline record:** `docs/internal/quality/00_baseline.md`. Per-package findings:
`docs/internal/quality/P1_utils.md` … `P14_cross_cutting.md` (14 docs) + 10
`P*_live_checkpoint.md` files.

---

## 1. The gate, before and after

| gate | baseline @ `49b648a` | now @ `063cd51` |
|---|---|---|
| `pytest` | **1588 passed**, 10 warnings, ~24–36 s | **2388 passed**, 11 warnings, 34.5 s |
| fresh clone with no `data/` | not measured — a fresh clone failed 11 tests at `e20176b` | **2374 passed, 14 skipped** (every skip names why; 2374 + 14 = the 2388 the mounted tree runs) |
| `ruff check .` (`select = ["E9","F"]`) | **RED: 31 errors** (15 F821, 9 F841, 7 F401) | **All checks passed** |
| `mypy` on production | **90 errors in 13 files**, legacy modules relaxed, strict list = 3 files | **Success: no issues found in 66 source files** under **global** `strict = true` (`python3 scripts/type_gate.py`) |
| coverage, like-for-like on the 62 baseline files | 86.4 % (11 652 stmts, 1587 missing) | **89.59 %** (12 454 stmts, 1296 missing) |
| coverage, everything swept today | — | **89.98 %** (13 314 stmts, 1334 missing) |
| package floors | 11 packages, none enforced | 12 packages, **all held**, enforced by `scripts/coverage_floors.py` + 18 tests |
| prod modules never named by a test import | 7 (incl. 5 `__init__`) | 7 (incl. 5 `__init__`) — the two real ones are now `utils/kb_utils.py` and `commands/registration.py` |
| offline rehearsals | not written | 5 scripts, **177 checks, all passing** |

The two numbers that did **not** improve are reported as-is: the *count* of `except Exception`
went up (185 → 193) and `getattr(` went up (122 → 139), because the sweep added guards. What
moved is the thing that mattered — see §4 and §5.

---

## 2. Size, per area

| area | files | LOC at baseline | LOC now | Δ |
|---|---|---|---|---|
| `bot_core/` | 22 → 25 | 11 636 | 14 127 | +2 491 |
| `commands/` | 14 → 15 | 3 530 | 4 391 | +861 |
| `kb/` | 13 → 13 | 7 318 | 7 961 | +643 |
| `utils/` | 9 → 9 | 1 683 | 1 890 | +207 |
| `config/` | 3 → 3 | 1 261 | 1 538 | +277 |
| `main.py` | 1 | **1 306** | **759** | **−547** |
| production total | 62 → 66 | 26 734 | 30 666 | +3 932 |
| `tests/` | 81 → 105 | 27 283 | 39 580 | +12 297 |
| `scripts/` | 21 → 28 | 4 331 | 7 132 | +2 801 (5 rehearsals + 3 gate scripts + `experiments/`) |

Production grew +3 932 lines while `main.py` lost 547 of its own: the growth is guards, logs,
docstrings and three extracted modules (`commands/registration.py`, `bot_core/contextual_fill.py`,
`bot_core/app_command_errors.py` — 860 statements, swept at 95.47 %).

---

## 3. Per package: findings, suite, floor

| pkg | owns | findings | suite after | floor: baseline → final |
|---|---|---|---|---|
| P1 `qa/p1-utils` | `utils/*.py` | 8 defects + 1 restructure | 1604 | 89.3 → **91.5** |
| P2 `qa/p2-config` | `config/*.py` | 7 | 1721 | 92.8 → **98.5** |
| P3 `qa/p3-delivery` | delivery + persistence | 8 | 1760 | 89.2 → **91.8** |
| P4 `qa/p4-ai` | `ai_client`, `agent_loop`, `ai_runs`, `errors` | 9 | 1811 | 88.8 → **92.8** |
| P5 `qa/p5-sessions` | sessions, `session_images`, `turn_logger`, `vault_sync`, `session_commands` | 12 | 1870 | 86.1 → **88.4** |
| P6 `qa/p6-kb-index` | index, `vector_db`, `embedder`, `chunker`, `reader`, `lexical`, `storage`, `contextual_gen` | 11 | 1911 | 83.9 → **87.6** |
| P7 `qa/p7-kb-retrieval` | `retrievers`, `tools`, `query_rewriter`, `reranker` | 11 (10 fixed, §H measured and deliberately left) | 1945 | 84.4 → **85.7** |
| P8 `qa/p8-items-rolls` | items + rolls domain | 13 | 2045 | 89.8 → **92.3** |
| P9 `qa/p9-commands` | the other `commands/*.py` | 10 | 2115 | 81.5 → **89.0** |
| P10 `qa/p10-main` | `main.py`, `health`, `command_sync` + 3 extractions | 9 | 2145 | 73.4 → **80.9** |
| P11 `qa/p11-image` *(prompt-frozen)* | `images`, `image_backend`, `image_prompt`, `prompt_profile`, `generate_image_command` | 10 | 2188 | 90.7 → **93.6** |
| P12 `qa/p12-tests` | `tests/` infrastructure | 9 | 2238 | (no floor: tests are not swept) |
| P13 `qa/p13-scripts` | `scripts/` triage + `gpu_switch_helper` | 8 | 2306 | new package → **98.4** |
| P14 `qa/p14-cross-cutting` | graph, silent excepts, `getattr`, typing | 6 except sites + 1 table guard + the type gate | 2385 | swept → 89.98 |
| P15 `qa/p15-closeout` | this report + §1/§2 below | 2 | 2388 | held |

**108 production defects** across P1–P11, each in its own commit with a test that was shown red
on the pre-fix code (the counts of red-first proofs are in each findings doc). P12–P14 added
infrastructure and cross-cutting guards rather than user-facing fixes; P15 is this close-out.

Every floor that moved *down* did so with a written reason in `coverage_floors.json` — there are
exactly two, both attribution corrections, not coverage losses: `commands/kb_commands.py` moving
into P9 (statements 604 → 846) and `bot_core/channel_delivery.py` being un-double-counted from
P8 (statements 1317 → 1061). No package ended the sweep below where it started.

---

## 4. Coupling: what the tree looks like now

| measure | baseline | now |
|---|---|---|
| import-time cycles (module-level `import`) | 0 | 0 |
| lazy-import cycles (function-level) | **16** | **2**, each named in `tests/test_import_cycles.py` with the reason it exists |
| deferred cross-module edges | 81 | 80 (ratcheted at ≤ 80) |
| deleted reverse edges | — | 4 pinned so they stay deleted (`errors→ai_client`, `channel_delivery→main`, `index→retrievers`, `image_prompt→image_backend`) |
| upward imports against `utils → config → kb/bot_core → commands → main` | not measured | asserted; none |
| `main.py` function-level imports | **49** | **17** |
| `followup.send` call sites | 97 | 59 |
| duplicated `MAX_LEN = 1900` | 10 sites | **0 definitions** (2 mentions survive in comments) |
| `AllowedMentions` | **0 occurrences in production** | 3 names: the policy object `DEFAULT_ALLOWED_MENTIONS`, its use as the delivery surface's default, and `main.py:221` declaring it on `commands.Bot(...)` (P10 §A) |
| blind `except …: pass` (nothing logged) | **22** | **18** (listed in §6) |
| `except Exception` | 185 | 193 |
| `# noqa: BLE001` | 90 | 105 |
| `getattr(` | 122 | 139 |
| mypy strict | 3 files opted in | strict **is** the config; 0 relaxations in production |

The last four rows are the honest part of this table. The sweep did not reduce the raw counts of
broad excepts, suppressions or duck-typed lookups — it added guards, and guards are made of
those. What changed is the *shape*: an except that used to convert a failure into an
indistinguishable value now names the failure, and the 42 new `BLE001` marks are suppressions
that say what they are suppressing. The metric that was aimed at — a swallow whose two outcomes
cannot be told apart — went 22 → 18, and §B of `P14_cross_cutting.md` fixes six of the sites
that were load-bearing enough to reproduce.

---

## 5. Gates the sweep leaves behind (they run forever after it)

| gate | command | bites when |
|---|---|---|
| coverage ratchet | `coverage json -o coverage.json && python3 scripts/coverage_floors.py` | a package drops below its floor with no written reason; a module is left unswept; a `pyproject.toml` source-dir change goes unnoticed; a floor is lowered without `--lower REASON` |
| type gate | `python3 scripts/type_gate.py` | any production module drifts out of `--strict`; a relaxation block is added without a target; a re-run with a different invocation is quoted as a result |
| import graph | `pytest tests/test_import_cycles.py` (12 tests, 86 collected with the others) | a module-level cycle is re-added; one of the 4 deleted edges returns; a module imports upward; a third lazy cycle appears; the deferred-edge ratchet is exceeded |
| repo hygiene | `pytest tests/test_repo_hygiene.py` (19) | scratch-named scripts land in the tree; a test reaches `os.environ` for agent-harness state (`PI_*`); a hand-run tool loses its usage line; an experiment file joins `scripts/experiments/` unlisted; a config comment points at a file that does not exist |
| rehearsals | `python3 scripts/qa_p{5,6,8,10,11}_*_rehearsal.py` | the behaviour a package fixed changes — offline, against real files/git/HTTP doubles |

`tests/test_coverage_ratchet.py`, `test_repo_hygiene.py`, `test_typing_gate.py` and
`test_import_cycles.py` are **74 tests** whose only job is to keep the sweep's promises true
(86 counting `test_p14_silent_excepts.py`).

---

## 6. What the sweep did NOT close

1. **Ten live checkpoints, none run.** `P3/P5/P6/P8/P9/P10/P11/P12/P13/P14_live_checkpoint.md`
   hold the host-side rebuild plus the exact Discord commands. The sandbox cannot run them: the
   bot, the RAG sidecars, gpu-switch and Unsloth Studio live on the host. Until they are run,
   every number above is a *static* verification.
2. **The Python-version caveat stands.** Every mypy number here was produced by the pinned
   `mypy 2.3.1` on **Python 3.14** in the sandbox; the project's dev env is the Windows `.venv`
   (3.12, `mypy python_version = "3.12"`). `Success: no issues found in 66 source files` must be
   re-run in the `.venv` before it is called production-strict-clean.
3. **18 blind swallows remain** (`except …:` whose body is `pass/continue/break`, nothing logged):
   `bot_core/agent_loop.py:343`, `bot_core/ai_client.py:1304`, `bot_core/ai_client.py:1584`,
   `bot_core/app_command_errors.py:147`, `bot_core/roll_buttons.py:437`, `bot_core/roll_buttons.py:475`,
   `commands/ai_command.py:284`, `commands/item_commands.py:210`, `commands/item_commands.py:297`,
   `commands/item_commands.py:380`, `commands/item_commands.py:441`, `commands/kb_commands.py:136`,
   `commands/roll_items_command.py:322`, `commands/session_commands.py:857`, `kb/index.py:2008`,
   `kb/vector_db.py:595`, `main.py:505`, `utils/embed_formatter.py:1039`.
   Six are genuinely "the last-resort path has nothing left to do", and the sweep's rule is that
   such a path must *say so in the log*; the rest are open.
4. **Ruff's `select` is still `["E9","F"]`.** The tree is clean under it; widening it (BLE, RET,
   C90, PLR…) is a decision with a diff attached — `P14_cross_cutting.md` §"What this package
   left open".
5. **Two production modules are still covered only transitively** — no test file imports them by
   name: `utils/kb_utils.py` (78.3 %) and `commands/registration.py` (77.2 %, written by P10 §R1,
   tested through `main`). Coverage exists; a test that names them does not.
6. **The lowest-coverage swept files** are now `main.py` 74.0 %, `bot_core/health.py` 75.0 %,
   `commands/registration.py` 77.2 %, `kb/reranker.py` 78.0 %, `utils/kb_utils.py` 78.3 %. At the
   baseline the worst was `commands/ai_stop_command.py` at **0.0 %**; nothing swept is at zero now.
7. **Deliberately left alone, with reasons on record:** P7 §H (BM25 negative IDF — measured both
   arms on the real 6122-chunk corpus), `IMAGE_CODE_CORRECTIONS` stays off in production (your
   2026-11-26 decision), the image-prompt pipeline's measured behaviour was not touched anywhere,
   and the ~394 header-only magic-item stubs (`data/item_collection`) are a DDB-harvest question,
   not a code question.
8. **`data/*/tools/` is still unswept and still carries no floor** (a decision from step 1,
   re-stated in `P13_scripts.md`), and the pipeline docs it lives under are gitignored.
9. **Four package floors pass inside the 0.05-point rounding allowance**: P10 80.86/80.9,
   P13 98.37/98.4, P4 92.76/92.8, P8 92.27/92.3. The ratchet prints this rather than hiding it.
   (At the P14 tip there were five; P15 §1's new test covered one more statement in
   `kb/contextual_gen.py` and P6 moved out, 87.61/87.6.)
10. **`bot_core/sessions.py` is still 1773 lines** — the largest production module. P5 fixed 12
    defects inside it and left the split as a stated open item.

---

## 7. P15 §1 — the close-out found one live defect, and it is fixed

Re-running all five rehearsals on the finished trunk (which no package gate had done) put
`scripts/qa_p6_kb_index_rehearsal.py` at **16/17**:

```
FAIL  the fill falls back to the SMALL hosted model  — picked None
```

The rehearsal was not wrong about the behaviour; it was wrong about the **knob**. It set
`bot_core.ai_client.DEFAULT_MODEL`, and P14 §E made `kb/contextual_gen.resolve_fill_model`
import `DEFAULT_MODEL` from `config.settings` (an implicit re-export is something mypy will not
vouch for). With no `MODEL_NAME` in the rehearsal environment the settings value is `None`,
`want` came out empty, the function answered "use the backend default", and the check reported
`picked None`. Measured, not guessed:

```
rehearsal's own shape -> (True, None)      # patching the re-export
with settings pinned -> (True, 'llama3.1:8b')
```

So a rehearsal had been passing for eleven packages by reading a name nothing read, and the
package gate (pytest + floors + ruff + type gate) never re-ran it.

Fixed both halves (`063cd51`): the rehearsal now sets the knob the code reads, with the reason
written there; and `test_the_fill_reads_its_model_from_settings_not_the_reexport` pins which of
the two `DEFAULT_MODEL` names is authoritative, in both directions. Shown red — moving the read
back to the re-export fails it *and* fails the two neighbouring #5 tests, which had always
depended on that source without saying so.

**Rehearsals on this tip:** p5 23 checks · p6 17/17 · p8 51/51 · p10 51/51 · p11 35 checks.
**Practice change:** the rehearsals are part of a package's gate from here, not something run
when someone remembers.

### P15 §2 — two files still described a policy the sweep had already shipped

`commands/session_commands.py` explained why the raw `/end_session` name option is never echoed:
*"the bot sets no global `allowed_mentions`, so an echoed `<@id>` or `@everyone` would ping"*,
and `tests/test_session_commands.py` repeated the same sentence in a docstring. P10 §A shipped a
bot-wide policy three packages later (`main.py:221` → `commands.Bot(allowed_mentions=…)`), so the
stated reason became false while the behaviour stayed right. Both now say what the tree does, and
the test says plainly that it would still pass with the policy removed — because the handler
sanitises. No new test: this is the class of thing `test_typing_gate`/`test_repo_hygiene` catch in
config, and nothing catches it in prose.

---

## 8. Reproducing every number in this file

```bash
python3 -m pytest -q -p no:cacheprovider --cov --cov-report=            # 2388 passed
coverage json -o coverage.json && python3 scripts/coverage_floors.py    # 12 floors held, 89.98 %
ruff check .                                                            # All checks passed
python3 scripts/type_gate.py                                            # 66 files, 0 errors
for s in 5_session 6_kb_index 8_items 10_main 11_image; do python3 scripts/qa_p${s}_*rehearsal.py; done
python3 scripts/coverage_floors.py --json                               # per-file floors
git diff --shortstat 49b648a HEAD                                       # 175 files, +29 273 / −3 230
```

A clean-clone check (what a fresh checkout on a machine without the gitignored `data/` gets):

```bash
git clone <repo> /tmp/clone && cd /tmp/clone && python3 -m pytest -q -p no:cacheprovider
# 2374 passed, 14 skipped — each skip names the fixture it needs (no data/ here, so the vault fixtures skip)
```

---

## 9. Landing the trunk on `main`

Nothing has been merged to `main` and nothing will be without your call. The facts for that
decision:

- `main` = `d945f18` (2026-11-24) and it **is an ancestor** of this work: `main..qa/p15-closeout`
  = 148 commits, `qa/p15-closeout..main` = 0. A merge would be a fast-forward — no conflicts,
  no merge commit.
- All 15 `qa/*` package branches stand on `origin` except `qa/p15-closeout` (not pushed yet), so
  the trunk can be reset and every package's work is still reachable:
  `git push --force-with-lease origin d945f18:refs/heads/refactor/quality-sweep` restores the
  pre-sweep trunk exactly.
- The trunk tip is the only tree where all 14 packages coexist; the individual `qa/*` branches
  are cumulative snapshots, not independent patches — merging them into `main` one by one would
  be merging the same commits 15 times.

---

## 10. The landing decision, made unattended, and the runbook that stands in for it

The step-16 question was put to you and you were away, so it was not left hanging: **`main` stays
at `d945f18`.** The trunk and `qa/p15-closeout` are pushed; nothing else was touched.

**Why "hold" rather than "fast-forward now".** A fast-forward of `main` is the cheapest kind of
merge — `main` is an ancestor, no conflict, reverses in one command. But §6 of this report is the
reason to wait: every number here was produced statically, in a sandbox, on Python 3.14, and the
three live checkpoints you approved (P3, P5, P11) plus the seven prepared later have never been
run. Landing a static sweep before its live evidence means the bot runs the sweep while the last
tenth of its proof is missing. Holding costs nothing: the work is pushed, and the merge is a
fast-forward whenever you want it.

**No tag was created.** `origin/main` already names `d945f18` and `refactor/message-delivery`
still names the sweep's base `49b648a`, so both ends of the sweep already have names and both are
recoverable.

**Status update, 2026-12-02 (§12): the runbook has been run.** The kit measured the host stack for
the first time — 4 containers, the gpu-switch helper in `rag` mode with both RAG sidecars answering,
Studio reachable with its model loaded, and the log-shape checks clean. The decision to hold `main`
stands, but the reason changed: not "no live evidence", now "three checks FAIL on the deployment
interpreter" (`type_gate`, `suite`, `rehearsals`). §12 records what passed, what failed and what has
to be read out of the next `--json` run before a fast-forward is worth doing.

### Runbook, when you want it

Live evidence first (host — the sandbox cannot reach Docker). Since P16 this starts with one
command instead of eleven:

```bash
.venv\Scripts\python.exe scripts\host_gate.py --json > gate.json   # every machine-checkable check
# then the docs, for the half a terminal cannot judge:
#   P3_live_checkpoint.md  (7 checks: delivery, webhook-token validity, fence survival)
#   P5_live_checkpoint.md  (10 checks: sessions, recap, vault push)
#   P11_live_checkpoint.md (10 checks: /image, the GPU window)
#   P6 · P8 · P9 · P10 · P12 · P13 · P14_live_checkpoint.md  (prepared, not approved as gates)
docker compose logs --since 30m bot | grep -iE "error|traceback"
```

Then land it one of three ways, in the order I would try them:

1. **Fast-forward the trunk branch onto `main`** once the checkpoints pass — 148 commits,
   conflict-free by construction (`main` is an ancestor of the trunk).
2. **One PR**, `refactor/quality-sweep` → `main`, reviewed as a whole. The sandbox token has no
   `pull:write`, so open it from the host; the diff to review is
   `git diff --stat main..refactor/quality-sweep` (175 files, +29 285 / −3 234).
3. **Revert after the fact** if the live run turns out badly: force `main` back to `d945f18` with
   `--force-with-lease`. No commit is reachable only from `main`, so nothing is lost either way.

And the one thing not to do: land it as 15 merges of the 15 `qa/*` branches. They are cumulative
snapshots of one trunk, not independent patches — merging them in order merges the same commits
fifteen times. Package-by-package *review* works (review each branch's diff against its parent,
then fast-forward `main` once); package-by-package *merging* does not.

---

## 11. P16 — the host kit, so the runbook is a command and not a favour

The runbook above was written for a person at a keyboard. The gap it left: eleven checkpoint docs
that a human has to read and type, and a `main` that waits on them.

`qa/p16-host-kit` closes it with two files:

- **`scripts/host_gate.py`** — 20 checks, one table, `--json`. It runs the type gate on the
  interpreter the bot ships on (3.12, not the sandbox's 3.14 — the sweep has been typing-checked on
  an interpreter the deployment does not use), lint, the full suite, all five rehearsals, the
  compose services and their health, the helper's live mode, the four malformed bodies at
  `POST /mode` (P14 §3), the RAG sidecars on the ports compose actually publishes, Studio
  reachability, the four log lines P14 §B added, the import shape P6 §1 fixed, the empty-payload
  shape P11 §E6 fixed, tracebacks, the shutdown client-close, the contextual-fill counters (§E4's
  two-window judge), the Visual Anchor sheet shape and `CHECKS` read back inside the container.
  Every row names the doc section it answers; a FAIL prints the line that failed. One seam —
  `Gate.compose_rows()`, `docker compose ps` parsed once per run — decides whether a quiet service is
  a boundary SKIP or a real outage: the first draft of this gate printed **FAIL** for `helper_mode`
  in the sandbox, and a red that trains people to ignore reds is worth less than no check. It refuses
  `docker compose up/down/build/stop/rm/restart` in one place, and POSTs nothing at the GPU
  endpoint without `--allow-helper-post`.
- **`.agents/skills/live-checkpoints`** — the same procedure as an agent skill, with the
  sandbox-vs-host boundary stated first, the gated flags and what each one unlocks, the pointer to
  `scripts/e2e_emulate.py` (real dispatch and retrieval, inside the container) and
  `scripts/e2e_discord_spike.py` (real Discord traffic, from anywhere), and the list of what an
  unattended agent must not reach for.

What the kit does **not** buy: the nine things in its `NEEDS A PERSON` list — a duplicate
"session ended", the shape of a fenced embed, an OCR reply, an ephemeral `/perms`, a reminder that
arrives, a typing indicator, an anchor rendered without invention, a cast painted whole. A green
table is the machine half of §10, and the kit says so at the end of every human-readable run.

Measured here, in the sandbox, where the host half cannot exist:

| | result |
|---|---|
| `type_gate`, `lint`, `rehearsals` (5) | **PASS** — the kit's own half works |
| `compose_services`, `helper_mode`, `rag_sidecars`, `studio`, all log checks, both container probes | **SKIP**, each with the boundary named (no host Docker daemon; the helper is not listening; no shutdown in the window) |
| `helper_malformed` | **SKIP** — refuses to POST at an endpoint that owns a card without `--allow-helper-post` |
| `emulated_commands` | **SKIP** — opt-in, `--emulate` |
| suite on this trunk | **PASS** (2 511 tests, +123 from `tests/test_host_gate.py` and the skill guards) |

`tests/test_host_gate.py` is what keeps the kit honest offline: 115 tests that drive every check
through fixtures — the log shapes, the helper JSON shapes, the rehearsal tallies — plus the
refusal itself (each mutating docker verb refused by name; a POST at `/mode` returning `None` with
a reason), and three registry guards: every check names a doc that exists, the four `QUIET_LINES_B`
still appear in the production files that produce them, and the `NEEDS A PERSON` list still covers
the nine things a terminal cannot see. `scripts/host_gate.py` is omitted from the coverage surface
by name (`pyproject.toml`), next to `coverage_floors.py` and `type_gate.py`, for the reason those
two are omitted: its tests drive it in-process and a real run is a subprocess on another machine.

**§8, written after the first attempt on the host produced a 0-byte `gate.json`.** A run now
describes itself. The banner names the interpreter (`python 3.12.x  C:\…\.venv\Scripts\python.exe`),
the repo root, the number of checks and the **wall time**; every row carries a measured cost and a
`secs` field in `--json`; `-v` echoes every subprocess with its exit code and its cost; and a run that
measured nothing prints `HOLLOW RUN: 0 of N checks measured anything`, naming the cause when the local
gates all skip (`this python has no mypy / ruff / pytest in it`). `--json` keeps stdout a pure JSON
array and sends the banner and the tally to **stderr**, so `--json > gate.json` is never a blank
terminal — an empty `gate.json` now means the script never started, and the console says so. The
interpreter is named because the deployment is `python:3.12-slim` while the sweep has been
type-checking on 3.14: run it on anything else and the gate warns on the same screen. Subprocesses are
launched with `cwd` at the repo root, so `docker compose` always answers about *this* compose file.
Three tests pin this, one of which fails if the file ever reintroduces a `SyntaxWarning` — the Windows
paths in a non-raw docstring did exactly that, printing a warning on every run.

## 12. The first host run, and the interpreter it exposed

`py -3.12 scripts\host_gate.py --json *> gate.json` on the deployment machine (Docker Desktop up),
2026-12-02. `docs/internal/quality/P17_live_checkpoint.md` quotes the artifacts (the 20-check JSON, the
interpreter banner, `mypy312.log`, `suite.log`, `p5.log`); the numbers below are read off those, not off
the console — the first version of this section was written from the console and three of its lines were
wrong, which is the reason that doc exists.

**Measured green on the host** — the half this sweep could never measure from a sandbox:
`compose_services` (4 containers, both rag-mode sidecars named) · `helper_mode` (`mode=rag`,
`reranker=True`, `image_loaded=False`, `docker_ok=True`) · `rag_sidecars` (reranker-llama:8090 up,
embedder-llama:8091 up) · `logs_quiet` (none of the four §B lines) · `logs_import_shape` ·
`logs_image_payload` · `logs_tracebacks` (none) · `perms_table` (8 CHECKS names resolve on the
container's own `discord.Permissions` 2.7.1) · `anchor_shape` (6 anchors, all typed). **INFO:**
`studio` (`http://host.docker.internal:8888/v1/models` → **HTTP 401**, §14), `logs_fill_counts`
(**coverage 6023/6023, lagging 0**), `legacy_anchor_log`. **Skipped as boundaries:** `lint` (no ruff in
the interpreter used), `logs_shutdown`, `helper_malformed`, `emulated_commands`, `restart_shutdown`.

Tally: **PASS 9 FAIL 3 SKIP 5 INFO 3, wall 9.6 s.**

**Three failures** (backlog #105). §13 says what two of them turned out to be:

| check | host | sandbox |
|---|---|---|
| `type_gate` | **FAIL — verdict: 1 error(s)** at **0.11 s** | clean on 3.14 with the same mypy 2.3.1; `mypy --python-version=3.12` is clean too |
| `suite` | **FAIL — 0 passed** at **0.05 s** | 2 573 passed |
| `rehearsals` | **FAIL** — all five, each `exit 1`, 0.80 s total | all five rehearsals pass |

**Why the first two attempts on the host printed nothing at all.** `.\.venv\Scripts\python.exe -V` wrote
0 bytes to `vtest.log` while `py -3.12 -V` wrote `Python 3.12.3`: the repo's `.venv` held **two venvs in
one folder** — the host's Windows one (`Scripts/`) and a Unix one (`bin/python` → a path that exists
only inside the agent sandbox, and no longer there), created by an agent running `venv` into the shared
working tree. `pyvenv.cfg` then claimed `version_info = 3.12.12` while the base install answering was
3.12.3. A launcher whose base interpreter is gone exits instantly and prints nothing. `AGENTS.md` now
carries the rule (`.venv` belongs to the host; agents never create a venv inside the repo), the skill
carries the rebuild recipe, and `_venv_notes` prints the folder's shape in every run's banner. This is
the same lesson as the interpreter warning, one layer down: **a gate that measures the wrong environment
is worse than no gate, because it looks like an answer.**

The `.venv` was rebuilt after that, and is the folder `P17_live_checkpoint.md` §4 describes: Windows
layout only, `version = 3.12.3`, `requirements.txt` installed, `pytest 9.1.1` present, **no mypy, no
ruff, no coverage**. Which is §13's whole story in one line — that venv can run the suite and cannot run
the type gate.

---

## 13. P17 — what the host run found, and the two FAILs that were the gate lying

`qa/p17-host-findings`, full write-up in `docs/internal/quality/P17_host_findings.md` and the run's
artifacts in `P17_live_checkpoint.md`. The interpreter that ran the static half had the **runtime**
dependencies in it (`requirements.txt`); mypy and ruff live only in
`pyproject.toml [project.optional-dependencies].dev`. So the two tool FAILs were not measurements:

| the console said | the machine said |
|---|---|
| `type_gate FAIL — verdict: 1 error(s)` | `No module named mypy`. The verdict line was mypy's **exit status**, not its count: 1 for one error, 1 for a hundred, 1 for a missing tool. Now it quotes mypy's own `Found N errors`, and a missing mypy gets status 4 → **SKIP** with `pip install -e .[dev]` as the reason |
| `suite FAIL — 0 passed` | `No module named pytest` → invented "0 passed". Now **SKIP** naming the fix, and a run that printed no counts says what it printed |
| `rehearsals FAIL — exit 1` ×5 | `/tmp` scratch dirs resolved to `C:/tmp` (drive root, refused) and `shutil.rmtree` died on git's read-only objects (`WinError 5`). A shared `scripts/_rehearsal_space.py` fixes both; the check now carries the traceback tail, because `FAILED:` lines were the only detail it kept |

**The dangerous one was underneath them.** `main.py::_pid_is_alive` asked "is this PID alive?" with
`os.kill(pid, 0)`. That is a probe on POSIX and `OpenProcess` + **`TerminateProcess`** on Windows, so
on the deployment host the single-instance guard would have **killed the other bot instance** and then
started anyway — and the P10 rehearsal that proved the guard refuses a live lock passed while killing
its own child process. Windows now answers through `GetExitCodeProcess`/`STILL_ACTIVE`, and the
rehearsal checks the thing that was invisible (`victim.poll() is None`).

Also fixed in passing: `coverage_floors.py --update` rewrote all 276 lines of the evidence file to
move three numbers (writer style ≠ file style). The writer now matches the file, and a test asserts
the committed file is byte-identical to what the writer produces.

**Still open — and it is not a type error** (P17 §6). Nothing the host measured showed one: the
`1 error(s)` was `No module named mypy`, and `mypy --python-version=3.12` on the pinned set is clean.
The open item is that **the host's static half has never run** — `type_gate` and `suite` never ran,
`lint` SKIPped — so "mypy: 0 errors over 66 files" is a Python 3.14 statement and "2 573 passed" is a
Python 3.14 / pytest 9.2.0 statement (pyproject pins 9.1.1). Neither has been measured on the machine
the bot ships from. The command that closes it is `P17_live_checkpoint.md` §7. If a real 3.12 run does
report something, `main.py`'s `DEFAULT_IMAGE_MODEL` (`str | None` handed to `openai.AsyncOpenAI(model=…)`)
is the likely site, and the two repairs there — a guard at the call site, or a narrower annotation in
the owner's `config/settings.py` — are not equivalent.

**Standing after P17:** `pytest` 2 573 · `ruff` clean · type gate clean here (3.14, and at a 3.12 target)
/ **host: never ran** · 12 coverage floors held (P10 81.5, P13 98.5, swept total 90.03%) · five
rehearsals green · `host_gate` green on the host's stack (4 containers, helper `mode=rag`, both RAG
sidecars, index 6023/6023, no tracebacks, perms table and anchor shape resolved against the container's
own discord.py). `main` remains held at `d945f18` — the landing decision is §10's, and the evidence
behind it is now a command rather than a promise.

---

## 14. What the host run taught the kit (same package, later commits)

Four changes, each one because a real number on the host was unreadable:

| change | why |
|---|---|
| `check_dev_tools`, **first** in `CHECKS` | a missing mypy arrived as `type_gate FAIL`, a missing pytest as `suite FAIL — 0 passed`, and nothing connected them. The gate now asks its own interpreter for mypy/pytest/ruff and prints one instruction (`pip install -e .[dev]`, mypy 2.3.1 · pytest 9.1.1 · ruff 0.16.8) before the consequences. It probes the trio `pyproject [dev]` declares, and a test reads pyproject to make sure it stays that trio |
| `check_studio` sends a credential | the host answered `HTTP 401` and the gate reported INFO, which is not a decision. It now sends the bearer the image backend itself would send (`IMAGE_INFER_API_KEY`, else `INFER_API_KEY`): 2xx → PASS saying whether it was authenticated; 401/403 **with** the key → **FAIL**, because a card that rejects the bot's credential is a card `/image` cannot paint with; 401 with no key set → INFO naming the variable. The key is never printed |
| the pins quoted in the gate's own strings | it said `pytest==8.4.3`, which pyproject has not pinned for a while (9.1.1). A gate that misquotes the pinned set teaches the wrong install line |
| `/gate.json` and `*.log` gitignored, `P17_live_checkpoint.md` written | a host run leaves UTF-16 artifacts in the repo root. Their content is evidence and belongs in a doc; the files themselves must not ride into a commit |

`tests/test_host_gate.py` is now 139 tests (was 115), including the credential shapes and the pin check.


