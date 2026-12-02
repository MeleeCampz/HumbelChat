# QA 00 — Sweep baseline gate

**Where:** sweep trunk `refactor/quality-sweep`, cut from `refactor/message-delivery` @ `49b648a`
(main is 17 commits behind that tip; `main..HEAD` is the image-prompt work + the delivery fix).
**When:** first step of the package-by-package quality sweep.
**This file changes no behaviour.** It records the numbers every later package is measured against.

---

## 1. Tooling, and the one caveat that applies to every package

Pinned from `pyproject.toml [project.optional-dependencies] dev`:

| tool | pinned | installed in sandbox |
|---|---|---|
| ruff | 0.16.8 | 0.16.8 ✅ |
| mypy | 2.3.1 | 2.3.1 ✅ (compiled) |
| pytest-cov / coverage | 7.0.0 / — | 7.0.0 / coverage 7.18.0 ✅ |
| pytest | 9.1.1 | **9.2.0** (sandbox pre-existing, not downgraded) |
| numpy | 1.26.4 | **2.5.4** (sandbox pre-existing) |

Tools were installed with `pip install --user --break-system-packages` into `~/.local`
(the sandbox image is externally-managed and `python3-venv` is not present), and
`~/.local/bin` was added to `PATH` in `/etc/sandbox-persistent.sh`.

**CAVEAT that must be repeated in every package findings doc:** the sandbox runs
**Python 3.14** while `pyproject.toml` sets `mypy python_version = "3.12"` and the real
dev env is the Windows `.venv` (3.12). A type error that depends on the interpreter
version must be re-confirmed in the Windows `.venv` before a package is called strict-clean.
`.venv/` in this tree is the Windows venv and its binaries are not runnable here.

## 2. The gate, exactly as it was run

```bash
python3 -m pytest -q -p no:cacheprovider --cov --cov-report=   # 1588 passed, 10 warnings, 35.8 s
coverage json -o cov.json && <aggregate per package>
ruff check .                                                  # project config: select = ["E9","F"]
mypy bot_core commands kb utils config main.py               # project config (legacy modules relaxed)
mypy --strict --follow-imports=skip bot_core/ai_runs.py commands/ai_stop_command.py utils/typing_loop.py
# P14 §E replaced both lines: `strict = true` is global, the three per-module overrides are
# gone, and the gate is `python3 scripts/type_gate.py`. The second invocation above is the one
# that manufactures errors — the same targets with --follow-imports=skip report ~75, ~50 of
# them `untyped-decorator` in commands/registration.py, because skipping imports makes
# discord.py read as untyped (scripts/type_gate.py --explain keeps the measurement).
```

There is **no CI runner in this repo** — `.github/workflows` does not exist. The "CI enforces
this" comment in `pyproject.toml` describes an intent, not a gate that runs; every number below
was produced by hand.

## 3. Baseline numbers

### Tests
**1588 passed**, 10 warnings, ~24–36 s. This is the number every package must keep (plus new tests).

### ruff (`select = ["E9", "F"]`) — RED: 31 errors

| code | count | where |
|---|---|---|
| F821 undefined-name | 15 | `bot_core/image_prompt.py` (14), `bot_core/images.py` (1) |
| F841 unused-variable | 9 | 3 in `image_prompt.py`, 1 in `scripts/rag_probe5_gemma_compare.py` (in `scripts/experiments/` since P13 §H), 5 in tests |
| F401 unused-import | 7 | `image_prompt.py`, `images.py`, 5 in tests |

By area: **bot_core 20** (17 `image_prompt.py` + 2 `images.py`, both owned by **P11, which is
behavior-frozen**), scripts 1 (P13), tests 10 (P12). Zero in `utils/`, `config/`, `kb/`, `commands/`.

Verified fact, not an assumption: both files carry `from __future__ import annotations`
(`image_prompt.py:30`, `images.py:20`), so the undefined `Sequence` / `Iterable` names are
**deferred annotation strings — no runtime NameError today**. They are still real debt: the
names are missing from the module's imports, and mypy reports them (15 `[name-defined]`).
They also mean those two modules can never pass `mypy --strict` as they stand.

The gate has been red before this sweep: `git show main:…` for the same two files gives
**16 errors on `main`** (incl. an `F402` shadowed-import that no longer fires on this tip).
The `pyproject.toml` comment "is green on the current tree" is not true of either tree.

### mypy (project config, all prod packages + `main.py`) — 90 errors in 13 files

| file | errors | owning package |
|---|---|---|
| `bot_core/image_prompt.py` | 34 | **P11 (frozen)** |
| `bot_core/images.py` | 25 | **P11 (frozen)** |
| `commands/generate_image_command.py` | 8 | P11 |
| `bot_core/session_images.py` | 7 | P5 |
| `kb/contextual_gen.py` | 6 | P6 |
| `commands/kb_commands.py` | 6 | P9 |
| `main.py` | 4 | P10 |
| `bot_core/sessions.py` | 3 | P5 |
| `bot_core/ai_client.py` | 3 | P4 |
| `kb/tools.py` 2, `kb/retrievers.py` 1, `kb/query_rewriter.py` 1 | 4 | P7 |
| `bot_core/channel_delivery.py` | 1 | P3 |

Top codes: `no-untyped-def` 18, `name-defined` 15, `type-arg` 11, `attr-defined` 10,
`arg-type` 9, `assignment` 6, `union-attr` 4.

**The strict list passes today:** `mypy --strict --follow-imports=skip` on
`bot_core/ai_runs.py`, `commands/ai_stop_command.py`, `utils/typing_loop.py` → *Success*.

**Consequence for the sweep gate:** 59 of the 90 errors live in the two frozen files. P11 may
not restructure `image_prompt.py`, so for P11 the gate is **"no new mypy errors, no new ruff
errors"** and those 59 are reported into the analysis doc rather than fixed. Everywhere else the
gate is a real reduction.

### Coverage — 87.1 % statements overall (11 334 stmts, 1 464 missing)

`[tool.coverage.run] source = ["bot_core","commands","kb","utils","config"]`; **branch coverage
is not enabled**, so the ratchet metric is statement coverage. `main.py` is **not in the source
list** even though 8 test files import it — measured separately with `--cov=main`: 72.0 %.
Adding `main` to the source list is a P10/P12 decision.

| area | files | stmts | missing | cov % |
|---|---|---|---|---|
| `bot_core` | 22 | 5279 | 566 | 89.3 |
| `kb` | 13 | 3238 | 516 | 84.1 |
| `commands` | 14 | 1659 | 268 | 83.8 |
| `utils` | 9 | 880 | 94 | 89.3 |
| `config` | 3 | 278 | 20 | 92.8 |

Worst prod files: `commands/ai_stop_command.py` **0.0 %** (10 stmts, and it *is* on the mypy
strict list — strict but never executed by a test), `commands/sync_command.py` 55.6 %,
`commands/perms_command.py` 65.9 %, `kb/vector_db.py` 72.8 %, `bot_core/ai_runs.py` 73.1 %,
`bot_core/health.py` 75.0 %, `kb/reranker.py` 78.0 %.

## 4. Package map and the coverage floors (the ratchet)

Floors are recorded in **`docs/internal/quality/coverage_floors.json`** — a package's floor may
only rise; a drop needs written justification in that package's findings doc. At P12 a test reads
that file and fails on a drop.

| pkg | owns | floor % | stmts | missing |
|---|---|---|---|---|
| P1 utils | `utils/*.py` (9) | **89.3** | 880 | 94 |
| P2 config | `config/*.py` (3) | **92.8** | 278 | 20 |
| P3 delivery | `channel_delivery`, `reminders`, `perms_report`, `history` | **89.2** | 584 | 63 |
| P4 ai | `ai_client`, `agent_loop`, `ai_runs`, `errors` | **88.8** | 961 | 108 |
| P5 sessions | `sessions`, `session_images`, `turn_logger`, `vault_sync`, `session_commands` | **86.1** | 1630 | 226 |
| P6 kb index | `index`, `vector_db`, `embedder`, `chunker`, `reader`, `lexical`, `storage`, `contextual_gen` | **83.9** | 2104 | 339 |
| P7 kb retrieval | `retrievers`, `tools`, `query_rewriter`, `reranker` | **84.4** | 1134 | 177 |
| P8 items/rolls | `item_tables`, `item_search`, `item_state`, `roll_buttons`, `item_commands`, `roll_items_command` | **89.8** | 910 | 93 |
| P9 commands | the other 9 `commands/*.py` | **81.5** | 622 | 115 |
| P10 main/lifecycle | `main.py`, `health`, `command_sync` | **73.4** | 665 | 177 |
| P11 image pipeline *(frozen)* | `images`, `image_prompt`, `prompt_profile`, `generate_image_command` | **90.7** | 1884 | 175 |
| — | **swept total** | **86.4** | 11 652 | 1 587 |

`scripts/` (4 331 LOC, 21 files) and `data/*/tools/` stay out of the coverage source (decision),
so they carry no floor.

## 5. What this step deliberately did **not** do

- No `git add -A`: the working tree still carries an unrelated deletion of
  `docs/image-backend-api.md`, which stays out of every sweep commit.
- No `ruff --fix`, no type fixes: fixing here would attribute work to the wrong package.
- No branch beyond the trunk: `qa/p1-utils` is cut from this tip as the next step starts.
- `pytest`/`numpy` were left at the sandbox versions (9.2.0 / 2.5.4) rather than downgraded to
  the pins: the suite is green as it is, and a downgrade would mix a dependency change into a
  baseline record. Numbers produced by the pinned tools (ruff, mypy) are version-exact.
