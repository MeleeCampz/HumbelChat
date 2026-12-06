# P13 — the scripts & ops package (2026-12-02)

**Package**: `scripts/` — 28 Python + 1 shell + 1 PowerShell. Two of them are production
code that no package owned: `gpu_switch_helper.py` (a compose SERVICE the bot calls
around every image window, 560 lines) and `gpu_switch.sh` (its manual CLI twin). The
rest are offline rehearsals, RAG eval harnesses and one-shot repair tools that a human
runs at a terminal. Plus the two files that decide how those run: `docker-compose.yml`
and `.env.example`.

Branch `qa/p13-scripts`, 8 commits + docs off `refactor/quality-sweep` (`7a3f639`):
`75893ba` §A · `9afcbb8` §B · `ea8a45a` §C · `a171158` §D · `e89ed96` §E ·
`8572230` §F · `ca72a68` §G · `8342399` §H · docs. Host-side checks: `docs/internal/quality/P13_live_checkpoint.md`
(12 checks, **not run yet** — they need the real docker socket, the real 4070 and Studio).

**The rule this package kept asking**: *what would the tree look like if the behaviour
were wrong?* Three of the seven findings are checks — a rehearsal check, a shell exit
code, a coverage entry — that could not report a wrong behaviour.

---

## §A — the P10 rehearsal's foreign-lock check was vacuous

`scripts/qa_p10_main_rehearsal.py` §G "a live process holds the sync lock → the bot skips
the sync" opened `SYNC_MARKER.with_name(".sync.lock")` — **a path the production gate never
opens** — and cleared the in-process flags that the real gate reads. Both halves made the
check un-failable: the bot was not looking at the file the rehearsal wrote.

Fixed in the rehearsal: the lock path is derived the way `bot_core/command_sync.py` derives
it (`SYNC_MARKER.with_name(".commands_sync.lock")`), the state flags are reset the way a
real process start resets them, and the "live process" arm now runs a **real child process**
that holds the lock, so the PID-liveness logic (P10 §D) is exercised rather than asserted.
51/51 checks pass; the reclaim and skip paths are logged and checked.

`python3 scripts/qa_p10_main_rehearsal.py` → 51/51. Proof it bites: with the old path the
rehearsal passes with the lock file named anything; with the derivation fixed, deleting the
child's PID from the lock is what makes the reclaim arm pass.

## §B — the gpu-switch helper's own request surface, and what its answers mean

`scripts/gpu_switch_helper.py` + `scripts/gpu_switch.sh` + `bot_core/image_backend.py`:

* **§B1/§B2 — `do_POST` crashed on a valid-JSON body that was not an object.**
  `"image"`, `null`, `["rag"]` (a hand-run curl, a proxy rewriting the body, a stale client)
  reached `.get("mode")` → `AttributeError` **inside the handler, above every `except`**:
  `http.server` printed a traceback and closed the connection with no response, so the CLI
  reported "helper unreachable" for a request it had itself malformed. Now: parse, require a
  JSON object, answer 400 with the reason.
* **§B3 — a non-JSON sidecar answer read as "not loaded".** `_req`/`_studio` accepted any
  body; an HTML error page from a proxy became `{}` from `_image_status()`, and the load wait
  polled that silence for the whole `IMAGE_LOAD_TIMEOUT_S` (300 s) before saying "not ready".
  `_req(..., require_json=True)` now names the status and the first 160 bytes, and
  `_STATUS_FAILURE_LIMIT = 3` fails the load wait after three failed status reads instead of
  after five minutes of counting a transport error as "not loaded yet".
* **§B4 — `gpu_switch.sh` merged "helper refused" and "helper answered 500".** `curl -sf`
  threw the body away and returned one failure code, so a 500 whose body said *"docker daemon
  unreachable — refusing to switch"* printed "helper unreachable — raw fallback", and the
  `image` arm then ran `docker compose stop reranker-llama embedder-llama` against a card the
  helper had already half-switched — the exact state the helper's refusal exists to prevent
  (AGENTS.md: no half-switched card). The CLI now separates: 0 switched · 1 refused (200 +
  `refused:`, containers untouched) · 2 no HTTP answer · 3 an HTTP error status, body printed.
* **§B5 — the mode read cost 4 Docker round-trips** (`_current_mode()` re-read both
  containers after `state()` had already read them). Consolidated in `state()`/`_current_mode()`.
* **§B6 — `docker_ok` was reported and never read.** With an unreachable daemon the helper
  derives its mode from `_docker_running` reads that each swallow their own failure as False,
  so it answers `mode="image"` with both sidecars "stopped" — and `ensure_image_mode` believed
  it: it skipped its own switch and told the retrievers the card was image-side. `docker_ok`
  has been in the payload since the 2026-11-05 docker.sock incident; the bot now logs
  `docker_ok=false … not a measurement` (observability only, deliberately — a hand-opened
  image window still works with a broken mount, and the rag restore at the end of the window
  is where a broken mount has to fail).
* **§B7 — `e.read()` on an HTTPError with no readable body raised `AttributeError`** inside
  the load path, turning a named load failure into an anonymous 500. The message now falls
  back to `str(e)` and always names the code.

68 tests in `tests/test_gpu_switch_helper.py` (was 21), including the docker TCP transport
over a real loopback listener, the Studio read over a real socket with its Bearer key
asserted, and the entrypoint booted as a real service answering `GET /mode`.

## §C — the service joins the swept surface

`pyproject.toml` `[tool.coverage.run].source` gains `scripts`, with the other 27 scripts
omitted **by name** (they read gitignored `data/`, talk to live sidecars, and run by hand —
a 0 % entry would drag the total while measuring nothing). `tests/test_coverage_ratchet.py`
reads the omit list with `tomllib`/`fnmatch` and asserts every `scripts/*.py` is swept or
named, and that no swept entry is also omitted: the next script can neither silently join at
0 % nor silently escape the floor — which is how this one escaped.

New floor `P13_ops_scripts`: **77.7 % → 97.9 %** (287 stmts, 6 missing: the
`if __name__ == "__main__"` serve-forever block, run by the subprocess boot test coverage.py
cannot see, and two docker error-raise tails). Swept source **89.10 % → 89.71 %**. All 12
package floors hold.

## §D — the helper's other half lives in three files that nothing kept in step

`docker-compose.yml` published `127.0.0.1:8082:8080` while `scripts/gpu_switch.sh` talks to
`${HOST_GPU_SWITCH_PORT:-8082}`. Setting the variable the CLI documents moved the CLI and left
the service where it was: every `gpu_switch.sh` command then reported "gpu-switch helper
unreachable" against a service that was running fine. The mapping now substitutes the same
variable with the same default.

Six helper-only variables (`HOST_GPU_SWITCH_PORT`, `PORT`, `RERANKER_CONTAINER`,
`EMBEDDER_CONTAINER`, `DOCKER_SOCKET`, `STUDIO_URL`, `HEALTH_TIMEOUT_S`) were read by
production code and documented nowhere: the helper shares the bot's `.env` (`env_file: .env`)
but `config/settings.py` never sees them. `.env.example` now has a block for them with their
defaults and the warning that they move with `docker-compose.yml`.

`TestComposeContract` (3 tests) reads the three files as text and holds them together —
published port = CLI default = documented default; mapped container port = the port the helper
listens on = the port its healthcheck probes; the helper's container-name defaults are names
compose actually creates. Proven to bite: hardcoding the port back, or renaming one container,
fails them with the message an operator would need.

## §E — what each hand-run tool says about running it

Audited all 28 scripts and all 11 `data/*/tools/` scripts: every one has a header docstring;
four did not say how they are run.

* **`scripts/gguf_head_check.py` had a real footgun.** It asked for `bytes=0-32000000` of a
  GGUF and then `r.read()`. A server that ignores the Range header answers **200 with the
  entire file**, so "look at the tensor list" could stream a 12 GB model into RAM. It now
  requires 206 Partial Content, reads only the requested length, and says what to do instead.
* `scripts/rag_mode_compare.py` documented its method and its isolation over 100 lines and
  never said how to run it. Added the recipe and the trap that matters: `/app/scripts` is the
  image's `COPY . .`, not a mount — after editing a harness on the host, re-running it runs
  the version the image was built with, which is how a "re-run" reproduces a finding that was
  already fixed. Same warning added to `scripts/image_rewrite_trace.py`.
* `scripts/gpu_switch_helper.py` got a Run block: compose owns it, `gpu_switch.sh` is the
  manual twin, running it by hand means supplying `DOCKER_SOCKET`/`DOCKER_HOST` and Studio
  reachability yourself, and its port has **no auth** — loopback only, never `0.0.0.0`.
* `data/` tools: nothing to add — each already carries "PRIVATE TOOL — do not commit or
  distribute (DDB ToS section V)" or "run ON YOUR OWN MACHINE with a signed-in DDB session".
  What was missing is in `AGENTS.md`: the two `PIPELINE.md` files it tells every reader (and
  every agent) to read before touching `data/` are **gitignored**, along with every tool under
  `data/` — a fresh clone or a `--clone` sandbox does not have them. AGENTS.md now says so, and
  says not to un-ignore them to make a task easier.

## §F — tests for what may sit in the tree, including what git cannot see

`tests/test_repo_hygiene.py` (12 tests at §F; 17 after §H). The audit found two undeclared probe scripts
(`scripts/env_probe.py`, `scripts/imports_probe.py`) reading the agent harness's own `PI_*`
variables — a live config checker, useless to anyone else. They are gone from the tree; these
are the checks that keep them gone: scratch-named scripts rejected in the index **and** in the
working tree; no repo file reads `PI_*`; every script has a header ≥ 120 chars **and** a line
saying how it is run (`_sandbox_shim.py` is exempt — imported, not run — and its own check
asserts it says it must be imported before `load_dotenv` and names `guard_vector_cache`); the
private `data/` pipeline stays untracked, every `.py` under it lives under a `tools/` directory
or is in an allow-list carrying its reason, and each has a docstring, because an ignored script
gets a header or it gets nothing.

The design point: a P12-style hygiene audit written against `git ls-files` checks the index,
and **every probe script this repo has collected by accident was untracked**. The guards walk
the tree.

## §G — the rehearsal that printed a check it could not fail, and the lint gate

`scripts/qa_p8_items_rehearsal.py` carried
`check("re-recording moves the message to the fresh end", True, "(see check below)")` —
permanently green; the real assertion is a few lines below it. Removed: 52/52 → 51/51, which
is the honest count. (The file's two other literal-`True` calls sit in `except` arms with the
not-raised case checked `False` just above them; they stay.)

`ruff check .` green for the first time in this sweep: 10 errors at the branch point (9
pre-existing, verified file by file against `7a3f639`; 1 introduced by §B) — unused imports in
`tests/test_botperms.py`, `tests/test_p4_truncated_response.py` and the new helper tests; dead
locals in `tests/test_sessions.py`, `tests/test_vault_sync.py` and
`scripts/rag_probe5_gemma_compare.py`.

---

---

## §H — the triage: seven measurement probes get a shelf that explains itself

The plan for this package said *document the reusable ones, move the superseded probes to
`scripts/experiments/` with a README, delete the truly dead*. The classification turned out
to be a question the tree can answer, not a judgment call:

> **Is there a live instruction elsewhere in the repo that sends a reader to this file?**

Six scripts pass it. `docs/configuration.md` says *"do not shrink `RERANK_TOP_K` / `RERANK_MAX_CHARS` or the server's `-c` context
without re-running `scripts/rag_floor_probe.py`"*
— that sentence makes it a tool, so it stayed, alongside `rag_eval.py`, `rag_benchmark.py`,
`rag_answer_eval.py`, `rag_agent_probe.py`, `rag_mode_compare.py`, plus `contextual_reindex.py`
and the two `e2e_*` harnesses named by `docs/rag.md` / `docs/e2e-testing.md`. Seven did not:
the 2026-09/2026-10 probes whose measurement is already written up in a dated analysis doc.

Moved (`git mv`, history intact): `rag_probe`, `rag_probe_after`, `rag_probe_after2`,
`rag_probe2_embed_compare`, `rag_probe3_table_test`, `rag_probe4_variants`,
`rag_probe5_gemma_compare` → **`scripts/experiments/`**, each header now opening with "a
MEASUREMENT RECORD, not a tool" and its in-container path corrected
(`/app/scripts/experiments/…`).

**`scripts/experiments/README.md` is an inventory, and it is enforced in both directions**:
every file on the shelf has a row (question asked · what it answered · the doc the result
landed in · what superseded it), every row names a file that exists, and every row names a
**document** — because without that link the next reader cannot tell a probe from a tool.
The supersessions are real code, not guesses: the armor-table prototype became
`kb/chunker.py::_table_to_plain_text`; the probe's "simulated rewriter" arm became
`kb/query_rewriter.py` behind `RAG_QUERY_REWRITER`; the three 33-query probes became the
golden set embedded verbatim in `scripts/rag_eval.py` (added 2026-10-10, which is why
`rag_eval.py`'s "keep it in sync with `rag_probe_after2.py`" instruction was deleted — the
shelf is a record, not something to keep in step with).

**Nothing was deleted.** A probe is the only way to re-derive a number that a setting is
sitting on; `git rm` would have made those settings unfalsifiable. Moving is reversible and
keeps `git log --follow` working.

**The guards** (in `tests/test_repo_hygiene.py`): the documentation guards now walk
`scripts/**`, not the top level — a filed-away probe still has to say what it measured and
how it was run; the shelf's README is checked from both sides; and the docs that send a
reader to a script are checked to still point at a file that exists. Proof they bite: a
planted `scripts/experiments/zz_unlisted_probe.py` + `scripts/zz_planted.py` failed **five**
guards at once, and `git mv scripts/rag_floor_probe.py scripts/experiments/` failed with
`docs/configuration.md → scripts/rag_floor_probe.py` — the very sentence that keeps it in
`scripts/`.

**Docs annotated, not rewritten.** `RAG_ANALYSIS_2026-09-27`, `RAG_PIPELINE_REVIEW_2026-10`
and `RAG_CODE_REVIEW_2026-11` (R7, **still un-run**) now name current paths; the pipeline
review got a status note saying its "replay queries against the live stack" half exists as
`rag_eval`/`rag_benchmark` while the **campaign-traffic curation half of that proposal is
still open**. `00_baseline.md`'s historical ruff count keeps its wording with a
parenthetical — it records a measurement at the cut, it is not an instruction.

**One side effect, said out loud:** `rag_probe_after2.py` was the only tracked `.py` stored
with CRLF, so its header edit reads as a 214-line diff while the change is four lines. It is
LF now, like the rest of the tree; the remaining CRLF outlier is `tests/test_rag_cpu_pipeline.py`,
left as an open hygiene item rather than smuggled into a scripts commit.

Also in `8342399`: `scripts/coverage_floors.py` printed **`ok (rounding)`** for a package
passing only inside the ratchet's 0.05-point allowance. **Deleted 2026-12-06** together
with the allowance itself: floors are stored to two decimals now and TOLERANCE is 0, so
there is no band between the floor and the measurement to name. The reason it existed —
`92.76% floor 92.80%  ok` otherwise reads like a broken gate, and a gate that reads like a
broken gate gets ignored instead of read. Two tests pin the leash (0.04 down passes and says
so; 0.20 down fails and does not claim rounding).

## Numbers

| | before P13 (`7a3f639`) | after |
|---|---|---|
| suite | 2286 passed | **2306 passed** (32 s) |
| `tests/test_gpu_switch_helper.py` | 21 tests | **68** |
| `tests/test_repo_hygiene.py` | — | **17** |
| scripts in `scripts/` | 28 Python | **21 Python + 7 in `scripts/experiments/`** (0 deleted) |
| `scripts/gpu_switch_helper.py` coverage | 77.7 % (measured, no floor) | **97.9 %**, floor `P13_ops_scripts` |
| swept source | 89.10 % | **89.71 %** (13 262 stmts, 1364 uncovered) |
| offline rehearsal checks | 17+52+35+51+24 | **17+51+35+51+24 = 178**, all green |
| `ruff check .` | 10 errors | **0** |

Every rehearsal re-run on this branch: `qa_p5` 24/24 · `qa_p6` 17/17 · `qa_p8` 51/51 ·
`qa_p10` 51/51 · `qa_p11` 35/35 (0 failed, 0 n/a).

## Open, named

1. **The pipeline docs are private and therefore invisible to a clone.** Both `PIPELINE.md`
   files are titled "private — do not publish" and the harvesters cite DDB ToS V, so they stay
   out of git by the owner's own rule. The consequence is now documented in AGENTS.md; whether
   a *public-safe* summary belongs in `docs/internal/` is the owner's call, not a sweep
   decision.
2. **`BOT_DISCORD_LOG_LEVEL`, `HOST_GPU_SWITCH_PORT` and the five other helper variables are
   not in `config/settings.py`.** Deliberate: `config/settings.py` is the bot's surface and the
   helper is a separate service. `TestComposeContract` is what keeps them consistent instead.
3. **`gpu_switch.sh`'s raw-docker fallback** still runs `docker compose stop/start` when the
   helper is down (that is the point of the fallback), which means the operator — not the
   helper — is the one holding the no-half-switched-card rule in that path. Documented in the
   script; a live checkpoint item.
4. **`gpu_switch_helper.py`'s 6 uncovered lines** are the `__main__` serve-forever block
   (exercised in a subprocess coverage.py cannot see) and two docker error-raise tails.
5. **`tests/test_rag_cpu_pipeline.py` is the last tracked file stored with CRLF.** Cosmetic;
   it belongs in the cross-cutting pass with a guard that says "no CRLF in tracked text", not
   in a scripts commit.
6. **R7 is still un-run** (`RAG_CODE_REVIEW_2026-11`): the lexical leg has never been A/B'd
   with and without contextual lines. The instrument exists (`scripts/rag_eval.py`); the
   measurement does not. ~1 h, measurement only.
7. **The golden set was never curated from real campaign traffic.** `RAG_PIPELINE_REVIEW_2026-10`
   asked for ~30 questions *from campaign traffic with an expected file/section each*; what
   exists is the 33 torture/regression queries the 2026-09 probes carried into `rag_eval.py`.
   Named in that doc's status note as the open half of its own proposal.

## Decisions made while unattended

1. **The compose port became variable-driven rather than deleting the variable.** Both options
   fix the mismatch; substituting `${HOST_GPU_SWITCH_PORT:-8082}` keeps every existing command
   working byte-identically when the variable is unset, and makes the documented variable mean
   what it says.
2. **`docker_ok` is observability, not a gate.** Refusing a paint when the helper cannot read
   its own mount would break an image window the operator opened by hand. The bot logs it; the
   rag restore at the end of the window is where a broken mount must fail. A test asserts the
   log and a test asserts the *absence* of a refusal.
3. **The helper's env variables were documented in `.env.example`, not moved into
   `config/settings.py`.** The bot must not grow a dependency on a sibling service's knobs.
4. **The hygiene guards walk the working tree, not the index.** A guard that only sees tracked
   files cannot catch the case that actually happened. `.venv`/`.git`/`__pycache__` are skipped;
   `data/` has its own rule so the private tools are not caught by a scratch-name pattern.
5. **`data/` tools were not rewritten.** Their headers already satisfy the audit; the gap was in
   AGENTS.md's claim about where the pipeline documentation lives. Editing gitignored pipeline
   scripts on the owner's mount, unreviewed, was not the safe move.
6. **The P8 rehearsal's check count was reduced rather than the placeholder re-pointed.**
   51 checks that can fail is worth more than 52 numbers, and the old number stays in the P8
   docs and backlog records with a note saying why it moved.
7. **Ruff errors were fixed in-package** rather than left for a later step: 9 of 10 are one-line
   deletions, and a sweep that reports "all green" must be able to say so about the gate it ran.
8. **The triage boundary is a question the tree answers** ("does a live instruction send a
   reader to this file?"), not a feel for which scripts look old — and the boundary is then
   *held* by a test that fails when someone moves a tool across it without updating the
   instruction. `rag_floor_probe.py` is the case that proved the test works.
9. **Nothing was deleted in the triage.** The plan allowed deleting "the truly dead"; every
   candidate turned out to be the only way to re-derive a number a setting rests on, so all
   seven were moved. A shelf with an enforced inventory is reversible and keeps `git log
   --follow`; an `rm` is neither.
