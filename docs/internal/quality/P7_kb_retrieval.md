# P7 — the KB retrieval package (sweep step 8)

Branch `qa/p7-kb-retrieval`, cut from the sweep trunk (`refactor/quality-sweep` @ `f608d0d`, the P6 tip).
Files: `kb/retrievers.py` (1081 → 1098 LOC), `kb/tools.py` (869 → 1002), `kb/vector_db.py` (488 → 576,
the §F move), `kb/index.py` (1995 → 2000), `kb/lexical.py` (92 → 98, comment only),
`kb/contextual_gen.py`, `commands/kb_commands.py`, `bot_core/agent_loop.py` (+12),
`scripts/qa_p6_kb_index_rehearsal.py`. Diff: **+1841 / −782 over 16 files.**

**10 measured findings: 9 fixed, 1 pinned (`§H`).** New tests: **33** in `tests/test_p7_kb_retrieval.py`
(new file) plus edits in 6 existing test files (suite **1911 → 1945**).

**The new tests were run against the pre-fix code** (a clean worktree at `refactor/quality-sweep` with
the package's test files copied onto the trunk source): **27 failed, 212 passed** across
`test_p7_kb_retrieval.py`, `test_kb_tools.py`, `test_vector_chunk_selection.py`, `test_p6_kb_index.py`,
`test_rag_cpu_pipeline.py`, `test_contextual_reembed.py`, `test_rag_review_fixes_2026_11.py`.
The 12 green-both tests in the new file are invariants the fixes must not break:

| test | why it is green on both arms |
|---|---|
| `TestDenseLegFailure…::test_invariant_both_legs_empty_still_falls_back_to_the_window_scan` | §A must not remove the window scan; it must only demote it to **after** the lexical leg. |
| `TestScopedSearchCandidates::test_lore_scope_still_excludes_the_rulebook` | §B widens the candidate set; the scope filter itself must keep working exactly as before. |
| `…::test_unknown_scope_is_a_correction_not_a_silence` | the scope-correction message predates §B and must survive the rewrite of the legs. |
| `TestRetrievalStrategySource::test_unknown_strategy_still_warns_and_uses_keyword` | §C moves where the setting is read; the warn-and-degrade branch is unchanged. |
| `TestChunkBudgetHasOneSource::test_default_char_cap_follows_the_setting` | the char cap already followed the setting; §D is about the *chunk* cap. Its red partner is `test_module_declares_no_shadow_budgets`. |
| `…::test_explicit_arguments_still_win` | §D must not stop a caller from overriding the budget explicitly. |
| `TestToolResultBudgetIsOneNumber::test_sections_that_fit_are_still_delivered_whole` | §E adds a "what did not fit" note only when something did not fit. |
| `test_roster_numbers_are_the_positions_session_file_matches` | §G changes the ORDER key, not the meaning of an ordinal: `/session_file N` still matches the Nth oldest. |
| `TestBM25IDFFloor` (all four) | §H is a PIN — it is green on both arms by design, and its job is to make any future change a decision. |
| `test_dense_top_is_none_only_when_the_dense_leg_scored_nothing` | §K must keep the None branch meaningful. (It was red on the trunk for a different reason — the dead-leg path there never reached the lexical leg at all, §A.) |

**Commit shape (bisectability).** Defect-sequential: `02d3079` §A · `03025d8` §B · `741f88f` §C ·
`c954b38` §D · `1424e78` §E · `0584904` §F · `d9520c2` §G+§H+§I+§J+§K · `30f8d62` line-ending cleanup.
§G/§I/§J/§K are one commit because they are one file's roster/legs region and splitting them would have
left a commit whose tests the next commit had not been written for yet.

**Gates.** `pytest` **1945 passed** (trunk gate: 1911) · package coverage against the recorded floors:

| file | floor before | after | Δ |
|---|---|---|---|
| `kb/retrievers.py` | 78.9 | **81.0** | +2.1 |
| `kb/tools.py` | 91.2 | **91.6** | +0.4 |
| `kb/query_rewriter.py` | 89.9 | 89.9 | — |
| `kb/reranker.py` | 78.0 | 78.0 | — |
| **package (4 files, 1161 stmts)** | 84.4 | **85.7** | +1.3 |

`kb/vector_db.py` is a **P6** file that §F edited, so P6's floor was re-verified on this tree:
72.8 → **75.1** for that file and 85.5 → **85.5** for the P6 package (322 missing of 2228 stmts) —
no P6 file dropped. Swept total 88.3 → **88.4** (12 024 stmts, 1392 missing).

`ruff check .` **31 → 30** errors: this package removed two imports its own changes made stale
(`json` in the P7 test file, a function-local `pathlib` in `test_rag_review_fixes_2026_11.py`). The
remaining 30 are the pre-existing ones, 24 of them in the frozen image-pipeline files.
`mypy bot_core commands kb utils config main.py` **90 → 89**; the `kb/` share is 12
(`contextual_gen.py` 6, `vector_db.py` 2, `tools.py` 2, `retrievers.py` 1, `query_rewriter.py` 1) —
all pre-existing, none introduced here. `mypy --strict` on the strict trio: still *Success*.
CAVEAT (standing): the sandbox is Python 3.14, the project is 3.12 — anything interpreter-sensitive
must be re-confirmed in the Windows `.venv`.

---

## §A — a dead dense leg jumped past the live lexical leg

`_retrieve_vector` read an empty dense ranking as "vector retrieval failed" and went to
`kb.reader.py`'s first-300-lines window scan, skipping the BM25 leg over the index that was already in
memory. One layer up the two situations are indistinguishable: `KBVectorIndex.query_with_embeddings`
swallows an embedder failure into `([], [])`. Measured in a probe (`/tmp/p7/probe.py`): embedder dying
mid-query → BM25 calls `[]`, documents came from the window scan. The weakest engine in the package
answered while the second-best was loaded.

**Fix:** keep the empty ranking, run the lexical leg, and reach the window scan only when **neither**
leg answered. `ranked` / `dense_scores` are now bound before the legs run — the old early return hid an
`UnboundLocalError` on exactly this path, because the selection and floor code reads them whatever the
dense leg did. `kb/vector_db.py` logs the swallowed failure with its error type, so "no hits" and
"the embed sidecar died" are no longer the same log line.

## §B — `search_kb(scope=…)` filtered its own top-k head, not the corpus

Both legs are windowed (`RAG_DENSE_TOP_K`, `max(top_k*3, 24)`) and the scope filter was applied
**after** the cut. On a ~6k-chunk vault an in-scope chunk ranked below both windows never reached
`keep()`: the tool answered *"No hits for 'plate armor' in scope 'rules'"* about content that IS
indexed, and the model went back to guessing file names — the behaviour #83 built these tools to stop.
Measured: a 201-chunk fixture with the rule chunk outside both windows returns "No hits in scope"
before the fix, the hit after.

**Fix:** a scoped call ranks the **whole corpus** in both legs. Cost measured, not assumed: BM25
already scores every chunk before truncating, and a full sort of ~6k rows is under 10 ms. Unscoped
calls keep their windows. `_corpus_size()` is the duck-typed chunk count so the test doubles still work.

## §C — the retrieval strategy had two sources and the documented one was inert

`kb/retrievers.py` carried `DEFAULT_METHOD = os.getenv("RAG_RETRIEVAL_METHOD", …)` evaluated **at import
time**, while `config/settings.py` read the same variable into `RAG_RETRIEVAL_METHOD`. The knob written
in `.env.example` was inert for every caller that did not pass `strategy=` — the `/ai` RAG path and
every KB tool. **Fix:** `default_method()` resolved at call time; `retrieve_kb_documents(strategy=None)`
follows it and `kb_commands` asks for it explicitly. Test `test_no_env_read_in_the_module` scans the
module's AST so a re-introduction is a test failure, not a code review catch.

## §D — one stage, two per-file chunk budgets

`kb/retrievers.py` declared `MAX_CHUNKS_PER_FILE = 5` and `MAX_CHARS_PER_FILE = 24_000` next to
`RAG_MAX_CHUNKS_PER_FILE` (default **3**) / `RAG_MAX_CHARS_PER_FILE`, and `select_ranked_chunks` used
the module copies as defaults: the RAG path (which passes the argument) attached 3 chunks per file, any
caller that omitted it attached 5. `MAX_CHARS_PER_FILE` was read by nothing. **Fix:** the settings are
the only source and both caps resolve per call. `tests/test_vector_chunk_selection.py` had a test that
*named the cap in a comment* while relying on the module copy — it now passes the budget explicitly,
and a new test pins that the default follows the setting.

## §E — the tool cap and the delivered cap were different numbers

`kb/tools.py` capped whole-file reads at a private `_READ_FILE_CAP = 40 000` while
`bot_core/agent_loop.py` sliced **every** tool message at a hard-coded `4000`. Measured on the real
party sheet: `read_section` produced **30 370 chars / 12 sections**, the model received **4 000 chars /
2 sections** cut mid-sentence, and the turn log recorded `result_chars=30370` — every log afterwards
described a read the model never had.

**Fix:** `TOOL_RESULT_CAP = 4000` is public in `kb/tools.py` and is the one cap; `agent_loop` imports it
(the test asserts both facts, plus that neither module carries a second number). A whole-file read now
fills the budget section-by-section and **names the sections it could not deliver**, with a re-read
recipe; the note shortens before the budget is exceeded, because the cap is the guarantee and the names
are the bonus. `result_chars` records the length the model actually received, with
`result_chars_from_tool` when a tool overshoots, and the fallback transcript carries the same text.

## §F — the BM25 corpus moved to the object that owns the doc list (the cycle edge is gone)

`kb/index.py::_warm_retrieval_caches` did `import kb.retrievers as R; R._get_bm25(idx)` — the one edge
that made `kb.index` and `kb.retrievers` a real import cycle. It existed to warm a corpus `kb.retrievers`
owned, cached against the identity of `idx._docs`: the package that **mutates** the list had to import
the package that **cached** it just to keep the cache honest, and a corpus that outlives its list ranks
text that is no longer in the index (the same class of bug P6 §6 fixed).

**Fix:** the corpus lives on `KBVectorIndex` (`bm25()`, `lexical_corpus()`, `iter_passages()`, with the
build lock `R6b` added); invalidation is by construction, because the cache sits on the object whose
mutation replaces the list. `kb.retrievers` kept the ranking (`_lexical_ranking`) and lost
`_bm25_cache` / `_get_bm25`. `lexical_corpus()` returns `(corpus, [(retrieval_name, passage_text), …])`
built from **one** doc-list object — the previous shape read `bm25.scores(query)` and then walked
`idx._docs` again by index, which can pair one generation's scores with another generation's names.
Three tests pin the tree fact: `kb/index.py` imports no `kb.retrievers`; `kb/vector_db.py` imports
`kb.lexical` (the algorithm) and no `kb.retrievers`; and a mutation invalidates the corpus with nobody
calling an invalidator.

Class-level defaults for `_bm25_cache` / `_bm25_lock` are required: `KBVectorIndex.from_entries` builds
by `cls.__new__` (the same reason `_mat_cache` is set there) and test ducks skip both constructors — the
first run after the move proved the gap in three tests. Test patch targets moved in the same commit:
`test_contextual_reembed.py`, `test_rag_cpu_pipeline.py` (its caching test now runs the **real** method
on a `KBVectorIndex` subclass that builds no embedder), `test_rag_review_fixes_2026_11.py`,
`test_p6_kb_index.py` (`_fill_store`'s duck is now a `KBVectorIndex` subclass),
`scripts/qa_p6_kb_index_rehearsal.py`.

## §G — the session roster was ordered by a date line that is often absent

`_session_roster_entries` sorted by `(date, index)` and made the ordinal the position in that list.
A `notes.md` with no `- Started:` line gave `date=""`, which sorts before every real date: with
SESSION_01 (dated) and SESSION_02 (no Started line), `list_sessions` told the model SESSION_02 was
**"Session 1"**, and `/session_file 1` returned the wrong session. A vault that stopped putting dates
in folder names cannot be ordered by them, and a missing header line is not evidence that a session
predates the campaign.

**Fix:** the key is `(index, date, name)` — the folder number orders, the date only breaks a tie between
two folders carrying the same number (the legacy `YYYY-MM-DD_NN` form produces those: the existing test
fixture has `2026-10-07_02` and `2026-10-20_02_Back_to_Alderheart`), and the name makes the order total
so a hand-made folder does not depend on `rglob` order. **Ordinals stay positional**, because that is
what `/session_file N` matches on (`e.ordinal == arg`) and what the tool contract says to the model
("'session 1' = oldest"); a gap in folder numbers still yields a dense roster, and every line prints the
exact folder name beside the ordinal.

## §H — BM25's IDF has no floor, and the lexical leg depends on that (**pinned, not changed**)

`kb/lexical.py`'s own comment claimed the Okapi `+1` "keeps IDF non-negative". It does not: a term that
appears in **every** document gets `log(0.5/(n+0.5)) + 1`, which is negative for every corpus size
(0.5/(n+0.5) ≤ 1/3 < 1/e), and `_lexical_ranking` keeps only `score > 0`. Measured on the **real** vault
(`data/knowledge`, 164 files → **6084 chunks**, 23 880 distinct terms):

| measurement | value |
|---|---|
| terms with IDF ≤ 0 in the real corpus | **3** — `the`, `a`, `of` (each appears in all 6084 chunks) |
| chunks whose most frequent token is one of those 3 | 3154 |
| lexical candidates surviving `score > 0` for `"a lamp and dried fish"` | **300** (4133 with IDF clamped at 0) |
| `"toll bridge"` / `"Boss Frey"` / `"the crossroads market"` | 13 / 14 / 44 — identical under both arms |
| stopword-only queries (`"the a"`, `"of"`) | 0 positive chunks under **both** arms |

So the trap is real and it is not only the one-document corner: a query containing a corpus-wide
single-letter term narrows the lexical leg by an order of magnitude on this vault, while the top-score
ordering barely moves for ordinary queries.

**Deliberately not changed.** Clamping IDF is a retrieval-behaviour change on a package whose ranking
is compared against stored baselines (`data/evals/mode_compare_*`, `scripts/rag_benchmark.py`,
`scripts/rag_eval.py`), and those comparisons need the embed sidecar — host-side GPU time, not a sweep
side effect. `TestBM25IDFFloor` pins the formula (including the exact n=1 value −0.0986…) and the
`score > 0` filter, so any change is a decision with an eval run attached. The comment is corrected;
the code is untouched. **Open question for the table owner:** clamp IDF at 0, or keep Okapi and keep the
`a`-query narrowing? It belongs with the RAG eval pass, not with this sweep.

## §I — a capped roster dropped the NEWEST sessions

`list_sessions` ended in `_cap()`, which keeps the HEAD: on a roster longer than the tool-output limit it
dropped the tail — **40 session folders on disk → 31 named, SESSION_33…40 invisible** to the model.
Those are the sessions a question about the campaign most likely needs.

**Fix:** the capped path assembles from the TAIL, says how many older sessions it left out, and keeps
the true count ("40 campaign session(s), oldest → newest:" with an omission note). If not even one entry
fits the framing, it names the newest folder and the `read_section` recipe instead of returning a shrug.
`_cap` itself is unchanged — other tools legitimately want head-preserving truncation, and §E already
made `search_kb` drop hits from the tail explicitly.

## §J — a dense leg that RAISED inside `search_kb` was swallowed without a word

Both legs ran under `asyncio.gather(..., return_exceptions=True)`; a lexical failure was logged and a
dense failure was turned into `[]`. The silent one was the leg whose failure **changes the answer order**:
with the embed sidecar stopped, `search_kb` answered from BM25 alone and nothing in the logs said the
dense leg was gone. **Fix:** both failures are logged with what answered instead
(`"search_kb dense leg failed (%s); lexical ranking only"`). The test asserts the log line by content.

## §K — `meta["dense_top"]` was not the dense leg's top score

`retrievers.py` wrote `dense_scores.get(final_ranked[0][0])` — the dense cosine **of the top fused
chunk**, which is None whenever the fused winner came from the lexical leg. Named beside `rerank_top`,
read by the turn logs (`bot_core/turn_logger.py`) and by `scripts/rag_mode_compare.py`'s comparison
table, so a lexical-answer run printed `dense_top=None`: "the dense leg found nothing", the opposite of
why it answered lexically. Checked before changing: only `rerank_top` is consumed by the agent trigger
(`ai_client.agent_trigger_reason`), so retrieval behaviour is untouched — this is a diagnostic field
being honest. **Fix:** `max(dense_scores.values()) if dense_scores else None`; None now means the dense
leg produced no scores at all. The test builds a fixture whose fused winner is the lexical chunk
(`1/(k+1) + 1/(k+2) > 1/(k+1)`) and asserts `dense_top == 1.0`.

---

## Decisions made while unattended

1. **§G keeps positional ordinals** rather than using the folder number as the ordinal. The vault-number
   reading is tempting (`SESSION_10` → "Session 10") but `/session_file N` matches `e.ordinal == N` and
   the tool contract says "session 1 = oldest"; switching would change what a human's `/session_file 3`
   selects. The measured defect (a missing `- Started:` line reordering the roster) is fixed by the sort
   key alone.
2. **§F put the corpus on `KBVectorIndex`, not in a new `kb/` module.** The cache's key is the identity
   of the doc list, so the storage object is its home; a separate module would keep an import edge and
   re-create the staleness problem. `kb.lexical` (the algorithm) is imported by `vector_db` — a leaf
   importing a leaf, not a cycle.
3. **§F also fixed the score/label pairing** (`lexical_corpus()` returning both from one list object).
   Not a separate finding in the read pass — it was visible only while moving the cache, and leaving it
   would have kept a generation-mismatch hazard in the new API.
4. **§H frozen** (decision above), with the comment corrected instead. Reporting a wrong comment is in
   scope; changing measured ranking is not.
5. **`kb/reranker.py` and `kb/query_rewriter.py` produced no defect.** Both were read line by line; the
   reranker's circuit/gate behaviour matches how `retrievers` and `tools` call it (the §A and §J fixes
   are what made the failure paths consistent), and `query_rewriter` is already settings-sourced after
   P4. `kb/reranker.py` at 78.0 % is the package's weakest coverage and is a P12 target, not a P7 defect.
6. **No file split in P7.** `retrievers.py` (1098) and `tools.py` (1002) are both large, but §F is the
   decoupling this package needed (a whole cycle edge removed) and a split of the live RAG path would
   produce a diff too large to review against a retrieval baseline. Precedent: P6 kept `index.py` whole.
   Recorded as a P15 candidate if the cross-cutting pass wants one.
7. **Line endings.** `tests/test_rag_cpu_pipeline.py` is the only file in this tree stored with CRLF;
   the §F patch rewrote it with `write_text()` and turned a 12-line change into 663 added / 632 removed
   lines. Restored in `30f8d62`. Standing rule for the rest of the sweep: check
   `git show <base>:<file> | head -c 200` for `\r\n` before rewriting a file wholesale.
8. **Two stale imports removed** (`json`, a function-local `pathlib`) because this package's own changes
   made them unused — not smuggled-in unrelated cleanup.

## What is deliberately not fixed here

- **§H's IDF clamp** (measured, pinned, eval-gated — see §H).
- **`_cap`'s head-preserving default** for every other tool: it is correct for the tools that rank
  newest-first content, and §I fixed the roster where it was wrong. A per-tool "keep the tail" knob is a
  P9 shared-reply-surface question, not a retrieval one.
- **`kb/reranker.py` coverage (78.0 %)** — no defect found; the gap is untested failure paths, which is
  test infrastructure (P12).
- **Nothing in the image pipeline was touched from here.** `bot_core/agent_loop.py`'s change is §E's cap
  import only.

## Follow-ups for the live checkpoint

1. **Scoped `search_kb` latency** (§B): a scoped call now ranks the whole ~6k-chunk corpus in both legs.
   Expected under 10 ms CPU for BM25 plus the sort, but it is a real change in work done per call —
   watch `search_kb` turn durations in the logs against the pre-fix numbers.
2. **Whole-file `read_section`** (§E): ask the bot something that needs the party sheet and check the
   turn log's `result_chars` now equals what the model was given, and that the "sections not delivered"
   note appears when a file is too big.
3. **Session roster** (§G, §I): with the real 40-session vault, `list_sessions` should name SESSION_40
   and say how many older ones it omitted; `/session_file 3` must still return the 3rd oldest.
4. **Turn-log diagnostics** (§J, §K): a lexical-only answer (reranker/embedder down, or image mode) must
   now show `retrieval_legs` plus a `dense_top` that means the dense leg's own best score, and a
   `search_kb dense leg failed` line where previously there was silence.
