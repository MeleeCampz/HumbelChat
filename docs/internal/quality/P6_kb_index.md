# P6 — the KB index package (sweep step 7)

Branch `qa/p6-kb-index`, cut from the sweep trunk (`refactor/quality-sweep` @ `f608d0d`, the P5 tip).
Files: `kb/index.py` (1843 → 1995 LOC), `kb/contextual_gen.py` (348 → 406), `kb/storage.py` (340 → 380),
`kb/embedder.py` (514 → 537), `kb/chunker.py` (573 → 583), `kb/reader.py` (513 → 515),
`config/settings.py` (+17), `.env.example` (+7), `scripts/qa_p6_kb_index_rehearsal.py` (303, new).
Diff: **+1428 / −38 over 10 files.**

**11 defects fixed, 7 fix commits + 1 rehearsal commit.** New tests: **39** in `tests/test_p6_kb_index.py`
(suite 1872 → **1911**).

**The new tests were run against the pre-fix code** (the package files plus `config/settings.py` and
`.env.example` checked out from `f608d0d`, the test file left at its new state): **25 failed, 14 passed**.
The 14 that pass on both arms are invariants the fix must not break, not accidents:

| test | why it is green on both arms |
|---|---|
| `test_a_genuinely_empty_kb_is_not_a_failed_load` | pins the boundary of §1: an empty KB is a **valid** empty index and must still be adopted, with `force_rebuild` not looping a rebuild on every call. |
| `test_cache_survives_a_failed_load_for_a_new_store` | the old code also kept the file here (its `_drop_chunk_cache()` was dead) — this pins the *file*, which the fix must never delete. |
| `test_update_single_document_reports_an_embed_failure` | the `except → False` branch existed; the new warning on the "no chunks" path had to leave it intact. |
| `test_partial_failure_still_serves_the_reusable_subset` | §2 must not turn a **partial** success into a failure: fresh file embedded, stale file not, index still serves the fresh one. |
| `test_plain_load_still_short_circuits` | §4's `force_rebuild` must not make an ordinary second `load()` rebuild anything. |
| `test_pinned_model_that_is_not_hosted_still_defers` | §5 changes only the FALLBACK pick. An operator-pinned model the backend does not host still defers the round — that is a config error, not a thing to paper over. |
| `test_unreadable_file_is_still_reported_as_unreadable` | §10 skips vanished files; a file that exists but cannot be read must still be reported. |
| `test_whole_file_fallback_still_indexes_a_chunker_less_file` | §3's cap must not remove the fallback that indexes a file the chunker refuses. |
| `test_chunker_guard_uses_the_knob` | a green-both test **by design**: `Chunker.split_file_sync` already refused over-cap files; §3 only makes it read the same knob. Its red partner is `test_settings_knob_is_the_single_source`. |
| `test_single_chunk_rename_still_pairs`, `test_rechunk_failure_falls_back_to_raw_text_pairing` | §8 adds a comparison, it does not replace the cheap one; the single-chunk path and the chunk-failure fallback must behave exactly as before. |
| `test_dotted_names_cannot_produce_a_hidden_kb_file[…]`, `[…full-width dots]`, `test_normal_names_are_untouched` | §11's sanitizer is not allowed to touch ordinary names, and two spellings were already harmless — they are guard rails against an over-broad rewrite. |

**Commit shape (bisectability).** Defect-sequential: `29f36b3` §1+§4 · `80d5904` §2 · `fd6890e` §3 ·
`b9a94d2` §5+§6+§7 · `e9fb481` §8 · `a23ce42` §9 · `c744d29` §10+§11 · `7683b79` rehearsal.
At every commit in the chain the **pre-existing** KB suite (`test_kb_sync`, `test_kb_commands`,
`test_kb_reader`, `test_kb_tools`, `test_kb_vector_index`, `test_chunker_sections`,
`test_chunker_full_doc_limit`, `test_contextual_*`, `test_embed_formatter`, `test_main_contextual_fill`,
`test_p2_embedder_client`, `test_p2_storage_hash_cache`, `test_p2_vector_numpy`, `test_rag_german_retrieval`,
`test_vector_chunk_selection`) was run in a clean worktree: **362 passed at all eight commits**
including the trunk tip. The new file is green at every commit it exists in — **7 · 10 · 17 · 23 · 26 ·
29 · 39** — because each commit carries only the tests for the defect it fixes. §1+§4 are one commit
(they edit the same `load()` / `_load_inner()` hunk); §5+§6+§7 are one commit (all three are the
contextual fill, and splitting them would have left a commit whose tests the next commit had not
been written for yet).

**Gates.** `pytest` **1911 passed** (trunk gate: 1872) · package coverage against the recorded floors:

| file | before (`f608d0d`) | after | Δ |
|---|---|---|---|
| `kb/contextual_gen.py` | 79.4 | **87.8** | +8.4 |
| `kb/storage.py` | 89.9 | **91.8** | +1.9 |
| `kb/chunker.py` | 85.6 | **86.9** | +1.3 |
| `kb/index.py` | 87.1 | **88.1** | +1.0 |
| `kb/reader.py` | 82.9 | **83.0** | +0.1 |
| `kb/embedder.py` | 80.2 | **80.3** | +0.1 |
| `kb/lexical.py` | 93.5 | 93.5 | — |
| `kb/vector_db.py` | 72.8 | 72.8 | — |
| **package (8 files, 2189 stmts)** | 84.0 | **85.4** | +1.5 |

With `kb/__init__.py` (100.0 %, 8 stmts) included — the file set the floor is recorded against — the
package is **2197 stmts / 319 missing: 84.0 → 85.5**, and that 85.5 is the new floor in
`coverage_floors.json` (`P6_kb_index`). The mapping step had recorded the baseline as 83.9; re-measured
at `f608d0d` with the suite as it now stands it is 84.0, and both numbers are written in the JSON note
so the rise is checkable either way.

Both numbers measured on the same tree with the **full** suite (`--cov`, source list
`bot_core/commands/kb/utils/config`); swept total 88.1 → **88.3**. `ruff check .` unchanged at the
**31** pre-existing errors (the two new files are clean). `mypy` on the eight package files unchanged
at **14** errors (all pre-existing: `kb/index.py:1354` `_rechunk`, `contextual_gen.py:270`, `reader.py:322`,
`vector_db.py:132`, `chunker.py:211`, `lexical.py:59,62,66`). No signature change, no public name removed.

---

## The offline rehearsal (`scripts/qa_p6_kb_index_rehearsal.py`)

Same role the P5 rehearsal played: unit tests prove each defect in isolation, the rehearsal drives the
**real chain** — `storage` → `chunker` → `KBIndexStore` → `KBVectorIndex` → `retrievers`' BM25 caches —
against a scratch KB (12 markdown files, header-split into 144 real chunks) with a stubbed embedder and
a stubbed chat backend. No network, no GPU, no Discord, nothing written outside a temp directory.
**17 checks: 17/17 on this branch, 7/17 on `f608d0d`.** The red list on the trunk commit:

| check | trunk behaviour |
|---|---|
| a failed load adopts nothing | `store._index` was an **empty index** |
| the on-disk cache survived | **0** cached chunk rows left of 144 |
| the same store recovers when the backend returns | **0 chunks** vs 156 the chunker saw |
| an over-cap upload is refused | 1,055,067 bytes **accepted** |
| a multi-chunk rename is reported as a rename | `renamed=[]`, every file reported as **added** |
| the fill falls back to the small hosted model | picked `Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf` |
| a dead chat backend sleeps between attempts, not after the last | `[3, 6, 9]` per batch |
| BM25 sees the generated framing | **0** of 156 corpus entries carried a framing line |
| a dotted upload name cannot hide a file | wrote `...txt`: hidden from the walk and the listing, **still indexed** |
| the listing survives a racing delete | `FileNotFoundError` — the whole scan aborted |

Two findings were only visible here. §6 was measured on **156 real chunks** (a unit test with three
fixtures cannot show that the corpus object is shared with the retrieval layer), and §10 pre-fix was
not a wrong answer but a **crash** of `/list_kb_docs`.

---

## §1 — a failed index load was adopted as an index

`_load_inner()` assigned `self._index` from `_build_fresh()` before the embed could fail, and when
`_embed_files()` raised it returned `self._index` — an **empty index that was already published**.
Every later `load()`, `sync_changes()` and `update_single_document()` short-circuits on
`self._index is not None`, so a bot whose embedding backend was down at boot served **zero chunks for
the rest of the process**, while the same function had just logged that it was *preserving* the cache
for exactly that case:

```
Vector initialization failed (will use keyword search only): ConnectError: …
Vector cache load failed (preserving on-disk cache for retry): …
```

The second line promised a retry that the store's own short-circuit made impossible. Measured in the
rehearsal: 144 cached chunk rows on disk → **0** after the failed load attempt → 0 chunks served after
the backend came back.

**Fix.** `_load_inner()` returns `KBVectorIndex | None`: `None` means "nothing was embedded and the
embedding step raised", and `self._index` is left unset. `load()` hands back an empty index *for that
call only*, so the caller still gets a usable object and `/reindex_kb`'s "❌ Vector index could not be
built" branch keeps working. Every held-lock caller (`sync_changes`, `update_single_document`,
`reembed_contextualized`) now treats `None` as **keep what you have**; `sync_changes` guards its own
final log line against `_index` still being unset.

**Tests.** `TestFailedLoadIsNotAdopted` (5): a failed rebuild adopts nothing; a model-identity mismatch
with a dead backend keeps the cache *and* does not poison the store; a genuinely empty KB is still a
valid empty index (the boundary); `update_single_document` reports an embed failure as `False` and
drops nothing; the cache file survives for a **new** store.

---

## §2 — an incremental load that could not re-embed wiped the chunk cache

`_load_incremental()` decided, *after* the chunk cache had already been deliberately kept, that
nothing was reusable and every file failed to re-embed, and returned an index with **zero docs** —
which `load()` then persisted, and `_persist_index_to_db` with an empty index **deletes the cache
database** (`_drop_chunk_cache()`). The one path that had chosen to preserve the cache because the
backend was down deleted it anyway, one function further down.

**Fix.** `_load_incremental()` returns `None` in exactly that case (nothing reused, re-embed failed):
"the load failed, keep the cache, retry later". A **partial** failure still returns the reusable
subset — one file failing is not a reason to lose the files that succeeded.

**Tests.** `TestIncrementalLoadKeepsCache` (3): all files stale + backend down keeps every row *and*
every file's mtime record (a file whose mtime was recorded but never embedded is the trap — the next
load must not believe it is done); the next load after a failure retries **from the cache**; a partial
failure still serves the subset.

---

## §3 — one file-size cap, four copies, three enforced

There were four independent copies of the "1 MB per KB source file" rule and no knob:
`_iter_kb_files` had `_MAX_BYTES_PER_FILE` (1 MB), `Chunker.split_file_sync` had `MAX_BYTES_PER_FILE`
(1 MB), `kb.reader.read_kb_files` had `max_bytes_per_file=1_048_576`, and `storage.MAX_FILE_SIZE`
allowed uploads up to **20 MB**. The comment sitting next to the index copy said *"size guard lives in
vector_db.Chunker"* — the wrong module, and the wrong fact: `_embed_files`' **whole-file fallback**
(the path for a file the chunker refuses) applied **no cap at all**.

The composite bug a user could actually produce: `/upload_kb` a 1–20 MB `.md` file → accepted (under
20 MB) → chunker refuses it → whole-file fallback embeds it as **one giant chunk** over the cap → the
next `/sync_kb` sees a file over the cap, treats it as **deleted**, and removes those chunks. The
document was indexed, invisible, and then reported as removed, while sitting in the KB folder.

**Fix.** `config.settings.KB_INDEX_MAX_FILE_BYTES` (env-overridable, default 1 MB, documented in
`.env.example`) is now the single source: `kb/index.py`, `kb/chunker.py`, `kb/reader.py` and
`kb/storage.py` all read it. `validate_upload` refuses what the indexers cannot index, with the cap
named in the message (so the user learns the limit rather than meeting it twice). The whole-file
fallback applies the cap too, and `update_single_document` logs when a file yields no chunks at all —
"empty file, or over the 1,048,576-byte cap … it stays on disk but RAG cannot see it" — instead of
reporting a plain successful update.

**Tests.** `TestOneSizeCap` (6): the settings knob IS the constant in all four modules; a 1.2 MB file
is never embedded as one giant chunk; `/sync` after an over-cap upload does not claim a removal; the
upload is refused at the door with the cap named; the reader uses the same number; the chunker guard
uses it (green both arms, pinning what must not change).

---

## §4 — `load(force_rebuild=True)` was swallowed by the short-circuit

`load()` began with `if self._index is not None: return self._index`, *before* looking at
`force_rebuild`. A caller that already had an index and asked for a rebuild got the old one and a
silent no-op. Latent in the current wiring only because of how lucky the callers are: `/reindex_kb`
builds a **throwaway** `KBIndexStore` each time, and `rebuild()` clears `_index` itself. The next
caller that reuses the live singleton — which is the obvious way to make `/reindex_kb`'s progress land
in the index the bot serves — would have got a rebuild that quietly did nothing.

**Fix.** `load()` drops the loaded index when `force_rebuild=True` (logged), then falls into the
normal path. An ordinary second `load()` still short-circuits.

**Tests.** `TestForceRebuildIsHonored` (2), one per branch — including the invariant that plain
`load()` does not rebuild.

---

## §5 — the contextual fill picked the biggest model on the backend

The fill does not need the campaign persona model; it needs *a* model the backend hosts. When the
configured one is not hosted, the fallback was one line:

```python
# Fallback: a real hosted id beats a guessed one. Prefer the shortest name —
# long ids are usually quantization variants of the same deployment.
return True, ids[0]
```

`ids` is `sorted(avail)`, so the pick was the **alphabetically-first hosted id** while the comment
above it claimed a shortest-name preference. With two models hosted — the shape the Strata card can
have — measured in the rehearsal: it picked **`Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf`** (36 chars)
over `llama3.1:8b` (11 chars), because `'M'` sorts before `'l'`. A 70 B quantization loaded for the job
of writing one-sentence chunk summaries, on a card whose mode is decided by the painting windows.

**Fix.** Rank by (path separators, tag length, length) and take the best: a `name:tag` id — a small
served model — beats a `dir/model.gguf` path, and a short quant-free tag beats a `Q4_K_M` one. The
choice is logged ("deterministic pick: fewest path separators, then shortest tag"), so a fill says
which model it ran on instead of leaving it to be guessed from timing.

**Tests.** `TestFillModelChoice` (3), two of them red pre-fix: picks the small hosted model; the same
two models given in the other order pick the same model (the old pick did not depend on listing order
either — it depended on the alphabet, the same accident in a different hat); and a **pinned** model the
backend does not host still defers the round (green both arms — §5 changes only the fallback).

---

## §6 — a contextual fill updated the search text without updating the search index

`generate_missing_context_lines` wrote framing lines into the live `_DocEntry` objects, then set
`inner._docs = list(inner._docs)` "so BM25/vector caches rebuild lazily". That assignment is a no-op:
the identity of the list object did not change, and `retrievers._get_bm25` caches per index keyed on
`(len(_docs), id(_docs))`; `KBVectorIndex._ensure_matrix` keys its numpy cache the same way. The
module's own design constraint promised the opposite — **"Live-safe — after each batch the sidecar is
reloaded into the index, so in-flight retrieval immediately benefits from the new lines"** — and
`kb/index.py::_reembed_window` states the house rule the fill broke: *"Replace the DOC LIST OBJECT,
don't mutate entries in place."* `reload_context_lines()` rebuilds the name map only.

So the lexical leg kept ranking the **pre-fill** passage — no `"Session 7 of the Humblewood campaign"`
framing to match — for the life of the process whenever the re-embed that normally replaces the list did
not run, and the function names three reasons that re-embed may not run: `reembed=False` (the offline
script's generate-only mode), a downed embedder ("continuing anyway: the context lines are still
usable for keyword search"), or the GPU flipped to image mode mid-fill. Measured in the rehearsal on
156 real chunks: after a successful fill, **0** corpus entries contained a framing line and the cache
object was the same object.

**Fix.** When any line was written (`mutated`), replace the doc list with a genuinely new object and
clear `_mat_cache` (the same pair `_reembed_window` applies), then run the store's own
`_warm_retrieval_caches(index)` so the lexical and dense legs are rebuilt rather than merely
invalidated. A one-line log says it happened and how many lines were applied; a failure to refresh is
a warning, never a lost fill — the framing is already on disk.

**Tests.** `TestFillRefreshesRetrievalCaches` (2): warm the BM25 cache first, run the fill, then read
the corpus and require the framing text (pre-fix: empty); and the list object must actually be
replaced.

---

## §7 — a failed batch slept after its last attempt

The retry loop slept `3 * (attempt + 1)` at the end of every failed attempt, including the last one:
`3 + 6 + 9 = 18 s` burned per batch **before** giving up, on a code path that had already decided to
give up. With `_ATTEMPTS=3` and dozens of batches in a fill round, a dead chat backend cost minutes of
sleep for nothing. Measured in the rehearsal: `[3, 6, 9]` per batch pre-fix, `[3, 6]` after.

**Fix.** Sleep only when an attempt remains (`attempt + 1 < _ATTEMPTS`).

**Test.** `TestFillRetrySleeps` — asserts the sleep sequence is exactly `[3, 6]` (pre-fix `[3, 6, 9]`).

---

## §8 — `/sync_kb` reported a renamed session log as a deletion plus an addition

Rename pairing compared the new file's signature against the removed file's **cached chunk contents**,
where the new signature was the raw file text. That can only match a file that chunked into ONE chunk.
Renaming a session log with header-split sections therefore never paired, and the report said
`removed: ['log03.md']`, `added: ['session-04-renamed.md']` — a user reading that looks for a document
that was never lost. (The chunks themselves came out right either way; only the report lied.)

**Fix.** `_chunked_sig()` re-chunks the new file and compares in the same shape the cached signature
has (chunk contents joined by NUL), but only **after** the cheap raw-text comparison failed — the
normal case still costs no chunking. A chunking failure falls back to the raw-text comparison, so the
old behaviour survives as the fallback.

**Tests.** `TestRenameDetection` (3): a multi-chunk rename is reported as a rename (pre-fix: empty);
a single-chunk rename still pairs; a chunk-failure falls back to raw-text pairing.

---

## §9 — the local embedding fallback raised the wrong error type

`Embedder._encode_batches_local`'s docstring promises the fallback "raises `EmbeddingError` with a
cause chain", and the encode path converts `EmbeddingError` **only** into `ConnectionError` — so any
other exception from the local backend propagated raw: a `ValueError` from an unknown model name, an
`OSError` from the local server socket, whatever the local path happened to raise. Callers that catch
`ConnectionError` (which is the documented failure mode of an embedder) silently did not catch them,
and `/sync_kb`'s per-file failure accounting never saw them as embed failures.

**Fix.** `Embedder._local_encode_checked` is the single call site for `_local_encode`: everything it
raises becomes `EmbeddingError` from the local backend, with `raise … from exc` keeping the chain and a
warning naming the type. The `ConnectionError` conversion on top of it is unchanged.

**Tests.** `TestLocalEncodeFailureIsClassified` (3): a backend failure surfaces as `EmbeddingError`
with a cause chain (pre-fix: `ValueError`); a per-batch local fallback failure likewise; and
`EmbeddingError` is a real exception class in the taxonomy (green both arms — it is the invariant the
conversion rests on).

---

## §10 — `/list_kb_docs` aborted when one file vanished mid-scan

`list_kb_files` called `entry.stat()` inside the walk with no guard, so a `FileNotFoundError` from a
file deleted by a vault sync or a session write between `rglob` and `stat` **crashed the whole
listing** — the command reported nothing, not one missing document. The walk in `kb/index._iter_kb_files`
already guarded both `is_file()` and `stat()`; the listing did not.

**Fix.** `try: stat = entry.stat() except OSError: continue`, with a comment naming the racing writer
(vault sync, session write) and pointing at the equivalent guard in `_iter_kb_files`.

**Tests.** `TestListingSurvivesARacingDelete` (2): a vanished file is skipped, the rest of the listing
is complete (pre-fix: the call raised); an unreadable file that still exists is still REPORTED as
unreadable. The rehearsal shows the same defect as a crash of the real call.

---

## §11 — an upload named `..` produced a KB file nothing could see

`validate_upload` builds the name as `f"{stem}{ext}"` from `Path(filename).stem`. An upload named `..`
(or `.`) yields the stem `..` and the file `...txt`. `kb/index._is_hidden_kb_path` skips any path part
starting with `.` — so the indexer's directory walk never saw it and `list_kb_files` skipped it
(hidden paths are not even reported as unreadable) — while `update_single_document` indexed it **by
explicit path**, because that path never consults the hidden rule. Result: a document that is in the
vector index, absent from `/list_kb_docs`, and therefore undeletable through the KB commands, vanishing
again on the next full load.

**Fix.** `_safe_stem()` returns `"uploaded_doc"` when the stem is empty, dot-prefixed, or made only of
dots and spaces — the three shapes that produce a file every KB reader hides — and `validate_upload`
logs both the filename it was given and the name it actually wrote. Ordinary names pass through
untouched.

**Tests.** `TestUploadNameCannotHideAFile` (6): parametrized over `..`, `...`, `..txt`, `...txt` (all
four red) plus `…` and `．．` (green guard rails — already harmless, pinned so a later broadening of the
sanitizer cannot make them harmful); the written file is never dot-prefixed and the summary names
exactly the file that was written; the indexer's walk AND `/list_kb_docs` agree the written file is
visible (pre-fix: it was not); `Session 5 Notes.md` is written unchanged.

---

## Decisions made while unattended

1. **`None` as the failure value, not an exception.** `_load_inner` returning `Optional` was chosen
   over raising, because every caller already has a "keep serving with keyword search" path and
   `load()`'s contract (hand back an index, empty is fine) is what `/reindex_kb` and the startup
   degraded-mode log are written against. Raising would have pushed the failure into six call sites
   for the same information.
2. **§3 got a settings knob rather than a smaller constant.** The four copies were the defect; picking
   one of them to be authoritative makes the disagreement impossible instead of reconciled. The knob is
   env-overridable and documented in `.env.example`, matching how every other budget in this repo is
   exposed (AGENTS.md: "budgets are settings, not guesses").
3. **§5 ranks instead of matching.** The old substring test asked "is this id related to the name I
   wanted?" — with a local model pinned and a hosted listing, that question has no good answer. The
   new rule answers a question the fill actually has: which hosted id is cheapest to load. The pinned
   model path was NOT changed, because a pinned-but-absent model is an operator config error and the
   deferral message is the useful outcome.
4. **§6 refreshes through the store's own warmer.** The fill is the writer, so it is the only party
   that knows a write happened. It replaces the doc list (the identity both caches key on) and calls
   `KBIndexStore._warm_retrieval_caches`, which builds the lexical and dense legs the way startup
   does — rather than deleting private cache entries in `kb.retrievers` from the package that owns the
   index. `_get_bm25`'s `(len, id)` key was left alone: it is correct given a replaced list, and
   changing it would invalidate caches for writers this package does not know about.
5. **§9 converts, never swallows.** The local path now raises one documented type; it does not turn a
   local failure into a success or into `ConnectionError` beyond the conversion that already existed.
6. **The rehearsal got its own commit** (`7683b79`) rather than riding along with a fix, so the
   evidence source is a separate, revertable thing and no fix commit depends on it.
7. **`vector_db.py` and `lexical.py` were read and left alone.** Both are in the package's file list,
   both had findings I judged not worth shipping in this pass (see below); their coverage is unchanged
   and their floors stay where they are.

---

## What is deliberately not fixed here

| candidate | why it waits |
|---|---|
| `vector_db.py:164-206` — the legacy JSON sidecar read path (59 uncovered statements, the package's worst file at 72.8 %) | It is dead weight rather than a defect: the SQLite path replaced it and `_migrate_sidecar_v3` handles the upgrade. Deleting it is a **user decision** (it is the only path that reads a pre-SQLite cache), and it belongs with a decision about whether any vault still has one. Proposed as a backlog question, not a fix. |
| `Embedder` probes the backend per batch (`probe_remote` in the encode loop) | Costly-by-design: the probe is how a mid-run backend death stops the batch loop instead of filling the index with zeros. Changing it changes GPU-window behaviour, which is P7/live-checkpoint territory. |
| `kb/index._docs`' public-ish reach into `retrievers` (`inner._docs`, `_get_bm25`'s `(len, id)` key) | A real coupling smell and the reason §6 was possible at all, but fixing it means giving `KBVectorIndex` a proper invalidation API used by *every* writer (`update_single_document`, `reembed_contextualized`, `sync_changes`), which is a package-boundary change. Recorded as a candidate for the P7 retrieval pass, where the readers live. |
| `contextual_gen`'s `_ATTEMPTS = 3` as a module constant | Should be a knob like every other budget, but it is not a defect and the rehearsal now measures the sleep sequence, so a future change is visible. |
| `lexical.py`'s three uncovered lines (75, 80, 88) | Empty-corpus and stop-word-only-query guards with no observable wrong behaviour; coverage-only work. |

## Follow-ups for the live checkpoint

`docs/internal/quality/P6_live_checkpoint.md` — the checks that need the host: a real `/reindex_kb`
against the Strata/Unsloth backends, a real embedder outage with the real cache file, a real
contextual-fill round on the campaign vault, and a rename made by the vault sync rather than by a test.
