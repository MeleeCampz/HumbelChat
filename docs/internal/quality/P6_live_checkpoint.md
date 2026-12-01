# P6 live checkpoint 3 — the KB index on the real backends (host-side)

Prepared on `qa/p6-kb-index` (sweep step 7). **Every check here runs on the host**, in the compose
stack: the sandbox cannot `docker compose` anything and cannot reach the embedding backend. Copy-paste
each block on the host, in order, and paste back what differs from the expected line. Nothing here
edits code.

Why this package needs a live pass at all: the offline rehearsal (`scripts/qa_p6_kb_index_rehearsal.py`,
17/17 green here, 7/17 on the trunk commit) drives the real chain with a **stubbed** embedder and a
**stubbed** chat backend. It cannot say what a real llama.cpp embedder does when it dies mid-`/reindex_kb`,
which model the fill really picks on the Strata card, or how long a real 5–6 s round trip makes a fill
round. Those are the three things only the host can answer.

Paths inside the bot container: KB documents `/app/data/knowledge` (host `data/knowledge`), chunk cache
`/app/data/kb_cache/vector_index.db` (host `data/kb_cache/vector_index.db`, tables `document_index` =
chunk rows, `metadata` = model/schema identity).

---

## 0. Baseline census — record these numbers first

```bash
cd <repo>
docker compose exec bot python - <<'PY'
import sqlite3, pathlib, collections
db = sqlite3.connect("/app/data/kb_cache/vector_index.db")
print("chunk rows :", db.execute("select count(*) from document_index").fetchone()[0])
print("sources    :", db.execute("select count(distinct source_file) from document_index").fetchone()[0])
print("identity   :", {k: v[:60] for k, v in db.execute("select key,value from metadata").fetchall()})
kb = pathlib.Path("/app/data/knowledge")
print("kb files   :", sum(1 for p in kb.rglob("*") if p.is_file()))
PY
```

Paste back all four lines. **These are the numbers every later check is compared against** — §1 and §2
are only provable if a row count is known before a failure, not after.

---

## 1. `/reindex_kb` against the real embedder

Run `/reindex_kb` in Discord. Expected: the status message edits several times (`📚 Embedding N/M
chunks…`), and the final report's chunk count equals the census row count from §0 (a rebuild of an
unchanged KB re-embeds everything but should not change the number of chunks).

Then, on the host:

```bash
docker compose exec bot python - <<'PY'
import sqlite3, pathlib
from kb.chunker import Chunker
from kb.index import KB_FILE_EXTENSIONS, _MAX_BYTES_PER_FILE

rows = sqlite3.connect("/app/data/kb_cache/vector_index.db").execute(
    "select count(*) from document_index").fetchone()[0]
kb = pathlib.Path("/app/data/knowledge")
# Mirror what the indexer actually walks: the KB extensions, under the size cap,
# skipping dot-paths — otherwise this count is comparable to nothing.
files = [p for p in sorted(kb.rglob("*"))
         if p.is_file() and p.suffix.lower() in KB_FILE_EXTENSIONS
         and not any(part.startswith(".") for part in p.parts)
         and p.stat().st_size <= _MAX_BYTES_PER_FILE]
sections = sum(len(Chunker.split_file_sync(p)) for p in files)
print("indexable files:", len(files))
print("db rows:", rows, "| chunker sections:", sections, "| match:", rows == sections)
PY
```

**Proves:** the cache and the chunker agree on the real KB (the rehearsal proved it on 144 synthetic
chunks; the campaign vault has files the chunker may treat differently — long session logs, CSVs,
html). **If it differs:** paste both numbers and the output of
`docker compose logs bot --since 10m | grep -iE "chunk|embed|index"` — a chunker/index disagreement is
a finding, not a nuisance.

---

## 2. The §1/§2 check: an embedder that is down at boot

```bash
docker compose stop embedder-llama
docker compose restart bot
sleep 30
docker compose logs bot --since 2m | grep -iE "vector|embed|keyword|cache"
docker compose exec bot python -c "import sqlite3;print(sqlite3.connect('/app/data/kb_cache/vector_index.db').execute('select count(*) from document_index').fetchone()[0])"
```

Expected, in this order:

- `Vector initialization failed (will use keyword search only): …` **and**
- `Vector cache load failed (preserving on-disk cache for retry): …`
- the row count is **unchanged from §0**. On the trunk commit the rehearsal measured this number going
  to **0** — 144 cached chunk rows deleted by the code that had just said it was preserving them.
- `/ai` and normal chat still answer, with keyword-sourced citations (the degraded mode is the point).

**Proves §1 and §2 together on the production cache file**: the failure must be retryable, and the
cache must survive it. This is the single most important check in the package.

---

## 3. Recovery, and how much work it costs

```bash
docker compose start embedder-llama
# wait until the service is healthy, then in Discord:  /sync_kb
docker compose logs bot --since 3m | grep -iE "sync|embed|index|cache"
```

Expected: `/sync_kb` reports the index healthy with the §0 chunk count, and the log contains **no
full-rebuild line** — nothing was re-embedded, because §2 left every row on disk and the files did not
change. If you see a re-embed of the whole KB, that is the "recorded mtime but never embedded" trap
(§2's second test) happening on real data — paste the log.

---

## 4. The file-size cap a user can actually hit

Create an over-cap document on the host and upload it in Discord (`/upload_kb`):

```bash
python3 - <<'PY'
from pathlib import Path
Path("/tmp/over-cap-chapter.md").write_text(
    "# A chapter the KB cannot index\n\n" + "the party argued about the old bridge. " * 60000,
    encoding="utf-8")
print(Path("/tmp/over-cap-chapter.md").stat().st_size, "bytes")
PY
```

Expected: `/upload_kb` **refuses** it with `File '…' is N bytes — the KB indexes files up to 1,048,576
bytes. Split it into smaller files…`. Then confirm nothing landed:

```bash
ls data/knowledge | grep -i over-cap || echo "nothing written (expected)"
```

And the cap is a knob, not a guess — after setting `KB_INDEX_MAX_FILE_BYTES=2097152` in `.env` and
restarting, the same upload should report the 2,097,152-byte number.

**Proves §3 on the real command path** (the sandbox proved it against `validate_upload` directly).

---

## 5. A rename made by the vault, not by a test

```bash
cd <vault>
git mv "SessionLogs/Session 5 - The Old Bridge.md" "SessionLogs/Session 05 - The Old Bridge.md"
git commit -m "rename session log"
```

Let the vault sync run (or trigger it), then `/sync_kb`. Expected: the report contains
`renamed: SessionLogs/Session 5 - … → SessionLogs/Session 05 - …` and **not** a removed+added pair for
the same document, and the chunk count is unchanged. Pre-fix this was the report a user actually read
for every multi-section session log rename — `removed: [one file]`, `added: [another file]`, while no
document was lost.

Paste the `/sync_kb` report line verbatim: this one is about what the message says.

---

## 6. The contextual fill on the real chat backend

Run one fill round with the background fill on (or the offline script, which shares the same core):

```bash
docker compose exec -e CONTEXTUAL_BACKGROUND_FILL=1 bot python - <<'PY'
import asyncio, time
from kb.retrievers import _ensure_index_store, _get_bm25, _lexical_ranking
from kb import contextual_gen

async def main():
    store = await _ensure_index_store("/app/data/knowledge")
    idx = store.get_index()
    print("chunks without a context line:",
          sum(1 for d in idx._docs if not d.context_line))
    _get_bm25(idx)                                  # warm the lexical cache first
    t0 = time.monotonic()
    n = await contextual_gen.generate_missing_context_lines(
        store, batch_pause=0, max_batches=2)
    print(f"lines generated: {n} in {time.monotonic()-t0:.1f}s")
    hits = _lexical_ranking(idx, "Humblewood campaign", 5)
    print("framing visible to BM25:",
          sum(1 for _n, p, _s in hits if "campaign" in p))
asyncio.run(main())
PY
```

Expected in the logs:

- `Contextual fill model fallback: '<DEFAULT_MODEL>' is not hosted; N model(s) are — using '<picked>'
  (deterministic pick: fewest path separators, then shortest tag)` — **paste the picked name.** If the
  backend hosts a large quantization and a small tag, the pick must be the small tag (§5 pre-fix picked
  `Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf` over `llama3.1:8b`). If `DEFAULT_MODEL` is hosted there is
  no fallback line at all — say which happened.
- `Contextual fill: doc list replaced so BM25/matrix see the new passages (N line(s) applied)`.
- `framing visible to BM25` > 0 **in the same process**. Pre-fix this was 0 until a restart, while the
  module's own docstring promised "in-flight retrieval immediately benefits from the new lines" (§6).

Also worth pasting: the wall-clock of the round. The offline rehearsal cannot measure a real 5–6 s
backend round trip, and this is the number that decides whether `CONTEXTUAL_FILL_*` budgets need a
knob change.

---

## 7. A fill against a dead chat backend: what it costs before giving up

```bash
docker compose exec -e CONTEXTUAL_FILL_MODEL=definitely-not-hosted:1 bot python - <<'PY'
import asyncio, time
from kb.retrievers import _ensure_index_store
from kb import contextual_gen
async def main():
    store = await _ensure_index_store("/app/data/knowledge")
    t0 = time.monotonic()
    n = await contextual_gen.generate_missing_context_lines(store, batch_pause=0, max_batches=1)
    print(f"lines: {n}, wall {time.monotonic()-t0:.1f}s")
asyncio.run(main())
PY
```

Expected: the round **defers** with the pinned-model message (that path is unchanged on purpose) and
costs ~1 s. If you instead run this with a reachable-but-broken backend (pin a hosted model id, then
stop the chat backend), the retry log must show two sleeps per batch — `attempt 1 … retrying`,
`attempt 2 … retrying`, `attempt 3 … no attempts left` — with **no sleep after the third**: 9 s per
batch instead of 18 (§7). Paste the three log lines with their timestamps.

---

## 8. A listing while the vault churns

While a vault sync or a session write is running, hammer the listing:

```bash
for i in $(seq 1 20); do
  docker compose exec bot python -c "from kb.storage import list_kb_files; d=list_kb_files('/app/data/knowledge'); print(len(d))"
done
docker compose logs bot --since 2m | grep -iE "FileNotFoundError|Traceback|list_kb"
```

Expected: 20 numbers, no traceback. Pre-fix, a file deleted between `rglob` and `stat` raised
`FileNotFoundError` out of the whole listing — the rehearsal saw it crash the real call (§10).

---

## 9. The local embed fallback reports the error it documents

Only if this deployment uses the local fallback (`EMBED_LOCAL=1` or an unreachable remote with
fallback on): stop the local embedder and trigger `/sync_kb` or `/reindex_kb`.

Expected: a log naming `EmbeddingError from the local embedding backend (<OriginalType>: …)` with the
original type named — a `ValueError` from a bad model name or an `OSError` from a dead socket must
arrive as `EmbeddingError` so the callers that catch it treat it as an embed failure (§9). Paste the
line; if the fallback is not configured here, write "N/A — local fallback not enabled" and move on.

---

## What to send back

For each check: the command's output verbatim (or "as expected"), plus anything unexpected in
`docker compose logs bot --since <window>` that mentions `vector`, `embed`, `index`, `cache`,
`Contextual fill`. Two of these checks (§2's row count, §6's pick + BM25 visibility) are the ones the
offline evidence cannot substitute for — if either disagrees with the expectation, P6 is not done.
