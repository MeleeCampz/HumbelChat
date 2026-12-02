# P14 live checkpoint — the host-side checks (2026-12-07, **not run yet**)

Everything in `P14_cross_cutting.md` was verified offline: 2387 tests in the working copy,
**2333 passed / 14 skipped in a fresh clone with no `data/`**, the coverage ratchet green with all
twelve floors held, `ruff` green, `mypy bot_core commands kb utils config main.py` clean under
global strict (66 files), and each of the 18 commits checked out in a clean worktree with the
suite run there.

What follows needs the real machine: the docker socket, the KB cache on disk, the vault, Discord,
or a live model. Checks 1–2 gate the rest.

**Before any of it** — this package changed production modules (`bot_core/image_prompt.py`,
`bot_core/image_backend.py`, `bot_core/sessions.py`, `bot_core/session_images.py`,
`kb/contextual_gen.py`, `kb/index.py`, `kb/vector_db.py`, `kb/embedder.py`, `utils/typing_loop.py`,
`scripts/gpu_switch_helper.py`), so both images have to be rebuilt:

```bash
docker compose up -d --build bot gpu-switch
docker compose ps                                   # bot + gpu-switch healthy
```

---

### 1. The gate, on the machine that ships it

```bash
python3 scripts/type_gate.py                 # expect: Success: no issues found in 66 source files
python3 scripts/type_gate.py --explain       # the invocation disagreements, written down
```

Expect clean. If the host's mypy version differs from the pinned `mypy==2.3.1`, the error set
differs — `--explain` is the place that difference gets compared instead of argued about. A host
failure that does not reproduce here is a version question, not a code question.

### 2. The helper still answers, and says what it measured

```bash
curl -s http://127.0.0.1:8082/mode | python -m json.tool
```

Expect `mode: "rag"`, `rag.reranker_running: true`, `rag.embedder_running: true`,
`image_loaded: false`, **`docker_ok: true`**. §E2 changed this file's request handling; if the
service answers at all, the mode read is intact. `docker_ok: false` is the P13 §B6 condition —
stop here and check the socket mount before reading anything below.

### 3. A malformed request is a 400 with a reason (§E2, §P13 §B1–§B2)

```bash
for body in 'null' '"image"' '["rag"]' '{'; do
  printf '%-10s -> ' "$body"
  curl -s -o /tmp/b -w '%{http_code}\n' -X POST -H 'Content-Type: application/json' \
       --data "$body" http://127.0.0.1:8082/mode
  head -c 160 /tmp/b; echo
done
```

Expect `400` for all four, each with a body that names the problem (`expected a JSON object, got
…`; the bare `{` is a JSON parse failure, not a crash). Before §E2 the first three closed the
connection with no response and the CLI reported a **helper outage** for a request the CLI itself
malformed. Then confirm nothing changed for the real path:

```bash
bash scripts/gpu_switch.sh status
bash scripts/gpu_switch.sh rag          # idempotent: already rag
```

### 4. The new logs are quiet on a healthy system (§B2, §B3, §B4, §B6)

This is the check that decides whether §B is observability or noise. Restart the bot, let the
index load finish, then:

```bash
docker compose restart bot
sleep 25
docker compose logs bot 2>&1 | grep -iE "unreadable embedding blob|could not re-chunk the file|numpy ranking failed|typing indicator send failed" | head
```

Expect **nothing**. The four strings above are the exact messages §B added (kb/index.py:1828,
kb/index.py:1605, kb/vector_db.py:478, utils/typing_loop.py:65). Four of §B's six fixes add a log
line to a path that should not be happening: a cache chunk whose embedding blob cannot be read, a
`_rechunk()` crash during cache validation, the numpy ranking failing on a vector set, a
typing-indicator send failing. If any appears, §B just told you something real about this
machine's index — write down which, because each message names the file/chunk count and the
exception type. (`typing indicator send failed` is at DEBUG, so it only shows if `LOG_LEVEL` is
DEBUG; a production run at INFO will not show it, which is the honest limitation of that check.)

The same four lines are what a *damaged* index looks like. Do not simulate that by editing
`data/kb_cache/vector_index.db` on the production card: the offline rehearsal in
`tests/test_p14_silent_excepts.py` already drives the corrupted-blob path, and a hand-edited cache
costs a full re-embed of ~5 944 chunks to undo.

### 5. Shutdown: the log line that used to be unreachable (§B5)

```bash
docker compose stop bot
docker compose logs bot 2>&1 | tail -40 | grep -iE "shutdown|closing the shared embeddings client|Bot shutdown complete"
```

Expect `Bot shutdown complete` and **no** `Closing the shared embeddings client failed`. Before §B5
the failure branch was `except Exception: pass` inside `close_client()`, which made main.py's own
`except … log.warning("Embeddings client shutdown failed: %s", e)` unreachable — the "clean
shutdown" sequence printed whether the close worked or not. A `Closing the shared embeddings
client failed: …` line now names the exception with a traceback, and the client is still reset
either way. `Embeddings client shutdown failed` should NOT appear: main.py's handler stays
unreachable for a close failure, and `tests/test_p14_silent_excepts.py` pins that as the shape of
the fix rather than pretending the handler became live. `Rerank client shutdown failed` is the
sibling that CAN fire, because `kb.reranker.close_client()` propagates on purpose.

### 6. The contextual fill's async re-embed counts what it says (§E4)

`KBIndexStore.reembed_contextualized()` is an async method — the production shape — and until §E4
no test in `tests/test_contextual_gen.py` had ever handed the fill an async store. The failure mode
is a fill that reports a repair count while the cache still holds pre-context vectors.

Do this against the **running bot's own numbers** (constructing a second `KBIndexStore` in a
one-shot container can decide the cache is stale and start a re-embed of every chunk on the card):

```bash
docker compose logs bot 2>&1 | grep -E "Contextual fill round|vector repair refreshed nothing" | tail -8
```

Expect lines of the shape:

```
Contextual fill round: 12 line(s) generated, 34 chunk(s) vector-repaired; 210 lagging left; coverage now 5734/5944.
```

Two windows in a row must show the `lagging left` number **falling** and `coverage now` rising. A
window that reports `N chunk(s) vector-repaired` with `lagging left` unchanged is the §E4 shape —
the await not awaited — and so is `vector repair refreshed nothing this round` repeated while the
embedder is up (that line is meant for a down backend, which the deferral logic keeps quiet).

### 7. A legacy Visual Anchor in the real vault (§E1)

`bot_core/image_prompt.py` used to hand `_split()` a **list** for an untyped (single-paragraph)
Visual Anchor, and `_split` walks its argument character by character — so the whole sheet line
came back as ONE clause, and with `scrub` on, one "no …" anywhere in it cut the whole description.
That is the 2026-11-24 incident's shape. It is latent today only because `IMAGE_CODE_CORRECTIONS`
is off; a legacy anchor is still a supported shape, and the loader already announces it:

```bash
docker compose logs bot 2>&1 | grep -i "legacy single-paragraph form" | tail -3
docker compose exec bot python - <<'PY'
from bot_core.images import _load_anchors
from bot_core.image_prompt import _split, has_negation
anchors = _load_anchors()
legacy = [a for a in anchors.values() if not a.typed]
print(f"anchors: {len(anchors)} | legacy (single-paragraph): {len(legacy)}")
for a in legacy:
    clauses = _split(a.blob)
    negated = [c for c in clauses if has_negation(c)]
    print(f"  {a.name}: {len(clauses)} clause(s); negated: {negated or '—'}")
PY
```

Expect either `legacy (single-paragraph): 0` — the vault is fully typed, so §E1 is a latent fix
that is now safe to keep — or names whose clause count is **greater than 1** with `negated` naming
only the short clauses that actually contain a "no …" / "without …". Before §E1 that same call
returned **one** clause (the entire blob) and `negated` was the whole description, which is what
`scrub` then cut. If a name appears with 1 clause, typing that sheet is the fix that matters.

### 8. The permissions report says every name it claims (§D)

Run `/perms` in Discord, or:

```bash
docker compose exec bot python - <<'PY'
from bot_core.perms_report import CHECKS
import discord
names = {a for a, _l, _r in CHECKS}
missing = [a for a in names if not hasattr(discord.Permissions, a)]
print("CHECKS:", len(CHECKS), "not a real discord.Permissions attribute:", missing)
PY
```

Expect `not a real discord.Permissions attribute: []`. `_read_perms()` reads each entry with
`getattr(perms_obj, attr, None)`, so a typo in the table does not crash — it makes that permission
permanently **unknown** in the report a human uses to decide whether the bot is configured. In the
Discord output, no row should read "unknown" for a permission the bot's own intents obviously have
or lack.

### 9. An image request end to end (§E6, §E2)

```bash
# /image a short scene in Discord, then:
docker compose logs bot 2>&1 | grep -iE "image backend|ImageGenError|NoneType|not subscriptable" | tail -10
```

Expect a delivered image and **no** `NoneType … not subscriptable` anywhere. §E6 is the case where
the backend answered 200 with an empty payload: that used to escape as a `TypeError` — a type not in
`_generate_one`'s except list — so the user watched the bot break instead of being told the paint
failed. If the bot ever does answer "the paint failed" for a 200, the log now says which payload
shape caused it.

### 10. Import shape after startup (§A)

```bash
docker compose logs bot 2>&1 | grep -iE "cannot import name|partially initialized|circular" | head
```

Expect nothing. §A's guarantee is about module-level imports, and the two remaining cycles
(`ask_ai → retrieval → rewriter → ai_client`, and the same seam one caller further out through
`agent_loop`/`kb.tools`) are function-level on purpose. This check catches the case where someone
makes one of them module-level: the tree imports, then a name is missing at call time.

---

## What a full pass looks like

Checks 1–3 clean, 4 produces **no** lines, 5 prints the clean-close line only, 6 agrees with
itself, 7 answers `legacy: 0` or names sheets to type, 8 answers `[]`, 9 delivers an image with no
`TypeError`, 10 silent. Record the numbers from 6 and 7 in `docs/internal/quality/P14_live_checkpoint.md`
under a "ran" section — they are the two that change what the next package has to fix.
