# E2E testing of the live bot

Two tools let you exercise the **running production pipeline** (dispatch →
RAG → rerank → LLM → reply) without typing in Discord. Both are plain scripts
in `scripts/` — no framework, no extra services.

## 1. In-container emulation harness (`scripts/e2e_emulate.py`)

Runs a REAL registered slash command inside the running container with a mock
interaction — full pipeline against live config/KB/backends, **zero Discord
traffic**. Run from the repo root on the host:

```bash
docker compose exec -T bot python scripts/e2e_emulate.py /ai message="ping"
docker compose exec -T bot python scripts/e2e_emulate.py /item_stats
docker compose exec -T bot python scripts/e2e_emulate.py /character action=list
```

### The whole surface, automated: `--all`

```bash
# read-only commands only (dispatch, item tables, KB listing, roster — no model call)
docker compose exec -T bot python scripts/e2e_emulate.py --all
docker compose exec -T bot python scripts/e2e_emulate.py --all --tiers safe,chat,image
docker compose exec -T bot python scripts/e2e_emulate.py --all --tiers mutating   # writes state
```

`--all` reads the scenario table in `scripts/e2e_scenarios.py` — one scenario per
registered command, **checked against the tree by `tests/test_e2e_scenarios.py`**, so a
command added to the bot without a scenario fails the suite. It prints `PASS/FAIL/SKIP`
per command and an `n/m scenario(s) passed` summary; `--json` also emits a single
`SURFACE_JSON={…}` line for a machine reader (stdout carries the bot's own logging, so a
consumer greps that prefix).

The tiers exist because the commands are not equally safe to run unattended:

| tier | what it does | default? |
| --- | --- | --- |
| `safe` | read-only: `/help`, `/item_stats`, `/item_search`, `/list_kb_docs`, `/character`, `/session_info`, `/botperms`, `/ai_stop` | yes |
| `chat` | spends a model call, writes nothing: `/ai`, `/translate`, `/summarize`, `/ocr` | yes |
| `image` | `/generate_image dry=true` — the rewrite runs, **nothing is painted**, the 4070 is never switched | yes |
| `mutating` | writes state: `/clear_history`, `/roll_items`, `/reset_rolls`, `/item_include`, `/item_exclude`, `/remind`, `/start_session`, `/session_notes`, `/session_file`, `/remind_next_session`, `/end_session`, `/upload_kb` | opt-in — or `scripts/e2e_full.py`, which isolates it |
| `heavy` | index work: `/sync_kb`, `/reindex_kb` | opt-in — same isolation |
| `discord` | `/sync` — re-uploads the global command set over the LIVE Discord API | **never** (no logged-in client in a mock run) |
| `paint` | a real `/generate_image` — owns the 4070 | **never** |

`host_gate.py --emulate` runs the default tiers; `--allow-chat` adds `chat,image`.
`host_gate.py --e2e-full` runs the scratch-isolated full surface (§3 below).

Why `/sync` is its own tier: `handle_sync_command` needs `interaction.client` to be a
**logged-in** bot. `scripts/e2e_emulate.py` passes the un-logged-in bot object, so the
tree sync raises and the handler replies `❌ Sync failed: …` — output, so a scenario with
no `expect` scored it PASS. Measured on the host 2026-12-05 (`logs/dev.log` 02:37:51
`Command sync failed`) while the row printed `PASS  /sync [heavy]`.

Run it **inside the container** for a faithful result: outside, the sidecar hostnames
(`embedder-llama`, `reranker-llama`) do not resolve, so dense retrieval degrades to lexical.

- Options are `key=value` pairs matching the command's parameter names;
  `None` for optional params. `/ai` needs `message=...` (and optionally
  `character=...`).
- Prints every captured output (content + embeds), elapsed time, and exits
  non-zero on error/timeout/no-output — usable as a smoke check.
- Env: `E2E_GUILD_ID` / `E2E_CHANNEL_ID` (fake ids, default `999000001`;
  history entries land under that key — test artifacts), `E2E_TIMEOUT`
  (default 300 s).
- The script ships in the image (`COPY . .`); after a git pull it is present
  on the next `docker compose up -d --build`. For immediate use without a
  rebuild: `docker cp scripts/e2e_emulate.py humbelchat-bot:/app/scripts/`.
- Limitation: commands whose delivery goes through `bot_core.channel_delivery`
  REST fallbacks (e.g. `/remind` posting later) need a logged-in bot and will
  fail loudly here — the harness is for turn-based slash commands.

## 2. Real Discord driver (`scripts/e2e_discord_turn.py` — and the older spike)

`scripts/e2e_discord_turn.py` is the driver to use: it sends `!ai <text>` as the second
("driver") bot account, **refuses any channel that is not `#private-bot`**, ignores the
`🧠 Thinking…` / `✍️ Writing…` progress post (which the bot deletes), reads embed FIELDS
as well as the description, waits for the answer to be stable, and exits non-zero when no
answer or an `--expect` substring is missing.

```bash
python scripts/e2e_discord_turn.py --text "ping"
python scripts/e2e_discord_turn.py --text "How does Sneak Attack work in D&D 5e?" --expect "1d6"
python scripts/e2e_discord_turn.py --text "ping" --json    # one TURN_JSON={…} line
```

`--channel` defaults to `private-bot`; `E2E_CHANNEL_ID` pointing at another channel is
refused unless `--allow-other-channel` is passed. `E2E_DRIVER_TOKEN` comes from `.env`.
Exit 0 = every turn was answered. It is the only tool here that needs real Discord
traffic — run it when you also want the gateway path checked, not on every gate run.

The older `scripts/e2e_discord_spike.py` is kept for its type-2 dead-end documentation; it
returns the FIRST message the bot posts, which on a slow turn is the progress placeholder.

## 2b. Real Discord driver, spike mode (`scripts/e2e_discord_spike.py`)

Sends REAL traffic to the live bot over the Discord REST API and polls for
its reply in a channel (default `#private-bot`). Runs from anywhere that can
reach discord.com — including this dev sandbox (no Docker involved).

### Prefix mode (the working real-E2E path)

```bash
python scripts/e2e_discord_spike.py --mode prefix --text "ping"
```

Sends `!ai <prompt>` as a plain message; the bot's `on_message` handler runs
the full production pipeline and answers in the channel.

**Caveat:** `on_message` ignores messages authored by the bot itself, so you
need a small **driver bot account**:

1. https://discord.com/developers/applications → *New Application* → e.g. `e2e-driver`.
2. *Bot* tab → reset token → copy it.
3. Invite it: OAuth2 URL generator → scope `bot`, permission
   *Send Messages / Read Message History*, open the URL, pick the server.
4. Run with the driver token (keep it out of `.env`/git — pass inline):

   ```bash
   E2E_DRIVER_TOKEN=<driver-bot-token> python scripts/e2e_discord_spike.py --text "who am I?"
   ```

Exit 0 = the live bot answered; the reply content/embeds are printed.

### Type-2 mode (documented dead end — kept for reference)

`--mode type2 --command help` creates a type-2 (application command) message
via REST. **Verified live 2026-10-17: with a bot token Discord accepts the
message but stores it as a plain empty type-0 message and dispatches NO
interaction to the bot** (the bot was confirmed alive via its vault-sync
activity; no log lines, no reply). Options cannot be carried this way either.
Conclusion: REST-created command messages do not trigger interactions; only
genuine client-side invocations (or prefix messages from a non-bot author) do.

## Running the harness OUTSIDE the container (e.g. this dev sandbox)

The harness can also run against the bind-mounted repo from any machine that
has the deps installed — no Docker needed. Verified 2026-10-17 from the dev
sandbox (`/ai` full turns worked, ~55 s each). Caveats:

- **Embeddings/reranker ARE reachable over IPv4**:
  `EMBED_URL=http://host.docker.internal:8091/v1` is
  `embedder-llama` (`qwen3-embedding-4b`) and `RERANK_API_BASE=http://host.docker.internal:8090/v1`
  is `reranker-llama` — full production-equivalent runs work from the sandbox
  (real vector index + rerank, no fallback). Plain `curl http://...` may fail
  with `[::1] refused` because dialing tries IPv6 first; force IPv4
  (`curl -4`) or let the HTTP client retry. Under heavy GPU load the embedder
  can hang — set `EMBED_TIMEOUT=10` so batches fall back to local quickly.
- **Local-fallback caveat:** if you DO run with `EMBED_BACKEND=local`, the
  stored vector index was built with `qwen3-embedding:4b`; with a local bge-m3
  query embedder the mismatch guard REJECTS it and attempts a rebuild against
  the live `data/knowledge/.vector_index_cache/vector_index.db`. A failed
  rebuild leaves the file untouched (verified), but a *successful* one would
  overwrite the production index — **back up the DB first** if you do this,
  or just run the harness inside the container (production env vars, no
  override needed).
- **Standalone processes rebuild on EVERY start:** the vector store is loaded
  once per process. A standalone script (harness/probe) that can't reach the
  qwen embedder falls back to local bge-m3 for the QUERY vector → dim mismatch
  vs the stored index → a full reindex attempt on every invocation (tens of
  minutes each, or an endless wait). Production is unaffected (single store,
  loaded at bot startup; if that load fails it degrades to keyword search).
  For long standalone RAG experiments, copy `data/knowledge` elsewhere and run
  with `--kb-path` / `KB_PATH` pointing at the copy so rebuilds hit the copy.
- Retrieval then degrades to keyword fallback (observed: German proper-noun
  queries attach session notes instead of the matching rulebook chapters —
  fine for plumbing verification, not for retrieval-quality testing).
- History entries land under the fake channel id; clean up afterwards with
  `/clear_history` through the harness.

## 3. The whole surface, isolated: `scripts/e2e_full.py`

`e2e_emulate.py --all --tiers mutating` writes where the **running bot** writes: a KB
document, the live history/session/reminder stores, the item state, and (in `heavy`) the
130 MB production vector index. That is why those tiers were never run unattended — the
half of the surface where the writes happen was the half nobody exercised.

`scripts/e2e_full.py` makes them safe by **isolation**, and then proves it:

1. build `data/.e2e_scratch/run-<ts>/` (inside the `./data` bind mount, so the container
   sees it at `/app/data/.e2e_scratch/run-<ts>/`);
2. copy the KB — docs, session notes **and `.vector_index_cache/`** (a live SQLite index is
   copied with `Connection.backup`, not by bytes) and the item tables;
3. run `e2e_emulate.py --all` inside the bot container with
   `docker compose exec -e KB_PATH=… -e ITEMS_DIR=… -e SESSIONS_NOTES_DIR=…
   -e HISTORY_PERSIST_FILE=… -e SESSIONS_PERSIST_FILE=… -e REMINDERS_PERSIST_FILE=…`,
   i.e. **before** `import main` reads `config.settings`;
4. verify the isolation afterwards: the production history/session/reminder/item stores
   must be unchanged (size+mtime) and the scratch tree must hold the writes. Either one
   failing is a FAIL. (`vector_index.db` is deliberately NOT a witness — the running bot's
   own vault sync rewrites it on a timer, which made the first full run fail while all 27
   scenarios passed.)

```bash
.\\.venv\\Scripts\\python.exe scripts\\e2e_full.py                 # safe,chat,image,mutating (~2.5 min)
.\\.venv\\Scripts\\python.exe scripts\\e2e_full.py --tiers all   # + heavy (/sync_kb, /reindex_kb, ~8 min)
.\\.venv\\Scripts\\python.exe scripts\\e2e_full.py --tiers mutating --keep   # inspect the scratch tree
.\\.venv\\Scripts\\python.exe scripts\\host_gate.py --e2e-full   # the same run as one gate row
```

It prints `PASS/FAIL` per command, the isolation verdict, and one `E2E_FULL_JSON={…}` line;
`report.json` is written next to the scratch tree (deleted unless `--keep`). `paint` and
`discord` are refused by name.

## 4. Recorded requests and the replay harness (`bot_core/image_records.py`)

Every image request writes **two JSON lines with the same `request_id`** — a `rewrite` stage
(plan, model turns, gathered evidence, findings, cuts, block sizes, final prompt, compose
timings) and a `paint` stage (seconds, bytes, size; or the error). They land in
`data/image_records/<date>.jsonl` (`IMAGE_RECORD_DIR`, `IMAGE_RECORD_ENABLED`), inside the
`./data` bind mount, so the host can read them. A record never fails a generation: an
unwritable directory is one warning.

The point is the replay harness:

```bash
# re-render the recorded PLANS through the current composer — no model, no GPU
.\.venv\Scripts\python.exe scripts\image_replay.py data\image_probes6-12-05_v2_baseline
ecords.jsonl
.\.venv\Scripts\python.exe scripts\image_replay.py data\image_records6-12-05.jsonl --json

# paint the re-rendered prompts (needs the container: Studio + .env)
docker compose exec -T bot python scripts/image_replay.py /app/data/image_records/2026-12-05.jsonl --paint
```

It reads both the product records and the 2026-12-05 step-1 baseline file, and it renders
through `bot_core.images.compose_from_plan` — the same seam the live path uses, so a replay
cannot drift into measuring a different function. A record whose old prompt IS today's render
comes back `changed: False`; that is the fidelity check.

### What the suite pins instead of prompt strings

`tests/test_image_invariants.py` states what a composed prompt must ALWAYS be — the style
sentence and the campaign's world line first, one line per figure with the identity clause
leading it (analysis §18), a count line written by code, a negation reported rather than
silently scrubbed, the lettering tail last — and `tests/golden/*.txt` freezes the wording of
two representative prompts byte for byte. Accepting a new wording is an explicit act:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_image_invariants.py --update-goldens
```

then commit the `tests/golden/` diff with it. That is why the old ~100
`assert "a line I saw once" in prompt` assertions were retired: they pinned wording
per test, so a wording change had to be re-baselined by hand while a re-ordering of
clauses could pass a hundred tests and break the invariant the batch measured.

## Environment variables (all three tools)

| Var | Meaning |
| --- | --- |
| `E2E_CHANNEL_ID` | target channel id (overrides name discovery) |
| `E2E_CHANNEL_NAME` | channel to discover by name (default `private-bot`) |
| `E2E_TIMEOUT` | seconds to wait for the bot's reply / command run |
| `E2E_DRIVER_TOKEN` | second bot account token for prefix mode |
| `E2E_GUILD_ID`, `E2E_CHANNEL_ID` (harness) | fake ids for the mock interaction |

Tokens are read from `.env` automatically (`DISCORD_BOT_TOKEN`); never print
them.

## Sandbox limitation (important)

The Docker daemon reachable from this dev sandbox is **not** the host's
Docker Desktop — containers on the host (e.g. `humblechat-bot`) are invisible
here and must NOT be started/managed from the sandbox. Anything that needs
`docker compose …` (the emulation harness, restarts, log inspection via docker)
must be run **on the host**. What DOES work from the sandbox: the REST driver
above, and reading `logs/`, `data/` directly (they're bind-mounted into this
checkout).
