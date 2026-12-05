# Docker deployment

The production bot runs in its own container via Docker Desktop. Everything is
driven from the repo root — the image holds only code + dependencies, all
runtime state lives in bind-mounted host directories.

## Layout

```
<repo>/                        # this checkout (e.g. C:\Repos\GitHub_Me\HumbelChat)
├── docker-compose.yml         # service definition
├── Dockerfile                 # python:3.12-slim + CPU torch + requirements.txt
├── .env                       # all bot config (env_file), incl. INFER_URL
├── characters.json            # personas (bind-mounted read path)
├── data/                      # KB docs, .vector_index_cache/, history.json
├── logs/                      # bot.log (INFO) + dev.log (DEBUG, rotated 10 MB × 5); ai_turns/ holds one JSON record per /ai turn
└── hf-cache/                  # HuggingFace model cache (bge-m3)
```

## Services (expected steady-state container set)

After the 2026-11 GPU split a plain `docker compose up -d` runs exactly FOUR
core containers:

| Container | Role |
|---|---|
| `humbelchat-bot` | the bot |
| `humbelchat-gpu-switch` | owns the 4070's rag⇄image mode switching (loopback `:8082`) |
| `humbelchat-reranker-llama` | RAG reranker (GPU 0, loopback `:8090`) |
| `humbelchat-embedder-llama` | RAG embedder (GPU 0, loopback `:8091`) |

Retired services stay in the file but are **profile-gated** so they never
start on a normal `up`: `reranker` (`--profile tei-rerank`, TEI),
`reranker-qwen` (vLLM rollback — would steal ~5 GiB of GPU 1, Strata chat's
card), `embedder-qwen` (removed). `tts-ollama` — the Ollama sidecar that was
renamed from `embedder-qwen` and finally served `/speak` — was **deleted from
the file outright** with the TTS feature (2026-11, backlog #81), so the first
`up` after that change WILL list `humbelchat-tts-ollama` as an orphan; clean it
with `--remove-orphans` once. If you see MORE containers than the table
above, they are leftovers from an older compose version; compose lists them
under the "orphan containers" warning. Clean them with `docker compose up -d
--remove-orphans` (or a one-time `docker compose down --remove-orphans`
before the next deploy).

## Operations

```bash
docker compose up -d --build   # build (if needed) + start; also the update flow after git pull
docker compose ps              # status
docker compose logs -f bot     # live stdout (file logs in logs/ are the source of truth)
docker compose restart bot     # restart
docker compose down            # stop (data is untouched — it's all on the host)
```

- `restart: unless-stopped` brings the container back after a crash or reboot.
- The bot itself has no HTTP endpoint and no healthcheck — judge its health
  from logs ("logged in as …", backend probe settling UP). Give ~10–20 s after
  a start before judging; bge-m3 loads from `hf-cache/` in seconds and the
  first backend-health probe can log a transient `DOWN (timeout)` that
  recovers. The sidecars (reranker/embedder/gpu-switch) DO have
  healthchecks; gpu-switch may briefly read "unhealthy" *during* a long mode
  switch (its status GET serializes behind the switch lock) — cosmetic.
- The container needs no published ports: the Discord gateway is an outbound
  WebSocket.

## Config / `.env`

The host `.env` is passed through as-is (`env_file`). Container-specific notes:

- `INFER_URL` — the unsloth studio API. From Docker Desktop,
  `host.docker.internal` resolves to the Windows host (predefined; no
  `extra_hosts` needed). If the API runs on another machine, use its LAN IP.
- `KB_PATH`, `CHARACTERS_FILE` are pinned to the bind mounts
  in `docker-compose.yml` — don't set them to Windows paths in `.env`.
- Model cache: `HF_HOME=/models/hf` is set in the image, backed by `./hf-cache`.
  First start downloads the models (~4 GB); later starts load from cache.

## Direct access to the knowledge database

The vector index / KB state is a plain SQLite file on the host:

```
data\knowledge\.vector_index_cache\vector_index.db
```

Open it with any SQLite tool (DB Browser for SQLite, the `sqlite3` CLI, or
Python's built-in `sqlite3` module). Rules of
thumb:

- **Reading while the bot runs is fine.** The bot is the sole writer; use
  read-only mode if your tool supports it.
- **Don't write to it live.** To analyze or repair, stop the container first
  (`docker compose down`) or work on a copy.
- After `/upload_kb` / `/sync_kb`, new rows appear in this DB immediately —
  no restart needed.

## Updating the bot

```bash
git pull
docker compose up -d --build   # rebuilds the image, recreates the container
docker compose logs -f bot     # watch it come up
```

Discord drops for a few seconds during the recreate; the bot re-logs in on
start. Run `/sync` in the bot's channel if slash commands misbehave after an
update.

### Build stamp — derived, nothing to remember

Every image is stamped with the commit it was built from, computed **during the
build**: the Dockerfile mounts the build context, resolves `.git/HEAD` → loose
ref file → `packed-refs` (a bare sha in `HEAD` covers detached-HEAD builds), and
writes the result to `/app/.build_sha`; the bot logs `Bot build sha: <sha>` at
startup. The `.git` fragments that `COPY . .` picked up are deleted from the
image in that same layer. For this to work `.dockerignore` re-includes exactly
`HEAD`, `packed-refs` and `refs/**` — a few kilobytes; `objects/`, `logs/`,
`index`, `hooks/` stay out of the context.

```bash
diff <(docker exec humbelchat-bot cat /app/.build_sha) <(git rev-parse HEAD) \
  && echo "bot on repo tip" || echo "STALE IMAGE — rebuild"
```

The stamp is *identification*, not freshness: `COPY . .` plus content-keyed
layers already guarantee the image holds the tree you built from. What the stamp
buys you is proof of *which commit is running* — it exists because a stale cached
build once served pre-fix code while looking healthy (2026-10-28). If the
derivation finds nothing (a context with no `.git` at all, e.g. a CI tarball) the
stamp is literally `unknown` and the bot logs a warning at startup rather than
staying silent; `docker compose build --build-arg GIT_SHA=<full sha>` is the
manual override for exactly that case.

### Build speed

- Code-only changes: everything is layer-cached, rebuild takes ~1 s.
- `requirements.txt` changes: pip wheels (incl. the ~900 MB CPU torch) are
  served from a daemon-side BuildKit cache mount — no re-download.
- The `.dockerignore` keeps the uploaded build context small (no venvs,
  caches, or runtime state). The only VCS files allowed in are the ref fragments
  the build stamp needs. If you add big directories to the repo, add them
  there too — the whole context is transferred on every build.
- A truly fresh machine (empty Docker cache) still pays one full download:
  base image + torch + requirements ≈ a few GB.

## Caveats

- **One process at a time.** Don't run a local `python main.py` dev session
  while the container is up — two processes would log into the same Discord
  token and fight over `data/`. Stop one before starting the other.
- The bot is only up while this machine + Docker Desktop run.
- Bind mounts from the Windows filesystem are slower than native storage; model
  load / reindexing may take a bit longer than on a Linux host.

## The image backend and Docker's NAT (a measured trap)

The image backend (Unsloth Studio) is a **host application**. On this host it listens on two
sockets — its own loopback API on `127.0.0.1:8889` and its UI/API on the LAN interface
(`192.168.x.x:8888`) — so the bot reaches it at

```
IMAGE_INFER_URL=http://host.docker.internal:8889/v1
```

`host.docker.internal` from a container is Docker Desktop's gateway, and it forwards to **host
services on loopback** (measured 2026-12-05: `host.docker.internal:8890` reached a host process
bound to `127.0.0.1:8890` with HTTP 200). That is why 8889 works from inside the bot.

**But a published port on the same number wins.** The `searxng` container had published
`127.0.0.1:8888`, and from that moment `host.docker.internal:8888` inside every container meant
*SearXNG*, not Studio:

| probe (same URL) | host | inside the bot container |
|---|---|---|
| `http://host.docker.internal:8888/v1/models` | **200** (Studio JSON) | **404** (SearXNG HTML) |

The host-side answer came from the machine's own interface (where the LAN-bound Studio lives);
the container's came from the published port. The bot could not paint anything, the gpu-switch
helper refused every image switch (`image_status_error: true` in `GET /mode`), and `/image` said
"image backend unreachable" — while `host_gate.py` printed two green rows. Both probes measured
the wrong thing (host side / any 2xx) and were fixed 2026-12-05 (checkpoint §19).

Current layout on this machine (keep the numbers straight):

| service | host address | who uses it |
|---|---|---|
| Studio (image) | `127.0.0.1:8889` (loopback API) and `<lan-ip>:8888` (UI) | bot + gpu-switch via `IMAGE_INFER_URL` (8889), browser UI (8888) |
| SearXNG (pi's web search) | `127.0.0.1:8887` | `~/.pi/agent/search.env` |
| strata chat backend | `127.0.0.1:8890` | pi/Strata |

How to check it — always from the container that paints:

```bash
# model list + Studio's own management API, from INSIDE the bot (the side that paints)
docker compose exec -T bot python -c "import os,urllib.request;print(urllib.request.urlopen(os.environ['IMAGE_INFER_URL']+'/models').status)"

# or the gate rows that do the same, plus the helper's own verdict
.\.venv\Scripts\python.exe scripts\host_gate.py --fast --only compose_services,helper_mode,studio
```

If those disagree with a host-side `curl`, it is the NAT: **check from the container**. Do not
"fix" it by trusting the host-side probe — that is the measurement that lied. A busy port number
(anything another container publishes) is the usual cause; free the number or point
`IMAGE_INFER_URL` at a port that reaches Studio. If Studio is restarted and its bindings change,
`netstat -ano | findstr :888` names the new one, and both the helper's `image_status_error` and
the gate's `studio` row say so in plain words.

## Local development (no Docker)

The tmux-based control script works for dev runs on any platform — it creates
the venv automatically if missing, so a fresh clone needs just one command:

```bash
./botctl.sh start   # sets up .venv if needed, then launches in a detached tmux session
```

See [Configuration](./configuration.md) for all env vars.
