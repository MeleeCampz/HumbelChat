# P13 live checkpoint — the host-side checks (2026-12-02, **not run yet**)

Everything in `P13_scripts.md` was verified offline: 2306 tests, 178 rehearsal checks, the
coverage ratchet green, `ruff` green. What follows needs the real machine — the docker socket,
the 4070, Studio, Discord, or a real second process. Run them in order; 1–2 gate the rest.

**Before any of it:** `docker compose up -d --build gpu-switch`. The published port is now
`127.0.0.1:${HOST_GPU_SWITCH_PORT:-8082}:8080` (§D), so an old container still carrying the
hardcoded mapping has to be recreated before anything else in this list means anything.

---

### 1. The service answers, and says what it measured

```bash
docker compose ps gpu-switch
curl -s http://127.0.0.1:8082/mode | python -m json.tool
```

Expect: `healthy`, and a payload with `mode: "rag"` (the steady state),
`rag.reranker_running: true`, `rag.embedder_running: true`, `image_loaded: false`,
**`docker_ok: true`**. If `docker_ok` is missing or false, stop here — the socket mount is the
thing §B6 is about.

### 2. The §D contract, in the real world

```bash
HOST_GPU_SWITCH_PORT=8099 docker compose up -d gpu-switch
HOST_GPU_SWITCH_PORT=8099 bash scripts/gpu_switch.sh status     # must reach :8099
HOST_GPU_SWITCH_PORT=8099 docker compose ps gpu-switch          # mapping shows :8099
# then restore:
docker compose up -d gpu-switch
```

This is the mismatch §D fixed. On the pre-P13 compose file the second command reported
"gpu-switch helper unreachable" while the service answered fine on 8082. If it prints the
mode, the variable means what the CLI documents.

### 3. A refusal is a refusal, not an outage (§B4)

```bash
docker compose stop unsloth-studio        # or whatever the Studio container is named
bash scripts/gpu_switch.sh image
docker compose ps                          # NOTHING must have changed
bash scripts/gpu_switch.sh status
docker compose start unsloth-studio
```

Expect: the helper answers `200 {"ok":true,…,"detail":"refused: …"}`, the CLI says
`helper [HTTP 200]: … refused:` and does **not** fall through to raw
`docker compose stop reranker-llama embedder-llama`. `docker compose ps` must show both
sidecars still running — the card was never half-switched. Then a second `image` attempt with
Studio back up must actually switch.

### 4. A 400 is blamed on the request, not on the helper

```bash
curl -s -o - -w '\nHTTP %{http_code}\n' -X POST -H 'Content-Type: application/json' \
     -d '"image"' http://127.0.0.1:8082/mode           # valid JSON, not an object
curl -s -o - -w '\nHTTP %{http_code}\n' -X POST -H 'Content-Type: application/json' \
     -d '{"mode":"sideways"}' http://127.0.0.1:8082/mode
```

Expect two `HTTP 400` answers naming the problem. Before §B the first one closed the
connection with no response at all, and the CLI reported a helper outage.

### 5. `docker_ok=false` is said out loud by the bot (§B6)

Break the mount deliberately (run the helper with a socket path that does not exist, or
`chmod` the mount away for a minute), then trigger a generation:

```bash
docker compose exec gpu-switch python /app/scripts/gpu_switch_helper.py  # hand-run, no mount
# or, on the bot side, watch a normal /image window:
tail -f logs/bot.log | grep -i "docker_ok\|not a measurement"
```

Expect: the helper still answers `GET /mode` (it must not die), with `docker_ok: false`, and
the bot logs that the reported mode is **not a measurement**. The window must still paint —
observability only, by decision 2 in `P13_scripts.md`. The rag restore at the end of the
window is where the broken mount should fail loudly.

### 6. The sync lock is really held by another live process (§A)

Start a second bot process (or any process that opens the lock and stays alive), then run
`/sync` in Discord:

```bash
python - <<'PY'
import os, pathlib, fcntl
p = pathlib.Path("data/knowledge/.commands_sync.lock")   # the marker's sibling, as the gate derives it
fd = os.open(p, os.O_CREAT | os.O_RDWR); os.write(fd, b"%d" % os.getpid())
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); input("holding the sync lock — run /sync now")
PY
```

Expect the bot to say it is skipping because another process is syncing, and to say the PID it
found. Then Ctrl-C that helper and run `/sync` again: a **stale** lock (dead PID) must be
reclaimed, said in the log, and the sync must proceed. This is the rehearsal arm §A rewrote —
the rehearsal proves it offline against a real child process; this proves it against the real
gate.

### 7. The rehearsals, on the host, with the real tree

```bash
for s in qa_p5_session_rehearsal qa_p6_kb_index_rehearsal qa_p8_items_rehearsal \
         qa_p10_main_rehearsal qa_p11_image_rehearsal; do python scripts/$s.py | tail -2; done
```

Expect **24/24 · 17/17 · 51/51 · 51/51 · 35 checks, 0 failed**. `qa_p8` is 51, not the 52 the
older P8 records say (§G removed a permanently-green line). None of them may write outside
their scratch directory; if one touches `data/knowledge` or `data/kb_cache`, that is a defect.

### 8. `gguf_head_check` against a real host (§E)

```bash
python scripts/gguf_head_check.py https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/main/qwen-image-2.1-turbo-Q4_K_M.gguf
curl -sI -X GET -H 'Range: bytes=0-1023' https://huggingface.co/<the same path> | head -5
```

Expect the header line (`v3 <arch> | tensors: N | top-level: …`) and, from the `curl -I`, a
`206` — the check that the script now requires. On a host that answers 200 the script must
refuse with "answered HTTP 200, not 206 Partial Content …", not download the model. Run it on
the host: a Hugging Face URL is a network call the sandbox proxy may block.

### 9. A harness edit actually reaches the container (§E)

```bash
docker compose exec bot ls /app/scripts/rag_mode_compare.py    # the image's COPY, not a mount
docker cp scripts/rag_mode_compare.py humbelchat-bot:/app/scripts/rag_mode_compare.py
```

Confirm the two differ before the `docker cp` if the file was edited. This is the trap the new
Run blocks name: without the copy (or a rebuild), a "re-run" of an eval harness runs the version
the image was built with.

### 10. A fresh `.env` still starts everything (§D)

```bash
cp .env.example .env.local && docker compose --env-file .env.local config | grep -A3 "8082"
```

Expect the gpu-switch port to resolve to 8082 with the new variables left commented, and
`docker compose config` to warn about nothing new. The six helper variables are documented as
comments; nothing in the helper may require them to be set.

### 11. The ratchet on the host, with the real `data/`

```bash
python -m pytest -q --cov --cov-report=json:coverage.json
python scripts/coverage_floors.py
```

The sandbox run skips 12 vault-shaped tests (`data/` is gitignored there); on the host they run.
Expect **all 12 package floors held**, `P13_ops_scripts` ≥ **97.9 %**, swept source ≥ **89.71 %**
— and if a number moved, `--update` with a note, never a silent `--lower`.

---

### 12. The standing harness still runs, and the shelf does not break it (§H)

```bash
docker compose exec -T bot python - < scripts/rag_eval.py
docker compose exec -T bot python /app/scripts/experiments/rag_probe3_table_test.py
```

Expect the eval harness to print its hit-rate / recall / latency block against the live index,
and the filed-away probe to run (it is a record, not a tool — but a record that no longer runs
is a lie). Both read-only: neither may write to the running index. If the second one 404s on
the path, the image predates §H — `docker cp` it in or rebuild, per check 9.

## What is already proven offline

* 68 tests for the helper (real loopback docker TCP, real socket Studio read with its Bearer
  key, the entrypoint booted as a service, the POST surface, the load-wait failure counter).
* 3 compose/CLI/env contract tests, proven to bite on a mutated copy of `docker-compose.yml`.
* 51 `qa_p8` checks, 51 `qa_p10` checks (with §A's real-child-process lock arm), 35 `qa_p11`,
  17 `qa_p6`, 24 `qa_p5`.
* 17 hygiene guards, proven to bite on a planted `scripts/scratch_env_check.py` (§F) and on two planted scripts in the §H shelf run (five guards at once).
* `ruff check .` clean; suite 2301 passed.
