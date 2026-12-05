---
name: live-checkpoints
description: Run the sweep's live checkpoints on the host — the P3–P14 "run it once on the real stack" checklists — with scripts/host_gate.py driving every machine-checkable check, the in-container emulator, and the real Discord driver. Use when asked to verify a merged refactor against the running bot, run the live checkpoints, check the running stack end to end, or validate the bot on the host.
---

# Live checkpoints (host-side verification)

A package is not *done* until its live checkpoint has run on the real stack. Since
the sweep merged, those checkpoints are the same list every time, and most of them
are now machine-checkable: `scripts/host_gate.py` runs them and prints a PASS / FAIL /
SKIP / INFO table, each row naming the doc section it answers.

## ⚠️ Sandbox limitation (read first)

**This skill is for an agent running ON THE HOST** (the Windows machine with Docker
Desktop, `.venv` on Python 3.12, and the live containers). Inside the dev sandbox its
Docker daemon is **not** the host's: `docker compose ps` there either fails or talks to
the wrong daemon, `host.docker.internal:8888` answers *something* that is not the
Studio the bot talks to, and the bot's own log files are on the host.

In the sandbox a host gate run is honest only about its SKIPs. If you are in the
sandbox, say so and stop: ask the user to run the kit on the host. What the sandbox
*can* do is `scripts/e2e_discord_spike.py` (real Discord traffic, no Docker — see
`docs/e2e-testing.md` §2) and the offline half (`--fast`, the rehearsals).

## Run the kit

Windows PowerShell, in the repo, with the repo's **own** interpreter (the container runs
`python:3.12-slim`, so a global `python` is the wrong tool even when it works):

```powershell
cd C:\Repos\GitHub_Me\HumbelChat
.\.venv\Scripts\python.exe -V                                # 3.12.x, or you are not in the venv
.\.venv\Scripts\python.exe scripts\host_gate.py              # the human table, ~1–2 min
.\.venv\Scripts\python.exe scripts\host_gate.py --json > gate.json
```

PowerShell needs the `.\` prefix on a relative executable path — `venv\Scripts\python.exe` on its own
is a command name, not a path, and errors before the script starts. `Test-Path .\.venv\Scripts\python.exe`
says whether the venv is where you think it is.

### Install the dev extras first, or the static half is three fake results

Measured on this host 2026-12-02: a `.venv` built from `requirements.txt` ran the gate and reported
`type_gate FAIL — verdict: 1 error(s)` and `suite FAIL — 0 passed`. Both were the **interpreter
answering `No module named mypy` / `No module named pytest`** in well under a second — those tools are
not in `requirements.txt`, they are in `pyproject.toml [project.optional-dependencies].dev`.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"     # mypy 2.3.1, ruff 0.16.8, pytest 9.1.1
```

The first row of the run is `dev_tools`, and it is the row that tells you whether the static half is a
measurement at all. If it says SKIP with a list of tools, nothing after it about mypy or pytest means
anything about the code.

And **`py -3.12` is not the venv**: `py -3.12 scripts\host_gate.py` ran the gate on the *system*
interpreter that day, and the banner caught it —
`note this run is NOT .venv's python: it is C:\Users\…\Python312\python.exe`. Read the banner's first
two lines before believing a single row: they name the interpreter and the `.venv`'s shape.

With `--json` the rows go to stdout (so the file is pure JSON) and the **banner, the wall time and the
tally go to stderr** — the terminal is never blank, and `gate.json` stays machine-readable. Exit code:
`0` when no check FAILs, `1` when one does. A SKIP is a boundary (no docker here, flag not given),
never a pass. Read `gate.json` — every row carries `status`, `detail`, `secs` and the `doc` section it
answers. Do not summarise a run from the exit code.

Subprocesses are launched with `cwd` set to the repo root, so `docker compose` answers about **this**
repo's compose file whatever directory you invoked the gate from. Docker Desktop has to be running
for anything service-shaped to be measured.

### If it finished instantly, it measured nothing

A real host run costs tens of seconds: mypy ~15–25 s, the suite ~40–60 s, the five rehearsals
~10–20 s. The gate prints `wall N.Ns` and a per-check `(N.Ns)`, and `-v` echoes every subprocess with
its exit code and cost. Run that you can diagnose in five seconds:

```powershell
Get-Command python | Select-Object -Expand Source     # a Store stub? wrong python
.\.venv\Scripts\python.exe -V                          # 3.12.x?
.\.venv\Scripts\python.exe -m mypy --version           # does this interpreter have mypy?
.\.venv\Scripts\python.exe -m ruff --version           # …and ruff?
.\.venv\Scripts\python.exe scripts\host_gate.py --only type_gate,lint,rehearsals   # 30 s, no suite
```

The gate also says it out loud: `HOLLOW RUN: 0 of N checks measured anything` when nothing was
measured, and `WARN every local check SKIPped: this python has no mypy / ruff / pytest in it` when
the interpreter is the problem. An empty `gate.json` (0 bytes) means the script produced no stdout at
all — python never started, or it died before printing; the traceback is on the console, not in the
file.

**A check that finished in 0.1 s measured nothing.** The host's `type_gate` row cost 0.11 s and the
`suite` row 0.05 s: no run over 66 files or 2 500 tests is that fast. When a row is fast and its status
is red, look for the tool before the code — that is exactly how a missing mypy became "1 error(s)" and a
missing pytest became "0 passed".

### Reading `gate.json` after a run

PowerShell's `*>` writes **UTF-16LE** and folds the gate's stderr banner into the file, so the artifact is
a banner followed by a JSON array — `json.load` on it fails, and the banner is the part that explains the
rows. Either read the human table on the console, or redirect deliberately:

```powershell
.\.venv\Scripts\python.exe scripts\host_gate.py --json | Set-Content -Encoding utf8 gate.json
```

`gate.json` and `*.log` are gitignored scratch (`.gitignore`). **The record is the checkpoint doc**
(`docs/internal/quality/P*_live_checkpoint.md`): quote the command, the interpreter banner, the tally and
the FAIL rows into it — `P17_live_checkpoint.md` is the shape to copy, including the three redirect logs
that turned three red rows into three explained ones.

### If `python -V` prints *nothing*, the `.venv` is contaminated

Measured on this host 2026-12-02: `.\.venv\Scripts\python.exe -V` printed no version and no error and
exited at once, so a gate run looked like it had finished instantly. The folder told the story — the
repo's `.venv` held **two venvs in one directory**: the host's Windows one (`Scripts/`) and a **Unix**
one (`bin/python` → a path inside the agent sandbox that no longer exists), because an agent that
shares this working tree ran a `venv` create into it. A launcher whose base interpreter is gone says
nothing at all. The gate now prints this on the same screen as the run:

```
WARN …/.venv/bin/python is a link to /home/agent/… which does not exist on this machine
WARN .venv carries TWO venv layouts in one folder (Scripts/ and bin/) …
```

Fix it by rebuilding the venv on the host (nothing in `data/`, `logs/`, `.env`, `characters.json` or
`hf-cache/` lives inside `.venv`):

```powershell
Remove-Item -Recurse -Force .\.venv
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -V            # must print Python 3.12.x this time
```

And tell an agent working in this repo **not to create a virtualenv inside it** — `.venv` belongs to
the host, and a second layout in that folder breaks the host's launcher silently.

Useful shapes:

```powershell
.\.venv\Scripts\python.exe scripts\host_gate.py --fast             # gates + services + logs, no suite
.\.venv\Scripts\python.exe scripts\host_gate.py --only compose_services,helper_mode,rag_sidecars,studio
.\.venv\Scripts\python.exe scripts\host_gate.py --emulate        # the whole command surface, in-container
.\.venv\Scripts\python.exe scripts\host_gate.py --since 15m --json
.\.venv\Scripts\python.exe scripts\host_gate.py -v               # what actually ran, and what it cost
```

Mutating checks are **opt-in and need the user's go-ahead** before you pass the flag:

| flag | what it unlocks | why it is gated |
|---|---|---|
| `--allow-restart` | `docker compose restart bot`, which puts a real shutdown in the log window | it restarts the running bot |
| `--allow-helper-post` | the four malformed bodies at `POST /mode` | a POST at the helper can move the 4070; the bodies are built so they cannot, but the endpoint owns a card |
| `--emulate` | `scripts/e2e_emulate.py --all` inside the container (the read-only `safe` tier) | it writes history entries under the harness's fake channel key |
| `--allow-chat` | `--emulate` adds the `chat,image` tiers (`/ai`, `/translate`, `/summarize`, `/ocr`, a **dry** `/generate_image`) | each spends a real inference |

Never run `docker compose up / down / build / stop / rm` from this skill. The gate refuses
them by name; do not route around it by calling docker directly.

## What a green run means, and what it does not

`host_gate.py` covers the machine-checkable half of P3, P5, P6, P8, P10, P11 and P14:
the 3.12 type gate, lint, the offline suite, all five rehearsals, the compose services
and their health, the helper's live mode and its malformed-body fix, the RAG sidecars
in rag mode, Studio reachability, the four log lines P14 §B added, the module-import
shape P6 §1 fixed, the empty-payload shape P11 §E6 fixed, tracebacks, the shutdown
client-close, the contextual-fill counters, the Visual Anchor sheet shape and the
perms table read back inside the container.

It does **not** cover what a person sees in Discord. Those are listed at the end of
every human-readable run, and they are the part that has to be reported back:

- `/end_session` during a live `/ai` turn — no duplicate "session ended", no error,
  the interrupted turn still lands in the archive.
- `/help` and `/item_stats` arriving as a message **and an embed** in both fence shapes
  (single and doubled), with content never empty.
- `/ocr` on a real image (P14: the model call now succeeds).
- `/perms` naming the missing permissions in the ephemeral reply.
- `/remind` delivering at the scheduled time.
- `/ai` showing a typing indicator, `/image` showing none.
- `/character list` rendering the Visual Anchor with no invented detail.
- `/generate_image "a party of 7 …"` and `/image` painting the whole cast —
  a GPU-window action: **the user runs these, not an unattended agent.**

So: a green table plus the human list answered is a checkpoint done. A green table
alone is the machine half.

## The Discord half, when there is no human at the keyboard

Two harnesses cover part of the human list without anyone typing in Discord
(`docs/e2e-testing.md`):

```bash
# Real dispatch, real retrieval, inside the container. Nothing is posted to Discord.
docker compose exec -T bot python scripts/e2e_emulate.py --all          # every read-only command
docker compose exec -T bot python scripts/e2e_emulate.py --all --tiers safe,chat,image
docker compose exec -T bot python scripts/e2e_emulate.py /ai message="ping"   # or one command

# Real Discord traffic, from anywhere that can reach discord.com (no Docker).
E2E_DRIVER_TOKEN=*** python scripts/e2e_discord_spike.py --mode prefix --text "ping"
```

The spike proves a reply lands and lets you read the payload the bot posted — that
covers the *delivery* half of the fence/report checks. It cannot tell you what a
rendered embed looks like on someone's screen, and it cannot judge whether an image
painted the cast. Say which half you measured.

Never drive `/generate_image`, `/image`, `/reindex_kb`, `/sync_kb` or `/upload_kb`
from an unattended run: they own the 4070 window or rewrite the index, and the sweep's
standing constraint is that no unattended tool loads a model onto the chat card or
shortens a painting window.

## Report the result where the sweep keeps its evidence

Write the run into the package's checkpoint doc
(`docs/internal/quality/P*_live_checkpoint.md`) or, for a whole-trunk run, into
`docs/internal/quality/SWEEP_REPORT.md` §10 — with the **command, the date and the
verdict**, in the shape P13 §F1 already uses. `gate.json` is a scratch artefact; the
docs are the record. If a check FAILs, open a `qa/*` branch and fix it there rather
than editing the doc to make the run look clean.

## Order to run in

1. `pip install -e ".[dev]"` if `dev_tools` has ever said SKIP in this repo.
2. `--fast` first: cheap gates, then services, then logs. A FAIL here is a broken
   build or a stopped service — settle it before anything else.
3. The full run (no `--fast`): adds the suite on the shipping interpreter.
4. `--emulate` once the services are green: the dispatch/retrieval half, in-container
   (`--all` covers the whole surface; `tests/test_e2e_scenarios.py` keeps it complete).
5. Ask the user before unlocking any mutating flag.
6. Read the `NEEDS A PERSON` list back to the user verbatim and ask them to run those
   — they are the difference between "the stack is healthy" and "the bot works".
