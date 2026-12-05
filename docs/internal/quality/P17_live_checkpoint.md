# P17 live checkpoint — the host run, as its own artifacts recorded it

Sweep item #105. Every other package in `docs/internal/quality/` has a `*_live_checkpoint.md`
written from a run on the owner's machine. This one is the first of the sweep, and it is written from
**the files that run left behind**, not from memory of it:

| artifact | what it is | state |
|---|---|---|
| `gate.json` | `scripts/host_gate.py --json` output (20 checks) | gitignored scratch (`/gate.json` in `.gitignore`), quoted below in full |
| `mypy312.log` | `py -3.12 -m mypy bot_core commands kb utils config main.py` | gitignored (`*.log`), quoted verbatim in §3 |
| `suite.log` | `py -3.12 -m pytest -q --tb=short` | ditto |
| `p5.log` | `py -3.12 scripts\qa_p5_session_rehearsal.py` | ditto — the traceback behind the `rehearsals` FAIL |
| `vtest.log`, `vtest2.log` | `.venv\Scripts\python.exe -V` and `py -3.12 -V`, from the earlier "the gate finished instantly" diagnosis (P16 §9) | ditto |

PowerShell wrote all six **UTF-16LE with a BOM**, and it merged the gate's stderr banner into
`gate.json`, so the file is a banner followed by a JSON array — a JSON reader must skip the prefix.
That is also why these files are gitignored: they are machine-shaped scratch, and their *content*
belongs in a doc like this one.

---

## §1 The command, and the interpreter it actually used

From the banner the artifact begins with:

```
py : python 3.12.3  C:\Users\<owner>\AppData\Local\Programs\Python\Python312\python.exe
At line:1 char:1
+ py -3.12 scripts\host_gate.py --json *> gate.json
repo C:\Repos\GitHub_Me\HumbelChat  checks 20  wall 9.6s
  note this run is NOT .venv's python: it is C:\Users\<owner>\AppData\Local\Programs\Python\Python312\python.exe,
  and the local checks (lint especially) run on what THAT interpreter has installed
`docker compose ps` exit 0: 4 container(s)
PASS 9   FAIL 3   SKIP 5   INFO 3
```

Two things to read off that before any check:

* **It ran the system Python 3.12.3, not the repo's `.venv`.** The command says `py -3.12`, and the
  banner (`host_gate.py::_venv_notes`, added in P16 §9) said so unprompted. The half of the gate that
  runs *inside* the interpreter therefore measured an interpreter with no dev tools in it (§3).
* **The banner is what made this diagnosable.** Before P16 §8 the run printed a table and a tally and
  nothing about what it had run on; 9.6 s of wall time looked like a measurement.

## §2 All 20 checks, as `gate.json` reported them

| check | status | secs | detail (trimmed) |
|---|---|---|---|
| `type_gate` | **FAIL** | 0.11 | verdict: 1 error(s) |
| `lint` | **SKIP** | 0.05 | ruff is not installed in this interpreter |
| `suite` | **FAIL** | 0.05 | 0 passed |
| `rehearsals` | **FAIL** | 0.80 | qa_p5 / qa_p6 / qa_p8 / qa_p10 / qa_p11: exit 1 (five, no reason) |
| `compose_services` | **PASS** | 0.16 | 4 container(s); rag-mode sidecars: `humbelchat-embedder-llama`, `humbelchat-reranker-llama` |
| `helper_mode` | **PASS** | 0.06 | mode=rag; reranker=True; embedder=True; image_loaded=False; docker_ok=True |
| `rag_sidecars` | **PASS** | 0.03 | reranker-llama:8090 up; embedder-llama:8091 up |
| `studio` | **INFO** | 0.02 | `http://host.docker.internal:8888/v1/models` → HTTP 401 |
| `logs_quiet` | **PASS** | 0.19 | none of the four §B lines in the last 30m |
| `logs_shutdown` | **SKIP** | 0.19 | no shutdown in this log window; `--allow-restart` unlocks `docker compose restart bot` |
| `logs_fill_counts` | **INFO** | 0.19 | 1 window: lagging 0, coverage **6023/6023** |
| `legacy_anchor_log` | **INFO** | 0.19 | no legacy-anchor announcement in this window |
| `logs_import_shape` | **PASS** | 0.16 | no import-shape lines |
| `logs_image_payload` | **PASS** | 0.20 | no `not subscriptable` line |
| `logs_tracebacks` | **PASS** | 0.19 | no tracebacks |
| `perms_table` | **PASS** | 5.99 | 8 CHECKS names all resolve on the container's own `discord.Permissions` |
| `anchor_shape` | **PASS** | 1.03 | 6 anchors, all typed |
| `helper_malformed` | **SKIP** | 0.00 | opt-in (`--allow-helper-post`): POSTs to `/mode` |
| `emulated_commands` | **SKIP** | 0.00 | opt-in (`--emulate`) |
| `restart_shutdown` | **SKIP** | 0.00 | opt-in (`--allow-restart`) |

**`PASS 9 FAIL 3 SKIP 5 INFO 3`, wall 9.6 s.**

## §3 The three FAILs, and the artifact that explains each

### `type_gate` — 0.11 s, and the interpreter's own answer

```
py : C:\Users\<owner>\AppData\Local\Programs\Python\Python312\python.exe: No module named mypy
At line:1 char:1
+ py -3.12 -m mypy bot_core commands kb utils config main.py *> mypy312 …
```

No run over 66 source files finishes in a tenth of a second. `verdict: 1 error(s)` was mypy's **exit
status** printed as a count (`scripts/type_gate.py`, fixed in P17 §1): mypy exits 1 for one error, for
a hundred, and for "No module named mypy". **There was no type error in that number.** See §6.

### `suite` — 0.05 s

```
py : C:\Users\<owner>\AppData\Local\Programs\Python\Python312\python.exe: No module named pytest
+ py -3.12 -m pytest -q --tb=short *> suite.log
```

"0 passed" was manufactured by a regex that found no counts and defaulted to zero (fixed in P17 §2).

### `rehearsals` — 0.80 s for five scripts, one line of detail each

```
  File "C:\Repos\GitHub_Me\HumbelChat\scripts\qa_p5_session_rehearsal.py", line 31, in <module>
    shutil.rmtree(ROOT)
  …
PermissionError: [WinError 5] Access is denied:
  '\\tmp\\p5\\install\\humblewood.git\\objects\\09\\903581ad2d76b7db4dd2cf58d37ed7fe361772'
```

The crash is in the **cleanup of a copy of the repo's own `.git`** before the rehearsal has rehearsed
anything: `pathlib` resolves `/tmp/…` on Windows to a folder at the root of the drive, git writes
object files read-only, and `shutil.rmtree` cannot unlink them. Fixed in P17 §3
(`scripts/_rehearsal_space.py`: `fresh_root()` on the platform temp dir keyed by PID, `remove_tree()`
with an `onexc` rescue). The gate's other half of the fix: a `FAILED:` line and a traceback tail
instead of `exit 1`.

## §4 The `.venv` that was there (read from the shared mount after the run)

```
home = C:\Users\<owner>\AppData\Local\Programs\Python\Python312
include-system-site-packages = false
version = 3.12.3
executable = C:\Users\<owner>\AppData\Local\Programs\Python\Python312\python.exe
command = C:\Users\<owner>\…\python.exe -m venv C:\Repos\GitHub_Me\HumbelChat\.venv
```

Windows layout only (`Scripts/`, no `bin/`) — the mixed-layout contamination diagnosed in P16 §9 was
rebuilt before this run. What is installed in it: 24 launcher exes, `pytest 9.1.1`, `pytest_asyncio
1.4.0`, `discord_py 2.7.1`, `openai 2.44.0`, `httpx 0.28.1`, `numpy 1.26.4`, `fastembed 0.8.0`,
`pillow 12.3.0` … and **no mypy, no ruff, no coverage**. That is `requirements.txt` (which carries
pytest and pytest-asyncio) and not `pyproject [project.optional-dependencies].dev`.

`vtest.log` is **0 bytes** and `vtest2.log` is `Python 3.12.3` — the P16 §9 pair: the contaminated
launcher printed nothing, the system interpreter answered.

## §5 Which versions each measurement belongs to

This is the part of "the suite passes" that a reader needs before believing it across machines:

| where | interpreter | mypy | ruff | pytest |
|---|---|---|---|---|
| the sweep's own runs (this sandbox) | **3.14** | 2.3.1 ✓ pinned | 0.16.8 ✓ pinned | **9.2.0** (pyproject pins 9.1.1) |
| `pyproject.toml [dev]` pins | — | 2.3.1 | 0.16.8 | 9.1.1, pytest-asyncio 1.4.0, pytest-cov 7.0.0 |
| the host `.venv` today | 3.12.3 | — | — | 9.1.1 ✓ |
| the container the bot ships in | `python:3.12-slim` | not installed (runtime image) | not installed | not installed |

So: **2575 passed** is a Python 3.14 / pytest 9.2.0 statement. `Success: no issues found in 66 source
files` is a Python 3.14 statement, and it is also clean with `--python-version=3.12` on the pinned
mypy — which is a *target-version* statement, not the same thing as running mypy inside 3.12. Neither
has been measured on the host.

## §6 What the host has therefore never measured

| gate | host state on 2026-12-02 | why |
|---|---|---|
| `type_gate` | **never ran** | `No module named mypy` in the interpreter that ran it |
| `lint` | SKIP | no `ruff` module there |
| `suite` | **never ran** | `No module named pytest` in that interpreter |
| `rehearsals` | ran and failed | the POSIX scratch-space bug (§3), fixed after the run |
| everything that asks the stack | measured and green | compose, helper, sidecars, six log checks, perms table, anchor shape |

There is **no open type error** in these artifacts, and recording that matters: the run said
"1 error(s)" and it would have been easy to write a finding about `main.py` and a `str | None`. The
finding is instead that **the static half of the sweep has never been run on the deployment machine**
— and `SWEEP_REPORT.md` §10's "main is not landed" rests on that, not on a failure.

## §7 The next run, in the order that avoids the two traps

```powershell
cd C:\Repos\GitHub_Me\HumbelChat
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"        # mypy 2.3.1, ruff 0.16.8, pytest 9.1.1
.\.venv\Scripts\python.exe scripts\host_gate.py --json *> gate.json
```

Use `.venv`'s launcher, **not `py -3.12`**: the first banner line has to read
`python 3.12.3  C:\Repos\GitHub_Me\HumbelChat\.venv\Scripts\python.exe`, and `dev_tools` (added after
this run, `scripts/host_gate.py::check_dev_tools`) has to read `PASS`. If the banner says
`…\Programs\Python\Python312\python.exe`, the run is measuring the wrong interpreter again and the
static half will be three results about a tool that is not there.

The three opt-ins that turn the remaining SKIPs into measurements — each unlocks something with a side
effect, which is why they are flags:

```powershell
… scripts\host_gate.py --allow-restart        # logs_shutdown + restart_shutdown (restarts the bot)
… scripts\host_gate.py --allow-helper-post    # helper_malformed (POSTs to the endpoint that owns a GPU)
… scripts\host_gate.py --emulate              # emulated_commands (writes history rows in the container)
```

## §8 What the green half proves, and what it does not

Proven on the deployment machine, first time in this sweep:

* the stack is up and shaped right — 4 containers, both rag-mode sidecars present by name;
* the gpu-switch helper answers its own mode JSON: `mode=rag`, reranker and embedder running, no image
  loaded, `docker_ok=True` — i.e. the card is in the state the bot leaves it in;
* the index is whole: **coverage 6023/6023, lagging 0**;
* none of the four P14 §B lines appear, and **no tracebacks at all** in the window;
* `perms_report.CHECKS` — the table P14 §D guarded — resolves against **the container's own**
  `discord.Permissions` (2.7.1), not the sandbox's;
* all 6 Visual Anchors are typed field lines, so the composer's verbatim-painting path is live data,
  not a fixture.

Not proven: a fresh shutdown (§5), the malformed-body rejections at `/mode`, the emulated command
surface, whether Studio accepts **the bot's own credential** (the 401 in §2 — `check_studio` now sends
the `IMAGE_INFER_API_KEY`/`INFER_API_KEY` bearer the image backend sends, so the next run answers that
question instead of reporting INFO), and the whole static half (§6).

---

## 11. The second host run (2026-12-03 01:11) — the static half, measured at last

`.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` at 00:51 (`.venv` now holds mypy 2.3.1,
ruff 0.16.8, pytest 9.1.1, coverage 7.18.0 and the project installed editable), then
`.\.venv\Scripts\python.exe scripts\host_gate.py --fast *> gate_fast.log`. The log is UTF-16 (PowerShell
`*>`) and its first lines are the part that matters:

```
host gate — C:\Repos\GitHub_Me\HumbelChat
  python 3.12.3  C:\Repos\GitHub_Me\HumbelChat\.venv\Scripts\python.exe      ← the venv, first time
  repo …  checks 21  wall 98.2s
  `docker compose ps` exit 0: 4 container(s)

  PASS   dev_tools  — mypy, pytest and ruff all importable here
  FAIL   type_gate  — verdict: 4 error(s)                                    (64.1s)
  PASS   lint       — All checks passed!                                      (0.6s)
  SKIP   suite      — skipped by --fast
```

Then the run died printing the fifth row — see §12. And the `--json` run that followed (§13) parked.

### `type_gate FAIL — 4 errors` is the finding, and it narrows what "clean" meant

The sweep's typing promise has been measured on **this sandbox's** interpreter (3.14) with **this
sandbox's** `site-packages`. mypy's answers depend on the stubs of the libraries that are actually
installed, so "0 errors over 66 files" was never a statement about the deployment dependency set —
numpy 1.26.4, discord.py 2.7.1, fastembed 0.8.0 and the rest as the host's `.venv` has them, on the
interpreter the bot runs on. Four errors there is not a regression introduced by the sweep; it is the
first measurement of the machine the code ships on. The text is outstanding:

```powershell
.\.venv\Scripts\python.exe scripts\type_gate.py --explain *> typegate312.log
```

## 12. The kit's own Windows defect, found by the same run

Every check finished and then the gate crashed on its own output:

```
  File "C:\Repos\GitHub_Me\HumbelChat\scripts\host_gate.py", line 1201, in main
    print(r.line(timing=True))
  File "…\Lib\encodings\cp1252.py", line 19, in encode
UnicodeEncodeError: 'charmap' codec can't encode character '\ufffd' in position 346
```

`Gate.run` decoded a rehearsal's output with `errors="replace"`, so a cp1252 byte became U+FFFD inside a
Result detail, and the host's cp1252 console cannot encode U+FFFD. The gate measured the machine and
could not report it — invisible on every machine this kit was written and tested on, because those
consoles are UTF-8. Fixed in P18 §1: children are told to write UTF-8 (`PYTHONUTF8=1`,
`PYTHONIOENCODING=utf-8`), undecodable bytes arrive as `\xe9`-style escapes instead of replacement
characters, and every row goes through `_emit`, which falls back to the stream's own encoding. Five
tests, one of which drives a strict cp1252 stream with no `reconfigure` — the shape that crashed.

## 13. The suite park, and the dead-man switch it justified

`.\.venv\Scripts\python.exe scripts\host_gate.py --json *> gate.json` started at **01:12:46** (that is
when `gate.json` appeared, at 0 bytes) and was still running at 01:57 — 45 minutes, with nothing to
read, because `--json` writes at the end and `-p no:cacheprovider` leaves nothing on disk. What the
mount does show is that the stall is inside **execution**, not collection: **107 `cpython-312` `.pyc`
files** for `tests/` were written between **01:12:49 and 01:12:54** (101 test modules + `conftest` +
`vault` + helpers) — pytest collected the whole suite in about five seconds and then no further import
happened for 45 minutes.

`pyproject.toml` now sets `faulthandler_timeout = 120`, measured in isolation first: a test sleeping 6 s
under `-o faulthandler_timeout=2` printed

```
Timeout (0:00:02)!
Thread 0x… [python3] (most recent call first):
  File "/tmp/p18/test_hang_probe.py", line 3 in test_a_parked_test
```

and the run continued. pytest's own switch, no new dependency: a parked suite names the file, the line
and the test it is stuck in. `check_suite` also gained `--suite-timeout` (default unchanged at 3600) so
the bound is a knob rather than a number hidden in a script.

## 14. The third host run (2026-12-03, 02:08–02:12) — both open questions answered from artifacts

Two files on the mount, no guessing needed.

### `typegate312.log` — the four errors, verbatim

```
mypy bot_core commands kb utils config main.py   (project config: strict = true globally)
kb\retrievers.py:288: error: Missing type arguments for generic type "ndarray"  [type-arg]
kb\retrievers.py:289: error: Missing type arguments for generic type "ndarray"  [type-arg]
kb\retrievers.py:327: error: Missing type arguments for generic type "ndarray"  [type-arg]
main.py:682: error: Unused "type: ignore" comment  [unused-ignore]
Found 4 errors in 2 files (checked 66 source files)
```

Two causes, both about **the machine reading the tree**, not about the sweep's changes:

* `main.py:682` is the P17 §4 Windows liveness line (`ctypes.windll.kernel32`). The ignore is *used*
  when mypy reads the tree as non-Windows (typeshed has no `windll` there) and *unused* when it reads
  it as Windows — and strict makes an unused ignore an error. **Reproduced here** with
  `mypy --platform=win32 main.py` against the pre-fix file: the identical `unused-ignore` line. The
  fix lists both codes (`# type: ignore[attr-defined, unused-ignore]`) and the gate now measures the
  Windows reading as one of its standing arms.
* `np.ndarray` with no type arguments is an error under numpy **1.26** stubs (the deployment pins
  `numpy==1.26.4`) and clean under numpy **2.x** (this sandbox has 2.5.4), because 2.x gives
  `ndarray` PEP-696 type defaults. The three arms are now `NDArray[np.float32]` /
  `NDArray[np.float64]` — which is also the honest claim (`sel_mat` stays float32 through `vstack`;
  `sel_norms` is float64 because `np.array([n])` and `np.append` promote a Python float). **This arm
  cannot be reproduced here** — it needs a numpy 1.26 reader, i.e. the host.

`scripts/type_gate.py` now prints the machine its verdict belongs to, because two claims about one
commit were the whole confusion:

```
mypy bot_core commands kb utils config main.py   (project config: strict = true globally)
  read as: python 3.14.4 on linux, mypy 2.3.1, numpy 2.5.4, discord.py 2.7.1
```

### `suite312.log` — where the suite parked, and the four failures before it

The run began at **02:12:36** (proved by `cpython-312` `.pyc` rewrites for exactly the two files the
previous commit had changed) and got to 25 % before the `faulthandler_timeout = 120` dump landed at
02:14:56: `getresponse → _read_status → socket.readinto` inside
`tests/test_gpu_switch_helper.py::test_the_script_boots_and_answers_mode`. Nothing was printed after
the dump.

The four `F` characters map to test numbers exactly (pytest `-q` prints 72 chars per line and the
percent is `line × 72 / 2582`): line 7 (19 %) has them at positions 14–15 → tests **446, 447**; line 8
(22 %) at 54–55 → tests **558, 559**. In collection order those are:

| test | cause |
|---|---|
| `test_coverage_ratchet.py::TestTheRealFloorsFile::test_every_measured_module_belongs_to_exactly_one_package` | `str(p.relative_to(ROOT))` yields `bot_core\images.py` on Windows; `coverage_floors.json` spells `bot_core/images.py`. Two set differences, both files that exist |
| `…::test_no_floor_names_a_module_that_no_longer_exists` | the same separator, read the other way |
| `test_gpu_switch_helper.py::TestDaemonTransport::test_docker_req_over_a_real_unix_socket` | no `socket.AF_UNIX` on this platform — the arm proves the container's docker socket |
| `…::test_plain_text_ping_body_is_not_a_failure` | same |

Fixed: `.as_posix()` for every repo-relative comparison in those tests, plus a new `ast`-based hygiene
guard that rejects `str(x.relative_to(ROOT))` anywhere in `tests/` or `scripts/` (verified against a
planted offender), and a named `pytest.skip` for the AF_UNIX arms instead of a false failure.

### The park itself: three hazards in one test

* `port = 8199` — a fixed port. A helper left alive by an interrupted run answers the *next* run's
  request, so the test talks to a process it never started. Now: a port the OS just released.
* `DOCKER_HOST=unix://<path>` on Windows — measured: the request was **accepted and never answered**;
  the inference is that AF_UNIX there is a named-pipe open that an absent pipe does not answer within
  `sock.settimeout`. The docker half is now a TCP endpoint that refuses instantly on every platform.
* `proc.stdout.read()` in the failure path — reading a pipe held open by a **live** child never
  returns. This is the line that turned a 20-second failure into a 45-minute hang, and it is the
  general defect: `_last_words()` kills the child first, then reads. `test_the_helper_is_killed_before_its_output_is_read`
  measures it (a 30-second sleeper has to be dead and readable in under 8 s).

Measured with the whole suite here: **2585 passed**, all 12 coverage floors held (swept source 90.03 %),
`ruff` clean, `type_gate` clean on both platform readings.

## 15. The fourth host run (2026-12-04 13:47–14:29) — the second host run finally happened, and it found ten

The run P17's "Next item" asked for was executed: the repo's own `.venv` (rebuilt as decided in
§4), dev extras installed, helper and Studio **down**. Artifacts on the mount: `gate2.log`
(21 checks), `typegate312b.log`, `suite312b.log`.

```
host gate — C:\Repos\GitHub_Me\HumbelChat
  python 3.12.3  C:\Repos\GitHub_Me\HumbelChat\.venv\Scripts\python.exe
  repo C:\Repos\GitHub_Me\HumbelChat  checks 21  wall 442.8s
  `docker compose ps` exit 0: 4 container(s)
  PASS dev_tools · PASS type_gate (verdict: clean) · PASS lint
  FAIL suite — 2567 passed, 8 skipped, 10 FAILED
  FAIL rehearsals — scripts/qa_p6_kb_index_rehearsal.py: exit 1
  FAIL helper_mode · FAIL studio   (both containers were down: refused on :8082 / :8888)
  INFO compose_services — sidecars up, bot=exited, gpu-switch=exited (mid-switch is cosmetic)
  SKIP rag_sidecars · logs_* · perms_table · anchor_shape · helper_malformed · emulated · restart_shutdown
```

### What this settles — the four 3.12 type errors are gone

`typegate312b.log` is the §11 question answered on the machine it was about:

```
read as: python 3.12.3 on win32, mypy 2.3.1, numpy 1.26.4, discord.py 2.7.1
Success: no issues found in 66 source files
verdict: clean
```

The `main.py` ignore and the three `NDArray[np.float32]/[np.float64]` arms from P18 §3 hold on
3.12.3 + numpy **1.26.4** (the deployment pin, which the sandbox cannot read). The sweep's "0 errors"
and the host's "4 errors" were statements about two machines; on the deployment's own dependency set
the tree is clean. `dev_tools` PASS and `lint` PASS also confirm the `.venv` rebuild took.

### The ten suite failures — every one Windows-only: two real bugs, eight platform/kit shapes

None reproduce on the sandbox (all ten pass there) because every one is a platform property the
3.14/Linux dev box does not have. Root causes and disposition:

| # | test | root cause | kind | disposition |
|---|---|---|---|---|
| 1 | `test_gpu_switch_helper.py::TestTheServiceItselfStarts::test_the_script_boots_and_answers_mode` | the helper **did** answer, after the 2 s client bound; `state()` makes three refused probes, and `:1` is not a fast-refusing endpoint on Windows | test timing | widened: `_free_loopback_port()` offline endpoint + 10 s per-attempt; re-run on host |
| 2 | `test_host_gate.py::…test_the_banner_says_what_interpreter_and_how_long` | `time.monotonic()` on Windows is GetTickCount64 (~15.6 ms tick); a sub-tick check measured `secs = 0.0`, `if self.secs:` omitted the cost | **kit** | **fixed**: `time.perf_counter()` |
| 3 | `test_images.py::TestHoldEventuallyExpires::…test_second_deferred_check_restores_when_no_new_painting` | two `time.monotonic()` reads inside one tick compare **equal**, so `_mode_switched_at > _hold_started_at` reads "no new painting" and rag is restored early | test timing | **fixed**: a 0.05 s sleep before the re-stamp |
| 4 | `test_main_startup_guards.py::…test_posix_answers_are_still_posix_answers` | `_pid_is_alive` branches on `os.name` **before** `os.kill`; the test never named the platform it measured | test shape | **fixed**: patch `os.name="posix"` |
| 5–7 | `test_p5_session_layer.py::TestVaultAdoption[commit/fetch/reset]` | `_rollback`'s `shutil.rmtree(…, ignore_errors=True)` cannot unlink git's 0444 objects on Windows, so the half-made `.git` stays and `ensure_cloned` reads it as "already cloned" **forever** | **production bug** | **fixed**: tolerant removal |
| 8 | `test_p6_kb_index.py::…test_vanished_file_is_skipped_not_fatal` | a bare `FileNotFoundError(self)` carries `errno=None`, which 3.12's `is_file()` **re-raises**; a real ENOENT is swallowed — the test measured a shape the filesystem never produces | 3.12-vs-3.14 | **fixed**: `errno=ENOENT` + a forced-guard arm |
| 9 | `test_rehearsal_space.py::…test_a_denied_unlink_is_rescued_by_opening_the_path` | `chmod(dir, 0o500)` denies nothing on Windows (mode bits do not gate unlink there), so the rescue was never exercised | test shape | **fixed**: read-only FILE on Windows, read-only DIR on POSIX |
| 10 | `test_session_notes_dedup.py::TestChunkerStrip::…test_merged_file_drops_the_superseded_notes_region` | CRLF: `## Notes[ \t]*$` never matches `## Notes\r`, so the superseded-notes strip **silently no-ops** and the raw notes stay indexed beside the merged log | **production bug** | **fixed**: normalise CRLF at read |

`rehearsals` was the same #8 shape inside `scripts/qa_p6_kb_index_rehearsal.py` (an errno-less
`FileNotFoundError` re-raised by 3.12's `is_file()`), not a defect in the KB index — fixed with the
same realistic `errno.ENOENT`.

### The two real Windows bugs, and why they matter

* **CRLF session notes.** A vault note edited on Windows is CRLF on disk. `kb.chunker.split_file_sync`
  decodes UTF-8 and then applies `^…$` anchors; `$` matches only before `\n`, never before `\r`, so
  `SESSION_NOTES_HEADER_RE` missed and `strip_merged_session_notes` returned the text unchanged. The
  raw `## Notes` region then reached RAG next to the canonical merged log — the exact duplication
  backlog #75 exists to stop. Fix: `content_text.replace("\r\n","\n").replace("\r","\n")` once, right
  after the read. `HEADER_RE`'s `(.+)$` was the second victim (trailing `\r` in every `section_path`);
  the same normalisation covers it. `tests/test_session_notes_dedup.py` now writes a CRLF file as
  **bytes**, so it pins this on every platform rather than only where the filesystem translates.
* **Half-made `.git` after a failed adoption.** `_adopt_existing_dir._rollback` removed the `.git` it
  created with `ignore_errors=True`; Windows refuses to unlink git's read-only objects, so the `.git`
  survived and `ensure_cloned`'s first line (`if (dir_path/".git").exists(): return None`) then treated
  the vault as cloned on every later tick — a repo that may have no remote, and no way back. Fix:
  `bot_core/vault_sync._remove_tree_tolerantly` (open the refused path — file then directory — and
  retry the one removal), the same repair `scripts/_rehearsal_space.remove_tree` already carried.
  One of those two should eventually become the shared implementation; they are kept apart because
  production must not import from `scripts/`.

### What changed in the tree (working tree, this pass)

`kb/chunker.py` (CRLF) · `bot_core/vault_sync.py` (rollback) · `scripts/host_gate.py`
(perf_counter) · `scripts/qa_p6_kb_index_rehearsal.py` (errno) · `tests/test_session_notes_dedup.py`,
`tests/test_p6_kb_index.py`, `tests/test_main_startup_guards.py`, `tests/test_images.py`,
`tests/test_rehearsal_space.py`, `tests/test_p5_session_layer.py`, `tests/test_gpu_switch_helper.py`.
Measured here: **2588 passed**, `ruff` clean, `type_gate` clean (66 files). The three new tests are
the CRLF arm, the forced guarded-stat arm, and the read-only-tree rollback arm.

### What the fourth run did NOT measure, and the next commands

The stack half was down, so `helper_mode`, `studio`, `rag_sidecars` and every log check SKIPped or
FAILed for absence, not for a defect. The static half (§10's blocker) is now green on the shipping
interpreter. Remaining, in order:

1. **Re-run the static half** to confirm the eleven fixes land on Windows:
   `.\.venv\Scripts\python.exe scripts\host_gate.py` — expect `suite` PASS (the ten + the p6
   rehearsal), `type_gate` PASS, `lint` PASS, `dev_tools` PASS.
2. **Bring the card services up** (bot + gpu-switch + Studio on GPU 0) and re-run, to decide
   `helper_mode` / `studio` / `rag_sidecars` / the four log checks and `anchor_shape` / `perms_table`.
3. **The three opt-ins**, each the owner's go-ahead: `--allow-restart` (fresh-boot log checks),
   `--allow-helper-post` (the four malformed `POST /mode` bodies), `--emulate` (in-container
   `/item_stats`, `/list_kb_docs`, `/character`, `/help`).
4. **The `NEEDS A PERSON` list** (9 rows) — the machine cannot see them.
5. Then §10: fast-forward `main` to `refactor/quality-sweep` (still held at `d945f18`).

### Open, recorded rather than fixed

* **`time.monotonic()` on Windows is a ~15.6 ms clock.** Two of the ten failures were that single
  property. The kit and one images test are fixed; timing-sensitive tests and any duration logging
  elsewhere should be swept for the same assumption (measure elapsed time with `time.perf_counter()`,
  and never compare two same-tick stamps with `>`).
* **`state()` latency with the daemon down.** On the host one `GET /mode` against three refused
  probes took long enough to outlive a 2 s client. The helper runs in a Linux container in
  production, so this is probably host-artifact-only — but if `/mode` is ever polled on Windows,
  decide whether `state()` should skip the two `_rag_running` probes once `_daemon_reachable()`
  already answers False (the mode is a guess either way).
* **Floors/`stmts`.** `kb/chunker.py` and `bot_core/vault_sync.py` gained statements; the 12 floors
  are not re-measured by this pass (`check_suite` runs without `--cov`). The next full-coverage
  measurement should update `docs/internal/quality/coverage_floors.json`.

## 16. First post-sweep source scan (2026-12-05) — the classic bug classes are clean

A deliberate hunt for *more* bugs after the sweep, run from the sandbox. The method and the result,
so the next pass knows what was already covered:

**Automated passes.**
* `ruff` with the bug-prone families enabled (`B, RUF, ASYNC, PIE, RET, C4, PLE, PLW, SIM, PERF,
  FURB, TRY`) over `bot_core commands kb utils config main.py scripts`: **299 findings, all style**
  (57 `global-statement`, 28 regex-flag-alias, 27 `contextlib.suppress`, 25 `zip` strict, …). The
  rules that signal a real defect fired **zero** times: no mutable default args, no bare `except:`,
  no `eval`/`exec`/`shell=True`, no `time.sleep` in an async function, no `subprocess.run` without an
  argument. `B023` (closure-over-loop-variable) fired 8 times and **all 8 are immediately-invoked**
  (a lambda awaited on the same line, a nested `_flush` used in the same iteration) — verified by
  reading each.
* Custom AST scans: unawaited coroutines (cross-referencing every `async def` name against bare
  `Expr(Call)` statements) → **0 real** (`history._save_to_disk` is sync); `os.environ[...]` → 0;
  resource-owning `open()` outside `with` → 1; `except BaseException` → 2; `while True` with no
  `break` → 2, both cancellation-driven monitor/ticker loops; broad `except` whose whole body is
  `pass` → 15 (the §6.3 blind-swallow register, unchanged).
* The whole suite under `PYTHONDEVMODE=1 -W error::ResourceWarning`: **2588 passed**, no production
  ResourceWarning (the only warnings are unclosed handles in test code).
* All five offline rehearsals re-run: **pass** (p5, p6 17/17, p10 52/52, p11 35 checks).
* A 8000-case fuzz of `message_parts` and `split_long_message` (random text with fences, pipes,
  newlines; invariant = join-back equality after stripping the intentional `[i/n]`/header prefix,
  and every part ≤ 2000): **0 failures**. (The first two fuzz runs "failed" only because the test
  bugged the header argument and the part-prefix — the splitter was right.)

**Deep reads (looking for logic bugs, not patterns).** `utils/url_fetch.py` (SSRF: pinned IP, per-hop
re-validation, byte cap, total deadline — solid), `bot_core/reminders.py` (atomic `tmp`+`os.replace`,
per-id delivery lock with a documented waiter-count fix — solid), `bot_core/item_tables.py`
(`_parse_price` handles `inf`/`nan`/negatives/underscores), `bot_core/contextual_fill.py` (the §E4
vector-repair judge is live-measured, not implausible in code), `commands/registration.py`,
`bot_core/agent_loop.py::_run_one` (gather is safe: the wrapper never raises `Exception`),
`main.py::on_message`/`on_shutdown`, `bot_core/image_backend.py` (load-retry + hold state machine),
state-writer atomicity in `history`/`sessions`/`item_state`/`roll_buttons`, config drift
(`config/settings.py` vs `.env.example`: 0 undocumented, 0 dead), datetime/UTC handling, and POSIX-only
constructs in script paths. **No new defect found.**

**Fixed (both trivial).**
* `main.py` — the build-sha read used bare `open("/app/.build_sha").read()`, leaking a `FileIO` to the
  GC; now `pathlib.Path(...).read_text(encoding="utf-8")`.
* `commands/ai_command.py::TurnProgress.finish` — `except BaseException: pass` around `await
  self._task` swallowed `KeyboardInterrupt`/`SystemExit` too; narrowed to
  `(asyncio.CancelledError, Exception)`.

**Larger, noted not fixed.**
* Two `assert`s live in production code and are stripped under `python -O` (`main.py:403`
  `assert bot.user is not None`, `commands/utility_commands.py:113` `assert interaction.channel is
  not None`). Their invariants hold today and the Dockerfile runs without `-O`, so this is a latent
  footgun rather than a bug; converting them to explicit `if … is None: raise RuntimeError(...)` is a
  policy call.
* The image prompt pipeline (`bot_core/image_prompt.py`, `images.py`, `image_backend.py`) was
  **not** re-reviewed here — it is deliberately frozen by the table owner (AGENTS.md,
  `IMAGE_CODE_CORRECTIONS=0`), and the analysis in `IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md` is its
  own deep review. A scanner pass over it should be a separate, measurement-backed exercise or not at
  all — a "fix" there is a behaviour change, not a cleanup.
* The 15 blind `except: pass` swallows and the rest of the sweep's deliberate non-fixes are the
  consolidated register in backlog #107.

## 17. Backlog #107 cleanup pass (2026-12-05) — the code-only items are done

The consolidated register (#107) was worked through for everything that needs no decision and no
host. Landed:

* **Blind swallows (SWEEP §6.3).** 17 of the 18 now log at `debug` (`agent_loop` retry fallback,
  the two `ai_client` stream-close cleanups, `app_command_errors` primary-response path, both
  `roll_buttons` cosmetic confirms, the four `item_commands` last-resort notices,
  `roll_items_command`, `session_commands`, `kb_commands` chunk estimate, `kb/index` conn close,
  `main` shutdown `cancel()`, `embed_formatter` defensive rebuild, `ai_command` progress task). The
  18th — `kb/vector_db._log_error` — is annotated instead: the logging call is itself what failed,
  so there is nowhere left to report it. `bot_core/ai_client.py`'s earlier fix (BaseException →
  `(CancelledError, Exception)`) is in the same set.
* **Two modules named by a test (SWEEP §6.5).** `tests/test_kb_utils_logging.py` (5 tests:
  missing dir, empty dir, ranking + `top_n`, hidden/`.chunks.jsonl` filters, the racing-delete
  guard) and `tests/test_registration_surface.py` (3 tests: the pinned 28-command surface, choices
  read at registration time, a second `register_slash_commands()` refused rather than stacked).
* **`lexical.py` uncovered guards.** `TestBM25DegenerateInputs` (4: no query tokens, `avgdl == 0`,
  a zero-length document, a term missing from the IDF table).
* **`contextual_gen` attempts knob.** `CONTEXTUAL_FILL_ATTEMPTS` (settings + `.env.example`),
  threaded through `generate_missing_context_lines(attempts=…)` from `bot_core/contextual_fill.py`.
* **The two production `assert`s** → explicit `RuntimeError` guards (`main.on_ready`,
  `commands/utility_commands` `/remind`), so `python -O` cannot turn them into an `AttributeError`.
* **P1's `_FENCE_RE`** was already fixed (module-level `_FENCE_OPEN_RE`); the register line was stale.

Deliberately left, with the reason:

| item | why it needs you, not a pass |
|---|---|
| `_get_persist_path` env re-read (cosmetic) | needs a second "resolved" flag; five test files reset `_persist_path = None` to force re-resolution and would all have to reset it too — churn for one dict lookup per save |
| four floors in the 0.05 rounding allowance | needs a fresh `--cov` measurement, not a code edit |
| 59 direct `followup.send` sites; `/end_session` recap clip | delivery-surface / product behaviour |
| `KBVectorIndex.query()` has no caller; `kb/index._docs` invalidation API | packages that own a decision or a multi-writer API |
| `scripts/*` typing; `sessions.py` split; `main.py` handlers | multi-file refactors, not a cleanup |
| image prompt pipeline | frozen by the table owner (AGENTS.md) |
| the whole of #107 §A and §B | host run and owner decisions — yours |

Measured: **2600 passed** (was 2588; +12 new tests), `ruff` clean, `type_gate` clean (66 files).

## 18. The live verification, automated (2026-12-05, host) — the definition of done, run

The handoff (`.pi/HANDOFF_2026-12-05.md`) left exactly one job: the live half, and making it
**repeatable** rather than a checklist. This run did both, on the host's own interpreter
(`.venv\Scripts\python.exe` → 3.12.3 / win32, the deployment's 3.12), after
`docker compose up -d --build` on `19266ae` so the image carried the same tree.

### 18.1 The one suite FAIL the host found — and it was a real bug

The baseline gate reported `suite — 2599 passed, 8 skipped, 1 FAILED`. The test was
`tests/test_kb_utils_logging.py::test_a_file_that_vanishes_between_glob_and_stat_is_skipped`,
written in the §17 pass to pin `utils/kb_utils.log_top_kb_files`' racing-delete guard. The guard
was in the wrong place:

```python
if p.is_file() and not p.name.endswith(".chunks.jsonl"):   # <- stat() happens HERE, outside
    try:
        files.append((p.name, p.stat().st_size))
    except OSError:
        continue                                            # only the second stat was guarded
```

`Path.is_file()` is a `stat()` too, so a file deleted between `rglob()` and the filter raised
`OSError` out of the **filter** and aborted the whole ranking — the shape the test names. Fixed by
moving both reads inside the `try` (the predicate is now `not name.endswith(".chunks.jsonl")` and
`is_file()`/`stat()` share the guard). Re-measured: the file's 5 tests pass, the gate's suite is
`2621 passed, 8 skipped`.

### 18.2 The half nobody exercised: `mutating` and `heavy`, isolated by environment

`e2e_emulate.py --all` drives every command, but the `mutating`/`heavy` tiers write where the
**running bot** writes: a KB document, the live history/session/reminder stores, the item state,
and `/reindex_kb` the 130 MB production vector index. That is why they were opt-in and, in
practice, never run — the writes are the half that matters.

`scripts/e2e_full.py` (new) makes them safe by isolation and then **proves** it:

1. builds `data/.e2e_scratch/run-<ts>/` inside the `./data` bind mount, so the container sees it
   at `/app/data/.e2e_scratch/run-<ts>/`;
2. copies the KB — docs, session notes and `.vector_index_cache/`; the live SQLite index is
   copied with `Connection.backup`, not by bytes, so `/reindex_kb` does not rebuild;
3. runs `e2e_emulate.py --all` with `docker compose exec -e KB_PATH=… -e ITEMS_DIR=…
   -e SESSIONS_NOTES_DIR=… -e HISTORY_PERSIST_FILE=… -e SESSIONS_PERSIST_FILE=…
   -e REMINDERS_PERSIST_FILE=…` — i.e. **before** `import main` reads `config.settings`;
4. fails the run if a production store moved (size+mtime) or if a write tier left nothing in the
   scratch tree. `tests/test_e2e_full_scratch.py` (10 tests) pins the env map, the refusal of a
   production path, a sibling-run path, the change detector and the SQLite snapshot.

Measured, tier by tier (scratch tree built in 2.4–9.6 s):

| run | result |
|---|---|
| `--tiers safe` | 10/10, isolation held |
| `--tiers mutating` | 12/12 (`/upload_kb` 92.5 s indexing the uploaded doc), scratch held `sessions.json`, `reminders.json`, `items/.rolled_state.json`, `kb/e2e-surface.txt`, `notes.md` |
| `--tiers heavy` | 3/3 — `/sync_kb` 169.2 s, `/reindex_kb` 278.9 s, scratch index rewritten, production untouched |
| default (`safe,chat,image,mutating`) | 27/27, `E2E_FULL_JSON ok=true` |
| gate row `--e2e-full --e2e-tiers all` | 29/29 in 523.6 s, `emulated_full_surface PASS` |

Two measurement defects were found **in the checker**, and both are the §12 lesson again:

* **the isolation witness lied in the noisy direction.** The first full run reported
  `FAIL isolation: production state moved: ['vector_index.db']` with 27/27 rows green. The
  override had held — the *live bot's own vault sync* rewrote its index inside the window. The
  witness list is now split: `PRODUCTION_WATCH` (history/sessions/reminders/item state, where only
  a command writes) must be unchanged, `BOT_MAINTAINED_WATCH` (index + context lines) is reported
  and not compared, and the positive proof is that the scratch tree holds the writes.
* **`/sync` scored PASS on its own failure reply.** In the heavy run it printed
  `PASS /sync [heavy]` while `logs/dev.log` 02:37:51 said `Command sync failed` — a mock
  interaction has no logged-in client, so `tree.sync()` raised and the handler replied
  `❌ Sync failed: …`. Output, so a scenario with no `expect` passed it. `/sync` now has its own
  tier `discord` ("needs the live API, not a mock"), which both tools REFUSE by name; the tier
  table, `docs/e2e-testing.md` and the suite check pin it.

### 18.3 The gateway half: `scripts/e2e_discord_turn.py`

The prefix path was driven by hand before. The new driver is the repeatable form and has three
properties the old `e2e_discord_spike.py` lacked: it **refuses any channel that is not
`#private-bot`** (a test prompt must not ping anyone; `E2E_CHANNEL_ID` pointing elsewhere is
refused without `--allow-other-channel`), it ignores the `🧠 Thinking…` / `✍️ Writing…` progress
post the bot deletes, and it reads embed **fields** — the first version measured a
5 000-character rules answer as "61 chars" because the long-answer path puts the body in fields.
`tests/test_e2e_discord_turn.py` (5 tests) pins all three readings.

Measured live, all in `#private-bot`, driver account `e2e-driver`, target `HumbleChat`:

| turn | result |
|---|---|
| `ping` | answered in 17.2 s — `**Marvin #14**: Online. Systems nominal…` |
| `Who is Boss Frey, and what do the session notes say happened with her?` | answered in 19.2 s, session-notes content in embed fields |
| `How does Sneak Attack work in D&D 5e?` (`--expect 1d6`) | answered in 19.0 s, 1 133 chars, `1d6` present |
| a long answer (ten infiltration methods) | answered in 31.8 s, 5 234 chars across 2 embeds |

Log evidence for the same turns (`logs/dev.log`, channel `1525316142980403292` = `#private-bot`):

```
02:49:32 bot: e2e-driver#7916 … in #private-bot: Who is Boss Frey, and what do the session notes say happened with her?
02:49:33 kb.retrievers: Vector scores for 'Who is Boss Frey…': top=0.682 median=0.389 min=0.384 (96 chunks)
02:50:01 kb.retrievers: Vector scores for 'How does Sneak Attack work in D&D 5e?': top=0.759 median=0.613 min=0.562 (96 chunks)
02:50:10 kb.retrievers:   attached chunk: humblewood/DnDRules/DnD5_5/classes.md [Classes -> Rogue -> Rogue Class Features -> Level 1: Sneak Attack]
02:50:28 kb.retrievers: Vector scores for 'Give me a detailed list of ten ways a party could infiltrate a castle…': top=0.476 (96 chunks)
```

Dense retrieval, rerank and attachment are all in the log for real gateway traffic — not only for
the in-container emulator.

### 18.4 The gate, end to end

```
.\.venv\Scripts\python.exe scripts\host_gate.py --emulate --allow-chat --e2e-full --e2e-tiers all --json > gate_p18_final.json
python 3.12.3  …\.venv\Scripts\python.exe    checks 22   wall 773.3s
PASS 17   FAIL 0   SKIP 3   INFO 2
```

* `dev_tools`/`type_gate` (`verdict: clean`)/`lint` (`All checks passed!`)/`suite`
  (**2621 passed, 8 skipped**)/`rehearsals` (5/5) — all PASS on the shipping interpreter.
* `compose_services` 4 up; `helper_mode mode=rag … docker_ok=True`; `rag_sidecars` both up;
  `studio` HTTP 200 **with `IMAGE_INFER_API_KEY`**.
* the seven log checks: `logs_quiet` PASS, `logs_tracebacks` PASS, `logs_fill_counts`
  `INFO lagging 0, coverage 6027/6027`, `anchor_shape` 6 anchors all typed, `perms_table` 8/8.
* `emulated_commands` 15/15 (safe,chat,image) and `emulated_full_surface` **29/29**
  (safe,chat,image,mutating,heavy) — the whole surface, one command, nothing written to production.
* SKIPs, each by name: `logs_shutdown` (needs a restart in the window), `helper_malformed`
  (`--allow-helper-post`), `restart_shutdown` (`--allow-restart`). These are the owner's go-aheads,
  not findings. `gate_p18_final.json` / `.log` hold the rows.

### 18.5 What is still deliberately a person

* **`paint`**: a real `/generate_image` owns the 4070. Run with the card in image mode, confirm the
  switch and the return, and that the composed prompt is the dry run's. Both new tools refuse the
  tier by name.
* The **9 `NEEDS_A_PERSON`** rows (fences/embeds on a phone, `/ocr`'s long band, `/remind`
  delivery, ephemeral visibility, the typing indicator, image cast).
* `--allow-restart` and `--allow-helper-post` were NOT taken in this run.
* `E2E_DRIVER_TOKEN` stays in the host's `.env` (gitignored) so the driver is ready for the next
  run; docs/e2e-testing.md §2 has the 2-minute setup if the account is ever replaced. It is a
  second bot account used only in `#private-bot`.

## 19. Image-pipeline audit (2026-12-05, host) — two green gate rows over a pipeline that could not paint

The owner asked for a review of the image generation pipeline with the frames in hand. Seven
requests were composed by the shipped configuration (`IMAGE_CODE_CORRECTIONS=0`) and painted in
one window; the frames, prompts and per-request notes are in `data/image_probes/2026-12-05_audit/`
(`ALBUM.md` next to the pictures, `MEASURE.md` next to the numbers). Two of the findings matter
beyond the frames.

### 19.1 The backend was unreachable FROM THE CONTAINER, and both `studio` checks said PASS

| probe (same URL) | host | inside the bot container |
|---|---|---|
| `http://host.docker.internal:8888/v1/models` | **200** (Studio JSON) | **404** (SearXNG HTML) |

`docker ps` named the cause: a `searxng` container had published `127.0.0.1:8888`, Studio kept
running on the LAN interface, and in a container `host.docker.internal` is Docker Desktop's
**gateway** — i.e. the host's *published* port, whoever owns it. So every Studio call the bot made
went to SearXNG. The gpu-switch helper knew: `GET /mode` carried
`"image_status_error": true` and `POST /mode {"mode":"image"}` was refused ("image backend
unreachable"), which is exactly why `/image` could not paint. The gate printed:

```
PASS  studio       — http://host.docker.internal:8888/v1/models -> HTTP 200 with the key …
PASS  helper_mode  — mode=rag; … docker_ok=True
```

Two independent defects in the *checking*, not in the pipeline:

* `check_studio` probed from the **host**, where `host.docker.internal` is the machine's own
  interface — a different address than the container's. A reachability probe has to run on the
  side of Docker's NAT that does the work.
* it trusted a **2xx** as "Studio". A search engine answering an HTML page with 200 is not a
  model server, and Studio's identity is not a status code.
* `check_helper_mode` never read `image_status_error` — the helper's own verdict had been in its
  payload since the GPU-split helper was written, and the row reported mode=rag (true: the card
  was in rag mode; it simply could never leave it).

Fixed, and measured after the fix against the **unchanged** production config:

```
FAIL  helper_mode  — … the helper cannot read Studio's status, so it REFUSES the image switch and /image cannot paint. Check the image backend from INSIDE the bot container (`studio` does exactly that); a port published by another service is the usual cause
FAIL  studio       — http://host.docker.internal:8888/v1/models -> HTTP 404 from inside the bot container — that is the answer the bot's own image calls get, so /image cannot paint. A non-Studio service publishing that host port answers exactly this way
```

`studio` now runs `docker compose exec … python -c` and requires **both** Studio surfaces —
`/v1/models` (an OpenAI-shaped list) and `/api/inference/images/status` (Studio's own management
endpoint) — so "something answers 200" can no longer pass. `helper_mode` reads
`image_status_error`. `docs/docker.md` documents the NAT trap, the container-side check, and the
two real fixes (move the other service off the port, or point `IMAGE_INFER_URL` at an address
containers can reach). The audit itself painted with `IMAGE_INFER_URL` pointed at the host's LAN
address in the probe process only; `.env` was reverted immediately.

### 19.2 The frames: the shipped configuration paints its cast, and its reporting is honest

| request | figures in prompt | painted | what it showed |
|---|---|---|---|
| party on the old bridge + Boss Frey | 7 | **7** | a red-and-white *road barrier* from the scene's "Boss Frey bars the crossing" — a verb read as an object, against the negative prompt's "modern objects" |
| Seta Onix carving a bow | 1 | 1 | anchor fields painted; the pose detail ("tongue poking") lost |
| Boss Frey at the forest edge | 1 | 1 | the vault holds no appearance, so the model's fox is painted and reported `look_invented` (the 2026-11-26 ruling); cudgel → sabre, coin pouch → chest |
| a black pudding in a corridor | 1 | 1 | snippet-backed look (9 of 14 words unbacked) painted as written |
| the party at a campfire | 6 | 6 | 7 clauses budget-compressed, no figure lost |
| a boat on a misty lake / its edit | 0 | 1 *unnamed* | **"Exactly 0 named figures in this image."** does not mean "nobody is here": an animal-folk sailor appears in both. The edit ("nochmal, aber mit Fackeln und ohne den Nebel") is exactly right |

Composition costs measured: 11.5 s for a single anchored PC, 17–19 s for an NPC/monster/party
scene, **94.5 s** for the party + unanchored-NPC request (one refinement turn, 6 findings → 1);
painting 13.6–41.4 s per frame; switch 33–54 s, restore 80.7–105.3 s. No figure was lost in any
of the 7 frames — the §22.1 thin-block risk did not fire on this set.

### 19.3 The fix, as implemented and measured (2026-12-05, host)

* **SearXNG moved off 8888** → `127.0.0.1:8887` (recreated from the same settings bind mount and
  volumes; `~/.pi/agent/search.env` updated). The host's 8888 is left to Studio's LAN-bound UI.
* **`IMAGE_INFER_URL=http://host.docker.internal:8889/v1`** for the bot and the gpu-switch helper
  (`.env`; both services recreated). Measured from inside both containers: `/v1/models` and
  `/api/inference/images/status` answer **HTTP 200** on 8889. `host.docker.internal` from a
  container forwards to host **loopback** services — proved by `host.docker.internal:8890` reaching
  the strata chat process bound to `127.0.0.1:8890` — so Studio's loopback API port is the one the
  containers can use; a *published* port on the same number shadows it (that was 8888).
* Gate after the change: `compose_services`, `helper_mode`, `rag_sidecars`, `studio` all **PASS**;
  `studio` reports "model list + Studio status, from INSIDE the bot container, with the key from
  `IMAGE_INFER_API_KEY`", and `GET /mode` no longer carries `image_status_error`.
* **Production path painted with no overrides** (`docker compose exec bot python - …`, the audit
  script): compose 3 595 chars / 1 495 chars; switch **32.7 s**, paints **18.7 s + 11.7 s**,
  restore **50.3 s**; 7/7 party figures painted. Frames: `data/image_probes/2026-12-05_final/`.
* pi's own configs followed the move: `~/.pi/agent/search.env` → 8887, and the `unsloth-studio`
  provider in `~/.pi/agent/models.json` → `127.0.0.1:8889` (backup `models.json.bak-…-studio-port`).

### 19.4 The code defects this audit fixed (all in the non-frozen backend/kit)

* **`_generate_one` retried every `ImageGenError`** — including a 200 that arrived with an EMPTY
  payload ("no image data") — while a timeout and a connection failure were deliberately not
  retried. The same exception class carried two opposite rules in one function; every retry keeps
  the 4070 out of rag mode for another 5 s plus a residency check. One rule now:
  `_retryable(exc)` = a 5xx, nothing else.
* **`generate_image` duplicated the whole window** (lock → switch → paint → restore → stamp) of
  `generate_images`; the batch's per-image failure handling had to be added to the batch alone,
  which is how two copies drift. The single image is now the batch of one, with the phase-name
  mapping (`painting 1/1` → `painting`, which `/image`'s progress text depends on) pinned by a
  test, and the single path still raising instead of returning a list.
* **`image_backend.studio_probe()`** — the bot's own view of the backend: two surfaces, identity
  over status code, never raises. A refused switch now names what actually answered
  (`gpu-switch refused … (backend probe: …)`) instead of leaving the reader with the helper's
  generic sentence.

Deliberately NOT changed (frozen pipeline or an owner decision, each with the measurement in
`data/image_probes/2026-12-05_audit/MEASURE.md` §4): the "Exactly 0 named figures" line (pinned
by `tests/test_image_prompt.py`), the `look ≤ 25 words` contract limit (logged, not a `Finding`,
so the model is never told), the per-channel previous-plan memory (measured harmless on an
unrelated scene, correct on an edit), and the refinement-turn economics of
`IMAGE_CODE_CORRECTIONS=0`.
