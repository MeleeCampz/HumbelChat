# P17 — the host's first run, and the five things it found

Sweep item #105. Branch `qa/p17-host-findings`, on trunk `refactor/quality-sweep` (base `15fd9f2`).

Everything before this package was measured on one machine — a Linux sandbox running Python 3.14.
The bot runs in Docker on a Windows host, on Python 3.12. P16 built `scripts/host_gate.py` to close
that gap and §10 of `SWEEP_REPORT.md` said plainly: *live checkpoints unrun → main is NOT landed*.
This package is what happened when the gate was finally run on the machine the bot lives on.

The gate was run on the host on 2026-12-02. `P17_live_checkpoint.md` is the record of that run — the
full 20-check table, the interpreter banner, and the three redirect logs, quoted from the artifacts.
The headline of it:

```
py : python 3.12.3  C:\Users\<owner>\AppData\Local\Programs\Python\Python312\python.exe
repo C:\Repos\GitHub_Me\HumbelChat  checks 20  wall 9.6s
PASS 9   FAIL 3   SKIP 5   INFO 3
```

The stack half was green: 4 containers with both rag-mode sidecars named, `mode=rag / docker_ok=True`
from the gpu-switch helper, both sidecars answering, index coverage **6023/6023 with lagging 0**, no
tracebacks, no §B lines, `perms_report.CHECKS` resolving against the **container's own**
`discord.Permissions` 2.7.1, and 6 typed Visual Anchors. That is the first live evidence this sweep has
had that the deployment still works.

The three FAILs were:

| check | what the gate said | wall |
|---|---|---|
| `type_gate` | **FAIL** — "verdict: 1 error(s)" | **0.11 s** |
| `suite` | **FAIL** — "0 passed" | **0.05 s** |
| `rehearsals` | **FAIL** — all five scripts, each reported as `exit 1` | **0.80 s** |

Two of those three were not findings about the code at all: they were the gate lying about what it
ran, in two different ways, and those timings are the proof (**no gate that measures anything finishes
in a tenth of a second**). The third was a real defect — in the rehearsals' scratch space, not in the
session layer they exist to rehearse. All three are fixed and tested. What is **open** is §6: the
static half of the sweep has never run on the deployment machine.

---

## §1 `type_gate` printed mypy's exit status as a count — so a missing tool read as a type error

`scripts/type_gate.py` ended with:

```python
print(f"verdict: {'clean' if code == 0 else f'{code} error(s)'}")
```

`code` is mypy's **process exit status**. mypy exits 1 for one error and for a hundred — and exits 1
for `No module named mypy`, which is what `python -m mypy` answers when the interpreter has no mypy.
The host's `.venv` was built from `requirements.txt` (the runtime dependencies); mypy and pytest come
from `pyproject.toml [project.optional-dependencies].dev`, which was not installed. So the gate
reported, on the machine the bot runs on, `type_gate FAIL — verdict: 1 error(s)` for a **tool that
was not there**.

`scripts/type_gate.py` now derives the verdict from what mypy *said*:

| situation | old output | new output |
|---|---|---|
| 7 real errors | `verdict: 1 error(s)` | `verdict: 7 error(s)` (the count from mypy's own `Found 7 errors in 3 files`) |
| clean | `verdict: clean` | `verdict: clean` |
| no mypy installed | `verdict: 1 error(s)` | `verdict: mypy is not installed in this interpreter — the sweep's pinned tools come from `pip install -e .[dev]` (mypy==2.3.1)`, exit **4** (`NO_TOOL_EXIT`) |
| usage / fatal error (exit 2/3) | `verdict: 2 error(s)` | `verdict: mypy exited 2 without printing a verdict (usage or fatal error — NOT a count of type errors)` |

`scripts/host_gate.py::check_type_gate` reads that status and reports **SKIP** with the install
command as the reason — the same shape the gate already used for "docker is not on PATH here" and
"this interpreter is 3.14, not 3.12". `host_gate.TYPE_GATE_NO_TOOL == type_gate.NO_TOOL_EXIT` is
pinned by test, so the two scripts cannot drift apart.

Tests: `tests/test_typing_gate.py::TestTheVerdictIsTheInstrument` (7 tests, driving `_verdict` and
`main()` with a stubbed mypy) and `tests/test_host_gate.py::TestWhatAMissingToolLooksLike`.

## §2 `suite` invented "0 passed" for an interpreter that had no pytest

Same shape, different tool: `check_suite` matched counts in the output and printed
`{counts.group(1) if counts else 0} passed` — so `No module named pytest` became `suite FAIL — 0
passed`, which reads as "the suite ran and produced nothing". Two changes:

* a missing pytest is a **SKIP** naming the fix (`pip install -e .[dev]`), stated as *"A missing tool
  is not a failed suite."*
* if a run reports **no counts at all**, the check now says what it actually printed
  (`exit 2: ERROR tests/test_x.py - ImportError while importing test module | no tests ran in 0.04s`)
  instead of manufacturing a number.

The same reporting fix was applied to `rehearsals`, which is §3's real problem.

## §3 The rehearsals were POSIX scripts, and the gate reported `exit 1` instead of the reason

Five rehearsals, five `exit 1`, one line of detail each. Three separate defects, two of them found
from the traceback the host printed:

**a) `qa_p5_session_rehearsal.py` could not create or delete its scratch tree.** It wrote under
`/tmp/p5/install`; on Windows `pathlib` resolves that to `C:/tmp/p5/install` — a folder at the root
of the drive, which a normal user is not allowed to create — and the leftover tree from a previous
run then killed the cleanup:

```
PermissionError: [WinError 5] Access is denied:
  '\\tmp\\p5\\install\\humblewood.git\\objects\\09\\903581ad2d76b7db4dd2cf58d37ed7fe361772'
```

(the path printed exactly like that: a Windows drive-relative absolute path, `\tmp\…` on whatever
drive the script was invoked from)

git writes object files read-only (0444) and `shutil.rmtree` will not unlink them on Windows. Note
the failure was in the *cleanup of a copy of the repo's own `.git`* — nothing to do with the session
layer the rehearsal exists to rehearse.

**b) `qa_p10_main_rehearsal.py` put its sync lock under `/tmp`** — same drive-root refusal, before
any lock check ran. (`qa_p6`/`qa_p8` already asked `tempfile` for their scratch space, which is why
the fix is two call sites and not five.)

**c) the gate's `rehearsals` check discarded the reason.** `FAILED:` lines were harvested and
tracebacks were not, so a script that crashed at line 31 was reported as `scripts/qa_p5…py: exit 1`.

Fixes: a shared `scripts/_rehearsal_space.py` (`fresh_root()` = the platform's temp dir, keyed by
PID, `QA_REHEARSAL_ROOT` overrides the whole scratch folder, never inside the repo; `remove_tree()`
opens a refused path and retries the removal, for both the read-only-file and read-only-directory
shapes). `check_rehearsals` now carries the last lines a script printed — a traceback's final line
*is* the finding — and names the "cannot import the project at all" case as an environment problem.

`fresh_root` also refuses to run on a scratch dir it could not clear: `shutil.rmtree` with an
`onexc` hook does not raise, so a failed cleanup would otherwise leave yesterday's fake vault in
place and a rehearsal would report checks passing against it.

Tests: `tests/test_rehearsal_space.py` (19 tests: the temp dir is the platform's, never the repo's;
leftovers removed; PID-keyed so two processes disagree; a refused unlink rescued by opening the file
*and* its directory; a non-removal failure reported through the same hook is not treated as a
removal; a scratch dir that will not clear stops the run) plus `TestWhatAMissingToolLooksLike`'s two
rehearsal tests, and a guard that no rehearsal hard-codes `/tmp` any more. The two rehearsals that
needed the helper were re-run here after the change: **p5 ALL CHECKS PASSED**, **p10 52/52**.

## §4 `_pid_is_alive` killed the process it was asking about (the dangerous one)

`main.py`, since before the sweep:

```python
def _pid_is_alive(pid: int) -> bool:
    …
    os.kill(pid, 0)          # "does this process exist?"
```

On POSIX, signal 0 is a probe. On Windows, CPython routes **any** signal value that is not
`CTRL_C_EVENT`/`CTRL_BREAK_EVENT` through `OpenProcess(PROCESS_TERMINATE)` + `TerminateProcess`, and
returns success. So on the deployment host:

* `main._enforce_single_instance` would **terminate the other bot instance** — the guard's answer to
  "another instance is running" was to kill it and then start anyway, instead of declining to start;
* the P10 rehearsal's "a lock held by a live process stops the gate" check killed its own child
  process, and **still passed** — the lock check and the murder were the same call.

`_pid_is_alive` now splits on `os.name`: POSIX keeps signal 0; Windows uses
`OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `GetExitCodeProcess` and reads
`STILL_ACTIVE (259)`, closing the handle whatever the answer was. A probe that cannot answer says
"not alive", matching the POSIX branch's `except OSError: return False` — stated direction: a lock
the OS will not vouch for is treated as stale and this instance starts, rather than a refusal built
on no information.

The rehearsal now checks the part that was invisible: `and reading the lock did not touch the
process it names` (`victim.poll() is None`). Under the old probe that line would have failed on
Windows — which is the point of writing it.

Tests: `tests/test_main_startup_guards.py::TestThePidLivenessProbeIsNotDestructive` (the probe leaves
a real child running; the Windows branch never reaches `os.kill`; the platform test comes before the
POSIX probe in the source) and `TestTheWindowsLivenessProbe` (5 tests driving the kernel32 pair —
still-active, already-exited, refused-open, refused-answer, and the handle closed even when the
answer fails; `ctypes.windll` is stubbed because it does not exist on Linux at all).

## §5 `coverage_floors.py --update` rewrote the evidence file's whole formatting

A re-measure that moved three numbers rewrote all 276 lines: the writer used `indent=1,
ensure_ascii=False` while the committed file was 2-space JSON with the evidence notes' em dashes
escaped. An evidence file whose routine update is a whole-file diff hides the numbers that moved, so
the writer now matches the file (`json.dumps(floors, indent=2)`), and a test asserts the committed
file is byte-identical to what the writer would write.

## §6 OPEN — the host's static half has never been measured (and a finding that nearly was invented)

The `1 error(s)` in §1 was `No module named mypy`. Nothing in the host's artifacts shows a type error,
and re-running the canonical invocation against the deployment's version target is clean:

```
Success: no issues found in 66 source files          # mypy 2.3.1, --python-version=3.12
```

So the honest state of the host's static gates is **unmeasured, not clean**:

| gate | host state on 2026-12-02 | why |
|---|---|---|
| `type_gate` | never ran | `No module named mypy` in the interpreter that ran it — and the run used the system Python 3.12.3, not `.venv`, which the banner itself said |
| `lint` | SKIP | no `ruff` module there |
| `suite` | never ran | `No module named pytest` |
| `rehearsals` | ran, and failed | §3's scratch-space bug, fixed after the run |

The `.venv` that was there had `requirements.txt` in it plus `pytest 9.1.1`: pytest is in
`requirements.txt` as a test dependency, mypy and ruff are only in
`pyproject.toml [project.optional-dependencies].dev`. A venv built from `requirements.txt` can run the
suite and cannot run the type gate. `check_dev_tools` (added after this run, first in `CHECKS`) now
reports which of the trio the interpreter has, before the three checks that need them report
consequences of their absence.

This is how every "clean" in this sweep has to be read, because mypy's answers depend on the
interpreter it runs under (`--python-version`, which stdlib stubs it reads):

| claim | measured on | is that the deployment? |
|---|---|---|
| `2562 passed` | sandbox Python 3.14, pytest 9.2.0 (pyproject pins 9.1.1) | no |
| `mypy: 0 errors over 66 files` | sandbox Python 3.14, mypy 2.3.1 | no |
| `Success: no issues found` with `--python-version=3.12` | sandbox mypy 2.3.1 against a 3.12 **target** | close, and not the same as mypy running inside 3.12 |
| `perms_table`, `anchor_shape`, index coverage, the six log checks | the container's own interpreter and the host's own files | **yes** |

`type_gate.py`'s header now names the interpreter its "clean" was measured on; `host_gate.py`'s banner
prints the interpreter, warns when it is not 3.12, warns when `.venv` looks contaminated, and
`dev_tools` reports the trio. §7 of `P17_live_checkpoint.md` is the command that closes this item.

If a real 3.12 run *does* report something, `main.py`'s `DEFAULT_IMAGE_MODEL` (`str | None`, passed to
`openai.AsyncOpenAI(model=…)`) is the site most likely to be it — and the two repairs there are not
equivalent: an `is not None` guard at the call site, or narrowing the annotation in
`config/settings.py`, which is the table owner's file and the contract every reader of that setting
relies on. Written as a **candidate**, because nothing has measured it.

## §7 What is now standing, and what the next host run should show

| gate | where it runs | state |
|---|---|---|
| pytest | sandbox + host `.venv` | 2562 passed here (was 2518 at `15fd9f2`) |
| ruff | sandbox + host | clean |
| type gate | sandbox clean (3.14, and clean again at `--python-version=3.12`); **host: never ran** | §6 |
| coverage floors | `scripts/coverage_floors.py` | all held; P10 81.5 (was 80.9), P13 98.5 (was 98.4), swept total 90.03% |
| rehearsals | sandbox all green | p5 ✓, p6 17/17, p8 ✓, p10 52/52, p11 ✓ |
| host stack | `scripts/host_gate.py` | compose/helper/RAG/Studio/logs **PASS** on the host |

The open question is still §10 of `SWEEP_REPORT.md`: `main` is not landed, and the landing decision
belongs to the owner. What this package changed is what the next run can be trusted to say: the gate
can now tell "this failed" apart from "this could not be run here", it names the interpreter and the
dev tools it is standing on, and it sends the image backend's own credential when it asks Studio a
question. The stack half is green on the deployment machine. The static half has to be run there once
before it is evidence.
