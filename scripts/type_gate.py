#!/usr/bin/env python3
r"""Run the repository's typing promise in one command (quality sweep P14 §E).

Usage: python3 scripts/type_gate.py            # the canonical gate
       python3 scripts/type_gate.py --explain  # the gate + the invocations that DISAGREE
       python3 scripts/type_gate.py --target bot_core/sessions.py

WHAT THE GATE IS
----------------
`mypy bot_core commands kb utils config main.py` under this project's pyproject config,
which sets `strict = true` globally. As of P14 §E that command reports **0 errors over 68 production source files** on the
interpreter the sweep was written on (Python 3.14 — and clean again with
`--python-version=3.12`, the deployment's version), and because the strictness is global rather
than a list of favouritism, a partial invocation (`mypy bot_core/sessions.py`) is held to the same
bar.

WHAT A NUMBER HERE MEANS (P17 §1, measured on the deployment host, 2026-12-02)
-----------------------------------------------------------------------------
Two facts a reader of a verdict needs, and this script used to say neither:

  * **A verdict used to be mypy's exit status, not a count.** `verdict: 1 error(s)` came from `code`,
    and mypy exits 1 for one error, for a hundred, AND for `/usr/bin/python: No module named mypy`.
    That is what happened on the host: `gate.json` records `type_gate FAIL — verdict: 1 error(s)` at
    **0.11 s** — no run over 66 files finishes in a tenth of a second — and `mypy312.log` records the
    interpreter's own answer, `…\Python312\python.exe: No module named mypy`. The host's static gate
    has therefore NEVER been measured; it reported a missing tool as a finding about the code.
    Since P17 §1 the verdict quotes the count mypy itself printed, and a missing mypy gets its own
    status (`NO_TOOL_EXIT = 4`) so a caller can tell "no tool here" from "N errors" — which is what
    `scripts/host_gate.py` turns into a SKIP.
  * **The interpreter changes the answer, so a verdict has to name one.** This script's "clean" was
    measured on Python 3.14; the deployment runs 3.12 (`Dockerfile: python:3.12-slim`). Re-running the
    canonical gate here with `--python-version=3.12` is also clean, so nothing so far disagrees —
    but the host has never had mypy installed (`requirements.txt` carries the runtime set; mypy,
    pytest and ruff are in `pyproject [project.optional-dependencies].dev`), so the comparison is an
    assumption until `pip install -e .[dev]` is run there. `scripts/host_gate.py` prints the
    interpreter in its banner, warns when it is not 3.12, and reports which dev tools are present.

Before P14 §E the same command reported 68 errors and the config carried a hand-written
list of three "strict" modules while 38 more modules were already strict-clean and none of
them were enforced. The debt was not hidden in the code — it was hidden in the invocation.

WHY `--explain` EXISTS
----------------------
The tree answers DIFFERENTLY depending on how mypy is invoked, and the difference is a
fact about the flags, not a regression. Measured numbers are printed by `--explain`; the
shapes worth knowing before anyone reads a count:

  canonical (follow imports, project config)      clean
  same targets with `--follow-imports=skip`       ~75 errors
      Skipping imports makes third-party code unreadable, and mypy then reports the
      discord.py decorators as untyped: `untyped-decorator` fires ~50 times in
      commands/registration.py ALONE, for decorators this repo does not own. The flag
      that looks like a speed-up manufactures the error class it then reports, which is
      how a repo can believe "mypy is failing" while its own code is fine.
  same targets read as a Windows tree (`--platform=win32`)   clean here; 4 errors there
      `sys.platform` and the stubs change which `# type: ignore` lines are USED, and strict makes an
      unused one an error in its own right. This is the arm that reproduces the host's main.py:682
      finding on a Linux machine, and the numpy half of it is the same class: the deployment pins
      numpy 1.26, whose `ndarray` has no type defaults, so a bare `np.ndarray` annotation is an
      error there and clean here (kb/retrievers.py's three, since named NDArray[dtype]).
  scripts/                                        ~303 errors
      Out of scope BY WRITTEN OVERRIDE (offline rehearsals, probes, hand-run tools). The
      one script that runs in production — scripts/gpu_switch_helper.py, the compose
      service the bot calls around every image window — has its own `strict = true`.

This script does not fix anything and does not install anything. It reports, and its exit
code is mypy's, so it can be the thing a CI step runs.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

# The production surface, as the config's `mypy_path`-free target list. If a new top-level
# package appears it has to be named HERE and in pyproject's overrides, or the gate quietly
# stops covering it.
CANONICAL_TARGETS = ["bot_core", "commands", "kb", "utils", "config", "main.py"]

# The invocation that disagrees, and why (see the docstring). Kept as data so the
# disagreement is said by the tool rather than remembered by a person.
MEASURED_ALTERNATIVES = [
    (
        ["--follow-imports=skip"],
        "skipping imports makes discord.py/openai read as untyped, so third-party "
        "decorators are reported as this repo's problem (untyped-decorator)",
    ),
    (
        ["--platform=win32"],
        "reading the tree as a Windows tree changes which ignores are USED — ctypes.windll "
        "exists in typeshed there and not here — and an unused ignore is itself an error under "
        "strict. main.py:682 (P17 §4) reported `unused-ignore` on the host and nothing on this "
        "sandbox at the same commit: measured with this exact flag, before the fix",
    ),
]


def _run(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "mypy", *args],
        capture_output=True, text=True, timeout=1800,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


NO_TOOL_EXIT = 4
"""Exit status meaning "there is no mypy here", which is not the same report as "there are errors".
`scripts/host_gate.py` turns it into a SKIP with a reason instead of a FAIL with a number."""


def read_as() -> str:
    """What this interpreter and these installed stubs make the verdict.

    Versions, not adjectives: the sweep has had a "clean" claim and a "4 errors" claim about the
    same commit, and the difference was the machine reading it.
    """
    import importlib.metadata
    import platform as _platform

    def ver(pkg: str) -> str:
        try:
            return f"{pkg} {importlib.metadata.version(pkg)}"
        except importlib.metadata.PackageNotFoundError:
            return f"{pkg} not installed"

    # numpy and discord.py are named because both have moved this repo's verdict: numpy's `ndarray`
    # type defaults (1.26 vs 2.x) and discord.py's decorators (P14 §E's untyped-decorator arm).
    return (f"python {_platform.python_version()} on {sys.platform}, "
            f"{ver('mypy')}, {ver('numpy')}, {ver('discord.py')}")


def _verdict(code: int, out: str) -> tuple[str, int]:
    """What mypy actually found, said as a count mypy itself printed.

    Until P17 §1 this line was `f"{code} error(s)"` — mypy's EXIT STATUS. mypy exits 1 for one error
    and for a hundred, so the sweep's headline number was a category, not a count, and a missing mypy
    (`python -m mypy` -> "No module named mypy", exit 1) came out as "verdict: 1 error(s)". That is
    what the host run of `scripts/host_gate.py` reported on 2026-12-02 for an interpreter that had no
    mypy installed at all.
    """
    if "No module named mypy" in out or "No module named 'mypy'" in out:
        return ("mypy is not installed in this interpreter — the sweep's pinned tools come from "
                "`pip install -e .[dev]` (mypy==2.3.1)", NO_TOOL_EXIT)
    if code == 0:
        return ("clean", 0)
    found = re.search(r"Found (\d+) errors?", out)
    if found:
        return (f"{found.group(1)} error(s)", code)
    if "SUCCESS" in out or "no issues found" in out:
        return ("clean", 0)
    # Exit 2 is a usage error, 3 is mypy's own fatal error, and neither is a count of type errors.
    return (f"mypy exited {code} without printing a verdict (usage or fatal error — NOT a count of "
            "type errors)", code or 1)


def _tail(out: str, n: int = 12) -> str:
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if len(lines) <= n:
        return "\n".join(lines)
    errors = [ln for ln in lines if "error:" in ln]
    return "\n".join([f"(first {n} of {len(errors)} errors)"] + errors[:n] + lines[-1:])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="type_gate", description="Run the mypy typing gate (P14 §E).")
    ap.add_argument("--explain", action="store_true",
                    help="also run the invocations that disagree, and say why")
    ap.add_argument("--target", action="append", default=None,
                    help="check these paths instead (still strict: the config is global)")
    ap.add_argument("--quiet", action="store_true", help="print only the verdict line")
    args = ap.parse_args(argv)

    targets = args.target or CANONICAL_TARGETS
    print(f"mypy {' '.join(targets)}   (project config: strict = true globally)")
    if not args.quiet:
        # A mypy verdict belongs to a machine as much as to a tree: it reads the stubs that are
        # INSTALLED and treats `sys.platform` as the platform it is running on. The sweep's "clean"
        # was measured on Linux with numpy 2.x; the deployment machine answered 4 errors at the same
        # commit (docs/internal/quality/P17_live_checkpoint.md §14, typegate312.log) because it is
        # Windows with numpy 1.26, whose `ndarray` has no type defaults. These are the numbers that
        # have to be in the room before any count is read as a claim about the code.
        print(f"  read as: {read_as()}")
    code, out = _run(targets)
    verdict, status = _verdict(code, out)
    if not args.quiet:
        print(_tail(out))
    print(f"verdict: {verdict}")

    if args.explain:
        print("\ninvocations that answer differently (measured, not assumed):")
        for extra, why in MEASURED_ALTERNATIVES:
            c, o = _run([*extra, *targets])
            v, _ = _verdict(c, o)
            print(f"  mypy {' '.join(extra)} {' '.join(targets)} -> {v}")
            print(f"    why: {why}")
        print("  mypy scripts -> out of scope by written override; "
              "scripts/gpu_switch_helper.py is strict on its own")

    return status


if __name__ == "__main__":
    raise SystemExit(main())
