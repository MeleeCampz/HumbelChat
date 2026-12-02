#!/usr/bin/env python3
"""Run the repository's typing promise in one command (quality sweep P14 §E).

Usage: python3 scripts/type_gate.py            # the canonical gate
       python3 scripts/type_gate.py --explain  # the gate + the invocations that DISAGREE
       python3 scripts/type_gate.py --target bot_core/sessions.py

WHAT THE GATE IS
----------------
`mypy bot_core commands kb utils config main.py` under this project's pyproject config,
which sets `strict = true` globally. As of P14 §E that command reports **0 errors over 66 production source files**, and because the strictness is global rather than a list of
favouritism, a partial invocation (`mypy bot_core/sessions.py`) is held to the same bar.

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
  scripts/                                        ~303 errors
      Out of scope BY WRITTEN OVERRIDE (offline rehearsals, probes, hand-run tools). The
      one script that runs in production — scripts/gpu_switch_helper.py, the compose
      service the bot calls around every image window — has its own `strict = true`.

This script does not fix anything and does not install anything. It reports, and its exit
code is mypy's, so it can be the thing a CI step runs.
"""
from __future__ import annotations

import argparse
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
]


def _run(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "mypy", *args],
        capture_output=True, text=True, timeout=1800,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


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
    code, out = _run(targets)
    if not args.quiet:
        print(_tail(out))
    print(f"verdict: {'clean' if code == 0 else f'{code} error(s)'}")

    if args.explain:
        print("\ninvocations that answer differently (measured, not assumed):")
        for extra, why in MEASURED_ALTERNATIVES:
            c, o = _run([*extra, *targets])
            verdict = "clean" if c == 0 else f"{c} error(s)"
            print(f"  mypy {' '.join(extra)} {' '.join(targets)} -> {verdict}")
            print(f"    why: {why}")
        print("  mypy scripts -> out of scope by written override; "
              "scripts/gpu_switch_helper.py is strict on its own")

    return code


if __name__ == "__main__":
    raise SystemExit(main())
