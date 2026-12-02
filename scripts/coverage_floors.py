#!/usr/bin/env python3
"""The coverage ratchet: fail when a package drops below the floor it was measured at.

WHY

Step 1 of the quality sweep recorded a per-package coverage floor for every
package before it was touched. A floor nobody checks is a floor nobody keeps, so
this is the thing that makes those numbers load-bearing:

    python3 -m pytest -q                                     # the suite
    python3 scripts/coverage_floors.py                       # the ratchet

It reads docs/internal/quality/coverage_floors.json, measures the tree NOW with
the same command the floors were recorded with, and exits non-zero naming every
package (and every file) that fell below its floor — with the number it fell to
and how far. `--update` writes today's numbers back into the floors file, which
is how a package floor is RAISED (never by editing the JSON by hand).

Three failure modes this is specifically shaped to catch:

* **A floor silently lowered.** `--update` refuses to lower a floor unless
  `--lower` is passed with a reason, which is recorded in the file next to the
  floor. A floor that moved down without a reason is the exact thing the sweep is
  meant to prevent; a floor that moved down WITH one is a written concession, so
  that run exits 0 for those packages and the reason is readable afterwards.
* **Evidence overwritten by a routine re-measure.** `re_measured_by` is the
  written evidence for a floor (how it was established, what moved) and `--update`
  does NOT touch it; the routine stamp goes to `last_verified`. `--note` is the
  deliberate way to change the evidence.
* **A package measured differently than it was recorded.** `total_statements` for
  a package is printed next to the recorded `stmts`, so a refactor that moved
  code into a new module is visible as a statement-count change rather than a
  mysterious coverage drop.

One allowance, printed rather than hidden: floors are stored to ONE decimal
(`--update` writes `round(pct, 1)`) and a measurement has two, so a package can sit a
hair under the number it was recorded with when nothing changed. `TOLERANCE` (0.05) is
that half-step, and a package that passes only inside it is printed as
`ok (rounding)` with a footer naming it — a lenient check has to look lenient, or the
next reader reads "92.76% floor 92.80% ok" as a broken gate and stops trusting the
output. tests/test_coverage_ratchet.py keeps it a rounding allowance and not a drift
budget: 0.04 down passes, 0.20 down fails.

Exit codes: 0 all floors held · 1 something fell · 2 the floors file or the
measurement is unusable (bad JSON, missing report, suite not green).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLOORS = ROOT / "docs" / "internal" / "quality" / "coverage_floors.json"
REPORT = ROOT / "coverage.json"
TOLERANCE = 0.05  # rounding noise in coverage.py percentages

#: The command the floors were measured with. Kept here so a re-measure is the
#: same measurement, not a different one.
MEASURE = [
    sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
    # No --cov=<pkg> list: the source set comes from [tool.coverage.run] in
    # pyproject.toml, so the ratchet and a human's `pytest --cov` measure the
    # same tree.
    "--cov", f"--cov-report=json:{REPORT}",
]


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return "unknown rev"


def measure(report: Path) -> dict[str, dict[str, float]]:
    """file -> {pct, stmts, missing} from a coverage.py JSON report."""
    data = json.loads(report.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for name, rep in data.get("files", {}).items():
        key = name.replace("\\", "/").lstrip("./")
        summary = rep["summary"]
        out[key] = {
            "pct": float(summary["percent_covered"]),
            "stmts": float(summary["num_statements"]),
            "missing": float(summary["missing_lines"]),
        }
    return out


def package_totals(files: dict[str, dict[str, float]],
                   listed: dict[str, float]) -> tuple[float, float, float, list[str]]:
    """(pct, stmts, missing, offenders) for one package's file set.

    A file the measurement does not know about is reported as an offender rather
    than skipped: a module that moved, was renamed, or stopped being imported by
    the suite otherwise looks like a coverage improvement.
    """
    stmts = missing = 0.0
    offenders: list[str] = []
    for rel in listed:
        got = files.get(rel)
        if got is None:
            offenders.append(f"{rel}: not in the coverage report at all")
            continue
        stmts += got["stmts"]
        missing += got["missing"]
    pct = 100.0 if stmts == 0 else 100.0 * (stmts - missing) / stmts
    return pct, stmts, missing, offenders


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true",
                    help="run the suite under coverage first (default when no report exists)")
    ap.add_argument("--report", type=Path, default=REPORT,
                    help="coverage.py JSON report to read instead of measuring")
    ap.add_argument("--update", action="store_true",
                    help="write today's measurements into the floors file")
    ap.add_argument("--lower", metavar="REASON", default=None,
                    help="with --update: allow floors to drop, recording REASON")
    ap.add_argument("--note", metavar="EVIDENCE", default=None,
                    help="with --update: replace each package's re_measured_by with "
                         "this evidence string (deliberate; a plain --update keeps it)")
    ap.add_argument("--json", action="store_true", help="machine-readable result")
    args = ap.parse_args()

    if not FLOORS.exists():
        print(f"no floors file at {FLOORS}", file=sys.stderr)
        return 2

    floors = json.loads(FLOORS.read_text(encoding="utf-8"))
    packages = floors.get("packages", {})

    if not args.report.exists() or args.run:
        print("measuring: running the suite under coverage …", file=sys.stderr)
        proc = subprocess.run(MEASURE, cwd=ROOT)
        if proc.returncode != 0:
            print("the suite is not green; a coverage floor says nothing about a "
                  "failing suite", file=sys.stderr)
            return 2

    if not args.report.exists():
        print(f"no coverage report at {args.report}", file=sys.stderr)
        return 2

    files = measure(args.report)
    results: dict[str, dict[str, float]] = {}
    failures: list[str] = []
    rounding_passes: list[str] = []

    for name, pkg in sorted(packages.items()):
        listed = pkg.get("files", {})
        pct, stmts, missing, offenders = package_totals(files, listed)
        floor = float(pkg.get("floor_pct", 0.0))
        recorded_stmts = float(pkg.get("stmts", 0) or 0)
        results[name] = {"pct": pct, "stmts": stmts, "missing": missing, "floor": floor}
        status = "ok" if pct + TOLERANCE >= floor else "BELOW"
        # A pass that only holds because of the rounding allowance has to SAY so. The
        # floors file stores one decimal (--update writes round(pct,1)) and a measurement
        # has two, so "92.76% floor 92.80% ok" is a real state of the ratchet — but printed
        # without a marker it reads like the gate is broken, which is how a lenient check
        # gets ignored instead of read.
        if status == "ok" and pct < floor:
            status = "ok (rounding)"
            rounding_passes.append(name)
        drift = ""
        if recorded_stmts and abs(stmts - recorded_stmts) > 0.5:
            drift = f"  statements {recorded_stmts:.0f} -> {stmts:.0f}"
        print(f"{name:<22} {pct:6.2f}%  floor {floor:6.2f}%  "
              f"stmts {stmts:5.0f} missing {missing:4.0f}  {status}{drift}")
        if status == "BELOW":
            failures.append(f"{name}: {pct:.2f}% is below its floor {floor:.2f}% "
                            f"({missing:.0f} statements uncovered of {stmts:.0f})")
        for rel, file_floor in listed.items():
            got = files.get(rel)
            if got is None:
                continue
            if got["pct"] + TOLERANCE < float(file_floor):
                failures.append(f"{name} / {rel}: {got['pct']:.2f}% is below its "
                                f"recorded {file_floor:.2f}%")
        for line in offenders:
            failures.append(f"{name} / {line}")

    swept_stmts = sum(v["stmts"] for v in files.values())
    swept_missing = sum(v["missing"] for v in files.values())
    swept = 100.0 * (swept_stmts - swept_missing) / swept_stmts if swept_stmts else 0.0
    print(f"\nswept source (everything coverage.py saw): {swept:.2f}%  "
          f"({swept_stmts:.0f} statements, {swept_missing:.0f} uncovered)")

    unknown = sorted(set(files) - {f for p in packages.values() for f in p["files"]})
    if unknown:
        print(f"\nmeasured but in NO package floor ({len(unknown)} files):")
        for rel in unknown:
            print(f"  {files[rel]['pct']:6.2f}%  {rel}")

    if args.update:
        lowered: list[str] = []
        for name, pkg in packages.items():
            got = results[name]["pct"]
            old = float(pkg.get("floor_pct", 0.0))
            if got + TOLERANCE < old:
                lowered.append(f"{name}: {old:.2f} -> {got:.2f}")
        if lowered and not args.lower:
            print("\n--update would LOWER these floors; pass --lower REASON to allow it:",
                  file=sys.stderr)
            for line in lowered:
                print(f"  {line}", file=sys.stderr)
            return 1
        for name, pkg in packages.items():
            r = results[name]
            pkg["floor_pct"] = round(r["pct"], 1)
            pkg["stmts"] = int(r["stmts"])
            pkg["missing"] = int(r["missing"])
            for rel in pkg["files"]:
                got = files.get(rel)
                if got is not None:
                    pkg["files"][rel] = round(got["pct"], 1)
            # `re_measured_by` is the EVIDENCE for the floor — how it was established
            # and what moved. A routine re-measure must not overwrite it (that is the
            # half of this file worth reading); the routine stamp goes to
            # `last_verified`. Pass --note to change the evidence deliberately.
            pkg["last_verified"] = {
                "at": date.today().isoformat(),
                "rev": _git_rev(),
                "coverage_pct": round(r["pct"], 2),
                "command": " ".join(MEASURE[1:]),
            }
            if args.note:
                pkg["re_measured_by"] = args.note
            if args.lower and name in {line.split(":")[0] for line in lowered}:
                # Only the packages that actually dropped get a lowering reason —
                # stamping every package made an unlowered floor look conceded.
                pkg["floor_lowered_reason"] = args.lower
        floors["packages"] = packages
        # The style has to match the file as committed. `indent=1, ensure_ascii=False` rewrote all
        # 276 lines on a re-measure that moved THREE numbers, because every em dash in the evidence
        # notes changed encoding along with them — an evidence file whose routine update is a
        # whole-file diff is an evidence file nobody can review (P17 §5).
        FLOORS.write_text(json.dumps(floors, indent=2) + "\n", encoding="utf-8")
        print(f"\nfloors rewritten: {FLOORS}")
        for line in lowered:
            print(f"  lowered: {line}")
        # A concession that was written down is not still a failure: the operator
        # named a reason, the reason is in the file, and the numbers now match the
        # tree. Failures for packages that did NOT drop stay on the list.
        lowered_names = {line.split(":")[0] for line in lowered}
        failures = [f for f in failures
                    if not any(f.startswith(f"{n}:") or f.startswith(f"{n} /")
                               for n in lowered_names)]

    if args.json:
        print(json.dumps({"swept_pct": round(swept, 2), "packages": results,
                          "rounding_passes": rounding_passes,
                          "failures": failures}, indent=1))

    if rounding_passes:
        print(f"\n{len(rounding_passes)} package(s) pass inside the {TOLERANCE}-point rounding "
              f"allowance — floors are stored to one decimal, a measurement has two: "
              f"{', '.join(rounding_passes)}")

    if failures:
        print(f"\nCOVERAGE RATCHET FAILED ({len(failures)}):")
        for line in failures:
            print(f"  - {line}")
        return 1
    print("\nall package floors held.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
