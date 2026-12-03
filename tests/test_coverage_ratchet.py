"""Tests for the coverage ratchet itself (P12).

`scripts/coverage_floors.py` is the thing that makes the per-package floors in
`docs/internal/quality/coverage_floors.json` load-bearing. Until now nothing
checked the checker: it could name a module that no longer exists, let a new
module land in no package at all, or overwrite a floor's written evidence on a
routine re-measure, and the suite would stay green.

Hermetic: every case runs the script against a hand-written coverage report and a
temp floors file, so no case depends on today's real numbers or re-runs the suite.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "coverage_floors.py"
FLOORS = ROOT / "docs" / "internal" / "quality" / "coverage_floors.json"
#: the same list [tool.coverage.run] source declares in pyproject.toml
SOURCE_DIRS = ("bot_core", "commands", "kb", "utils", "config")
#: P13 §G: `scripts` is in the source set, but only these are swept — the rest are
#: named by an omit pattern in pyproject.toml. Kept here so a new script cannot join
#: the surface (at 0 %) or escape the floor without a test noticing.
#: `_rehearsal_space.py` (P17 §3) joins it because it is a shared helper with unit
#: tests of its own, not a hand-run tool: it is measured where it is used.
SWEPT_SCRIPTS = ("scripts/gpu_switch_helper.py", "scripts/_rehearsal_space.py")


def _report(files: dict[str, tuple[int, int]]) -> str:
    """A coverage.py JSON report in the shape the ratchet reads.

    files: rel -> (num_statements, missing_lines)
    """
    return json.dumps({
        "files": {
            rel: {"summary": {
                "percent_covered": 100.0 * (n - m) / n if n else 0.0,
                "num_statements": n,
                "missing_lines": m,
            }}
            for rel, (n, m) in files.items()
        },
        "totals": {"percent_covered": 0.0},
    })


def _floors(packages: dict[str, dict]) -> str:
    return json.dumps({"packages": packages}, indent=1)


def _run(tmp_path: Path, report: str, floors: str, *args: str) -> subprocess.CompletedProcess:
    report_path = tmp_path / "cov.json"
    report_path.write_text(report, encoding="utf-8")
    floors_path = tmp_path / "floors.json"
    floors_path.write_text(floors, encoding="utf-8")
    # FLOORS/REPORT are module constants of the script, so the temp files are
    # injected by rebinding them, and the extra CLI args go through sys.argv.
    driver = (
        "import pathlib, runpy;"
        "import scripts.coverage_floors as cf;"
        f"cf.FLOORS = pathlib.Path({str(floors_path)!r});"
        f"cf.REPORT = pathlib.Path({str(report_path)!r});"
        "raise SystemExit(cf.main())"
    )
    return subprocess.run(
        [sys.executable, "-c", driver, *args],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )


_PKG = {
    "Pdemo": {
        "files": {"bot_core/one.py": 90.0},
        "floor_pct": 90.0,
        "stmts": 100,
        "missing": 10,
        "re_measured_by": "hand-written evidence for the test",
    }
}


class TestTheRatchetDecides:
    def test_a_package_at_its_floor_passes(self, tmp_path):
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 10)}), _floors(_PKG))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "all package floors held." in proc.stdout

    def test_a_package_below_its_floor_fails_and_names_the_number(self, tmp_path):
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 25)}), _floors(_PKG))
        assert proc.returncode == 1
        assert "Pdemo: 75.00% is below its floor 90.00%" in proc.stdout, proc.stdout

    def test_a_fraction_of_a_point_is_the_rounding_it_is_allowed(self, tmp_path):
        """Floors are STORED rounded to one decimal (`--update` writes round(pct,1))
        while a measurement is exact, so a package can sit a hair under the number
        it was recorded with without anything having changed. TOLERANCE is that
        half-step (0.05) and this test is its leash: it is a rounding allowance,
        not a budget for drift."""
        floors = _floors({**_PKG, "Pdemo": {**_PKG["Pdemo"], "stmts": 2500, "missing": 251}})
        report = _report({"bot_core/one.py": (2500, 251)})     # 89.96 vs floor 90.0
        got = _run(tmp_path, report, floors)
        assert got.returncode == 0, got.stdout + got.stderr
        assert "89.96" in got.stdout
        # …and it says so. A pass printed as a plain "ok" under a floor it is numerically
        # below reads like a broken gate, and a gate that reads like a broken gate gets
        # ignored.
        assert "ok (rounding)" in got.stdout, got.stdout
        assert "rounding allowance" in got.stdout, got.stdout

    def test_a_real_drop_is_not_hidden_by_that_allowance(self, tmp_path):
        """The same package, 0.20 of a point down: an actual loss must fail even
        though a loss 5× smaller passes."""
        report = _report({"bot_core/one.py": (1000, 102)})     # 89.80 vs floor 90.0
        got = _run(tmp_path, report, _floors(_PKG))
        assert got.returncode == 1, got.stdout + got.stderr
        assert "BELOW" in got.stdout
        assert "ok (rounding)" not in got.stdout, got.stdout

    def test_a_file_below_its_own_recorded_percentage_fails(self, tmp_path):
        """The package average must not hide one file rotting inside it."""
        floors = _floors({"Pdemo": {**_PKG["Pdemo"], "floor_pct": 70.0}})
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 40)}), floors)
        assert proc.returncode == 1
        assert "Pdemo / bot_core/one.py: 60.00% is below its recorded 90.00%" in proc.stdout

    def test_a_module_that_moved_out_of_the_report_is_an_error_not_an_improvement(self, tmp_path):
        """A floor naming a file the suite no longer measures must not read as 100 %."""
        proc = _run(tmp_path, _report({}), _floors(_PKG))
        assert proc.returncode == 1
        assert "not in the coverage report at all" in proc.stdout, proc.stdout

    def test_a_statement_count_change_is_printed(self, tmp_path):
        """A refactor that moved code shows up as `statements 100 -> 140`, not a mystery."""
        proc = _run(tmp_path, _report({"bot_core/one.py": (140, 14)}), _floors(_PKG))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "statements 100 -> 140" in proc.stdout, proc.stdout


class TestLoweringIsADeliberateAct:
    def test_update_refuses_to_lower_a_floor_without_a_reason(self, tmp_path):
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 30)}), _floors(_PKG), "--update")
        assert proc.returncode == 1
        assert "would LOWER these floors" in proc.stderr, proc.stderr
        # Nothing was written: a refusal must not half-apply.
        written = json.loads((tmp_path / "floors.json").read_text(encoding="utf-8"))
        assert written["packages"]["Pdemo"]["floor_pct"] == 90.0

    def test_update_with_a_reason_lowers_and_records_it(self, tmp_path):
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 30)}), _floors(_PKG),
                    "--update", "--lower", "the module lost a feature, see the findings doc")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        written = json.loads((tmp_path / "floors.json").read_text(encoding="utf-8"))
        pkg = written["packages"]["Pdemo"]
        assert pkg["floor_pct"] == 70.0
        assert pkg["floor_lowered_reason"] == "the module lost a feature, see the findings doc"

    def test_a_reason_is_attached_only_to_the_package_that_dropped(self, tmp_path):
        floors = _floors({"Pdemo": _PKG["Pdemo"],
                          "Pfine": {"files": {"bot_core/two.py": 50.0}, "floor_pct": 50.0,
                                    "stmts": 100, "missing": 50, "re_measured_by": "x"}})
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 30),
                                      "bot_core/two.py": (100, 50)}), floors,
                    "--update", "--lower", "only Pdemo moved")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        written = json.loads((tmp_path / "floors.json").read_text(encoding="utf-8"))
        assert "floor_lowered_reason" in written["packages"]["Pdemo"]
        assert "floor_lowered_reason" not in written["packages"]["Pfine"], \
            "a package that did not drop must not look conceded"


class TestEvidenceSurvivesAReMeasure:
    def test_a_plain_update_keeps_the_written_evidence(self, tmp_path):
        """`re_measured_by` is why a floor is trusted; a routine run must not overwrite it."""
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 5)}), _floors(_PKG), "--update")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        written = json.loads((tmp_path / "floors.json").read_text(encoding="utf-8"))
        pkg = written["packages"]["Pdemo"]
        assert pkg["re_measured_by"] == "hand-written evidence for the test"
        assert pkg["floor_pct"] == 95.0
        assert pkg["last_verified"]["coverage_pct"] == 95.0, "the routine stamp goes elsewhere"

    def test_note_replaces_the_evidence_on_purpose(self, tmp_path):
        proc = _run(tmp_path, _report({"bot_core/one.py": (100, 5)}), _floors(_PKG),
                    "--update", "--note", "re-measured after the split, see P13 doc")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        written = json.loads((tmp_path / "floors.json").read_text(encoding="utf-8"))
        assert written["packages"]["Pdemo"]["re_measured_by"] == \
            "re-measured after the split, see P13 doc"


class TestTheRealFloorsFile:
    """The shipped file, checked without re-running the suite."""

    @pytest.fixture(scope="class")
    def floors(self) -> dict:
        return json.loads(FLOORS.read_text(encoding="utf-8"))

    def _owned(self, floors: dict) -> dict[str, str]:
        return {rel: name
                for name, pkg in floors["packages"].items() for rel in pkg["files"]}

    def _measured(self) -> list[str]:
        out: list[str] = []
        for d in SOURCE_DIRS:
            # `.as_posix()`, not str(): the floors file spells every module with "/" and
            # scripts/coverage_floors.py normalises the same way, so a Windows `bot_core\\images.py`
            # here is a fake finding about a file that exists.
            out += [p.relative_to(ROOT).as_posix() for p in (ROOT / d).rglob("*.py")]
        out.append("main.py")
        out += list(SWEPT_SCRIPTS)
        return out

    def test_every_measured_module_belongs_to_exactly_one_package(self, floors):
        owned = self._owned(floors)
        unowned = sorted(set(self._measured()) - set(owned))
        assert unowned == [], f"modules the ratchet does not watch: {unowned}"

    def test_no_floor_names_a_module_that_no_longer_exists(self, floors):
        ghost = sorted(set(self._owned(floors)) - set(self._measured()))
        assert ghost == [], f"floor entries naming files that moved or died: {ghost}"

    def test_no_module_is_claimed_by_two_packages(self, floors):
        seen: dict[str, list[str]] = {}
        for name, pkg in floors["packages"].items():
            for rel in pkg["files"]:
                seen.setdefault(rel, []).append(name)
        dupes = {rel: names for rel, names in seen.items() if len(names) > 1}
        assert dupes == {}, f"a file counted in two floors is measured twice: {dupes}"

    def test_every_floor_carries_its_evidence(self, floors):
        missing = [name for name, pkg in floors["packages"].items()
                   if not str(pkg.get("re_measured_by", "")).strip()]
        assert missing == [], f"floors nobody can say how they were set: {missing}"

    def test_the_swept_file_set_matches_the_coverage_source(self, floors):
        """What the ratchet watches is what coverage.py measures — same list."""
        import re
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        block = pyproject[pyproject.index("[tool.coverage.run]"):]
        listed = re.findall(r'source\s*=\s*\[([^\]]*)\]', block)[0]
        sources = [s.strip().strip('"\'') for s in listed.split(",")]
        assert tuple(sources) == SOURCE_DIRS + ("main", "scripts"), (
            f"pyproject coverage source changed to {sources}; SOURCE_DIRS in this test and "
            "the package map in coverage_floors.json must change with it")

    def test_every_script_is_swept_or_explicitly_omitted(self, floors):
        """`scripts` is in the source set, so every script under it is either a
        swept file carrying a floor or a name on the omit list. A wildcard omit
        would let the next script added to scripts/ vanish from the measurement
        silently — that is how a production service ends up unwatched.
        """
        import fnmatch
        import tomllib
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        omits = cfg["tool"]["coverage"]["run"]["omit"]
        swept = {f for pkg in floors["packages"].values() for f in pkg["files"]}
        unexplained = []
        for path in sorted((ROOT / "scripts").rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel in swept:
                continue
            if not any(fnmatch.fnmatch(rel, pat) for pat in omits):
                unexplained.append(rel)
        assert unexplained == [], (
            f"scripts neither swept nor omitted (add a floor or name them in "
            f"[tool.coverage.run] omit): {unexplained}")
        leaked = [rel for rel in SWEPT_SCRIPTS
                  if any(fnmatch.fnmatch(rel, pat) for pat in omits)]
        assert leaked == [], f"SWEPT_SCRIPTS claims {leaked} is measured, omit says it is not"


class TestTheEvidenceFileStaysReviewable:
    """P17 §5 — a routine `--update` moved three numbers and rewrote all 276 lines, because the
    writer used `indent=1, ensure_ascii=False` while the committed file was 2-space JSON with the
    evidence notes' em dashes escaped. An evidence file whose routine update is a whole-file diff is
    a file nobody reads, and the numbers that actually moved are the point of it."""

    def test_the_committed_file_is_exactly_what_the_writer_writes(self):
        text = FLOORS.read_text(encoding="utf-8")
        data = json.loads(text)
        assert json.dumps(data, indent=2) + "\n" == text, (
            "the ratchet's writer and the file it rewrites must agree on style, or a re-measure "
            "that changes nothing produces a whole-file diff")

    def test_the_writer_says_why_its_style_is_fixed(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "json.dumps(floors, indent=2)" in src, "the writer must stay in the file's style"
        assert "moved THREE numbers" in src or "three numbers" in src.lower(), \
            "the reason belongs in the code, not only in a commit message"
