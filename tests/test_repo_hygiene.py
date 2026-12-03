"""Repo hygiene — what may sit in the tree, and what a hand-run tool must say.

Added in P13 §F. The audit that produced it found three real things:

  1. two undeclared probe scripts (`scripts/env_probe.py`, `scripts/imports_probe.py`)
     had been written into scripts/, reading the agent harness's own `PI_*`
     environment variables (a live config checker: it answers questions about THIS
     machine, so a copy of the repo would carry a tool that says nothing about the
     repo). They are gone from the tree now; nothing here keeps them gone but these
     checks.
  2. the checks a P12-style hygiene audit naturally writes ("no stray probe
     scripts") were run against `git ls-files`, i.e. the INDEX — and everything
     under data/ plus anything untracked is invisible to the index. A guard that
     only sees tracked files cannot catch a scratch script dropped into scripts/
     and never staged, which is exactly the case that happened.
  3. `scripts/gguf_head_check.py` asked for a 32 MB byte range of a GGUF and read
     whatever came back: a server that ignores Range answers 200 with the WHOLE
     model, so a header check could stream 12 GB into RAM. Fixed with a 206 check.

The rule these tests hold: scratch material does not stay in the tree; a tool that
a human runs by hand says what it is and how to run it; the data pipeline's private
tools (DDB harvesting, whose own headers say "do not commit or distribute") stay
out of git; and the machine-specific environment of whoever is running the agent is
not read by repo code.

Extended in P13 §H, when seven measurement probes moved from `scripts/` to
`scripts/experiments/`: the documentation guards now walk `scripts/**` (a filed-away probe
still has to say what it measured), and the shelf itself has an inventory — a README that
names every script on it, says what it measured and what superseded it, and is checked in
both directions. A shelf you cannot read is just a place to hide scripts.
"""
from __future__ import annotations

import ast
import fnmatch
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Walking the working tree means walking what git cannot see — which is the point.
# These are not repositories of project code.
TREE_EXCLUDES = {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
                 ".ruff_cache", "node_modules", ".venv-old", ".pixi", "cleanup"}

# Names that mean "someone was experimenting here". The `rag_probe*` family is the
# deliberate exception — the 2026-09 measurement probes, filed in scripts/experiments/ in
# P13 §H with an inventory README — and it is governed by the documentation guard instead:
# a probe is fine as long as it says what it measured, how it was run, and where its result
# is written up.
SCRATCH_PATTERNS = re.compile(
    r"(^|_)(scratch|playground|oneoff|one_off|backup|bak|dump)(_|$)|_tmp[_.]|^tmp_|^debug_|scratch_",
    re.I,
)

# The agent harness's own environment: PI_MODEL, PI_SESSION, PI_DATA_DIR, … A repo
# file that reads them is answering questions about the machine, not about the repo.
HARNESS_ENV = re.compile(r"""os\.environ(\.get)?\[?\(?\s*["']PI_""")


def _tracked(*paths: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", *paths], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return [line for line in out.stdout.splitlines() if line.strip()]


def _tree(*paths: str, skip_data: bool = True) -> list[Path]:
    roots = [ROOT / p for p in paths]
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            rel = p.relative_to(ROOT)          # a Path: the filters below read .parts
            parts = rel.parts
            if any(part in TREE_EXCLUDES for part in parts):
                continue
            if skip_data and parts and parts[0] == "data":
                continue
            found.append(p)
    return sorted(found)


def _source(rel: str | Path) -> str:
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


class TestScratchMaterialDoesNotStay:
    def test_no_tracked_scratch_named_scripts_outside_the_test_suite(self):
        offenders = [f for f in _tracked("*")
                     if f.endswith(".py") and not f.startswith("tests/")
                     and SCRATCH_PATTERNS.search(Path(f).name)]
        assert not offenders, f"scratch-shaped scripts in the index: {offenders}"

    def test_no_scratch_named_scripts_in_the_working_tree_either(self):
        """git ls-files cannot see an untracked file, and every probe script this
        repo has ever collected by accident was untracked."""
        offenders = [p.relative_to(ROOT).as_posix() for p in _tree("scripts", "bot_core", "commands",
                                                            "kb", "utils", "config", "main.py")
                     if SCRATCH_PATTERNS.search(p.name)]
        assert not offenders, (
            f"scratch-shaped scripts sitting in the tree (tracked or not): {offenders}")

    def test_no_repo_file_reads_the_agent_harness_environment(self):
        """PI_MODEL / PI_SESSION / PI_DATA_DIR describe the machine running the agent,
        not this repo. A file that reads them is a live config checker, and it is
        useless (or wrong) for anyone else — the two scripts that started this audit
        were untracked, so the index alone would never have named them."""
        offenders = []
        for p in _tree("scripts", "bot_core", "commands", "kb", "utils", "config", "main.py"):
            if HARNESS_ENV.search(p.read_text(encoding="utf-8", errors="replace")):
                offenders.append(p.relative_to(ROOT).as_posix())
        for p in _tree("tests"):
            if HARNESS_ENV.search(p.read_text(encoding="utf-8", errors="replace")):
                offenders.append(p.relative_to(ROOT).as_posix() + " (tests may pin their own env, "
                                                       "but not by reading the harness's)")
        assert not offenders, (
            f"files reading PI_* harness variables (a live config checker, not repo "
            f"code): {offenders}")


class TestHandRunToolsSayHowToRunThem:
    """scripts/ is run by a person at a terminal, usually under time pressure
    ("switch the card back", "re-run the rehearsal"). A script that does not say
    what it touches is a script someone runs against the wrong thing.

    This walks `scripts/**`, not just the top level: scripts/experiments/ (P13 §H) is
    inside scripts/, and a probe that has been filed away still has to say what it
    measured and how it was run — that is the whole reason it is worth keeping.
    """

    MIN_DOCSTRING_CHARS = 120

    def _docstring(self, path: Path) -> str:
        try:
            return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        except SyntaxError as e:  # pragma: no cover - a broken script is its own failure
            raise AssertionError(f"{path.relative_to(ROOT).as_posix()} does not parse: {e}") from e

    def _scripts(self) -> list[Path]:
        return sorted(p for p in (ROOT / "scripts").rglob("*.py")
                      if "__pycache__" not in p.parts)

    def test_every_script_has_a_docstring_that_says_what_it_is(self):
        scripts = self._scripts()
        assert scripts, "no scripts found — this check has stopped meaning anything"
        thin = {p.relative_to(ROOT).as_posix(): len(self._docstring(p)) for p in scripts
                if len(self._docstring(p)) < self.MIN_DOCSTRING_CHARS}
        assert not thin, f"scripts without a real header docstring: {thin}"

    # The phrasings the family actually uses. "Run inside container: python - < this
    # file" is a complete instruction; it just is not "Usage:".
    RUN_LINE = re.compile(
        r"Run:?\s|Run INSIDE|Run inside|Usage:|python3? scripts/|bash scripts/"
        r"|python - < this file|docker compose (exec|run|up)|docker exec")

    # Imported by the rag_* eval scripts, never run by hand.
    IMPORTED_MODULES = {"_sandbox_shim.py"}

    def test_every_script_says_how_it_is_run(self):
        missing = []
        for p in self._scripts():
            if p.name in self.IMPORTED_MODULES:
                continue
            doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or ""
            if not self.RUN_LINE.search(doc):
                missing.append(p.relative_to(ROOT).as_posix())
        assert not missing, (
            f"scripts whose header never says how to run them: {missing}")

    def test_the_sandbox_shim_says_who_imports_it_and_what_it_guards(self):
        """scripts/_sandbox_shim.py is not run by hand: the rag_* eval scripts import
        it BEFORE `load_dotenv` so the sandbox reaches the published sidecar ports.
        Undocumented, the next reader deletes it and a whole eval family stops working
        in here — and the vector-cache guard is the one that stops a run quietly
        mixing two different embedding models with one on-disk index."""
        src = _source("scripts/_sandbox_shim.py")
        assert "BEFORE `load_dotenv`" in src or "BEFORE load_dotenv" in src, (
            "the shim must say it has to be imported before the .env load")
        assert "guard_vector_cache" in src, "the cache-model guard must be named"
        # …and the importers still import it the way the header describes.
        importers = [p.name for p in self._scripts()
                     if re.search(r"^import _sandbox_shim", p.read_text(encoding="utf-8"), re.M)]
        assert importers, "no script imports the shim any more — update this check and the header"


class TestTheExperimentShelfIsAnInventory:
    """scripts/experiments/ (P13 §H) holds measurement probes whose question was already
    answered. The directory is worth having only while it explains itself: a shelf you
    cannot read is just a place to hide scripts. So the README is an INVENTORY, and these
    checks hold it in both directions."""

    SHELF = ROOT / "scripts" / "experiments"
    README = SHELF / "README.md"

    # docs a reader follows today (not the dated write-ups, which are records of what a
    # script measured on a particular day). If one of them says "run scripts/x.py",
    # scripts/x.py has to exist where it says. The RAG review docs are in the list because
    # P13 §H updated their script paths: they still send a reader to a tool, so the
    # reference has to resolve.
    STANDING_DOCS = ("AGENTS.md", "docs/configuration.md", "docs/rag.md", "docs/e2e-testing.md",
                     "docs/docker.md", "docs/commands.md", "docs/internal/RAG_ANALYSIS_2026-09-27.md",
                     "docs/internal/RAG_PIPELINE_REVIEW_2026-10.md",
                     "docs/internal/RAG_CODE_REVIEW_2026-11.md",
                     "docs/internal/EVAL_EMBEDDINGGEMMA.md")

    def test_the_shelf_exists_and_is_omitted_from_coverage(self):
        """Filed-away probes must not join the swept surface at 0 % — and must not be able to."""
        import tomllib
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        omits = cfg["tool"]["coverage"]["run"]["omit"]
        assert any(fnmatch.fnmatch("scripts/experiments/rag_probe.py", p) for p in omits), omits
        assert self.README.exists(), "scripts/experiments/ has no README — it is a hiding place"

    def test_every_script_on_the_shelf_has_a_row_in_the_inventory(self):
        readme = self.README.read_text(encoding="utf-8")
        unlisted = [p.name for p in sorted(self.SHELF.glob("*.py"))
                    if f"`{p.name}`" not in readme]
        assert not unlisted, (
            f"scripts/experiments/ scripts with no row in README.md (what did they "
            f"measure, where is the result written up, what superseded them?): {unlisted}")

    def test_no_inventory_row_names_a_script_that_is_not_on_the_shelf(self):
        readme = self.README.read_text(encoding="utf-8")
        rows = re.findall(r"^\| `(rag_[a-z0-9_]+\.py)`", readme, re.M)
        assert rows, "the inventory table has no script rows — it stopped being an inventory"
        ghosts = [n for n in rows if not (self.SHELF / n).exists()
                  and not (ROOT / "scripts" / n).exists()]
        assert not ghosts, f"README names scripts that exist nowhere: {ghosts}"

    def test_a_superseded_probe_stays_findable_from_its_own_result(self):
        """The point of the shelf is that a number behind a setting can be re-derived. Each
        row must therefore name the document that holds its result."""
        readme = self.README.read_text(encoding="utf-8")
        for p in sorted(self.SHELF.glob("*.py")):
            row = next((ln for ln in readme.splitlines()
                        if ln.startswith(f"| `{p.name}`")), None)
            assert row, f"{p.name} has no inventory row"
            assert re.search(r"docs/[A-Za-z0-9_./-]+\.md", row), (
                f"inventory row for {p.name} does not name the document its measurement "
                "landed in — without it the next reader cannot tell a probe from a tool")

    def test_docs_that_send_a_reader_to_a_script_are_not_left_pointing_at_a_moved_one(self):
        offenders: list[str] = []
        for rel in self.STANDING_DOCS:
            doc = ROOT / rel
            if not doc.exists():
                continue
            for name in set(re.findall(r"scripts/(?:experiments/)?[a-z0-9_]+\.(?:py|sh|ps1)",
                                       doc.read_text(encoding="utf-8"))):
                if not (ROOT / name).exists():
                    offenders.append(f"{rel} → {name}")
        assert not offenders, (
            f"standing docs point at scripts that are not there (moved in the §H triage "
            f"without updating the instruction): {offenders}")


def _require_local_data(rel: str) -> Path:
    """Say plainly that a private, gitignored file is absent, instead of failing the suite
    or measuring nothing (tests/vault.py's rule for the vault files: an honest skip beats a
    red test, and both beat a check that silently checks nothing in a fresh clone)."""
    path = ROOT / rel
    if not path.is_file():
        pytest.skip(f"{rel} is gitignored — data/ is private and a fresh clone does not "
                    f"have it, so this check can only run in a working copy")
    return path


class TestPrivateDataPipelineStaysPrivate:
    """data/** is gitignored, and it holds the DDB harvesting tools whose own headers
    say "PRIVATE TOOL — do not commit or distribute" (DDB ToS section V). Two things
    follow, and both are worth a check: the privacy actually holds, and the ignored
    Python files that do exist are pipeline tools that say what they are — not
    scratch."""

    # A .py under data/ that is NOT under a tools/ directory, with the reason it may be.
    ALLOWED_OUTSIDE_TOOLS = {
        "data/rebuild_merged_log.py":
            "one-shot repair of an ended session's merged log; its docstring carries "
            "the `docker compose run` recipe and the stop-the-bot warning",
    }

    def test_nothing_under_data_is_tracked(self):
        tracked = _tracked("data")
        assert not tracked, (
            f"data/ is private by the pipeline's own rule (its PIPELINE.md files are "
            f"titled 'private — do not publish' and the harvesters cite DDB ToS V); "
            f"tracked files: {tracked}")

    def test_every_python_under_data_is_a_documented_tool(self):
        found = sorted(p for p in (ROOT / "data").rglob("*.py")
                       if "__pycache__" not in p.parts)
        if not found and not (ROOT / "data").is_dir():
            pytest.skip("no data/ in this checkout — the private pipeline tools only exist "
                        "in a working copy, so there is nothing here to audit")
        offenders: list[str] = []
        undocumented: list[str] = []
        for p in found:
            rel = p.relative_to(ROOT).as_posix()
            if "tools" not in p.parts and rel not in self.ALLOWED_OUTSIDE_TOOLS:
                offenders.append(rel)
                continue
            try:
                doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8", errors="replace")))
            except SyntaxError:
                doc = None
            if not doc or len(doc) < 80:
                undocumented.append(rel)
        assert not offenders, (
            f"python files under data/ outside a tools/ directory: {offenders}. Either "
            f"move them into the pipeline's tools/ dir or record why they may sit here")
        assert not undocumented, (
            f"pipeline tools whose header does not explain themselves (they are "
            f"gitignored, so a docstring is the only documentation they will ever "
            f"have): {undocumented}")

    def test_the_pipeline_docs_say_where_they_live(self):
        """AGENTS.md tells every reader (and every agent) to read
        data/book_collection/PIPELINE.md before regenerating data — but that file is
        gitignored, so a fresh clone does not have it. The instruction is only honest
        while it says so."""
        agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        m = re.search(r"(?s)## Data pipelines.*?(?=\n## )", agents)
        assert m, "AGENTS.md has no 'Data pipelines' section"
        assert re.search(r"gitignored|not in git|local only|not tracked", m.group(0), re.I), (
            "AGENTS.md points at PIPELINE.md files under data/ without saying they are "
            "gitignored and absent from a fresh clone")
        for rel in _PIPELINE_DOCS:
            title = _require_local_data(rel).read_text(encoding="utf-8").splitlines()[0]
            assert "private" in title.lower(), f"{rel} no longer says it is private: {title!r}"


_PIPELINE_DOCS = ("data/book_collection/PIPELINE.md",
                  "data/item_collection/tools/PIPELINE.md")


class TestGgufHeaderCheckRefusesAFullDownload:
    """scripts/gguf_head_check.py asks for a 32 MB byte range of a GGUF to read its
    tensor list. A server that ignores Range answers 200 with the whole file, and the
    script used to `read()` all of it: a header check that could stream a 12 GB model
    into RAM on the machine that was only trying to look at its first 32 MB."""

    @pytest.fixture()
    def tool(self, monkeypatch):
        # The module runs its argv loop at import; empty argv keeps the import safe.
        monkeypatch.setattr(sys, "argv", ["gguf_head_check.py"])
        sys.modules.pop("gguf_head_check", None)
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            yield importlib.import_module("gguf_head_check")
        finally:
            sys.path.pop(0)
            sys.modules.pop("gguf_head_check", None)

    def test_a_server_that_honours_range_is_read_at_the_requested_length(self, tool, monkeypatch):
        seen: dict[str, object] = {}

        class Resp:
            status = 206

            def read(self, amt=-1):
                seen["amt"] = amt
                return b"\x00" * 1024

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def urlopen(req, timeout=None):
            seen["range"] = req.headers.get("Range")
            return Resp()

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        out = tool.fetch("https://example.test/model.gguf", 0, 32_000_000)
        assert seen["range"] == "bytes=0-32000000", seen
        assert seen["amt"] == 32_000_001, "the read must stop at the requested length"
        assert len(out) == 1024

    def test_a_server_that_ignores_range_is_refused_by_name(self, tool, monkeypatch):
        class Resp:
            status = 200

            def read(self, amt=-1):
                return b"\x00" * (12 * 1024 * 1024 * 1024 if amt < 0 else amt)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: Resp())
        with pytest.raises(RuntimeError, match="not 206 Partial Content") as exc:
            tool.fetch("https://example.test/model.gguf", 0, 32_000_000)
        assert "whole file" in str(exc.value), exc.value

    def test_a_local_path_is_read_without_the_network_at_all(self, tool, tmp_path):
        f = tmp_path / "model.gguf"
        f.write_bytes(b"GGUF" + b"\x00" * 28)
        # fetch() takes an INCLUSIVE byte range: 0..8 is 9 bytes.
        assert tool.fetch(str(f), 0, 8) == b"GGUF\x00\x00\x00\x00\x00"

class TestAConfigCommentPointsAtSomethingReal:
    """pyproject.toml is the file a reader trusts about how the repo is checked, and a
    comment in it can name machinery the repo does not have. Until P14 §E10 this one did:

        "the rest are listed with their error counts in
         docs/internal/quality/mypy_debt.json (re-measured by scripts/mypy_debt.py);
         tests/test_mypy_debt.py checks that every production module appears in exactly
         one of the two lists"

    None of those three paths has ever existed in this repo's history (`git log --all --`
    on them is empty), next to a sentence about CI that this repo also never had. A claim
    about enforcement that has no enforcement behind it is worse than no claim: it is why
    `mypy: 0 errors` could be recorded while the tree answered 68."""

    def test_every_repo_path_named_in_a_pyproject_comment_exists(self):
        """Only claims ROOTED in a repo directory are checked — a comment that mentions
        `setup.py` is talking about packaging in general, not pointing a reader at a file."""
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        missing: list[str] = []
        for line in text.splitlines():
            if not line.lstrip().startswith("#"):
                continue
            for token in re.findall(
                    r"\b(?:scripts|tests|docs|bot_core|commands|kb|utils|config)/[\w./-]*[\w-]",
                    line):
                if any(part == "*" for part in token.split("/")):
                    continue                       # an omit pattern, not a file claim
                if not (ROOT / token).exists():
                    missing.append(token)
        assert not missing, (
            f"pyproject.toml comments point at paths that are not in the repo: {missing}. "
            f"Either write the machinery or say what actually checks this")

    def test_the_gate_this_file_describes_is_the_gate_that_exists(self):
        """The comment block names `mypy bot_core commands kb utils config main.py` as the
        measurement. scripts/type_gate.py must run that command, not a variation of it."""
        gate = (ROOT / "scripts" / "type_gate.py").read_text(encoding="utf-8")
        for target in ("bot_core", "commands", "kb", "utils", "config", "main.py"):
            assert f'"{target}"' in gate or target in gate.split("\n")[0], (
                f"scripts/type_gate.py no longer targets {target}, while pyproject.toml "
                f"describes that invocation as the gate")

class TestTheAgentSkillsSayWhatTheyGovern:
    """`.agents/skills/*` is an operational surface: an agent follows it literally. A skill that
    names a script which no longer exists, or omits a flag that unlocks a mutating action, is a
    hole in the safety story rather than a typo."""

    SKILLS = sorted((ROOT / ".agents" / "skills").iterdir()) if (ROOT / ".agents" / "skills").is_dir() else []

    @pytest.mark.parametrize("skill_dir", SKILLS, ids=lambda d: d.name)
    def test_every_skill_has_frontmatter_that_names_itself(self, skill_dir):
        md = skill_dir / "SKILL.md"
        assert md.is_file(), f"{skill_dir.name}/SKILL.md is missing"
        text = md.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{md} has no frontmatter"
        front = text.split("---\n")[1]
        assert f"name: {skill_dir.name}" in front, f"{md} names a different skill than its directory"
        m = re.search(r"description: (.+)", front)
        assert m and len(m.group(1)) > 60, f"{md} has a description too thin to route on"

    def test_the_live_checkpoint_kit_is_a_skill_and_its_script_exists(self):
        md = ROOT / ".agents" / "skills" / "live-checkpoints" / "SKILL.md"
        assert md.is_file(), "the host kit has no skill, so no agent will find it"
        text = md.read_text(encoding="utf-8")
        assert "scripts/host_gate.py" in text
        assert (ROOT / "scripts" / "host_gate.py").is_file()

    def test_the_skill_names_every_flag_that_unlocks_a_mutating_action(self):
        """host_gate.py refuses mutation unless a flag is passed. If a skill documents a subset,
        an agent either can't finish a checkpoint or reaches for docker directly."""
        gate = _source("scripts/host_gate.py")
        flags = set(re.findall(r'add_argument\("--(allow-[a-z-]+|--?emulate)"', gate)) \
            | set(re.findall(r'add_argument\("(--emulate)"', gate))
        assert flags, "the gate has no gated flags — did the refusal story change?"
        skill = (ROOT / ".agents" / "skills" / "live-checkpoints" / "SKILL.md").read_text(encoding="utf-8")
        missing = {f for f in flags if f.lstrip("-") not in skill}
        assert not missing, f"flags that mutate but are not documented in the skill: {missing}"

    def test_the_skill_refuses_the_gpu_and_index_commands_it_could_reach(self):
        skill = (ROOT / ".agents" / "skills" / "live-checkpoints" / "SKILL.md").read_text(encoding="utf-8")
        for cmd in ("/generate_image", "/reindex_kb", "/sync_kb", "/upload_kb"):
            assert cmd in skill, f"the skill never says {cmd} is out of an unattended run's reach"
        assert "docker compose up" in skill or "docker compose up / down / build" in skill


class TestNoSourceWarnsWhenItIsCompiled:
    """A Windows path or a regex written without `r` turns `\\P`, `\\R`, `\\(` into a SyntaxWarning the
    first time the file is imported — printed on the host, on every run, before the first line of real
    output. `host_gate.py` did this until P16 §8, and `type_gate.py` did it again in P17 (a docstring
    quoting `…\\Python312\\python.exe`), so the guard covers the tree rather than the file someone
    complained about."""

    def test_a_repo_relative_path_is_built_in_one_form(self):
        """`str(p.relative_to(ROOT))` is a different string on each machine: `bot_core\\images.py`
        on the deployment machine, `bot_core/images.py` here. Every literal in this repo spells the
        slash form — `docs/internal/quality/coverage_floors.json`, this file's own allow-list,
        pyproject's omit patterns — so the shape quietly invented two failures on the host run of
        2026-12-03 (`test_every_measured_module_belongs_to_exactly_one_package` and
        `test_no_floor_names_a_module_that_no_longer_exists` reported files that exist).
        `.as_posix()` is the form that means the same thing on both machines.
        """
        # ast, not text: the shape has to be found in code, not in the prose that warns about it.
        offenders = []
        for p in _tree("tests", "scripts"):
            for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "str" and node.args):
                    continue
                arg = node.args[0]
                if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)
                        and arg.func.attr == "relative_to"):
                    offenders.append(f"{p.relative_to(ROOT).as_posix()}:{node.lineno}")
        assert not offenders, (
            "a repo-relative path reaching a comparison in a machine-local form "
            "(use `.as_posix()`): " + ", ".join(offenders))

    def test_no_repo_source_emits_a_syntax_warning(self):
        import warnings
        files = _tree("bot_core", "commands", "kb", "utils", "config", "scripts", "tests")
        files.append(ROOT / "main.py")
        offenders: list[str] = []
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", SyntaxWarning)
                    compile(p.read_text(encoding="utf-8"), rel, "exec", dont_inherit=True)
            except SyntaxWarning as exc:
                offenders.append(f"{rel}: {exc}")
            except (SyntaxError, ValueError) as exc:
                offenders.append(f"{rel}: does not parse ({exc})")
        assert not offenders, f"sources that warn when compiled: {offenders}"

    def test_the_suite_has_a_dead_man_switch(self):
        """A parked suite has to name the test it parked in. The host run of 2026-12-03 sat inside
        `check_suite` for 45 minutes with nothing printed — collection had finished (107 `cpython-312`
        .pyc files written in 5 s) and then silence, because `--json` buffers until the end and
        `-p no:cacheprovider` leaves nothing on disk to watch. `faulthandler_timeout` is pytest's own
        switch (measured: `Timeout (0:00:02)!` followed by the frame inside the sleeping test), so a
        stall reports WHERE instead of asking a person to guess.
        """
        import tomllib
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        seconds = cfg["tool"]["pytest"]["ini_options"].get("faulthandler_timeout")
        assert isinstance(seconds, int) and 0 < seconds < 600, (
            f"faulthandler_timeout = {seconds!r}: it has to be a real timeout, short enough that a "
            "dump arrives while someone is still watching the run")

    def test_the_two_files_that_taught_this_guard_are_still_raw(self):
        """Both gate scripts quote Windows paths in their module docstrings. Losing the `r` is a
        one-character change that a green suite does not notice."""
        for rel in ("scripts/host_gate.py", "scripts/type_gate.py"):
            src = _source(rel)
            assert re.match(r'#!/usr/bin/env python3\nr"""', src), f"{rel} is no longer a raw docstring"
