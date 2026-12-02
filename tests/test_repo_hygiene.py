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
"""
from __future__ import annotations

import ast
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

# Names that mean "someone was experimenting here". `*_probe.py` under scripts/ is a
# deliberate, documented family (the rag probes) and is governed by the documentation
# guard instead: a probe is fine as long as it says what it measured and how to run it.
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
            rel = p.relative_to(ROOT)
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
        offenders = [str(p.relative_to(ROOT)) for p in _tree("scripts", "bot_core", "commands",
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
                offenders.append(str(p.relative_to(ROOT)))
        for p in _tree("tests"):
            if HARNESS_ENV.search(p.read_text(encoding="utf-8", errors="replace")):
                offenders.append(str(p.relative_to(ROOT)) + " (tests may pin their own env, "
                                                       "but not by reading the harness's)")
        assert not offenders, (
            f"files reading PI_* harness variables (a live config checker, not repo "
            f"code): {offenders}")


class TestHandRunToolsSayHowToRunThem:
    """scripts/ is run by a person at a terminal, usually under time pressure
    ("switch the card back", "re-run the rehearsal"). A script that does not say
    what it touches is a script someone runs against the wrong thing."""

    MIN_DOCSTRING_CHARS = 120

    def _docstring(self, path: Path) -> str:
        try:
            return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        except SyntaxError as e:  # pragma: no cover - a broken script is its own failure
            raise AssertionError(f"{path.relative_to(ROOT)} does not parse: {e}") from e

    def test_every_script_has_a_docstring_that_says_what_it_is(self):
        scripts = sorted((ROOT / "scripts").glob("*.py"))
        assert scripts, "no scripts found — this check has stopped meaning anything"
        thin = {str(p.relative_to(ROOT)): len(self._docstring(p)) for p in scripts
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
        for p in sorted((ROOT / "scripts").glob("*.py")):
            if p.name in self.IMPORTED_MODULES:
                continue
            doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or ""
            if not self.RUN_LINE.search(doc):
                missing.append(str(p.relative_to(ROOT)))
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
        importers = [p.name for p in sorted((ROOT / "scripts").glob("*.py"))
                     if re.search(r"^import _sandbox_shim", p.read_text(encoding="utf-8"), re.M)]
        assert importers, "no script imports the shim any more — update this check and the header"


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
        offenders: list[str] = []
        undocumented: list[str] = []
        for p in found:
            rel = str(p.relative_to(ROOT))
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
        for rel in ("data/book_collection/PIPELINE.md", "data/item_collection/tools/PIPELINE.md"):
            title = (ROOT / rel).read_text(encoding="utf-8").splitlines()[0]
            assert "private" in title.lower(), f"{rel} no longer says it is private: {title!r}"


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
