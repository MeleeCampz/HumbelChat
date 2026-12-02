"""The typing gate's CONFIG bookkeeping (quality sweep P14 §E).

These tests do not run mypy — a real run is ~35 s and belongs to `scripts/type_gate.py`
(or a CI step). What they do is pin the SHAPE of the promise, because the failure mode P14
§E found was not a bad annotation, it was a config that made a lax check look like a strict
one: `pyproject.toml` declared three "strict" modules while 38 more were already
strict-clean and enforced nothing, and `docs/internal/CODE_ANALYSIS_2026-10-27.md` recorded
"mypy: 0 errors" for a tree that reported 68 under the documented command.

What is pinned here:
  * `strict = true` is GLOBAL — so a partial invocation (`mypy one_file.py`) is not laxer;
  * the relaxations are exactly `scripts.*` and `tests.*`, named, with the production
    script re-strictened — no wildcard swallowing the next module;
  * the gate's target list still covers every production package on disk;
  * the disagreement between invocations is recorded IN the tool, not in someone's memory.
"""
from __future__ import annotations

import pathlib
import tomllib

import pytest

import scripts.type_gate as tg

REPO = pathlib.Path(__file__).resolve().parent.parent
PYPROJECT = REPO / "pyproject.toml"


def _cfg() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)["tool"]["mypy"]


PRODUCTION_PACKAGES = ["bot_core", "commands", "kb", "utils", "config"]


class TestStrictIsGlobalNotFavouritism:
    def test_tool_mypy_sets_strict_globally(self):
        cfg = _cfg()
        assert cfg.get("strict") is True, (
            "strict = true was removed from [tool.mypy]. P14 §E made it global so that "
            "`mypy <any file>` cannot pass a laxer bar than the gate does."
        )

    def test_the_relaxations_are_exactly_scripts_and_tests(self):
        """Every override block is a written exception, so a new block needs a reason."""
        blocks = _cfg().get("overrides", [])
        relaxed = [b for b in blocks if b.get("strict") is False]
        assert len(relaxed) == 1, [b.get("module") for b in relaxed]
        assert sorted(relaxed[0]["module"]) == ["scripts.*", "tests.*"], relaxed[0]["module"]

    def test_the_production_script_is_strict_on_its_own(self):
        """scripts/ is relaxed; the compose service inside it is not (P13 owns its rules)."""
        blocks = _cfg().get("overrides", [])
        helper = [b for b in blocks if "scripts.gpu_switch_helper" in b.get("module", [])]
        assert len(helper) == 1 and helper[0].get("strict") is True, helper

    def test_no_leftover_per_module_strict_list(self):
        """The old 41-name list is gone: global strict makes it dead weight, and a dead
        list is how a repo keeps believing it is enforcing something it is not."""
        blocks = _cfg().get("overrides", [])
        assert all("strict" in b for b in blocks), [b.get("module") for b in blocks]
        assert sum(1 for b in blocks if b.get("strict") is True) == 1

    def test_third_party_imports_are_still_ignored(self):
        """`ignore_missing_imports` is what keeps the gate about OUR code: without it the
        canonical run fails on discord.py/openai stub availability, not on annotations."""
        assert _cfg().get("ignore_missing_imports") is True


class TestTheGateCoversTheProductionTree:
    def test_targets_are_named_packages_that_exist(self):
        for t in tg.CANONICAL_TARGETS:
            assert (REPO / t).exists(), f"type_gate targets a path that is gone: {t}"

    def test_every_production_package_is_a_target(self):
        named = set(tg.CANONICAL_TARGETS)
        for pkg in PRODUCTION_PACKAGES:
            assert pkg in named, f"{pkg}/ exists in the repo but the gate does not check it"
        assert "main.py" in named, "the entry point is outside the gate"

    def test_a_new_top_level_module_is_visible_to_this_test(self):
        """If someone adds a production package, the gate must be told. This test is the
        notice: a new top-level package with imports of ours is not automatically swept."""
        top = {p.name for p in REPO.iterdir()
               if p.is_dir() and (p / "__init__.py").exists()
               and not p.name.startswith(("tests", "scripts", "docs", "data", "temp"))}
        extra = top - set(PRODUCTION_PACKAGES)
        assert extra == set(), (
            f"new production package(s) {sorted(extra)} are not in "
            f"scripts/type_gate.py::CANONICAL_TARGETS"
        )

    def test_the_gate_script_is_omitted_from_coverage_by_name(self):
        """It shells out to mypy, so coverage can only see its imports — sweeping it would
        report 0 % for a tool whose real work happens in a subprocess (same reason as
        scripts/coverage_floors.py, and the same silent-gap failure mode P13 §C guards)."""
        with PYPROJECT.open("rb") as fh:
            omit = tomllib.load(fh)["tool"]["coverage"]["run"]["omit"]
        assert "scripts/type_gate.py" in omit, omit


class TestTheDisagreementIsRecordedNotRemembered:
    def test_the_follow_imports_flag_is_named_in_the_tool(self):
        """`--follow-imports=skip` is the invocation that produced phantom errors for years
        (third-party decorators read as untyped). It must stay named where a reader can hit
        it, or the next person re-derives it from scratch."""
        alts = [a for args, _ in tg.MEASURED_ALTERNATIVES for a in args]
        assert "--follow-imports=skip" in alts, tg.MEASURED_ALTERNATIVES

    def test_each_alternative_explains_its_own_count(self):
        for args, why in tg.MEASURED_ALTERNATIVES:
            assert args and why.strip(), args
            assert "untyped" in why.lower(), why

    def test_the_docstring_says_the_canonical_run_is_clean_today(self):
        doc = (REPO / "scripts" / "type_gate.py").read_text(encoding="utf-8")
        assert "0 errors over 66 production source files" in doc, "gate docstring drifted"

    def test_the_promised_count_matches_the_source_tree(self):
        """The docstring quotes a file count. If a module is added or deleted the number is
        stale, and a stale measurement in a gate docstring reads like a verified one."""
        n = sum(1 for pkg in PRODUCTION_PACKAGES
                for _ in (REPO / pkg).rglob("*.py")) + 1  # + main.py
        doc = (REPO / "scripts" / "type_gate.py").read_text(encoding="utf-8")
        assert f"{n} production source files" in doc, (
            f"tree now has {n} production source files; update the gate's claim"
        )


class TestP14FixesStayFixed:
    """P14 §E changed behaviour while removing annotations, not only annotations. Each of
    these was a place where the type error WAS the bug."""

    def test__split_refuses_a_list_instead_of_gluing_it(self):
        from bot_core import image_prompt as ip
        with pytest.raises(TypeError, match="expects a string"):
            ip._split(["a cloak", "a hat"])

    def test_a_legacy_anchor_loses_only_its_negated_clause(self):
        from bot_core import image_prompt as ip
        a = ip.Anchor(name="Boss Frey", blob="no cloak, a wide brim hat and a revolver")
        out, dropped = a.clauses_for({}, scrub=True)
        assert dropped == ["no cloak"], dropped
        assert out["outfit"] == ["a wide brim hat and a revolver"], out

    def test_the_gpu_helper_reports_a_scalar_daemon_answer_as_an_error(self, monkeypatch):
        """`_docker_req(...) or []` used to read a JSON `null` as "zero containers"."""
        import scripts.gpu_switch_helper as h

        class _Resp:
            status = 200
            def read(self) -> bytes:
                return b"null"

        class _Conn:
            def request(self, *a) -> None: pass
            def getresponse(self): return _Resp()
            def close(self) -> None: pass

        monkeypatch.setattr(h, "_UnixHTTPConnection", lambda *a: _Conn())
        with pytest.raises(h.DockerAPIError, match="not a JSON object or array"):
            h._docker_req("/containers/whatever/json")

    def test_the_helper_status_stays_an_object(self, monkeypatch):
        import scripts.gpu_switch_helper as h
        monkeypatch.setattr(h, "_studio", lambda *a, **k: ["not", "an", "object"])
        with pytest.raises(Exception, match="expected a JSON object"):
            h._image_status(strict=True)

