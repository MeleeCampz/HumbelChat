"""P16 — the host gate (`scripts/host_gate.py`) tested where it can be tested: offline.

`host_gate.py` is the sweep's host-side half: the type gate on the shipping interpreter, the five
rehearsals, the compose/helper/sidecar services, and the log greps the live-checkpoint docs asked
a human to type. Most of what it measures needs the owner's machine, so what THIS file measures is
the gate's own behaviour:

  * each check DECIDES correctly against a fixture — the log shapes, the helper JSON shapes, the
    probe outputs, the rehearsal tallies — with the reason a SKIP carries stated,
  * the gate cannot mutate the stack by accident: the docker-verb refusal is in one place and a
    POST at the GPU endpoint is opt-in,
  * one unreachable service degrades to a SKIP with a reason and never ends the run,
  * every check names the checkpoint section it answers, and that file exists.

`scripts/host_gate.py` is omitted from the coverage surface (pyproject), the same reason
`coverage_floors.py` and `type_gate.py` are: its tests drive it hermetically, and a real run is a
subprocess on a machine this suite is not on.
"""
from __future__ import annotations

import inspect
import io
import json
import pathlib
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.host_gate as hg  # noqa: E402

QUALITY_DOCS = ROOT / "docs" / "internal" / "quality"


# ─────────────────────────── fixtures ───────────────────────────

def make_gate(tmp_path: pathlib.Path, env_extra: str = "", **opts: object) -> hg.Gate:
    """A gate rooted in a scratch dir with a synthetic .env — never the real repo's config.

    `env_extra` appends lines to that synthetic file, because `Gate` reads .env once in its
    constructor: writing the file after the gate exists would change a file the gate never re-read.
    """
    (tmp_path / ".env").write_text(
        "HOST_GPU_SWITCH_PORT=8123\n"
        "IMAGE_INFER_URL=http://studio.test:8888/v1\n"
        + env_extra,
        encoding="utf-8",
    )
    return hg.Gate(hg.Options(**opts), root=tmp_path)


#: In-container Studio probe fixtures — the exact lines `_STUDIO_PROBE` prints.
STUDIO_PROBE_OK = (
    "STUDIO_PROBE base http://studio.test:8888/v1 key_present True\n"
    'STUDIO_PROBE models 200 application/json {"object": "list", "data": [{"id": '
    '"unsloth/Qwen-Image", "owned_by": "unsloth-studio"}]}\n'
    'STUDIO_PROBE image_status 200 application/json {"loaded": false, '
    '"resident_mib": null}\n')
STUDIO_PROBE_SQUATTER = (
    "STUDIO_PROBE base http://studio.test:8888/v1 key_present True\n"
    "STUDIO_PROBE models 200 text/html <!DOCTYPE html><html class=\"no-js\">SearXNG</html>\n"
    "STUDIO_PROBE image_status 404 body Not Found\n")
STUDIO_PROBE_NO_STATUS = (
    "STUDIO_PROBE base http://studio.test:8888/v1 key_present True\n"
    'STUDIO_PROBE models 200 application/json {"object": "list", "data": []}\n'
    "STUDIO_PROBE image_status 404 body Not Found\n")
STUDIO_PROBE_UNREACHABLE = (
    "STUDIO_PROBE base http://studio.test:8888/v1 key_present True\n"
    "STUDIO_PROBE models ERR URLError <urlopen error [Errno 111] Connection refused>\n"
    "STUDIO_PROBE image_status ERR URLError <urlopen error [Errno 111] "
    "Connection refused>\n")
STUDIO_PROBE_401_NO_KEY = (
    "STUDIO_PROBE base http://studio.test:8888/v1 key_present False\n"
    "STUDIO_PROBE models 401 body Unauthorized\n")
STUDIO_PROBE_401_WITH_KEY = (
    "STUDIO_PROBE base http://studio.test:8888/v1 key_present True\n"
    "STUDIO_PROBE models 401 body Unauthorized\n")

RUNNING_STACK = [{"name": "humbelchat-bot", "service": "bot", "state": "running", "health": "healthy"},
                 {"name": "humbelchat-gpu-switch", "service": "gpu-switch", "state": "running",
                  "health": "healthy"}]


def stub(gate: hg.Gate, *, rc: int = 0, out: str = "", err: str = "",
         logs: str = "", http: object | None = None,
         rows: list[dict[str, str]] | None = RUNNING_STACK,
         ps_exit: int | None = 0) -> list[tuple[str, ...]]:
    """Replace the seams every check goes through, and record what was asked for.

    `rows` is the compose stack the gate believes is running: most checks ask a running service,
    and the gate refuses to report a service outage when it cannot see the stack at all. Pass
    `rows=[]` with a non-zero `rc` to measure a daemon that refused the question.
    """
    calls: list[tuple[str, ...]] = []
    gate.compose_rows = lambda: list(rows or [])  # type: ignore[method-assign]

    def fake_run(argv, *, timeout: int = 600):
        calls.append(("run", *argv))
        gate._trace(list(argv), rc, time.monotonic())   # same bookkeeping the real seam does
        return rc, out, err

    def fake_http(url, *, method: str = "GET", body: bytes | None = None,
                  headers: dict[str, str] | None = None, timeout: int = 12):
        calls.append(("http", method, url, headers))
        if not callable(http):
            return (200, "{}", "")
        # A fixture that only speaks the oldest shape of this seam could not measure a check that uses
        # a newer parameter, so the fixture is asked which shape it takes.
        if "headers" in inspect.signature(http).parameters:  # type: ignore[arg-type]
            return http(url, method, body, headers)  # type: ignore[misc]
        return http(url, method, body)  # type: ignore[misc]

    def fake_rows() -> list[dict[str, str]]:
        # mirrors Gate.compose_rows' bookkeeping so a test never hand-sets the gate's internals
        gate.ps_exit, gate.ps_error = ps_exit, (err.strip()[:200] if ps_exit else "")
        return list(rows or [])

    gate.compose_rows = fake_rows  # type: ignore[method-assign]
    gate.run = fake_run  # type: ignore[method-assign]
    gate.http = fake_http  # type: ignore[method-assign]
    gate.compose_logs = lambda service="bot": logs  # type: ignore[method-assign]
    return calls


MODE_RAG = json.dumps({"mode": "rag", "image_loaded": False, "docker_ok": True,
                       "rag": {"reranker_running": True, "embedder_running": True}})
MODE_IMAGE = json.dumps({"mode": "image", "image_loaded": True, "docker_ok": True,
                         "rag": {"reranker_running": False, "embedder_running": False}})
FILL_WINDOW = ("Contextual fill round: 12 line(s) generated, 34 chunk(s) vector-repaired; "
               "210 lagging left; coverage now 5734/5944.")
FILL_WINDOW_ADVANCED = ("Contextual fill round: 9 line(s) generated, 20 chunk(s) vector-repaired; "
                        "190 lagging left; coverage now 5754/5944.")


# ─────────────────────── pure readers, exactly as used ───────────────────────

class TestTheReaders:
    def test_env_reader_ignores_comments_and_quotes(self, tmp_path):
        (tmp_path / "x.env").write_text(
            "# a comment\nHOST_GPU_SWITCH_PORT=8099\n#PORT=8080\nNAME=\"quoted \"value\"\n\n",
            encoding="utf-8",
        )
        env = hg.read_env_file(tmp_path / "x.env")
        assert env == {"HOST_GPU_SWITCH_PORT": "8099", "NAME": "quoted \"value"}

    def test_missing_env_is_an_empty_answer_not_an_error(self, tmp_path):
        assert hg.read_env_file(tmp_path / "absent.env") == {}

    def test_publish_map_reads_the_service_a_port_belongs_to(self, tmp_path):
        text = (
            "services:\n"
            "  bot:\n"
            "    build: .\n"
            "  reranker-llama:\n"
            "    environment:\n"
            "      - CUDA_VISIBLE_DEVICES=0\n"
            "    ports:\n"
            "      - \"127.0.0.1:8090:8080\"\n"
            "  gpu-switch:\n"
            "    ports:\n"
            "      - \"127.0.0.1:${HOST_GPU_SWITCH_PORT:-8082}:8080\"\n"
        )
        got = hg.compose_publish_map(text)
        assert got["reranker-llama"] == ["127.0.0.1:8090:8080"]
        assert got["gpu-switch"] == ["127.0.0.1:${HOST_GPU_SWITCH_PORT:-8082}:8080"]
        assert "bot" not in got, "an env list item must not be read as a published port"

    def test_compose_var_substitution_uses_the_env_then_the_default(self, tmp_path):
        gate = make_gate(tmp_path)
        assert hg.expand_compose_vars("${HOST_GPU_SWITCH_PORT:-8082}", gate.env) == "8123"
        assert hg.expand_compose_vars("${NOT_SET_AT_ALL:-8082}", gate.env) == "8082"

    def test_host_port_is_second_from_the_end_in_both_shapes(self):
        assert hg.host_port_of("127.0.0.1:8090:8080") == "8090"
        assert hg.host_port_of("8082:8080") == "8082"
        assert hg.host_port_of("8080") == ""

    def test_ps_rows_survive_both_compose_output_shapes(self):
        array = json.dumps([{"Name": "humbelchat-bot", "State": "running", "Health": "healthy"},
                           {"Name": "humbelchat-gpu-switch", "State": "running",
                            "Labels": "compose.service.health=healthy"}])
        lines = json.dumps({"Name": "humbelchat-bot", "State": "running"})
        rows = hg.parse_compose_ps(array) + hg.parse_compose_ps(lines)
        assert [r["name"] for r in rows] == ["humbelchat-bot", "humbelchat-gpu-switch", "humbelchat-bot"]
        assert rows[1]["health"] == "healthy", "the labels form is what older compose prints"
        assert hg.parse_compose_ps("") == []
        assert hg.parse_compose_ps("NAME  STATE\nbot  running") == []

    def test_fill_windows_parse_the_shipped_sentence(self):
        windows = hg.parse_fill_lines(f"…\n{FILL_WINDOW}\nnoise\n{FILL_WINDOW_ADVANCED}\n…")
        assert windows == [
            {"lines": 12, "repaired": 34, "lagging": 210, "now": 5734, "total": 5944},
            {"lines": 9, "repaired": 20, "lagging": 190, "now": 5754, "total": 5944},
        ]

    def test_anchor_probe_parses_its_own_report(self):
        out = ("anchors: 9 | legacy (single-paragraph): 2\n"
               "  Boss Frey: 7 clause(s); negated: none\n"
               "  Old Bridge: 1 clause(s); negated: ['no lanterns']\n")
        assert hg.parse_anchor_probe(out) == (9, 2, [("Boss Frey", 7), ("Old Bridge", 1)])
        assert hg.parse_anchor_probe("nothing useful") == (None, None, [])

    def test_scan_lines_returns_the_whole_line_it_matched(self):
        text = "info line\nWARNING: unreadable embedding blob for 12 chunk(s)\nother"
        hits = hg.scan_lines(text, ("unreadable embedding blob",))
        assert hits == ["WARNING: unreadable embedding blob for 12 chunk(s)"]


class TestEmulatedCommands:
    def test_the_emulator_is_opt_in_and_says_what_it_writes(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate)
        res = hg.check_emulated_commands(gate)
        assert res.status == "SKIP" and "--emulate" in res.detail and "history" in res.detail

    def test_the_default_tier_has_no_mutating_or_gpu_command(self):
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "scripts"))
        import e2e_scenarios as sc

        names = [s.command for s in sc.scenarios_for(
            tuple(hg.EMULATE_DEFAULT_TIERS.split(",")))]
        assert "/item_stats" in names and "/help" in names and "/ai" not in names
        banned = ("generate_image", "reindex_kb", "sync_kb", "upload_kb", "end_session",
                  "start_session", "clear_history", "reset_rolls", "roll_items", "remind",
                  "sync")
        assert not any(b in name for name in names for b in banned), \
            "an emulator default must not switch the 4070, rebuild the index or rewrite a session"

    def test_the_surface_is_driven_in_one_call_and_a_green_exit_is_a_pass(self, tmp_path):
        gate = make_gate(tmp_path, emulate=True)
        calls = stub(gate, out="  PASS  /help  [safe]  (0.0s)\n\n9/9 scenario(s) passed")
        res = hg.check_emulated_commands(gate)
        assert res.status == "PASS", res.detail
        assert "9/9 scenario(s) passed" in res.detail
        run_calls = [c for c in calls if c[0] == "run" and "scripts/e2e_emulate.py" in c]
        assert len(run_calls) == 1, "one --all call, not one probe per command"
        assert "--all" in run_calls[0]
        assert run_calls[0][run_calls[0].index("--tiers") + 1] == hg.EMULATE_DEFAULT_TIERS

    def test_a_failing_scenario_is_named(self, tmp_path):
        gate = make_gate(tmp_path, emulate=True)
        stub(gate, rc=1, out="  FAIL  /help  [safe]  (0.0s) — boom\n"
                              "FAILED  /help [safe]: boom\n2/3 scenario(s) passed")
        res = hg.check_emulated_commands(gate)
        assert res.status == "FAIL" and "/help" in res.detail and "boom" in res.detail

    def test_a_container_that_is_not_running_is_a_skip(self, tmp_path):
        gate = make_gate(tmp_path, emulate=True)
        calls = stub(gate, rc=1, err='service "bot" is not running')
        res = hg.check_emulated_commands(gate)
        assert res.status == "SKIP" and "bot container is not reachable" in res.detail
        assert sum(1 for c in calls if c[0] == "run") == 1

    def test_chat_and_image_are_not_driven_without_the_chat_flag(self, tmp_path):
        gate = make_gate(tmp_path, emulate=True)
        calls = stub(gate, out="ok 9/9 scenario(s) passed")
        hg.check_emulated_commands(gate)
        run = next(c for c in calls if c[0] == "run" and "scripts/e2e_emulate.py" in c)
        assert run[run.index("--tiers") + 1] == hg.EMULATE_DEFAULT_TIERS
        assert "chat" not in run[run.index("--tiers") + 1]

        gate2 = make_gate(tmp_path, emulate=True, allow_chat=True)
        calls2 = stub(gate2, out="ok 14/14 scenario(s) passed")
        res = hg.check_emulated_commands(gate2)
        assert res.status == "PASS"
        run2 = next(c for c in calls2 if c[0] == "run" and "scripts/e2e_emulate.py" in c)
        assert "chat" in run2[run2.index("--tiers") + 1]


class TestEmulatedFullSurface:
    """The scratch-isolated tiers (scripts/e2e_full.py) as a gate row."""

    SUMMARY = {"ok": True, "tiers": ["safe", "mutating"], "passed": 22, "failed": 0,
               "production_changed": [], "elapsed_s": 120.5, "failures": []}

    def test_it_is_opt_in_and_names_the_isolation(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate)
        res = hg.check_emulated_full_surface(gate)
        assert res.status == "SKIP" and "--e2e-full" in res.detail
        assert "scratch" in res.detail and "production" in res.detail

    def test_a_green_run_reports_the_tally_and_the_tiers(self, tmp_path):
        gate = make_gate(tmp_path, e2e_full=True)
        calls = stub(gate, out="E2E_FULL_JSON=" + json.dumps(self.SUMMARY))
        res = hg.check_emulated_full_surface(gate)
        assert res.status == "PASS" and "22 passed" in res.detail
        run = next(c for c in calls if c[0] == "run")
        assert any("e2e_full.py" in part for part in run)
        assert run[run.index("--tiers") + 1] == "safe,chat,image,mutating"

    def test_production_moving_is_a_failure_even_with_every_row_green(self, tmp_path):
        moved = dict(self.SUMMARY, ok=False, production_changed=["sessions.json"])
        gate = make_gate(tmp_path, e2e_full=True)
        stub(gate, out="E2E_FULL_JSON=" + json.dumps(moved))
        res = hg.check_emulated_full_surface(gate)
        assert res.status == "FAIL" and "PRODUCTION MOVED" in res.detail

    def test_a_failed_scenario_is_named(self, tmp_path):
        bad = dict(self.SUMMARY, ok=False, passed=21, failed=1,
                   failures=["/upload_kb [mutating]: boom"])
        gate = make_gate(tmp_path, e2e_full=True)
        stub(gate, out="E2E_FULL_JSON=" + json.dumps(bad))
        res = hg.check_emulated_full_surface(gate)
        assert res.status == "FAIL" and "/upload_kb" in res.detail

    def test_no_summary_line_is_a_failure_not_a_pass(self, tmp_path):
        gate = make_gate(tmp_path, e2e_full=True)
        stub(gate, rc=1, err="the bot container is not running")
        res = hg.check_emulated_full_surface(gate)
        assert res.status == "FAIL" and "no E2E_FULL_JSON" in res.detail
        assert "not running" in res.detail


# ───────────────────── the §E4 judge: the shape it hunts ─────────────────────

class TestTheFillJudge:
    def test_no_window_is_a_skip_not_a_pass(self):
        status, detail = hg.judge_fill([])
        assert status == "SKIP" and "no `Contextual fill round` window" in detail

    def test_one_window_reports_instead_of_claiming(self):
        status, _ = hg.judge_fill(hg.parse_fill_lines(FILL_WINDOW))
        assert status == "INFO"

    def test_two_windows_that_move_are_the_pass(self):
        status, detail = hg.judge_fill(hg.parse_fill_lines(FILL_WINDOW + "\n" + FILL_WINDOW_ADVANCED))
        assert status == "PASS" and "lagging 210 -> 190" in detail

    def test_repaired_but_nothing_moved_is_the_bug(self):
        same = FILL_WINDOW + "\n" + FILL_WINDOW.replace("12 line(s)", "8 line(s)")
        status, detail = hg.judge_fill(hg.parse_fill_lines(same))
        assert status == "FAIL" and "vector-repaired" in detail and "NOTHING moved" in detail

    def test_a_number_that_rises_the_wrong_way_is_said_not_blamed(self):
        backwards = FILL_WINDOW + "\n" + FILL_WINDOW.replace("210 lagging", "260 lagging")
        status, detail = hg.judge_fill(hg.parse_fill_lines(backwards))
        assert status == "INFO" and "not monotone" in detail


# ───────────────────────── mutation cannot be accidental ─────────────────────────

class TestTheGateRefusesToChangeAnything:
    @pytest.mark.parametrize("verb", ["restart", "up", "stop", "build", "down", "rm", "cp"])
    def test_mutating_docker_verbs_are_refused_by_name(self, verb):
        with pytest.raises(PermissionError, match=f"docker compose {verb}"):
            hg._refuse_mutating_docker(["docker", "compose", verb, "bot"], hg.Options())

    @pytest.mark.parametrize("verb", ["ps", "logs", "exec", "config", "version"])
    def test_read_only_verbs_pass(self, verb):
        hg._refuse_mutating_docker(["docker", "compose", verb, "bot"], hg.Options())

    def test_restart_is_unlocked_only_by_the_flag(self):
        hg._refuse_mutating_docker(["docker", "compose", "restart", "bot"],
                                   hg.Options(allow_restart=True))

    def test_the_refusal_is_enforced_in_the_seam_not_in_the_check(self, tmp_path):
        gate = make_gate(tmp_path)
        with pytest.raises(PermissionError):
            gate.run(["docker", "compose", "restart", "bot"])

    def test_a_post_to_the_gpu_endpoint_is_opt_in(self, tmp_path):
        gate = make_gate(tmp_path)
        status, body, err = gate.http(gate.helper_url(), method="POST", body=b'{"mode":"image"}')
        assert status is None and "--allow-helper-post" in err and body == ""
        assert "refused" in err

    def test_the_malformed_body_check_skips_instead_of_reaching_the_switcher(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate)
        res = hg.check_helper_malformed(gate)
        assert res.status == "SKIP" and "owns a GPU" in res.detail

    def test_with_the_flag_it_runs_the_four_bodies_and_expects_400(self, tmp_path):
        gate = make_gate(tmp_path, allow_helper_post=True)

        def fake_http(url, method, body):
            return (400, json.dumps({"error": "expected a JSON object, got null"}), "")

        stub(gate, http=fake_http)
        res = hg.check_helper_malformed(gate)
        assert res.status == "PASS"
        assert res.detail.count("-> 400") == 4

    def test_a_closed_connection_is_reported_as_the_pre_fix_shape(self, tmp_path):
        gate = make_gate(tmp_path, allow_helper_post=True)
        stub(gate, http=lambda url, method, body: (None, "", "connection reset"))
        res = hg.check_helper_malformed(gate)
        assert res.status == "FAIL" and "helper outage" in res.detail


# ───────────────────────────── the local checks ─────────────────────────────

class TestLocalChecks:
    def test_type_gate_reports_the_canonical_verdict(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="Success: no issues found in 66 source files\nverdict: clean\n")
        assert hg.check_type_gate(gate).status == "PASS"

    def test_a_mypy_failure_is_a_FAIL_and_says_the_line(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, out="bot_core/sessions.py:12: error: missing return type  [no-any-return]\n"
                             "Found 1 error in 1 file (checked 66 source files)\n")
        res = hg.check_type_gate(gate)
        assert res.status == "FAIL" and "Found 1 error" in res.detail

    def test_a_missing_interpreter_tool_is_a_SKIP(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=127, err="command not found: x")
        assert hg.check_type_gate(gate).status == "SKIP"

    def test_lint_reports_its_last_line(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="All checks passed!")
        assert hg.check_lint(gate).status == "PASS"
        stub(gate, rc=1, out="F401 imported but unused\nFound 3 errors.")
        res = hg.check_lint(gate)
        assert res.status == "FAIL" and res.detail == "Found 3 errors."

    def test_lint_without_ruff_installed_says_so(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err="/usr/bin/python: No module named ruff")
        assert hg.check_lint(gate).status == "SKIP"

    def test_suite_counts_are_said_back(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="2388 passed, 14 skipped in 34.11s")
        res = hg.check_suite(gate)
        assert res.status == "PASS" and "2388 passed" in res.detail and "14 skipped" in res.detail

    def test_a_failing_suite_is_not_wrapped_in_optimism(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, out="2 failed, 2386 passed in 30s")
        res = hg.check_suite(gate)
        assert res.status == "FAIL" and "2 FAILED" in res.detail

    def test_rehearsals_are_re_run_and_their_tallies_collected(self, tmp_path):
        gate = make_gate(tmp_path)
        calls = stub(gate, out="17/17 checks passed")
        res = hg.check_rehearsals(gate)
        assert res.status == "PASS"
        assert res.detail.count("checks passed") == len(hg.REHEARSALS)
        assert all(any(rel in c for c in calls) for rel in hg.REHEARSALS), \
            "every rehearsal in the list has to actually be run"

    def test_a_rehearsal_that_fails_names_its_check(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, out="FAIL  the fill falls back to the SMALL hosted model — picked None\n"
                             "FAILED: the fill falls back to the SMALL hosted model\n"
                             "16/17 checks passed")
        res = hg.check_rehearsals(gate)
        assert res.status == "FAIL" and "SMALL hosted model" in res.detail

    def test_the_rehearsal_list_is_the_five_the_sweep_left(self):
        assert hg.REHEARSALS == (
            "scripts/qa_p5_session_rehearsal.py", "scripts/qa_p6_kb_index_rehearsal.py",
            "scripts/qa_p8_items_rehearsal.py", "scripts/qa_p10_main_rehearsal.py",
            "scripts/qa_p11_image_rehearsal.py",
        )
        for rel in hg.REHEARSALS:
            assert (ROOT / rel).is_file(), f"{rel} is listed but not in the repo"


# ─────────────────────── services: compose, helper, sidecars ───────────────────

class TestServiceChecks:
    def test_both_services_present_is_a_pass(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rows=[{"name": "humbelchat-bot", "service": "bot", "state": "running",
                          "health": "healthy"},
                         {"name": "humbelchat-gpu-switch", "service": "gpu-switch",
                          "state": "running", "health": "healthy"},
                         {"name": "humbelchat-embedder-llama", "service": "embedder-llama",
                          "state": "running", "health": ""}])
        res = hg.check_compose_services(gate)
        assert res.status == "PASS" and "embedder-llama" in res.detail

    def test_a_missing_bot_is_a_failure_naming_it(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rows=[{"name": "humbelchat-gpu-switch", "service": "gpu-switch",
                          "state": "running", "health": ""}])
        res = hg.check_compose_services(gate)
        assert res.status == "FAIL" and "humbelchat-bot" in res.detail

    def test_no_containers_is_a_skip_with_the_reason(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rows=[])
        res = hg.check_compose_services(gate)
        assert res.status == "SKIP" and "no containers reported" in res.detail

    def test_a_compose_that_errors_says_what_it_said(self, tmp_path):
        """'no containers' from a working daemon and 'no containers' from a daemon that refused the
        question are different situations, and a gate that prints the same sentence for both hides
        which one to fix."""
        gate = make_gate(tmp_path)
        stub(gate, rows=[], ps_exit=1, err="failed to connect to the docker API at npipe: ...")
        res = hg.check_compose_services(gate)
        assert res.status == "SKIP" and "exited 1" in res.detail and "docker API" in res.detail
        res = hg.check_compose_services(gate)
        assert res.status == "SKIP" and "no containers" in res.detail

    def test_unhealthy_is_said_with_the_switch_caveat_not_as_red(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rows=[{"name": "humbelchat-bot", "service": "bot", "state": "running",
                          "health": "healthy"},
                         {"name": "humbelchat-gpu-switch", "service": "gpu-switch",
                          "state": "running", "health": "unhealthy"}])
        res = hg.check_compose_services(gate)
        assert res.status == "INFO" and "cosmetic" in res.detail

    def test_helper_mode_in_rag_is_read_field_by_field(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, http=lambda url, method, body: (200, MODE_RAG, ""))
        res = hg.check_helper_mode(gate)
        assert res.status == "PASS"
        for part in ("mode=rag", "reranker=True", "embedder=True", "docker_ok=True"):
            assert part in res.detail

    def test_no_stack_is_a_boundary_SKIP_not_a_helper_outage(self, tmp_path):
        """A sandbox has no host containers. Reporting 'the helper is down' there is a lie that
        trains everyone to ignore the red."""
        gate = make_gate(tmp_path)
        stub(gate, rows=[])
        res = hg.check_helper_mode(gate)
        assert res.status == "SKIP" and "boundary" in res.detail and "not an outage" in res.detail

    def test_the_helper_url_honours_the_same_variable_the_cli_honours(self, tmp_path):
        gate = make_gate(tmp_path)
        assert gate.helper_url() == "http://127.0.0.1:8123/mode"

    def test_docker_ok_false_stops_everything_below_it(self, tmp_path):
        gate = make_gate(tmp_path)
        bad = json.dumps({"mode": "rag", "docker_ok": False, "rag": {}})
        stub(gate, http=lambda url, method, body: (200, bad, ""))
        res = hg.check_helper_mode(gate)
        assert res.status == "FAIL" and "docker.sock" in res.detail

    def test_image_mode_is_not_an_error(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, http=lambda url, method, body: (200, MODE_IMAGE, ""))
        assert hg.check_helper_mode(gate).status == "INFO"

    def test_the_helpers_own_studio_verdict_is_read_at_last(self, tmp_path):
        """2026-12-05: the helper's payload carried `image_status_error: true` (it could not reach
        Studio, so it REFUSED every image switch) and this row still printed PASS because mode=rag
        is all it read. The card really is in rag mode — it just can never leave it."""
        payload = json.dumps({"mode": "rag", "docker_ok": True, "image_status_error": True,
                              "rag": {"reranker_running": True, "embedder_running": True}})
        gate = make_gate(tmp_path)
        stub(gate, http=lambda url, method, body: (200, payload, ""))
        res = hg.check_helper_mode(gate)
        assert res.status == "FAIL", res.detail
        assert "REFUSES the image switch" in res.detail

    def test_a_helper_that_answers_with_prose_is_a_failure(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, http=lambda url, method, body: (200, "mode: rag (probably)", ""))
        res = hg.check_helper_mode(gate)
        assert res.status == "FAIL" and "no JSON" in res.detail

    def test_sidecars_are_probed_on_the_ports_compose_publishes(self, tmp_path):
        gate = make_gate(tmp_path)
        (tmp_path / "docker-compose.yml").write_text(
            "services:\n  reranker-llama:\n    ports:\n      - \"127.0.0.1:8090:8080\"\n"
            "  embedder-llama:\n    ports:\n      - \"127.0.0.1:8091:8080\"\n", encoding="utf-8")
        calls = stub(gate, http=lambda url, method, body: (
            200, MODE_RAG, "") if "mode" in url else (200, "ok", ""))
        res = hg.check_rag_sidecars(gate)
        assert res.status == "PASS", res.detail
        probed = [c[2] for c in calls if c[0] == "http"]
        assert any(":8090/health" in u for u in probed) and any(":8091/health" in u for u in probed)

    def test_sidecars_down_while_the_helper_says_rag_is_the_failure_that_matters(self, tmp_path):
        gate = make_gate(tmp_path)
        (tmp_path / "docker-compose.yml").write_text(
            "services:\n  reranker-llama:\n    ports:\n      - \"127.0.0.1:8090:8080\"\n"
            "  embedder-llama:\n    ports:\n      - \"127.0.0.1:8091:8080\"\n", encoding="utf-8")
        stub(gate, http=lambda url, method, body: (
            200, MODE_RAG, "") if "mode" in url else (None, "", "connection refused"))
        res = hg.check_rag_sidecars(gate)
        assert res.status == "FAIL" and "fails open" in res.detail

    def test_in_image_mode_the_sidecars_are_stopped_on_purpose(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, http=lambda url, method, body: (200, MODE_IMAGE, ""))
        res = hg.check_rag_sidecars(gate)
        assert res.status == "SKIP" and "BY DESIGN" in res.detail

    def test_sidecars_skip_when_the_mode_is_unknown_rather_than_double_failing(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, http=lambda url, method, body: (None, "", "connection refused"))
        res = hg.check_rag_sidecars(gate)
        assert res.status == "SKIP" and "mode is unknown" in res.detail

    def test_a_service_with_no_published_host_port_says_that(self, tmp_path):
        gate = make_gate(tmp_path)
        (tmp_path / "docker-compose.yml").write_text(
            "services:\n  reranker:\n    profiles: [\"tei-rerank\"]\n", encoding="utf-8")
        stub(gate, http=lambda url, method, body: (200, MODE_RAG, ""))
        res = hg.check_rag_sidecars(gate)
        assert res.status == "SKIP" and "compose network only" in res.detail

    def test_studio_identity_from_inside_the_container_is_the_pass(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out=STUDIO_PROBE_OK)
        res = hg.check_studio(gate)
        assert res.status == "PASS", res.detail
        assert "INSIDE the bot container" in res.detail, ("a probe on the HOST measures Docker's "
                                                          "NAT from the wrong side")

    def test_a_200_from_another_server_is_not_dressed_as_a_pass(self, tmp_path):
        """2026-12-05: SearXNG published the host port 8888 first, answered the bot's
        /v1/models with an HTML body, and the host-side probe still PASSed."""
        gate = make_gate(tmp_path)
        stub(gate, out=STUDIO_PROBE_SQUATTER)
        res = hg.check_studio(gate)
        assert res.status == "FAIL", res.detail
        assert "not an OpenAI model list" in res.detail

    def test_a_404_for_the_models_path_is_a_failure_not_an_opinion(self, tmp_path):
        """The live shape 2026-12-05: the bot container's host.docker.internal:8888 answered 404
        because a SearXNG container had published that host port. The bot cannot paint through it."""
        gate = make_gate(tmp_path)
        stub(gate, out="STUDIO_PROBE base http://studio.test:8888/v1 key_present True\n"
                       "STUDIO_PROBE models 404 body Not Found\n")
        res = hg.check_studio(gate)
        assert res.status == "FAIL" and "HTTP 404" in res.detail, res.detail

    def test_the_management_api_failing_means_it_is_not_studio(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out=STUDIO_PROBE_NO_STATUS)
        res = hg.check_studio(gate)
        assert res.status == "FAIL" and "not Studio" in res.detail, res.detail

    def test_studio_unreachable_from_the_container_is_a_failure(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out=STUDIO_PROBE_UNREACHABLE)
        res = hg.check_studio(gate)
        assert res.status == "FAIL" and "UNREACHABLE FROM THE BOT CONTAINER" in res.detail
        assert "publishing that host port" in res.detail, "name the usual cause: a squatted port"

    def test_no_IMAGE_INFER_URL_says_which_fallback_applies(self, tmp_path):
        gate = make_gate(tmp_path)
        gate.env.pop("IMAGE_INFER_URL")      # the real host .env may or may not carry it
        stub(gate)
        res = hg.check_studio(gate)
        assert res.status == "SKIP" and "INFER_URL" in res.detail


# ─────────────────────────────── the log checks ───────────────────────────────

class TestLogChecks:
    def test_quiet_on_a_healthy_system(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="index loaded\nserving 5944 chunks\n")
        assert hg.check_logs_quiet(gate).status == "PASS"

    @pytest.mark.parametrize("line", hg.QUIET_LINES_B)
    def test_each_of_the_four_lines_is_reported_as_information_about_this_machine(
            self, tmp_path, line):
        gate = make_gate(tmp_path)
        stub(gate, logs=f"INFO  starting\nWARNING {line} for 12 chunk(s) in Session 04.md\n")
        res = hg.check_logs_quiet(gate)
        assert res.status == "INFO" and line in res.detail

    def test_no_logs_is_a_skip_not_a_quiet_pass(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="")
        assert hg.check_logs_quiet(gate).status == "SKIP"

    def test_a_module_level_cycle_shape_is_caught(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="ImportError: cannot import name 'query_with_embeddings' from 'kb.retrievers'\n")
        res = hg.check_logs_import_shape(gate)
        assert res.status == "FAIL" and "module-level" in res.detail

    def test_an_empty_payload_that_became_a_type_error_is_named(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="TypeError: 'NoneType' object is not subscriptable\n")
        res = hg.check_logs_image_payload(gate)
        assert res.status == "FAIL" and "P11 §E6" in res.detail

    def test_the_word_nonetype_alone_is_not_the_shape(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="WARN NoneType passed to a formatter (handled)\n")
        assert hg.check_logs_image_payload(gate).status == "PASS"

    def test_a_traceback_fails_and_points_at_where_to_read(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="ERROR session write failed\nTraceback (most recent call last):\n  File x\n")
        res = hg.check_logs_tracebacks(gate)
        assert res.status == "FAIL" and "docker compose logs bot" in res.detail

    def test_an_acknowledged_traceback_is_printed_not_hidden(self, tmp_path):
        gate = make_gate(tmp_path, expected_tracebacks=("known-benign teardown",))
        stub(gate, logs="Traceback (most recent call last): known-benign teardown\n")
        assert hg.check_logs_tracebacks(gate).status == "PASS"

    def test_clean_shutdown_is_the_shape_of_the_fix(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="Closing the shared embeddings client\nBot shutdown complete\n")
        res = hg.check_logs_shutdown(gate)
        assert res.status == "PASS" and "absent is the shape" in res.detail

    def test_a_close_failure_is_a_failure(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="Closing the shared embeddings client failed: ConnectionError\n")
        assert hg.check_logs_shutdown(gate).status == "FAIL"

    def test_no_shutdown_in_the_window_wants_the_restart_flag(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="serving 5944 chunks\n")
        res = hg.check_logs_shutdown(gate)
        assert res.status == "SKIP" and "--allow-restart" in res.detail

    def test_fill_counts_come_from_the_running_bots_own_numbers(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs=f"{FILL_WINDOW}\nother\n{FILL_WINDOW_ADVANCED}\n")
        res = hg.check_logs_fill_counts(gate)
        assert res.status == "PASS" and "coverage 5734 -> 5754" in res.detail

    def test_legacy_anchor_log_reports_rather_than_verdicts(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, logs="WARN Visual Anchor 'Boss Frey' is in the legacy single-paragraph form\n")
        res = hg.check_legacy_anchor_log(gate)
        assert res.status == "INFO" and "1 announcement line" in res.detail


# ───────────────────────── container probes (real vault, real discord.py) ─────────────────────────

class TestContainerProbes:
    def test_perms_table_clean_reads_back_the_count(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="CHECKS: 8 not a real discord.Permissions attribute: []\n")
        res = hg.check_perms_table(gate)
        assert res.status == "PASS" and "8 CHECKS" in res.detail

    def test_a_typo_in_the_table_is_said_with_why_it_is_invisible(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="CHECKS: 8 not a real discord.Permissions attribute: ['send_messagse']\n")
        res = hg.check_perms_table(gate)
        assert res.status == "FAIL" and "send_messagse" in res.detail and "getattr" in res.detail

    def test_a_container_that_is_not_running_is_a_skip(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err="service \"bot\" is not running")
        assert hg.check_perms_table(gate).status == "SKIP"

    def test_all_typed_anchors_is_the_clean_answer(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="anchors: 9 | legacy (single-paragraph): 0\n")
        assert hg.check_anchor_shape(gate).status == "PASS"

    def test_a_legacy_anchor_that_splits_into_one_clause_is_the_incident_shape(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="anchors: 9 | legacy (single-paragraph): 1\n"
                       "  Old Bridge: 1 clause(s); negated: ['no lanterns']\n")
        res = hg.check_anchor_shape(gate)
        assert res.status == "FAIL" and "Old Bridge" in res.detail and "character by character" in res.detail

    def test_legacy_anchors_that_split_properly_are_a_to_do_list_not_a_failure(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out="anchors: 9 | legacy (single-paragraph): 2\n"
                       "  Boss Frey: 7 clause(s); negated: none\n"
                       "  Marvin: 5 clause(s); negated: none\n")
        res = hg.check_anchor_shape(gate)
        assert res.status == "INFO" and "should be typed" in res.detail

    def test_the_probes_import_the_production_names_the_checkpoint_doc_names(self):
        """A probe that imports the wrong name is a green SKIP forever. These are the real ones."""
        assert "from bot_core.perms_report import CHECKS" in hg._PROBE_PERMS
        assert "from bot_core.images import _load_anchors" in hg._PROBE_ANCHORS
        assert "from bot_core.image_prompt import _split, has_negation" in hg._PROBE_ANCHORS

        from bot_core.images import _load_anchors  # noqa: F401
        from bot_core.image_prompt import _split, has_negation  # noqa: F401
        from bot_core.perms_report import CHECKS  # noqa: F401
        assert _split("a; b") and has_negation("no lanterns") and CHECKS


# ───────────────────────────── how a run behaves ─────────────────────────────

class TestARun:
    def test_a_check_that_raises_degrades_to_a_skip_with_the_exception_named(self, tmp_path, monkeypatch):
        gate = make_gate(tmp_path)

        def explode(_g):
            raise RuntimeError("the helper socket hung")

        monkeypatch.setattr(hg, "CHECKS", (hg.Check("explode", "test", explode),))
        results = hg.run_checks(gate)
        assert results[0].status == "SKIP" and "RuntimeError: the helper socket hung" in results[0].detail

    def test_a_refusal_inside_a_check_is_a_skip_not_a_crash(self, tmp_path, monkeypatch):
        gate = make_gate(tmp_path)

        def wants_a_restart(_g):
            hg._refuse_mutating_docker(["docker", "compose", "up", "-d", "bot"], hg.Options())
            return hg.Result("never", "PASS")

        monkeypatch.setattr(hg, "CHECKS", (hg.Check("needs_up", "test", wants_a_restart),))
        results = hg.run_checks(gate)
        assert results[0].status == "SKIP" and "--allow-restart" in results[0].detail

    def test_fast_skips_the_suite_and_says_why(self, tmp_path, monkeypatch):
        gate = make_gate(tmp_path)
        monkeypatch.setattr(hg, "CHECKS", (hg.Check("suite", "gate", lambda g: hg.Result("suite", "PASS")),))
        results = hg.run_checks(gate, with_suite=False)
        assert results[0].status == "SKIP" and "--fast" in results[0].detail

    def test_only_selects_checks_by_name(self, tmp_path, monkeypatch):
        gate = make_gate(tmp_path)
        monkeypatch.setattr(hg, "CHECKS", (
            hg.Check("a", "x", lambda g: hg.Result("a", "PASS")),
            hg.Check("b", "x", lambda g: hg.Result("b", "PASS")),
        ))
        assert [r.name for r in hg.run_checks(gate, ["b"])] == ["b"]

    def test_exit_code_is_red_only_for_a_failure(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(hg, "CHECKS", (hg.Check("skipped", "x",
                                                   lambda g: hg.Result("skipped", "SKIP", "no docker")),))
        assert hg.main(["--json"]) == 0
        assert json.loads(capsys.readouterr().out)[0]["status"] == "SKIP"

        monkeypatch.setattr(hg, "CHECKS", (hg.Check("broken", "x",
                                                   lambda g: hg.Result("broken", "FAIL", "boom")),))
        assert hg.main(["--json"]) == 1

    def test_a_human_run_prints_the_needs_a_person_list(self, monkeypatch, capsys):
        monkeypatch.setattr(hg, "CHECKS", (hg.Check("a", "x", lambda g: hg.Result("a", "PASS")),))
        hg.main([])
        out = capsys.readouterr().out
        assert "NEEDS A PERSON" in out and "does not cover these" in out
        assert "A SKIP is this sandbox-or-host boundary" in out

    def test_tally_counts_every_status(self):
        counts = hg.tally([hg.Result("a", "PASS"), hg.Result("b", "FAIL"),
                           hg.Result("c", "SKIP"), hg.Result("d", "INFO")])
        assert counts == {"PASS": 1, "FAIL": 1, "SKIP": 1, "INFO": 1}


class TestWhatARunSaysAboutItself:
    """The failure this kit can produce that looks like success: a run that measured nothing and
    returned 0. Every line here is about making that visible on the screen."""

    def _main(self, monkeypatch, capsys, statuses, argv):
        monkeypatch.setattr(hg, "CHECKS", tuple(
            hg.Check(n, "x", lambda g, n=n, s=st: hg.Result(n, s, "fixture reason"))
            for n, st in statuses))
        code = hg.main(argv)
        out = capsys.readouterr()
        return code, out.out, out.err

    def test_the_banner_says_what_interpreter_and_how_long(self, monkeypatch, capsys):
        _code, out, _err = self._main(monkeypatch, capsys, [("type_gate", "PASS")], [])
        assert "python 3." in out and "wall " in out and "repo " in out
        assert "(0." in out, "a per-check cost should be printed: 'instant' has to be data, not vibes"

    def test_a_run_that_measured_nothing_says_HOLLOW_RUN(self, monkeypatch, capsys):
        _code, out, _err = self._main(monkeypatch, capsys,
                                      [("type_gate", "SKIP"), ("helper_mode", "SKIP"),
                                       ("logs_quiet", "SKIP")], [])
        assert "HOLLOW RUN: 0 of 3 checks measured anything" in out
        assert "not a pass and not a failure" in out

    def test_local_checks_all_skipping_points_at_the_venv(self, monkeypatch, capsys):
        """type_gate / lint / suite / rehearsals all SKIPping has one common cause: this python is
        not the repo's .venv. The gate now says the cause, not just the fact."""
        _code, out, _err = self._main(monkeypatch, capsys,
                                      [(n, "SKIP") for n in hg.LOCAL_CHECKS] + [("helper_mode", "PASS")],
                                      [])
        assert "every local check SKIPped" in out and "mypy / ruff / pytest" in out
        assert "HOLLOW RUN" not in out, "a service passed: it is a partial run, not an empty one"

    def test_an_interpreter_that_is_not_the_shipped_one_is_named(self, monkeypatch, capsys):
        monkeypatch.setattr(hg, "TARGET_PYTHON", (3, 99))
        _code, out, _err = self._main(monkeypatch, capsys, [("type_gate", "PASS")], [])
        assert "is not the deployment's 3.99" in out and "python:3.12-slim" in out

    def test_the_shipped_interpreter_gets_no_warning(self, monkeypatch, capsys):
        monkeypatch.setattr(hg, "TARGET_PYTHON", sys.version_info[:2])
        _code, out, _err = self._main(monkeypatch, capsys, [("type_gate", "PASS")], [])
        assert "not the deployment's" not in out

    def test_json_keeps_stdout_machine_readable_and_the_banner_goes_to_stderr(self, monkeypatch, capsys):
        """`--json > gate.json` must not be a silent terminal: the file gets the rows, the screen
        gets the interpreter, the wall time and the tally."""
        code, out, err = self._main(monkeypatch, capsys, [("type_gate", "PASS"), ("helper_mode", "SKIP")],
                                    ["--json"])
        rows = json.loads(out)                     # stdout parses, cleanly
        assert [r["name"] for r in rows] == ["type_gate", "helper_mode"]
        assert code == 0
        assert "wall " in err and "PASS 1" in err and "SKIP 1" in err

    def test_each_check_carries_a_measured_cost(self, monkeypatch):
        import time as _t

        def slow(_g):
            _t.sleep(0.05)
            return hg.Result("slow", "PASS")

        monkeypatch.setattr(hg, "CHECKS", (hg.Check("slow", "x", slow),))
        res = hg.run_checks(hg.Gate(hg.Options(), root=pathlib.Path(".")))
        assert res[0].secs > 0.04, "no measurement, no 'instant' detection"

    def test_verbose_echoes_every_subprocess_it_ran(self, tmp_path, capsys):
        gate = make_gate(tmp_path, verbose=True)
        stub(gate, out="All checks passed!")
        hg.check_lint(gate)
        err = capsys.readouterr().err
        assert "$ " in err and "exit 0" in err and "in 0." in err

    def test_without_verbose_the_gate_stays_quiet(self, tmp_path, capsys):
        gate = make_gate(tmp_path)
        stub(gate, out="All checks passed!")
        hg.check_lint(gate)
        assert capsys.readouterr().err == ""

    def test_a_contaminated_venv_is_named_by_the_banner(self, tmp_path, monkeypatch, capsys):
        """What actually happened on the host 2026-12-02: `.venv` held a Windows venv AND a Unix one,
        `\\.venv\\Scripts\\python.exe -V` printed NOTHING, and a gate run looked like it had finished
        instantly. The banner has to describe the folder, because the launcher itself says nothing."""
        venv = tmp_path / ".venv"
        (venv / "Scripts").mkdir(parents=True)
        (venv / "Scripts" / "python.exe").write_bytes(b"MZ")
        (venv / "bin").mkdir()
        gone = tmp_path / "not-here" / "python3.12"
        (venv / "bin" / "python").symlink_to(gone)
        notes = hg._venv_notes(tmp_path, str(venv / "Scripts" / "python.exe"))
        joined = "\n".join(notes)
        assert "TWO venv layouts" in joined and "bin/" in joined
        assert "does not exist on this machine" in joined and "not-here" in joined
        assert "Remove-Item" in joined, "the note has to end in the command that fixes it"

    def test_a_healthy_windows_venv_prints_no_venv_warning(self, tmp_path):
        venv = tmp_path / ".venv"
        (venv / "Scripts").mkdir(parents=True)
        exe = venv / "Scripts" / "python.exe"
        exe.write_bytes(b"MZ")
        joined = "\n".join(hg._venv_notes(tmp_path, str(exe)))
        assert "WARN" not in joined and "TWO venv layouts" not in joined

    def test_running_outside_the_venv_says_so(self, tmp_path):
        venv = tmp_path / ".venv"
        (venv / "Scripts").mkdir(parents=True)
        (venv / "Scripts" / "python.exe").write_bytes(b"MZ")
        joined = "\n".join(hg._venv_notes(tmp_path, str(tmp_path / "py-3.12.exe")))
        assert "this run is NOT .venv's python" in joined

    def test_a_unix_layout_venv_on_a_windows_host_is_flagged(self, tmp_path):
        venv = tmp_path / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("#!/bin/sh\n")
        joined = "\n".join(hg._venv_notes(tmp_path, str(tmp_path / "python.exe")))
        assert "Unix-layout venv" in joined and "no Scripts/python.exe" in joined

    def test_pyvenv_cfg_that_disagrees_with_the_interpreter_inside_it_is_named(self, tmp_path):
        venv = tmp_path / ".venv"
        (venv / "Scripts").mkdir(parents=True)
        exe = venv / "Scripts" / "python.exe"
        exe.write_bytes(b"MZ")
        (venv / "pyvenv.cfg").write_text("home = C:/elsewhere\nversion_info = 3.99.1\n",
                                         encoding="utf-8")
        joined = "\n".join(hg._venv_notes(tmp_path, str(exe)))
        assert "pyvenv.cfg says version_info 3.99" in joined

    def test_no_venv_at_all_is_said_plainly(self, tmp_path):
        joined = "\n".join(hg._venv_notes(tmp_path, str(tmp_path / "python.exe")))
        assert "no .venv in this repo" in joined

    def test_the_venv_notes_reach_the_console_banner(self, tmp_path, monkeypatch, capsys):
        (tmp_path / ".venv" / "bin").mkdir(parents=True)
        monkeypatch.setattr(hg, "CHECKS", (hg.Check("type_gate", "x",
                                                   lambda g: hg.Result("type_gate", "PASS", "fixture")),))
        monkeypatch.setattr(hg, "ROOT", tmp_path)
        hg.main([])
        assert "no Scripts/python.exe" in capsys.readouterr().out

    def test_the_gate_runs_its_subprocesses_at_the_repo_root(self, tmp_path):
        r"""`docker compose` answers about the compose file in its WORKING directory. Running the
        gate from C:\Users\Tobias must still measure THIS repo's stack, so the seam sets cwd."""
        gate = make_gate(tmp_path)
        seen: list[str] = []
        real = subprocess.run

        def spy(cmd, **kw):
            seen.append(kw["cwd"])
            return real(["true"], capture_output=True, text=True, timeout=10)

        subprocess.run = spy  # type: ignore[assignment]
        try:
            gate.run(["docker", "compose", "ps"])
        finally:
            subprocess.run = real  # type: ignore[assignment]
        assert seen == [str(tmp_path)]


class TestTheSourceOfTheGateIsClean:
    def test_compiling_the_gate_emits_no_syntax_warning(self):
        """The docstring carries Windows paths (`C:\\Repos`). A non-raw docstring turns `\\R` into a
        SyntaxWarning printed on EVERY run — the first version of this file did exactly that, and a
        gate that opens with a warning looks broken even when it is not."""
        import warnings
        source = (ROOT / "scripts" / "host_gate.py").read_text(encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(source, "scripts/host_gate.py", "exec", dont_inherit=True)

    def test_the_docstring_tells_a_windows_reader_which_interpreter_to_use(self):
        import ast
        doc = ast.get_docstring(ast.parse(
            (ROOT / "scripts" / "host_gate.py").read_text(encoding="utf-8")))
        assert doc and ".venv" in doc and "python:3.12-slim" in doc
        assert "HOLLOW RUN" in doc, "the doc must say what an instant run means"

    def test_the_skill_gives_the_windows_recipe(self):
        skill = (ROOT / ".agents" / "skills" / "live-checkpoints" / "SKILL.md").read_text(encoding="utf-8")
        assert r".\.venv\Scripts\python.exe" in skill
        assert "HOLLOW RUN" in skill and "Get-Command python" in skill


# ───────────────────── the registry: every check answers a real section ─────────────────────

class TestTheRegistry:
    def test_every_check_names_what_it_answers(self):
        assert hg.CHECKS, "the gate has no checks — the whole script is decoration"
        names = [c.name for c in hg.CHECKS]
        assert len(names) == len(set(names)), f"duplicate check names: {names}"
        for chk in hg.CHECKS:
            assert chk.doc, f"{chk.name} answers nothing"
            assert callable(chk.fn)

    def test_every_doc_reference_names_a_file_that_exists(self):
        """The gate is a pointer into the checkpoint docs. A pointer at a deleted doc is a lie."""
        refs = {chk.doc for chk in hg.CHECKS} | {doc for _label, doc in hg.NEEDS_A_PERSON}
        missing: list[str] = []
        for ref in refs:
            for name in ref.replace("–", " ").split():
                if name.endswith("_checkpoint") or name.endswith(".md"):
                    stem = name[:-3] if name.endswith(".md") else name
                    # A reference with a path in it (docs/e2e-testing.md) is repo-root relative;
                    # AGENTS.md lives at the root; everything else is a quality doc.
                    if "/" in name:
                        where = ROOT / name
                    else:
                        where = ROOT / name if name == "AGENTS.md" else QUALITY_DOCS / f"{stem}.md"
                    if not where.is_file():
                        missing.append(f"{ref} -> {stem}.md")
        assert not missing, f"checks point at docs that are not in the repo: {missing}"

    def test_the_need_a_person_list_covers_the_checks_no_terminal_can_run(self):
        """Five of the sweep's live checks are about what a human SEES in Discord. If this list
        shrinks, a green host run starts meaning something it does not."""
        text = " ".join(label for label, _doc in hg.NEEDS_A_PERSON).lower()
        for topic in ("end_session", "fence", "ocr", "ephemeral", "typing", "image", "perms",
                      "reminder"):
            assert topic in text, f"the human half no longer mentions {topic}"
        assert len(hg.NEEDS_A_PERSON) >= 8

    def test_the_quiet_lines_are_the_four_the_fixes_added(self):
        """P14 §B added exactly these log lines. Renaming one in production without renaming it
        here turns a quiet-on-healthy check permanently green."""
        sources = {
            "kb/index.py": ("unreadable embedding blob", "could not re-chunk the file"),
            "kb/vector_db.py": ("numpy ranking failed",),
            "utils/typing_loop.py": ("typing indicator send failed",),
        }
        for rel, needles in sources.items():
            text = (ROOT / rel).read_text(encoding="utf-8")
            for needle in needles:
                assert needle in text, f"{needle} is no longer said in {rel} — update the gate"
        assert set(hg.QUIET_LINES_B) == {n for needles in sources.values() for n in needles}

    def test_the_script_is_omitted_from_coverage_by_name(self):
        """scripts/host_gate.py drives production over subprocesses: sweeping it would report 0 %
        for a module this file tests in-process. It must be NAMED, not wildcard-omitted."""
        import tomllib
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        omits = cfg["tool"]["coverage"]["run"]["omit"]
        assert "scripts/host_gate.py" in omits, "name it in [tool.coverage.run] omit"


class TestWhatAMissingToolLooksLike:
    """P17 §1/§2 — the host's first run (2026-12-02) reported `type_gate FAIL "verdict: 1 error(s)"`
    and `suite FAIL "0 passed"` on an interpreter that had **no mypy and no pytest installed**. Both
    were the wrapper mistaking a tool's failure-to-start for a measurement of the code. A missing tool
    is a boundary: it is reported as SKIP with the install command in the reason, exactly like a
    sandbox that cannot see Docker.
    """

    def test_type_gate_skips_when_the_wrapper_says_there_is_no_mypy(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=hg.TYPE_GATE_NO_TOOL,
             out="verdict: mypy is not installed in this interpreter — `pip install -e .[dev]\"")
        res = hg.check_type_gate(gate)
        assert res.status == "SKIP", res.detail
        assert "not installed" in res.detail and ".[dev]" in res.detail

    def test_type_gate_skips_on_the_raw_no_module_named_shape(self, tmp_path):
        """Also without the wrapper: a bare `python -m mypy` failing this way is not a type error."""
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err="/usr/local/bin/python3.12: No module named mypy")
        res = hg.check_type_gate(gate)
        assert res.status == "SKIP" and "not installed" in res.detail

    def test_the_number_a_failing_type_gate_prints_is_the_number_mypy_found(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, out="main.py:761: error: No overload variant  [call-overload]\n"
                             "Found 1 error in 1 file (checked 66 source files)\nverdict: 1 error(s)")
        res = hg.check_type_gate(gate)
        assert res.status == "FAIL" and res.detail == "verdict: 1 error(s)", res.detail

    def test_a_suite_with_no_pytest_is_not_reported_as_zero_tests(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err="/usr/local/bin/python3.12: No module named pytest")
        res = hg.check_suite(gate)
        assert res.status == "SKIP", res.detail
        assert "not installed" in res.detail and "not a failed suite" in res.detail

    def test_a_suite_that_reported_no_counts_says_what_it_printed(self, tmp_path):
        """Inventing "0 passed" for a collection crash reads like a suite that ran and lost."""
        gate = make_gate(tmp_path)
        stub(gate, rc=2, out="ERROR tests/test_x.py - ImportError while importing test module\n"
                             "no tests ran in 0.04s")
        res = hg.check_suite(gate)
        assert res.status == "FAIL"
        assert "ImportError" in res.detail, res.detail

    def test_a_rehearsal_failure_carries_the_reason_not_just_an_exit_code(self, tmp_path):
        """Five `exit 1`s in one line told the reader nothing; the p5 cause was a WinError 5 three
        lines above the exit. The last thing a script printed is carried out now."""
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err="Traceback (most recent call last):\n"
                             "  File \"scripts/qa_p5_session_rehearsal.py\", line 31, in <module>\n"
                             "    shutil.rmtree(ROOT)\n"
                             "PermissionError: [WinError 5] Access is denied: "
                             "'C:/tmp/p5/install/humblewood.git/objects/09/903581ad'")
        res = hg.check_rehearsals(gate)
        assert res.status == "FAIL"
        assert "WinError 5" in res.detail, res.detail

    def test_a_rehearsal_that_cannot_import_the_project_names_the_environment(self, tmp_path):
        """Not a broken rehearsal: the interpreter cannot import the repo at all. That is the same
        boundary as `suite`, and it has to be said as one."""
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err="ModuleNotFoundError: No module named 'discord'")
        res = hg.check_rehearsals(gate)
        assert res.status == "FAIL" and "dependencies" in res.detail, res.detail

    def test_the_two_wrappers_agree_on_what_no_tool_means(self):
        """`host_gate` reads `type_gate`'s status, so "no tool here" has to be one number."""
        import scripts.type_gate as tg
        assert hg.TYPE_GATE_NO_TOOL == tg.NO_TOOL_EXIT


class TestTheDevToolsProbe:
    """P17 §1/§2: a missing mypy reached the host's reader as `type_gate FAIL`, a missing pytest as
    `suite FAIL — 0 passed`, and nothing connected them. The gate now asks its own interpreter first."""

    def test_the_probe_runs_before_anything_that_needs_the_tools(self):
        """Otherwise the reader sees three consequences and has to find the cause themselves, which is
        exactly what happened on 2026-12-02."""
        assert hg.CHECKS[0].name == "dev_tools"
        assert "dev_tools" in hg.LOCAL_CHECKS, "it measures this interpreter, like the checks it explains"

    def test_a_missing_tool_is_named_with_the_line_that_installs_it(self):
        probe = lambda m: None if m in ("mypy", "pytest") else object()  # noqa: E731
        r = hg.check_dev_tools(hg.Gate(hg.Options()), probe=probe)
        assert r.status == "SKIP"
        # The named list is the whole sentence's subject: exactly the tools this interpreter lacks.
        assert r.detail.startswith("mypy, pytest not importable"), r.detail
        assert "pip install -e .[dev]" in r.detail
        assert "requirements.txt installs the runtime set only" in r.detail, \
            "the reason a venv built from requirements.txt cannot run the static half"
        for pin in ("2.3.1", "9.1.1", "0.16.8"):
            assert pin in r.detail, "the versions the sweep measured with are part of the instruction"

    def test_an_interpreter_that_has_them_says_so(self):
        probe = lambda m: object()  # noqa: E731
        r = hg.check_dev_tools(hg.Gate(hg.Options()), probe=probe)
        assert r.status == "PASS"

    def test_the_pinned_trio_it_probes_is_the_one_pyproject_declares(self):
        """A probe that checks for the wrong names would PASS on a machine that cannot run the gate."""
        import tomllib
        root = pathlib.Path(__file__).resolve().parents[1]
        with open(root / "pyproject.toml", "rb") as fh:
            py = tomllib.load(fh)
        declared = {s.split("==")[0] for s in py["project"]["optional-dependencies"]["dev"]}
        assert set(hg.DEV_TOOLS) <= declared, hg.DEV_TOOLS
        assert hg.DEV_TOOLS == ("mypy", "pytest", "ruff")


# ─────────────────── the Studio credential (P17 §8, from the host's HTTP 401) ───────────────────

class TestTheStudioCredential:
    """`gate.json` (2026-12-02) reported `studio INFO — HTTP 401`. That single number meant two
    different things and the gate could not tell them apart: "Studio wants a key .env does not set"
    (a config gap) and "Studio rejects the key the bot has" (a broken /image). The probe sends the
    same header `bot_core/image_backend.py` sends and reports which var it came from."""

    def test_a_401_with_no_key_in_env_names_the_var_that_fixes_it(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, out=STUDIO_PROBE_401_NO_KEY)
        res = hg.check_studio(gate)
        assert res.status == "INFO"
        assert "INFER_API_KEY is empty in .env" in res.detail, res.detail

    def test_a_401_WITH_the_key_sent_is_a_failure_because_the_card_refuses_the_bot(self, tmp_path):
        gate = make_gate(tmp_path, env_extra="IMAGE_INFER_API_KEY=secret-studio-key\n")
        stub(gate, out=STUDIO_PROBE_401_WITH_KEY)
        res = hg.check_studio(gate)
        assert res.status == "FAIL", "reachable is not usable: the helper's switch would die here"
        assert "IMAGE_INFER_API_KEY was sent" in res.detail and "rejects the credential" in res.detail
        assert "secret-studio-key" not in res.detail, "the gate reports a credential, never prints one"

    def test_a_pass_says_whether_it_was_authenticated(self, tmp_path):
        gate = make_gate(tmp_path, env_extra="IMAGE_INFER_API_KEY=k\n")
        stub(gate, out=STUDIO_PROBE_OK)
        assert "with the key from IMAGE_INFER_API_KEY" in hg.check_studio(gate).detail

    def test_the_key_lookup_is_the_one_config_settings_uses(self):
        """IMAGE_INFER_API_KEY, else INFER_API_KEY. A gate that probes with a different credential
        proves nothing about the bot's own calls."""
        assert hg._studio_key({"IMAGE_INFER_API_KEY": "a", "INFER_API_KEY": "b"}) == "a"
        assert hg._studio_key({"INFER_API_KEY": "b"}) == "b"
        assert hg._studio_key({}) == ""

    def test_an_empty_IMAGE_INFER_API_KEY_falls_back_and_names_the_right_var(self, tmp_path):
        gate = make_gate(tmp_path, env_extra="IMAGE_INFER_API_KEY=\nINFER_API_KEY=chat-key\n")
        stub(gate, out=STUDIO_PROBE_401_WITH_KEY)
        res = hg.check_studio(gate)
        assert res.status == "FAIL" and "INFER_API_KEY was sent" in res.detail, res.detail

    def test_the_probe_parses_its_own_lines(self):
        probe = hg.parse_studio_probe(STUDIO_PROBE_OK)
        assert probe["base"] == "http://studio.test:8888/v1"
        assert probe["key_present"] is True
        assert probe["models"]["code"] == 200 and '"data"' in probe["models"]["body"]
        assert probe["status"]["code"] == 200 and '"loaded"' in probe["status"]["body"]
        empty = hg.parse_studio_probe("nothing useful")
        assert empty["models"] is None and empty["status"] is None
        assert hg.judge_studio_probe(empty, "IMAGE_INFER_API_KEY")[0] == "SKIP"

    def test_no_container_to_probe_is_a_skip_not_a_verdict(self, tmp_path):
        gate = make_gate(tmp_path)
        stub(gate, rc=1, err='service "bot" is not running')
        res = hg.check_studio(gate)
        assert res.status == "SKIP" and "cannot exec into the bot container" in res.detail


class TestTheGateCanReportOnAWindowsConsole:
    """The host run of 2026-12-03 measured 21 checks and then died printing them:

        File "…\\scripts\\host_gate.py", line 1201, in main
            print(r.line(timing=True))
        UnicodeEncodeError: 'charmap' codec can't encode character '\\ufffd' in position 346

    The character was the gate's own doing: `Gate.run` decoded a rehearsal's cp1252 output with
    `errors="replace"`, so the replacement char travelled from a subprocess into a Result detail and
    into a `print` on a console whose code page has no such character. A gate that measures a machine
    and cannot report it is worse than no gate, and the failure is invisible anywhere the console
    happens to be UTF-8 — which is every run this kit was written and tested on.
    """

    def test_undecodable_child_output_arrives_as_an_escape(self, tmp_path):
        gate = make_gate(tmp_path)
        rc, out, _err = gate.run([sys.executable, "-c",
                                  "import sys; sys.stdout.buffer.write(b'qa_p5 said caf\\xe9 here')"])
        assert rc == 0
        assert "\ufffd" not in out, ("U+FFFD is the character that killed the print on cp1252; an "
                                     "undecodable byte has to arrive as something the console can write")
        assert "qa_p5 said" in out and "re" in out, out
        assert "\\xe9" in out, f"the byte should be visible as an escape, not hidden: {out!r}"

    def test_the_children_are_told_to_write_utf8(self, tmp_path):
        """Half the fix is upstream: python children answering in the legacy code page is what produced
        the undecodable bytes in the first place."""
        gate = make_gate(tmp_path)
        rc, out, err = gate.run([sys.executable, "-c",
                                 "import os; print(os.environ['PYTHONUTF8'], os.environ['PYTHONIOENCODING'])"])
        assert rc == 0, err
        assert out.strip() == "1 utf-8"

    def test_emit_writes_through_a_console_that_refused_the_character(self):
        buf = io.BytesIO()
        stream = io.TextIOWrapper(buf, encoding="cp1252", errors="strict")
        hg._emit(stream, "  FAIL   rehearsals  — qa_p5 said caf\ufffd here")
        raw = buf.getvalue()
        assert raw, "the fallback has to actually write something"
        assert b"qa_p5 said caf" in raw and b"\\ufffd" in raw, raw
        assert b"here" in raw

    def test_a_strict_console_does_not_kill_the_run(self, tmp_path, monkeypatch):
        """`reconfigure(errors=...)` is the first fix and a normal TextIOWrapper has it. This stream has
        neither `reconfigure` nor a lenient encoder, which is the shape that crashed the host run — and
        the run still has to finish and exit on its measurements."""
        class Cp1252:
            encoding = "cp1252"

            def __init__(self) -> None:
                self.buffer = io.BytesIO()

            def write(self, s: str) -> None:
                self.buffer.write(s.encode(self.encoding, "strict"))

            def flush(self) -> None:
                pass

        out, err = Cp1252(), Cp1252()
        monkeypatch.setattr(hg.sys, "stdout", out)
        monkeypatch.setattr(hg.sys, "stderr", err)
        monkeypatch.setattr(hg, "CHECKS", (hg.Check("rehearsals", "P17 §2", lambda g: hg.Result(
            "rehearsals", "FAIL", "qa_p5 said caf\ufffd here")),))
        assert hg.main(["--fast"]) == 1, "the exit code still answers the measurement, not the print"
        raw = out.buffer.getvalue()
        assert b"FAIL   rehearsals" in raw and b"qa_p5 said caf\\ufffd here" in raw, raw
        assert b"NEEDS A PERSON" in raw, "the human half still gets said"

    def test_the_suite_bound_is_the_knob(self, tmp_path):
        """45 minutes of nothing is what a default that nobody can see bought on 2026-12-03."""
        gate = make_gate(tmp_path, suite_timeout=42)
        seen: list[int] = []
        gate.run = lambda argv, *, timeout: (seen.append(timeout), 0, "2388 passed", "")[1:]
        res = hg.check_suite(gate)
        assert res.status == "PASS" and seen == [42]
        assert hg.Options().suite_timeout == 3600, "the default stays generous; the knob is the point"
        assert hg._parser().parse_args(["--suite-timeout", "60"]).suite_timeout == 60
