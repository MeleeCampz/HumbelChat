"""Pipeline v2, step 3 — `scripts/image_replay.py`.

The replay is the harness every later prompt-shape change is inspected with, so two properties
matter more than its formatting:

1. it must read BOTH record shapes (the product JSONL and the step-1 baseline file);
2. it must re-render through the SAME seam the live path uses (`images.compose_from_plan`) —
   a replay that rebuilds the composer call by hand measures a different function than the one
   that paints, which is the divergence this rewrite exists to remove.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.image_replay as replay  # noqa: E402
from bot_core import images, prompt_profile  # noqa: E402


def _profile(style: str = "A painted storybook scene.") -> prompt_profile.Profile:
    return prompt_profile.Profile(
        style=style, world_rule="", negative_prompt="", party_sheet="",
        base_chars=1100, chars_per_figure=420, max_chars=3600, foreground_figures=4,
        source="<test>", min_figure_chars=300, frame_split_at=0, warnings=())


PLAN = {"scene": "On an old bridge, Seta Onix draws her bow.",
        "figures": [{"name": "Seta Onix", "pose": "drawing her bow"}],
        "entities": [], "lighting": "dusk", "palette": "", "mood": ""}


def _write(tmp_path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    return path


class TestReadingBothRecordShapes:
    def test_product_records_merge_their_two_stages(self, tmp_path):
        rid = "abc123"
        rows = [
            {"request_id": rid, "stage": "rewrite", "request": "a bridge", "plan": PLAN,
             "prompt": "OLD", "findings": [{"code": "figure_thin_line"}], "block_chars": [5]},
            {"request_id": rid, "stage": "paint", "request": "a bridge", "plan": PLAN,
             "prompt": "OLD", "paint": {"bytes": 10}},
        ]
        loaded = replay.load_records(_write(tmp_path, rows))
        assert len(loaded) == 1
        rec = loaded[0]
        assert rec["id"] == rid and rec["old_prompt"] == "OLD"
        assert rec["plan"]["scene"].startswith("On an old bridge")

    def test_the_refined_plan_is_the_one_replayed(self, tmp_path):
        rows = [{"request_id": "r", "stage": "rewrite", "request": "x",
                 "plan": {"scene": "first"}, "refined_plan": {"scene": "refined"},
                 "prompt": "P"}]
        assert replay.load_records(_write(tmp_path, rows))[0]["plan"] == {"scene": "refined"}

    def test_the_step1_baseline_shape_is_read(self, tmp_path):
        rows = [{
            "id": "01_party_bridge", "request": "the party on a bridge", "prompt": "PAINTED",
            "composes": [
                {"plan": {"scene": "first"}, "result": {"prompt": "FIRST", "findings": [],
                                                        "block_chars": [1], "figures": 1}},
                {"plan": PLAN, "result": {"prompt": "PAINTED",
                                          "findings": [{"code": "x"}],
                                          "block_chars": [100, 200], "figures": 2}},
            ],
        }]
        rec = replay.load_records(_write(tmp_path, rows))[0]
        assert rec["id"] == "01_party_bridge"
        assert rec["plan"]["scene"].startswith("On an old bridge"), "last composition is painted"
        assert rec["old_prompt"] == "PAINTED"
        assert rec["old_blocks"] == [100, 200]

    def test_a_malformed_line_is_skipped(self, tmp_path):
        path = tmp_path / "r.jsonl"
        path.write_text('{"request_id": "a", "stage": "rewrite", "plan": {"scene": "s"}, '
                        '"prompt": "P"}\nnot json\n', encoding="utf-8")
        assert [r["id"] for r in replay.load_records(path)] == ["a"]


class TestRendering:
    def test_the_replay_renders_through_the_live_seam(self):
        """A record whose old prompt IS today's render must come out unchanged — that is the
        proof the replay is not a second composer."""
        rec = {"id": "x", "request": "a bridge", "plan": PLAN, "old_prompt": "",
               "old_findings": [], "old_blocks": [], "old_figures": None}
        composed = replay.render(rec, {}, _profile())
        assert composed is not None
        rec["old_prompt"] = composed.prompt
        row = replay.compare(rec, composed, _profile().style)
        assert row["changed"] is False
        assert row["delta"] == 0 and row["style_first"] and row["count_line"]

    def test_a_record_without_a_plan_is_reported_not_crashed(self):
        rec = {"id": "x", "request": "x", "plan": None, "old_prompt": "P"}
        row = replay.compare(rec, None, "S")
        assert row["rendered"] is False and "no usable plan" in row["error"]


class TestTheCommand:
    def _patch_vault(self, monkeypatch):
        monkeypatch.setattr(images, "_load_anchors", lambda: {})
        monkeypatch.setattr(replay.prompt_profile, "load", lambda: _profile())

    def test_a_batch_prints_a_table_and_exits_zero(self, tmp_path, monkeypatch, capsys):
        self._patch_vault(monkeypatch)
        rec = {"request_id": "r", "stage": "rewrite", "request": "a bridge", "plan": PLAN,
               "old_prompt": "something else entirely", "block_chars": [1], "figures": 1}
        assert replay.main([str(_write(tmp_path, [rec]))]) == 0
        out = capsys.readouterr().out
        assert "image replay" in out and "a bridge" in out and "chars" in out

    def test_json_emits_one_machine_line(self, tmp_path, monkeypatch, capsys):
        self._patch_vault(monkeypatch)
        rec = {"request_id": "r", "stage": "rewrite", "request": "a bridge", "plan": PLAN,
               "old_prompt": "old", "block_chars": [], "figures": 1}
        assert replay.main([str(_write(tmp_path, [rec])), "--json"]) == 0
        line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("REPLAY_JSON=")]
        assert line, "no REPLAY_JSON line"
        payload = json.loads(line[0].split("=", 1)[1])
        assert payload["records"] == 1 and payload["rendered"] == 1

    def test_a_record_without_a_plan_makes_the_run_non_zero(self, tmp_path, monkeypatch, capsys):
        self._patch_vault(monkeypatch)
        rec = {"request_id": "r", "stage": "rewrite", "request": "x", "plan": None,
               "old_prompt": "old"}
        assert replay.main([str(_write(tmp_path, [rec]))]) == 1

    def test_a_missing_file_is_a_clear_error(self, tmp_path, capsys):
        assert replay.main([str(tmp_path / "nope.jsonl")]) == 2
        assert "does not exist" in capsys.readouterr().err
