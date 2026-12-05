"""Pipeline v2, step 2 — one JSON line per image request.

The record is the A/B harness the rest of the rewrite is measured with: if it does not
carry the PLAN, the findings and the final prompt together, a later claim ("the new
composer is better") has nothing to compare against. It must also never fail a
generation — a broken mount is a log line, not a lost image.
"""
from __future__ import annotations

import json
import pathlib

import pytest

import bot_core.image_backend as backend
import bot_core.image_records as R
import bot_core.images as images


@pytest.fixture
def records_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(R.settings, "IMAGE_RECORD_DIR", str(tmp_path))
    monkeypatch.setattr(R.settings, "IMAGE_RECORD_ENABLED", True)
    return tmp_path


def _lines(directory: pathlib.Path) -> list[dict]:
    files = sorted(directory.glob("*.jsonl"))
    assert files, "no record file was written"
    return [json.loads(l) for l in files[-1].read_text(encoding="utf-8").splitlines() if l.strip()]


class TestTheRecordItself:
    def test_begin_names_the_request_and_keeps_an_id(self):
        rec = R.begin(request="  a scene  ", source="slash", channel=(1, 2), model="m")
        assert rec.request == "a scene"
        assert rec.request_id and rec.stage == "rewrite"
        assert rec.channel == (1, 2) and rec.model == "m"

    def test_every_record_is_one_line(self, records_dir):
        for name in ("one", "two"):
            rec = R.begin(request=name)
            rec.prompt = f"p-{name}"
            assert R.write(rec) is not None
        rows = _lines(records_dir)
        assert [r["request"] for r in rows] == ["one", "two"]
        assert rows[0]["prompt"] == "p-one"

    def test_one_request_two_stages_merge_by_id(self, records_dir):
        """Rewrite and paint are separated by a mode switch on another card, so they are
        two lines with the same id — and the paint line must not lose the plan."""
        rec = R.begin(request="x")
        rec.plan = {"scene": "a bridge"}
        rec.prompt = "the prompt"
        R.write(rec)
        rec.stage = "paint"
        rec.timings["paint_s"] = 3.5
        rec.paint = {"seconds": 3.5, "bytes": 10}
        R.write(rec)

        merged = R.by_request(_lines(records_dir))
        assert list(merged) == [rec.request_id]
        row = merged[rec.request_id]
        assert row["stage"] == "paint" and row["paint"]["bytes"] == 10
        assert row["prompt"] == "the prompt" and row["plan"] == {"scene": "a bridge"}

    def test_disabled_means_silent(self, records_dir, monkeypatch):
        monkeypatch.setattr(R.settings, "IMAGE_RECORD_ENABLED", False)
        assert R.write(R.begin(request="x")) is None
        assert list(records_dir.glob("*.jsonl")) == []

    def test_an_unwritable_directory_is_a_log_line_not_an_exception(
            self, tmp_path, monkeypatch, caplog):
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setattr(R.settings, "IMAGE_RECORD_DIR", str(blocker))
        monkeypatch.setattr(R.settings, "IMAGE_RECORD_ENABLED", True)
        with caplog.at_level("WARNING", logger="bot.image_records"):
            assert R.write(R.begin(request="x")) is None
        assert any("could not be written" in r.getMessage() for r in caplog.records)

    def test_tuples_and_dataclasses_survive_json(self, records_dir):
        rec = R.begin(request="x")
        rec.block_chars = (1, 2)
        rec.findings = [{"code": "figure_thin_line", "fixable": True}]
        rec.timings = {"compose_s": 1.2}
        assert R.write(rec) is not None
        row = _lines(records_dir)[0]
        assert row["block_chars"] == [1, 2]
        assert row["findings"][0]["code"] == "figure_thin_line"


class TestTheRewriteStageIsWrittenByPreparePrompt:
    async def test_a_successful_rewrite_is_recorded_with_its_prompt(self, records_dir, monkeypatch):
        async def fake_rewrite(text, memory_key=None, on_phase=None, record=None):
            if record is not None:
                record.plan = {"scene": "a bridge", "figures": []}
            return ["COMPOSED PROMPT"]
        monkeypatch.setattr(images, "rewrite_prompt", fake_rewrite)

        prompt = await images.prepare_prompt("a scene", memory_key=(5, 6))
        assert prompt == "COMPOSED PROMPT"
        rows = _lines(records_dir)
        assert len(rows) == 1
        row = rows[0]
        assert row["request"] == "a scene" and row["prompt"] == "COMPOSED PROMPT"
        assert row["channel"] == [5, 6] and row["plan"]["scene"] == "a bridge"
        assert row["timings"]["compose_s"] >= 0

    async def test_a_failed_rewrite_records_the_error_and_paints_the_raw_text(
            self, records_dir, monkeypatch):
        async def boom(*a, **kw):
            raise images.ImageGenError("no plan at all")
        monkeypatch.setattr(images, "rewrite_prompt", boom)
        prompt = await images.prepare_prompt("raw request", memory_key=(1, 1))
        assert prompt == "raw request"
        row = _lines(records_dir)[0]
        assert "no plan at all" in row["error"]
        assert row["prompt"] == "raw request"

    async def test_raw_passthrough_is_recorded_too(self, records_dir):
        prompt = await images.prepare_prompt("verbatim", raw=True, memory_key=(1, 1))
        assert prompt == "verbatim"
        row = _lines(records_dir)[0]
        assert row["prompt"] == "verbatim" and row["error"] is None


class TestThePaintStageIsWrittenByTheBackend:
    async def test_the_window_writes_a_paint_line_with_the_byte_count(
            self, records_dir, monkeypatch):
        async def fake_ensure(on_phase):
            return None

        async def fake_restore():
            return None

        async def fake_one(client, prompt, side, seed=None):
            return b"png-bytes"

        monkeypatch.setattr(backend, "ensure_image_mode", fake_ensure)
        monkeypatch.setattr(backend, "_restore_rag_after_painting", fake_restore)
        monkeypatch.setattr(backend, "_generate_one", fake_one)
        monkeypatch.setattr(backend, "_image_client", lambda: object())
        monkeypatch.setattr(backend, "_stamp_painting_window", lambda: None)

        rec = R.begin(request="x")
        results = await backend.generate_images(["the prompt"], records=[rec])
        assert results == [b"png-bytes"]
        row = _lines(records_dir)[-1]
        assert row["stage"] == "paint"
        assert row["paint"]["bytes"] == len(b"png-bytes")
        assert row["timings"]["paint_s"] >= 0

    async def test_a_refused_switch_names_the_error_on_every_record(
            self, records_dir, monkeypatch):
        async def refuse(on_phase):
            raise backend.ImageGenError("gpu-switch refused the switch")

        async def fake_restore():
            return None

        monkeypatch.setattr(backend, "ensure_image_mode", refuse)
        monkeypatch.setattr(backend, "_restore_rag_after_painting", fake_restore)
        monkeypatch.setattr(backend, "_image_client", lambda: object())

        recs = [R.begin(request=str(i)) for i in range(2)]
        with pytest.raises(backend.ImageGenError):
            await backend.generate_images(["a", "b"], records=recs)
        rows = _lines(records_dir)
        assert len(rows) == 2
        assert all("refused" in r["paint"]["error"] for r in rows)

class TestTheReaders:
    """`read`/`by_request` are what the replay harness uses; a malformed line is skipped, not fatal."""

    def test_a_malformed_line_is_skipped(self, records_dir):
        path = records_dir / "2026-01-01.jsonl"
        path.write_text('{"request_id": "a", "stage": "rewrite"}\n'
                        'not json\n'
                        '{"request_id": "b", "stage": "rewrite"}\n', encoding="utf-8")
        rows = R.read(path)
        assert [r["request_id"] for r in rows] == ["a", "b"]

    def test_a_record_without_an_id_is_ignored_by_the_grouping(self):
        grouped = R.by_request([{"request_id": ""}, {"stage": "rewrite"}, {}])
        assert grouped == {}

    def test_the_default_directory_follows_the_bind_mount(self, tmp_path, monkeypatch):
        """IMAGE_RECORD_DIR empty = <KB_PATH>/../image_records, which in the container is
        /app/data/image_records — the only path the host can read."""
        monkeypatch.setattr(R.settings, "IMAGE_RECORD_DIR", "")
        monkeypatch.setattr(R.settings, "KB_PATH", str(tmp_path / "knowledge"))
        assert R.record_dir() == tmp_path / "image_records"

    def test_repeated_write_failures_are_debug_after_the_first(self, tmp_path, monkeypatch, caplog):
        blocker = tmp_path / "nope"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setattr(R.settings, "IMAGE_RECORD_DIR", str(blocker))
        monkeypatch.setattr(R.settings, "IMAGE_RECORD_ENABLED", True)
        monkeypatch.setattr(R, "_write_failures", 0)
        with caplog.at_level("DEBUG", logger="bot.image_records"):
            R.write(R.begin(request="a"))
            R.write(R.begin(request="b"))
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1, "a broken mount warns once, not per request"


class TestTheBackendWithoutRecords:
    async def test_painting_without_records_still_works(self, monkeypatch):
        """The record is instrumentation: `records=None` must paint exactly as before."""
        async def fake_ensure(on_phase):
            return None

        async def fake_restore():
            return None

        async def fake_one(client, prompt, side, seed=None):
            return b"png"

        monkeypatch.setattr(backend, "ensure_image_mode", fake_ensure)
        monkeypatch.setattr(backend, "_restore_rag_after_painting", fake_restore)
        monkeypatch.setattr(backend, "_generate_one", fake_one)
        monkeypatch.setattr(backend, "_image_client", lambda: object())
        monkeypatch.setattr(backend, "_stamp_painting_window", lambda: None)
        assert await backend.generate_images(["a", "b"]) == [b"png", b"png"]

    async def test_a_short_or_empty_record_list_is_tolerated(self, records_dir, monkeypatch):
        async def fake_ensure(on_phase):
            return None

        async def fake_restore():
            return None

        async def fake_one(client, prompt, side, seed=None):
            return b"png"

        monkeypatch.setattr(backend, "ensure_image_mode", fake_ensure)
        monkeypatch.setattr(backend, "_restore_rag_after_painting", fake_restore)
        monkeypatch.setattr(backend, "_generate_one", fake_one)
        monkeypatch.setattr(backend, "_image_client", lambda: object())
        monkeypatch.setattr(backend, "_stamp_painting_window", lambda: None)
        await backend.generate_images(["a", "b"], records=[None, R.begin(request="b")])
        await backend.generate_images(["a"], records=[])
        assert [r["request"] for r in _lines(records_dir)] == ["b"]
