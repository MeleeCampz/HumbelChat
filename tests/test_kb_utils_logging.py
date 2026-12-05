"""`utils/kb_utils.py`, named by a test.

The sweep's coverage note: `utils/kb_utils.py` (78.3 %) is one of two production
modules **no test imports by name** — coverage existed only transitively. This
exercises `log_top_kb_files` directly, including the filters (hidden paths, the
`.chunks.jsonl` sidecars) and the racing-delete guard.
"""
from __future__ import annotations

import logging
import pathlib
from unittest.mock import patch

from utils.kb_utils import log_top_kb_files

LOG = "bot"


def _messages(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.name == LOG)


def test_a_missing_directory_is_a_silent_no_op(caplog):
    with caplog.at_level(logging.INFO, logger=LOG):
        log_top_kb_files(pathlib.Path("/does/not/exist/kb"))
    assert _messages(caplog) == ""


def test_an_empty_directory_says_so(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=LOG):
        log_top_kb_files(tmp_path)
    assert "No KB files found to rank." in _messages(caplog)


def test_it_ranks_the_largest_first_and_honours_top_n(tmp_path, caplog):
    (tmp_path / "small.md").write_text("x", encoding="utf-8")
    (tmp_path / "medium.md").write_text("x" * 500, encoding="utf-8")
    (tmp_path / "large.md").write_text("x" * 5000, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOG):
        log_top_kb_files(tmp_path, top_n=2)
    body = _messages(caplog)
    assert "large.md" in body and "medium.md" in body
    assert "small.md" not in body, "top_n was not respected"


def test_hidden_files_and_sidecars_are_skipped(tmp_path, caplog):
    (tmp_path / "real.md").write_text("x" * 10, encoding="utf-8")
    (tmp_path / "notes.md.chunks.jsonl").write_text("x" * 9999, encoding="utf-8")
    hidden = tmp_path / ".vector_index_cache"
    hidden.mkdir()
    (hidden / "vector_index.db").write_text("x" * 9999, encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("x" * 9999, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOG):
        log_top_kb_files(tmp_path, top_n=10)
    body = _messages(caplog)
    assert "real.md" in body
    assert "chunks.jsonl" not in body
    assert "vector_index.db" not in body and ".hidden.md" not in body


def test_a_file_that_vanishes_between_glob_and_stat_is_skipped(tmp_path, caplog):
    """The KB root is a live directory; `stat()` can race a concurrent delete."""
    (tmp_path / "here.md").write_text("x" * 10, encoding="utf-8")
    (tmp_path / "gone.md").write_text("x" * 20, encoding="utf-8")
    real_stat = pathlib.Path.stat

    def flaky_stat(self, *a, **k):
        if self.name == "gone.md":
            raise OSError("deleted between glob() and stat()")
        return real_stat(self, *a, **k)

    with patch.object(pathlib.Path, "stat", flaky_stat):
        with caplog.at_level(logging.INFO, logger=LOG):
            log_top_kb_files(tmp_path, top_n=10)
    body = _messages(caplog)
    assert "here.md" in body, "one vanished file aborted the ranking"
    assert "gone.md" not in body
