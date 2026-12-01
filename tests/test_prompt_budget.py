"""Tests for Phase 3 prompt budget (decision Q3a) — _apply_prompt_budget.

Pure function: trims oldest history first, then lowest-ranked RAG docs, to
keep the estimated prompt (system + history + final user msg w/ RAG) under
PROMPT_BUDGET_CHARS. RAG context is always preserved over history.

P4 note: the estimator now measures what is SENT — the rendered
``<history_context>`` block (wrapper + instruction line + per-turn tags) and
the final user message including ``[Previous session context]``. The trimming
fixtures below therefore carry bigger budgets than the pre-P4 versions: at the
old numbers the honest estimate says the whole history block cannot fit, and
"some history survives" was only ever true because the wrapper was invisible
to the arithmetic. See TestWhatTheEstimatorCounts for the counting itself.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from bot_core import ai_client as ac


class TestApplyPromptBudget:
    @pytest.fixture(autouse=True)
    def _no_honesty_rules(self, monkeypatch):
        # These tests exercise trimming mechanics with small budgets (180–700
        # chars); the RAG honesty-rules block (~750 chars, attached whenever
        # rag_context is non-empty) would dwarf them. Pin it off so the
        # estimates are deterministic.
        monkeypatch.setattr(ac, "RAG_HONESTY_RULES", "")

    def test_no_trim_when_under_budget(self, monkeypatch):
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 10_000)
        hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        docs = [("a.md", "aaa")]
        hist2, docs2, ctx, names = ac._apply_prompt_budget(
            hist, docs, "=== Knowledge Base ===\naaa", ["a.md"],
            "You are Marvin.", "Master", "question",
        )
        assert hist2 == hist
        assert docs2 == docs
        assert names == ["a.md"]

    def test_trims_oldest_history_first(self, monkeypatch):
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 600)
        # 5 history messages; system + question + RAG are the "base".
        hist = [{"role": "user", "content": f"m{i}" * 20} for i in range(5)]
        docs = [("a.md", "aaa")]
        result = ac._apply_prompt_budget(
            hist, docs, "ctx", ["a.md"],
            "sys", "", "q",
        )
        hist2, docs2, _, _ = result
        # history was trimmed (some messages dropped), but RAG docs untouched.
        assert len(hist2) < len(hist)
        assert docs2 == docs
        # the SURVIVING messages are the most recent (kept from the tail).
        assert hist2[-1]["content"] == hist[-1]["content"]

    def test_rag_preserved_over_history(self, monkeypatch):
        """When the prompt is over budget and history is what makes it over,
        history is trimmed (oldest first) while RAG docs are kept in full —
        RAG context is always preserved over history."""
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 650)
        docs = [("a.md", "aaa")]  # small RAG — must be fully preserved
        ctx, names = ac._build_rag_context(docs)
        hist = [{"role": "user", "content": "m" * 50} for _ in range(5)]  # big history
        with patch.object(ac.log, "info"):
            hist2, docs2, _, names2 = ac._apply_prompt_budget(
                hist, docs, ctx, names, "sys", "", "q",
            )
        # history was trimmed (oldest-first), RAG untouched
        assert len(hist2) < len(hist)
        assert hist2[-1]["content"] == hist[-1]["content"]  # most recent kept
        assert docs2 == docs
        assert names2 == names

    def test_lowest_ranked_docs_dropped_first(self, monkeypatch):
        """Once history is exhausted, lowest-ranked RAG docs (the tail) are
        dropped first and the highest-ranked doc is kept."""
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 300)
        hist = []  # no history to trim
        docs = [(f"f{i}.md", "x" * 100) for i in range(3)]
        ctx, names = ac._build_rag_context(docs)
        with patch.object(ac.log, "info"):
            hist2, docs2, _, names2 = ac._apply_prompt_budget(
                hist, docs, ctx, names, "sys", "", "q",
            )
        # at least one doc dropped (lowest-ranked = tail)
        assert len(docs2) < len(docs)
        assert docs2[0][0] == "f0.md"  # highest-ranked kept
        assert names2 == [d[0] for d in docs2]

    def test_all_docs_dropped_if_base_alone_over(self, monkeypatch):
        """If even the base prompt (no history, no RAG) exceeds the budget,
        every RAG doc is dropped AND a warning notes the base is over."""
        # base = len("sys") + len("q") = 4, so budget 3 makes base over.
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 3)
        hist = [{"role": "user", "content": "x" * 50}]
        docs = [("a.md", "y" * 50)]
        with patch.object(ac.log, "info"), patch.object(ac.log, "warning") as mw:
            result = ac._apply_prompt_budget(hist, docs, "ctx", ["a.md"], "sys", "", "q")
        hist2, docs2, _, names2 = result
        assert docs2 == []
        assert names2 == []
        assert len(hist2) <= len(hist)
        assert mw.called  # base-alone-over warning

    def test_empty_inputs_noop(self, monkeypatch):
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 100)
        hist2, docs2, ctx, names = ac._apply_prompt_budget(
            [], [], "", [], "sys", "", "q",
        )
        assert hist2 == [] and docs2 == [] and names == []


class TestWhatTheEstimatorCounts:
    """P4: the estimate is the prompt, not the stored parts.

    The budget exists to keep the request under the model's context window, so
    every character the model receives has to be in the arithmetic. Before P4
    ``_est`` summed the RAW stored history contents and called
    ``_append_user_message(username, user_message, rag_context)`` — leaving two
    real parts of the prompt uncounted: the history block's XML wrapper/tags
    (measured: a 6-turn block of 60-char turns renders 730 chars for 360 chars
    of content) and ``[Previous session context]`` (up to
    ``LAST_SESSION_MAX_CHARS`` = 4000 chars by default).
    """

    @pytest.fixture(autouse=True)
    def _no_honesty_rules(self, monkeypatch):
        monkeypatch.setattr(ac, "RAG_HONESTY_RULES", "")

    def test_history_block_overhead_is_counted(self, monkeypatch):
        """The raw history fits; the RENDERED block does not — so it must trim."""
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 500)
        hist = [{"role": "user", "content": f"u{i}" * 40} for i in range(6)]
        raw = sum(len(m["content"]) for m in hist)
        rendered = len(ac._render_history_block(hist))
        # The gap this test is about: the wrapper, its "background only"
        # instruction line and the per-turn <turn>/<user> tags — 383 chars of
        # prompt the old sum never saw.
        old_estimate = len("sys") + raw + len(ac._append_user_message("", "q", ""))
        assert old_estimate < 500 < len("sys") + rendered + 1
        with patch.object(ac.log, "info"):
            hist2, docs2, _, _ = ac._apply_prompt_budget(
                hist, [], "", [], "sys", "", "q",
            )
        assert len(hist2) < len(hist)          # trimmed, because the block is over
        assert hist2[-1]["content"] == hist[-1]["content"]  # oldest-first

    def test_previous_session_block_is_counted(self, monkeypatch):
        """Same prompt with and without the last-session block: only the one
        that pays for it gets trimmed."""
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 400)
        hist = [{"role": "user", "content": "m" * 40},
                {"role": "assistant", "content": "a" * 40}]
        session_ctx = "S" * 3000
        with patch.object(ac.log, "info"), patch.object(ac.log, "warning"):
            same, _, _, _ = ac._apply_prompt_budget(
                hist, [], "", [], "sys", "", "q",
            )
            trimmed, _, _, _ = ac._apply_prompt_budget(
                hist, [], "", [], "sys", "", "q",
                session_context=session_ctx,
            )
        assert same == hist              # without the session block: fits
        assert len(trimmed) < len(hist)  # with it, the block is paid for

    def test_dropping_a_doc_that_was_never_attached_keeps_names_true(
        self, monkeypatch,
    ):
        """``names`` must describe the context that is actually sent.

        ``_build_rag_context`` truncates at ``RAG_MAX_DOCS`` while the drop
        loop pops from the full retrieved list — and ``retrieve_kb_documents``
        documents ``top_n`` as a SOFT cap, so the retriever may hand back more
        docs than the context ever held. Popping the citation list for a
        document that was never in the prompt (the old code) left the Sources
        line and the JSONL turn record describing a set of files the model
        never saw.
        """
        monkeypatch.setattr(ac, "RAG_MAX_DOCS", 2)
        monkeypatch.setattr(ac, "PROMPT_BUDGET_CHARS", 180)
        docs = [(f"f{i}.md", "x" * 60) for i in range(3)]
        ctx, names = ac._build_rag_context(docs)
        assert names == ["f0.md", "f1.md"]      # f2 never made it into the prompt
        with patch.object(ac.log, "info"):
            _, docs2, ctx2, names2 = ac._apply_prompt_budget(
                [], docs, ctx, names, "sys", "", "q",
            )
        assert len(docs2) < len(docs)
        # Every name said is a document in the context, and every document in
        # the context is said — no stale pop, no silent re-include.
        assert names2 == [n for n in names2 if f"--- {n} ---" in ctx2]
        assert [d[0] for d in docs2 if f"--- {d[0]} ---" in ctx2] == names2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
