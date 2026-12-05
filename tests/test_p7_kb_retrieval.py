"""P7 (kb retrieval) package regressions — §A–§K of docs/internal/quality/P7_kb_retrieval.md.

Hermetic: no network, no models, no GPU. Every test names the defect it
catches; each was shown RED on the pre-fix tree (`refactor/quality-sweep`
before this branch), except the ones marked *invariant*, which pin behavior
the fix must not change.

Coverage of the findings
------------------------
§A  a dead dense leg must fall back to the LIVE lexical leg, not to the
    reader.py 300-line window scan          TestDenseLegFailureUsesTheLiveLexicalLeg
§B  a scoped search_kb must not filter AFTER its own top-k cut  TestScopedSearchCandidates
§C  the retrieval strategy comes from config.settings, not an import-time getenv
§D  one budget for per-file chunk/char caps (no module mirror of the settings)
§E  one tool-result budget shared by kb.tools and bot_core.agent_loop, and a
    whole-file read names what it could not deliver  TestToolResultBudgetIsOneNumber
§F  the BM25 corpus lives with the index object → kb.index no longer imports
    kb.retrievers (the cycle edge)           TestBm25LivesWithTheIndex
§G  session roster ordinals follow the folder number, not a missing date line
§H  BM25's IDF floor is FROZEN behavior, pinned so a change is deliberate
§I  the session roster keeps the NEWEST sessions when it must trim
§J  a failed dense leg inside search_kb is logged (the lexical failure already was)
§K  meta["dense_top"] is the dense leg's own top score
"""
from __future__ import annotations

import ast
import logging
import pathlib
import types
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio  # noqa: F401  (marker provider)

import kb.retrievers as R
import kb.tools as T
from config import settings
from kb.lexical import BM25
from kb.vector_db import KBVectorIndex

# ─────────────────────────── hermetic fixtures ───────────────────────────


from tests.kb_mocks import DownEmbedder, FakeEmbedder


async def _tool_text(name, args):
    """The model-facing text of one tool call (the tool also returns evidence)."""
    return (await T.execute_tool(name, args)).text


def _dead_embedder():
    """The backend dies mid-request — what a stopped RAG sidecar looks like."""
    from kb.embedder import EmbeddingError

    return DownEmbedder(error=EmbeddingError("embed sidecar stopped mid-request (test)"))

def _index(
    rows: list[tuple[str, str, str, list[float]]],
    query_vec: list[float] | None = None,
    dead: bool = False,
) -> KBVectorIndex:
    """KBVectorIndex over (path, section, content, embedding) rows."""
    entries = [(f"{path} [{sec}]", content, path) for path, sec, content, _ in rows]
    embeddings = [list(row[3]) for row in rows]
    idx = KBVectorIndex.from_entries(entries, embeddings)
    idx._embedder = _dead_embedder() if dead else FakeEmbedder(vector=query_vec or [1.0, 0.0])
    return idx


def _install_store(
    monkeypatch: pytest.MonkeyPatch,
    idx: KBVectorIndex,
    kb_path: pathlib.Path | str = "kb-test",
) -> None:
    """Put *idx* behind the retrieval singleton the tools and the RAG path use."""
    store = types.SimpleNamespace(get_index=lambda: idx)
    monkeypatch.setattr(R, "_index_store", store)
    monkeypatch.setattr(R, "_kb_path_for_store", str(kb_path))
    monkeypatch.setattr(R, "_gpu_mode", "rag")
    # P7 §F: the BM25 corpus cache is per-index (KBVectorIndex._bm25_cache), so a
    # fresh fake index needs no module-level reset — a stale corpus can no longer
    # outlive the doc list it describes.
    monkeypatch.setattr(T, "_kb_path", lambda: pathlib.Path(str(kb_path)))
    # No LLM, no network in these tests: the expansion pass must not reach for a
    # client and the rerank stage must not reach for a sidecar.
    monkeypatch.setattr(settings, "RAG_QUERY_REWRITER", False)
    monkeypatch.setattr(settings, "RERANK_ENABLED", False)


# ═════════════════ §A: the dense leg's failure order ═════════════════


class TestDenseLegFailureUsesTheLiveLexicalLeg:
    """`query_with_embeddings` swallows a backend failure and answers ([], []).

    "No dense chunks" therefore looks identical to "nothing matched", and the
    old code answered that by skipping the BM25 leg over the LIVE index and
    going straight to kb.reader's first-300-lines window scan — the weakest
    engine in the package, on a corpus that was already in memory.
    """

    @pytest.mark.asyncio
    async def test_lexical_leg_answers_from_the_index_before_the_window_scan(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        kb = tmp_path / "kb"
        kb.mkdir()
        (kb / "DiskOnly.md").write_text(
            "zombie stats live in this disk file too\n", encoding="utf-8")
        idx = _index([
            ("Lore/Beast.md", "Stat", "zombie stat block: HP 22, undead", [1.0, 0.0]),
            ("Lore/Town.md", "Notes", "undead outbreak in Oakhaven", [0.7, 0.3]),
            # A third chunk: BM25's IDF (§H) drops a term that appears in EVERY
            # chunk, so a two-chunk corpus can never answer lexically.
            ("Lore/Market.md", "Notes", "rope, lamps and dried fish", [0.2, 0.9]),
        ], dead=True)
        _install_store(monkeypatch, idx, kb)

        lex_calls: list[str] = []
        real_lex = R._lexical_ranking

        def spy(i: object, q: str, limit: int):
            lex_calls.append(q)
            return real_lex(i, q, limit)

        monkeypatch.setattr(R, "_lexical_ranking", spy)
        scan = AsyncMock(return_value=[("DiskOnly.md", "zombie stats live in this")])
        monkeypatch.setattr(R, "_keyword_fallback", scan)

        meta: dict[str, object] = {}
        docs = await R.retrieve_kb_documents(
            "zombie", kb, strategy="vector", top_n=3, meta=meta)

        assert lex_calls, (
            "the BM25 leg over the live index was never consulted: a dead dense "
            "leg jumped straight past it to the disk window scan")
        assert any("stat block" in content for _, content in docs), (
            f"answer did not come from the indexed corpus: {docs}")
        # call_count, not .awaited: on this interpreter AsyncMock.awaited is an
        # auto-created child mock, so it is truthy whether or not it ran.
        assert scan.call_count == 0, "the window-scan fallback ran although BM25 had hits"
        assert meta["retrieval_legs"] == "lexical", meta

    @pytest.mark.asyncio
    async def test_the_failure_is_named_in_the_log(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        kb = tmp_path / "kb"
        kb.mkdir()
        idx = _index([("Lore/A.md", "S", "zombie lore", [1.0, 0.0]),
                      ("Lore/B.md", "S", "rope and lamps", [0.0, 1.0])], dead=True)
        _install_store(monkeypatch, idx, kb)
        with caplog.at_level(logging.WARNING, logger="kb.retrievers"):
            await R.retrieve_kb_documents("zombie", kb, strategy="vector", top_n=3)
        assert any("dense" in m.lower() and "lexical" in m.lower()
                   for m in caplog.messages), (
            f"no log says the dense leg produced nothing and what answered instead: "
            f"{caplog.messages}")

    @pytest.mark.asyncio
    async def test_invariant_both_legs_empty_still_falls_back_to_the_window_scan(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        kb = tmp_path / "kb"
        kb.mkdir()
        (kb / "DiskOnly.md").write_text("owlbear den notes\n", encoding="utf-8")
        idx = _index([("Lore/A.md", "S", "nothing related here", [1.0, 0.0])], dead=True)
        _install_store(monkeypatch, idx, kb)
        scan = AsyncMock(return_value=[("DiskOnly.md", "owlbear den notes")])
        monkeypatch.setattr(R, "_keyword_fallback", scan)

        meta: dict[str, object] = {}
        docs = await R.retrieve_kb_documents(
            "owlbear", kb, strategy="vector", top_n=3, meta=meta)
        assert scan.call_count == 1 and docs == [("DiskOnly.md", "owlbear den notes")]
        assert meta["retrieval_legs"] == "keyword", meta


# ═════════════════ §B: scoped search candidate windows ═════════════════


class TestScopedSearchCandidates:
    """`search_kb(scope=…)` filtered the RANKED HEAD, not the corpus.

    With 100 lore chunks crowding the dense (RAG_DENSE_TOP_K) and lexical
    windows, the one rulebook chunk never reached the filter, so the tool
    answered "No hits in scope 'rules'" about content that is indexed.
    """

    @pytest.mark.asyncio
    async def test_rule_hit_survives_a_lore_heavy_corpus(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The production shape: ~6k chunks where the in-scope chunk ranks below
        # BOTH candidate windows. Lore chunks repeat the phrase (high tf), the
        # rule chunk is short, and half the corpus is unrelated so BM25's IDF
        # stays positive (§H) and the ranking is the thing that cuts.
        rows = [(f"Lore/Page{i}.md", "Body", "plate armor " * 12 + f"lore page {i}",
                 [1.0 - i * 0.001, 0.0]) for i in range(100)]
        rows += [(f"Lore/Other{i}.md", "Body", f"grain tariffs and ledger notes {i}",
                  [0.1, 0.9]) for i in range(100)]
        rows.append(("DnDRules/books/Armor.md", "Armor Class",
                     "plate armor AC 18, stealth disadvantage", [0.5, 0.5]))
        idx = _index(rows, query_vec=[1.0, 0.0])
        _install_store(monkeypatch, idx)

        out = await _tool_text("search_kb",
                                   {"query": "plate armor", "scope": "rules"})
        assert "No hits" not in out, out
        assert "DnDRules/books/Armor.md" in out, (
            "the scoped hit exists in the index but was cut by the top-k window: "
            f"{out[:200]}")

    @pytest.mark.asyncio
    async def test_lore_scope_still_excludes_the_rulebook(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Invariant: scope filtering itself must keep working."""
        rows = [("Lore/Beast.md", "Stat", "owlbear stats", [1.0, 0.0]),
                ("DnDRules/books/Bestiary.md", "Owlbear", "owlbear AC 13", [0.9, 0.1])]
        idx = _index(rows)
        _install_store(monkeypatch, idx)
        out = await _tool_text("search_kb", {"query": "owlbear", "scope": "lore"})
        assert "Lore/Beast.md" in out and "DnDRules" not in out

    @pytest.mark.asyncio
    async def test_unknown_scope_is_a_correction_not_a_silence(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        idx = _index([("Lore/A.md", "S", "owlbear", [1.0, 0.0])])
        _install_store(monkeypatch, idx)
        with pytest.raises(T.ToolCallParseError):
            await _tool_text("search_kb", {"query": "owlbear", "scope": "bestiary"})


# ═════════════════ §C: the strategy knob has one source ═════════════════


class TestRetrievalStrategySource:
    def test_no_env_read_in_the_module(self) -> None:
        tree = ast.parse(pathlib.Path("kb/retrievers.py").read_text(encoding="utf-8"))
        getenv = [ast.unparse(n) for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and n.func.attr == "getenv"]
        assert not getenv, (
            "kb.retrievers reads env vars directly: RAG_RETRIEVAL_METHOD was read "
            "at import time here while config.settings read its own copy, so the "
            f"knob named in .env.example was inert here ({getenv})")

    def test_default_method_follows_live_settings(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "RAG_RETRIEVAL_METHOD", "keyword")
        assert R.default_method() == "keyword"
        monkeypatch.setattr(settings, "RAG_RETRIEVAL_METHOD", "vector")
        assert R.default_method() == "vector"

    @pytest.mark.asyncio
    async def test_strategy_default_takes_the_live_setting(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        monkeypatch.setattr(settings, "RAG_RETRIEVAL_METHOD", "keyword")
        spy = AsyncMock(return_value=[("hit.md", "content")])
        monkeypatch.setattr(R, "_retrieve_keyword", spy)
        out = await R.retrieve_kb_documents("q", tmp_path, top_n=2)
        assert out == [("hit.md", "content")]
        spy.assert_awaited()

    @pytest.mark.asyncio
    async def test_unknown_strategy_still_warns_and_uses_keyword(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        spy = AsyncMock(return_value=[])
        monkeypatch.setattr(R, "_retrieve_keyword", spy)
        with caplog.at_level(logging.WARNING, logger="kb.retrievers"):
            await R.retrieve_kb_documents("q", tmp_path, strategy="fuzzy")
        spy.assert_awaited()
        assert any("Unknown retrieval strategy" in m for m in caplog.messages)


# ═════════════════ §D: one per-file chunk budget ═════════════════


class TestChunkBudgetHasOneSource:
    def test_module_declares_no_shadow_budgets(self) -> None:
        for name in ("MAX_CHUNKS_PER_FILE", "MAX_CHARS_PER_FILE"):
            assert not hasattr(R, name), (
                f"kb.retrievers still carries {name}: a module-level mirror of "
                "RAG_MAX_CHUNKS_PER_FILE / RAG_MAX_CHARS_PER_FILE that callers "
                "silently disagree with")

    def test_default_chunk_cap_follows_the_setting(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "RAG_MAX_CHUNKS_PER_FILE", 2)
        ranked = [(f"big.md [Section {i}]", f"chunk{i}" * 10, 0.9 - i * 0.01)
                  for i in range(8)]
        docs = dict(R.select_ranked_chunks(ranked, top_n=5))
        assert docs["big.md"].split("\n\n") == ["chunk0" * 10, "chunk1" * 10], (
            "the default per-file chunk cap ignored RAG_MAX_CHUNKS_PER_FILE=2 "
            f"(got {len(docs['big.md'].split(chr(10) * 2))} chunks)")

    def test_default_char_cap_follows_the_setting(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "RAG_MAX_CHARS_PER_FILE", 150)
        ranked = [("f.md [A]", "A" * 100, 0.9), ("f.md [B]", "B" * 100, 0.8)]
        docs = dict(R.select_ranked_chunks(ranked, top_n=3, max_chunks_per_file=5))
        assert len(docs["f.md"]) <= 150, docs["f.md"]

    def test_explicit_arguments_still_win(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "RAG_MAX_CHUNKS_PER_FILE", 1)
        ranked = [("f.md [A]", "a", 0.9), ("f.md [B]", "b", 0.8)]
        docs = dict(R.select_ranked_chunks(
            ranked, top_n=3, max_chunks_per_file=2, max_chars_per_file=10_000))
        assert docs["f.md"] == "a\n\nb"


# ═════════════════ §E: one tool-result budget ═════════════════


_SHEET_ROWS = [
    ("HumbleWood/Characters/Player Characters.md", f"Section {i}",
     f"ANCHOR-{i}: " + ("a distinctive visual anchor line " * 40), [1.0 - i * 0.001, 0.0])
    for i in range(12)
]


class TestToolResultBudgetIsOneNumber:
    """The tool layer produced up to 40 000 chars; the agent loop sliced every
    tool result at a hard-coded 4000. Measured on the pre-fix code: a whole-file
    read returned 30 370 chars / 12 sections and the model saw 4000 chars / 2
    sections, cut mid-sentence, while the turn log recorded result_chars=30370.
    """

    @pytest.fixture
    def sheet_kb(self, tmp_path: pathlib.Path) -> pathlib.Path:
        kb = tmp_path / "kb"
        kb.mkdir()
        (kb / "Player Characters.md").write_text("# sheet\n", encoding="utf-8")
        return kb

    @pytest.mark.asyncio
    async def test_a_tool_result_never_exceeds_the_cap_the_loop_delivers(
        self, monkeypatch: pytest.MonkeyPatch, sheet_kb: pathlib.Path,
    ) -> None:
        idx = _index(_SHEET_ROWS)
        _install_store(monkeypatch, idx, sheet_kb)
        out = await _tool_text("read_section", {"file": "Player Characters"})
        assert len(out) <= T.TOOL_RESULT_CAP, (
            f"read_section returned {len(out)} chars, the loop slices at "
            f"{T.TOOL_RESULT_CAP} — the model silently gets a prefix")

    @pytest.mark.asyncio
    async def test_a_truncated_whole_file_read_names_what_is_missing(
        self, monkeypatch: pytest.MonkeyPatch, sheet_kb: pathlib.Path,
    ) -> None:
        idx = _index(_SHEET_ROWS)
        _install_store(monkeypatch, idx, sheet_kb)
        out = await _tool_text("read_section", {"file": "Player Characters"})
        shown = out.count("### ")
        assert 0 < shown < 12, out[:200]
        assert "not shown" in out and "section" in out, (
            "the model is not told that sections exist beyond the cut, so it "
            f"answers as if the sheet were that short: …{out[-200:]}")
        # A follow-up call for a named section must be possible: the note names
        # at least one real section path fragment.
        assert any(f"Section {i}" in out for i in range(shown, 12))

    @pytest.mark.asyncio
    async def test_sections_that_fit_are_still_delivered_whole(
        self, monkeypatch: pytest.MonkeyPatch, sheet_kb: pathlib.Path,
    ) -> None:
        """Invariant (#42): a whole-file read stays 'every section in one shot'."""
        idx = _index([
            ("HumbleWood/Sheet.md", f"S{i}", f"short anchor {i}", [1.0 - i * 0.01, 0.0])
            for i in range(4)])
        _install_store(monkeypatch, idx, sheet_kb)
        (sheet_kb / "Sheet.md").write_text("# s\n", encoding="utf-8")
        out = await _tool_text("read_section", {"file": "Sheet"})
        assert out.count("### ") == 4 and "not shown" not in out

    @pytest.mark.asyncio
    async def test_agent_loop_uses_the_tool_layer_cap_not_a_literal(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import bot_core.agent_loop as AL

        # The loop reads the tool layer's constant (imported name), so that is
        # the patch target — and the two must hold ONE number (asserted below).
        monkeypatch.setattr(AL, "TOOL_RESULT_CAP", 1200)
        monkeypatch.setattr(
            AL, "execute_tool",
            AsyncMock(return_value=AL.ToolResult("x" * 9000)))
        turns = ['{"tool": "read_section", "args": {"file": "X"}}', "answer"]

        seen: list[dict] = []

        async def complete_capture(messages: list[dict], model: str = "",
                                   **kw: object) -> str:
            seen[:] = list(messages)
            return turns.pop(0) if turns else "answer"

        _answer, meta = await AL.run_agent_loop(
            complete=complete_capture, model="m", system_prompt="s",
            user_message="read X", max_iterations=2, max_tool_calls=1,
            budget_seconds=20)
        tool_msgs = [m for m in seen if m.get("role") == "tool"]
        assert tool_msgs, seen
        assert len(tool_msgs[0]["content"]) == 1200, (
            f"the loop delivered {len(tool_msgs[0]['content'])} chars of a "
            f"{T.TOOL_RESULT_CAP}-char budget")
        assert meta.tool_calls_detail[0]["result_chars"] == len(tool_msgs[0]["content"]), (
            "the turn log records a different size than the model received")
        assert meta.tool_calls_detail[0].get("result_chars_from_tool") == 9000, (
            "a tool that overshot its own cap is silently sliced instead of named")
        assert tool_msgs[0]["content"] in meta.gathered_context, (
            "the fallback transcript carries a different tool text than the model saw")

    def test_agent_loop_and_tools_share_one_number(self) -> None:
        import bot_core.agent_loop as AL

        assert AL.TOOL_RESULT_CAP == T.TOOL_RESULT_CAP, (
            f"agent_loop slices at {AL.TOOL_RESULT_CAP} while kb.tools caps "
            f"results at {T.TOOL_RESULT_CAP}")

    def test_agent_loop_has_no_second_tool_result_number(self) -> None:
        src = pathlib.Path("bot_core/agent_loop.py").read_text(encoding="utf-8")
        assert "result[:4000]" not in src, (
            "agent_loop still slices tool results at a magic 4000 instead of the "
            "kb.tools cap it shares with the tool layer")
        assert "TOOL_RESULT_CAP" in src




# ──────────────────────────────────────────────────────────────────────────
# §F — the kb.index ↔ kb.retrievers cycle, pinned as a fact about the tree
# ──────────────────────────────────────────────────────────────────────────
def _imported_modules(path: str) -> set[str]:
    """Top-level and function-level module names imported by *path*."""
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class TestTheIndexRetrieversCycleIsGone:
    """kb.index used to import kb.retrievers inside _warm_retrieval_caches, the
    one edge that made the two packages a real cycle (P7 §F). It existed to
    warm a BM25 corpus kb.retrievers owned — a cache kb.index had to invalidate
    because ITS mutations replace the doc list. The corpus moved to
    KBVectorIndex (bm25 / lexical_corpus), so the warm-up calls the object it
    just mutated and the edge is gone."""

    def test_kb_index_does_not_import_kb_retrievers(self):
        imports = _imported_modules("kb/index.py")
        assert not any(m == "kb.retrievers" or m.startswith("kb.retrievers.")
                       for m in imports), sorted(imports)

    def test_kb_vector_db_does_not_import_kb_retrievers(self):
        """The corpus moved to the storage layer, but it must not reach back up
        into retrieval: only kb.lexical (the algorithm) is imported."""
        imports = _imported_modules("kb/vector_db.py")
        assert not any(m == "kb.retrievers" or m.startswith("kb.retrievers.")
                       for m in imports), sorted(imports)
        assert "kb.lexical" in imports

    def test_the_corpus_cache_is_invalidated_by_the_mutation_not_by_an_import(self):
        """What the removed edge was FOR: after a mutation the corpus must describe
        the NEW doc list, without anyone calling an invalidator."""
        import threading

        from kb.vector_db import KBVectorIndex

        class DuckIndex(KBVectorIndex):
            def __init__(self, docs):
                self._docs = docs
                self._mat_cache = None
                self._bm25_cache = None
                self._bm25_lock = threading.Lock()

        class Doc:
            def __init__(self, name, text):
                self.name, self.text = name, text

            def retrieval_name(self):
                return self.name

            def passage_text(self):
                return self.text

        # Three docs, not one: BM25's IDF is NEGATIVE for a term that appears in
        # every document (n=1 -> log(0.5/1.5)+1 < 0), so a one-document corpus
        # scores nothing whatever the text says (the same trap kb.index's own
        # lexical corpus has to live with).
        idx = DuckIndex([
            Doc("rules.md [R]", "archery ranges and cover"),
            Doc("gear.md [G]", "longsword damage and weight"),
        ])
        old_corpus = idx.bm25()
        assert old_corpus.scores("archery")[0] > 0.0

        # A mutation replaces the list (kb.index does this on every update).
        idx._docs = idx._docs + [Doc("lore.md [L]", "the toll bridge at dusk")]
        new_corpus = idx.bm25()
        assert new_corpus is not old_corpus, "a corpus outlived the list it tokenized"
        assert new_corpus.scores("toll bridge")[2] > 0.0
        assert idx.lexical_corpus()[1] == [
            ("rules.md [R]", "archery ranges and cover"),
            ("gear.md [G]", "longsword damage and weight"),
            ("lore.md [L]", "the toll bridge at dusk"),
        ]


# ──────────────────────────────────────────────────────────────────────────
# §G / §I — the session roster: what orders it, and what a cap is allowed to drop
# ──────────────────────────────────────────────────────────────────────────
def _session_kb(tmp_path, folders: list[tuple[str, str]]) -> pathlib.Path:
    """A vault whose SessionLogs hold *folders* (name, notes.md body)."""
    logs = tmp_path / "humblewood" / "HumbleWood" / "SessionLogs"
    for name, body in folders:
        d = logs / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "notes.md").write_text(body + "\nmore notes\n", encoding="utf-8")
    return tmp_path


@pytest.mark.asyncio
async def test_roster_order_survives_a_missing_started_line(tmp_path, monkeypatch):
    """P7 §G: the ordinal was the position in a list sorted by (date, number), so
    a folder whose notes.md has no '- Started:' line got date="" and sorted
    BEFORE every dated folder — SESSION_02 was reported as 'Session 1'."""
    kb_root = _session_kb(tmp_path, [
        ("SESSION_01_DerAnfang", "- Started: 2026-09-09\nThe party leaves the farm."),
        ("SESSION_02_WitchHut", "They arrive at the witch's hut.  (no Started line)"),
        ("SESSION_03_Alderheart", "- Started: 2026-10-20\nBandits at the gates."),
    ])
    monkeypatch.setattr("config.settings.KB_PATH", str(kb_root))
    out = await _tool_text("list_sessions", {})

    assert "3 campaign session(s)" in out
    i1, i2, i3 = out.index("Session 1"), out.index("Session 2"), out.index("Session 3")
    assert i1 < i2 < i3
    # The dateless folder is the SECOND session, because its folder says 02.
    assert "SESSION_02_WitchHut" in out[i2:i3], out
    assert "SESSION_01_DerAnfang" in out[i1:i2] and "SESSION_03_Alderheart" in out[i3:]


@pytest.mark.asyncio
async def test_roster_numbers_are_the_positions_session_file_matches(tmp_path, monkeypatch):
    """A gap in folder numbers must not leave a hole in the ordinals: /session_file
    N matches e.ordinal == N and the tool says 'session 1 = oldest', so the
    ordinal is the position in the vault-numbered order."""
    kb_root = _session_kb(tmp_path, [
        ("SESSION_01_A", "- Started: 2026-09-09\nfirst"),
        ("SESSION_05_E", "- Started: 2026-10-09\nfifth"),
    ])
    monkeypatch.setattr("config.settings.KB_PATH", str(kb_root))
    out = await _tool_text("list_sessions", {})
    assert "Session 1 · 2026-09-09 · A" in out
    assert "Session 2 · 2026-10-09 · E" in out
    assert "SESSION_05_E" in out  # the exact folder name is always on the line


@pytest.mark.asyncio
async def test_capped_roster_keeps_the_newest_sessions(tmp_path, monkeypatch):
    """P7 §I: _cap keeps the HEAD, so a roster longer than the tool-output limit
    dropped the NEWEST sessions — on a 40-session vault the tool named 31 and
    SESSION_33…40 were invisible to the model."""
    n = 60
    kb_root = _session_kb(tmp_path, [
        (f"SESSION_{i:02d}_A_session_title_long_enough_to_be_realistic_{i}",
         f"- Started: 2026-{(i % 12) + 1:02d}-0{i % 9 + 1}\n"
         f"Session {i} notes, long enough that the whole roster cannot fit "
         f"inside the tool output limit on its own.")
        for i in range(1, n + 1)
    ])
    monkeypatch.setattr("config.settings.KB_PATH", str(kb_root))
    out = await _tool_text("list_sessions", {})

    assert len(out) <= T.TOOL_RESULT_CAP
    assert f"{n} campaign session(s)" in out          # the count is the true count
    assert "SESSION_60_" in out, out[-400:]           # the NEWEST is named
    assert "older session(s) omitted" in out          # and the gap is said
    assert "read_section(file=" in out                # the follow-up hint survives
    assert "SESSION_01_" not in out                   # what was dropped is the oldest


# ──────────────────────────────────────────────────────────────────────────
# §J — a dense leg that RAISES inside search_kb must be said in the logs
# ──────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_search_kb_logs_a_dense_leg_that_raised(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The lexical failure was logged; the dense failure was not — so the leg whose
    failure changes the answer order was the silent one."""
    rows = [("Lore/Bridge.md", "Bridge", "the toll bridge at dusk, toll again", [1.0, 0.0]),
            ("Lore/Ledger.md", "Ledger", "grain tariffs and ledger notes", [0.9, 0.1])]
    idx = _index(rows)
    idx.query_with_embeddings = AsyncMock(
        side_effect=RuntimeError("embed sidecar stopped mid-request"))
    _install_store(monkeypatch, idx)

    with caplog.at_level(logging.WARNING, logger="kb.tools"):
        out = await _tool_text("search_kb", {"query": "toll bridge"})

    assert "No hits" not in out, out          # the lexical leg still answered
    assert "Lore/Bridge.md" in out
    messages = [r.getMessage() for r in caplog.records if "search_kb" in r.getMessage()]
    assert any("dense leg failed" in m for m in messages), (
        "the tool answered from BM25 alone and no log said the dense leg was gone: "
        f"{messages}")


# ──────────────────────────────────────────────────────────────────────────
# §K — meta["dense_top"] means the dense leg's best score
# ──────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_dense_top_is_the_dense_legs_own_top_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fused winner that came from the lexical leg made the field None — reading
    as 'the dense leg found nothing' in the turn logs and in rag_mode_compare.py's
    table, which is the opposite of why the run answered lexically."""
    rows = [
        # Dense winner: cosine 1.0 with the query vector, but its TEXT shares no
        # term with the query, so BM25 drops it (score ≤ 0) and it is not in the
        # lexical leg at all.
        ("Lore/Ledger.md", "Ledger", "grain tariffs and ledger notes", [1.0, 0.0]),
        # Fused winner: BM25 rank 1 AND inside the dense window at cosine 0.6, so
        # its fused score beats the dense winner's (1/(k+1) + 1/(k+2) > 1/(k+1)).
        ("Lore/Bridge.md", "Bridge", "toll bridge toll bridge toll bridge at dusk",
         [0.6, 0.8]),
    ]
    idx = _index(rows, query_vec=[1.0, 0.0])
    _install_store(monkeypatch, idx)
    monkeypatch.setattr(settings, "RAG_DENSE_TOP_K", 48)
    monkeypatch.setattr(settings, "RAG_ATTACH_FLOOR", 0.0)   # selection is not the point

    meta: dict[str, object] = {}
    docs = await R._retrieve_vector("toll bridge", "kb-test", top_n=2, meta=meta)

    names = [n for n, _ in docs]
    assert any("Bridge" in n for n in names), names
    assert names[0].startswith("Lore/Bridge"), (
        "the fixture must produce a lexical fused winner for this to test anything: "
        f"{names}")
    assert meta["dense_top"] == pytest.approx(1.0), (
        f"dense_top read the FUSED winner's dense cosine ({meta['dense_top']}) "
        "instead of the dense leg's own best score")
    assert meta["retrieval_legs"] == "dense+lexical"


@pytest.mark.asyncio
async def test_dense_top_is_none_only_when_the_dense_leg_scored_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The None branch keeps its meaning: no dense scores at all."""
    # Two docs, not one: BM25's IDF is negative for a term in EVERY document, so
    # a one-document corpus gives the lexical leg nothing to rank (§H) and this
    # test would be measuring the wrong emptiness.
    rows = [("Lore/Bridge.md", "Bridge", "the toll bridge at dusk, toll again", [1.0, 0.0]),
            ("Lore/Ledger.md", "Ledger", "grain tariffs and ledger notes", [0.9, 0.1])]
    idx = _index(rows, dead=True)
    _install_store(monkeypatch, idx)
    monkeypatch.setattr(settings, "RAG_ATTACH_FLOOR", 0.0)

    meta: dict[str, object] = {}
    docs = await R._retrieve_vector("toll bridge", "kb-test", top_n=2, meta=meta)
    assert docs, "the lexical leg must still answer (P7 §A)"
    assert meta["dense_top"] is None


# ──────────────────────────────────────────────────────────────────────────
# §H — BM25's IDF has no floor, and the lexical ranking depends on that
# ──────────────────────────────────────────────────────────────────────────
class TestBM25IDFFloor:
    """PIN, not a fix: this is frozen behaviour the whole package is built on.

    kb/lexical.py's own comment claimed the Okapi +1 "keeps IDF non-negative".
    It does not: a term in EVERY document gets log(0.5/(n+0.5)) + 1, which is
    negative for every corpus size, and _lexical_ranking() keeps only score > 0.
    Consequences that other code now depends on:

      - a term that appears in every chunk contributes nothing lexically, so a
        query made only of such terms yields NO lexical hits at all;
      - a one-document corpus can never produce a lexical hit whatever its text
        says — which is why kb.index's own corpus fixture uses 3 documents and
        why the §K fixture above needs two.

    A change here (clamping at 0, changing the +1) is a retrieval-behaviour
    change and must be a decision, not an accident. This test is the tripwire.
    """

    def test_idf_for_a_term_in_every_document_is_negative_at_every_corpus_size(self):
        for n in range(1, 7):
            corpus = ["toll bridge" for _ in range(n)]
            scores = BM25(corpus).scores("toll bridge")
            assert all(s < 0.0 for s in scores), (n, scores)

    def test_the_exact_idf_formula_is_pinned(self):
        """n=1, df=1 → log(0.5/1.5) + 1 = -0.0986…, times the tf factor k1+1 over
        (1 + k1(1-b+b·1)) = 2.5/2.5 = 1 for a 2-token doc with avgdl=2."""
        import math

        score = BM25(["toll bridge"]).scores("toll")[0]
        expected = math.log(0.5 / 1.5) + 1.0
        assert score == pytest.approx(expected * (2.5 / 2.5)), score

    def test_a_term_in_some_documents_is_positive_and_is_what_lexical_hits_need(self):
        corpus = ["toll bridge at dusk", "grain tariffs", "ledger notes"]
        scores = BM25(corpus).scores("toll bridge")
        assert scores[0] > 0.0 and scores[1] == 0.0 and scores[2] == 0.0

    def test_the_ranking_drops_non_positive_scores(self):
        """_lexical_ranking's `score > 0` filter is where the negative IDF becomes
        an absent hit."""
        idx = _index([
            ("Bridge.md", "Bridge", "toll bridge", [1.0, 0.0]),
            ("Ledger.md", "Ledger", "toll bridge", [0.0, 1.0]),
        ])
        assert R._lexical_ranking(idx, "toll bridge", limit=10) == []


class TestBM25DegenerateInputs:
    """The three guards in `BM25.scores` that nothing else reaches: no query tokens, a
    corpus with no usable tokens (avgdl == 0 — the division the guard protects), a
    zero-length document, and a term missing from the IDF table. None changes ranking
    behaviour; each exists so a punctuation-only query or an empty chunk cannot turn a
    retrieval call into a ZeroDivisionError/KeyError."""

    def test_an_empty_or_tokenless_query_scores_everything_zero(self):
        bm = BM25(["toll bridge", "grain tariffs"])
        assert bm.scores("") == [0.0, 0.0]
        assert bm.scores("   !!!   ") == [0.0, 0.0]   # tokenizes to nothing

    def test_a_corpus_with_no_tokens_at_all_scores_zero(self):
        bm = BM25(["", "!!!"])
        assert bm.avgdl == 0.0
        assert bm.scores("anything") == [0.0, 0.0]

    def test_a_zero_length_document_is_skipped_not_divided(self):
        bm = BM25(["toll bridge", ""])
        scores = bm.scores("toll")
        assert scores[0] > 0.0 and scores[1] == 0.0

    def test_a_term_missing_from_the_idf_table_is_ignored(self):
        """Defensive: `idf` is built from the whole corpus so this cannot happen in
        normal use — a partial/corrupt table must degrade, not KeyError."""
        bm = BM25(["toll bridge", "grain tariffs"])
        bm.idf.pop("toll", None)
        assert bm.scores("toll") == [0.0, 0.0]
