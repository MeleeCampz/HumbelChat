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
from kb.vector_db import KBVectorIndex

# ─────────────────────────── hermetic fixtures ───────────────────────────


class _FakeEmbedder:
    """Deterministic offline embedder: every query encodes to a fixed vector."""

    def __init__(self, vec: list[float]) -> None:
        self._vec = list(vec)
        self.calls = 0

    async def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [list(self._vec) for _ in texts]


class _DeadEmbedder:
    """The backend dies mid-request — what a stopped RAG sidecar looks like."""

    async def encode(self, texts: list[str]) -> list[list[float]]:
        from kb.embedder import EmbeddingError

        raise EmbeddingError("embed sidecar stopped mid-request (test)")


def _index(
    rows: list[tuple[str, str, str, list[float]]],
    query_vec: list[float] | None = None,
    dead: bool = False,
) -> KBVectorIndex:
    """KBVectorIndex over (path, section, content, embedding) rows."""
    entries = [(f"{path} [{sec}]", content, path) for path, sec, content, _ in rows]
    embeddings = [list(row[3]) for row in rows]
    idx = KBVectorIndex.from_entries(entries, embeddings)
    idx._embedder = _DeadEmbedder() if dead else _FakeEmbedder(query_vec or [1.0, 0.0])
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

        out = await T.execute_tool("search_kb",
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
        out = await T.execute_tool("search_kb", {"query": "owlbear", "scope": "lore"})
        assert "Lore/Beast.md" in out and "DnDRules" not in out

    @pytest.mark.asyncio
    async def test_unknown_scope_is_a_correction_not_a_silence(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        idx = _index([("Lore/A.md", "S", "owlbear", [1.0, 0.0])])
        _install_store(monkeypatch, idx)
        with pytest.raises(T.ToolCallParseError):
            await T.execute_tool("search_kb", {"query": "owlbear", "scope": "bestiary"})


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
        out = await T.execute_tool("read_section", {"file": "Player Characters"})
        assert len(out) <= T.TOOL_RESULT_CAP, (
            f"read_section returned {len(out)} chars, the loop slices at "
            f"{T.TOOL_RESULT_CAP} — the model silently gets a prefix")

    @pytest.mark.asyncio
    async def test_a_truncated_whole_file_read_names_what_is_missing(
        self, monkeypatch: pytest.MonkeyPatch, sheet_kb: pathlib.Path,
    ) -> None:
        idx = _index(_SHEET_ROWS)
        _install_store(monkeypatch, idx, sheet_kb)
        out = await T.execute_tool("read_section", {"file": "Player Characters"})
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
        out = await T.execute_tool("read_section", {"file": "Sheet"})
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
            AsyncMock(return_value="x" * 9000))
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
