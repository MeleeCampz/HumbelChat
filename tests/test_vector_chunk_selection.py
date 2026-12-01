"""Tests for select_ranked_chunks — the vector path's chunk selection.

Regression context: the Rogue table bug.  The vector index ranked
``classes.md [Rogue Class Features]`` (a self-contained section with the
full features table) at the top, but the old code discarded ranked content
and re-windowed the raw file by keyword anchors — missing the section and
making the model answer "the KB does not contain the Rogue table".

These tests pin the contract: ranked index chunks are served directly,
multiple per file, with per-file caps, for both structured (header-split)
and unstructured ("Full Document", e.g. player session logs) data.
"""
from kb.chunker import Chunker
from kb.retrievers import select_ranked_chunks
from kb.vector_db import _DocEntry


def _ranked(*items):
    """Build a ranked list from (name, content, score) tuples."""
    return [(n, c, s) for n, c, s in items]


class TestSelectRankedChunks:
    def test_empty_input(self):
        assert select_ranked_chunks([]) == []

    def test_single_chunk_returned_verbatim(self):
        ranked = _ranked(("classes.md [Rogue Class Features]", "### Rogue Class Features\n<table>...</table>", 0.9))
        docs = select_ranked_chunks(ranked, top_n=5)
        assert len(docs) == 1
        name, content = docs[0]
        assert name == "classes.md"
        # Content must be the exact index chunk — no re-windowing.
        assert content == "### Rogue Class Features\n<table>...</table>"

    def test_rogue_scenario_table_chunk_survives(self):
        """The regression: a top-ranked self-contained table section must
        reach the context even when other files also match."""
        ranked = _ranked(
            ("character-creation.md [Full Document]", "Class Overview ... Rogue ... Dexterity", 0.86),
            ("classes.md [Rogue Class Features]", "### Rogue Class Features\n**Rogue Features**\n<table>Level|Proficiency Bonus|Class Features|Sneak Attack</table>", 0.85),
            ("monsters-A-Z.md [Traits]", "**Speed** 30 ft.", 0.70),
            ("equipment.md [Weapons]", "## Weapons\nlongsword", 0.65),
        )
        docs = select_ranked_chunks(ranked, top_n=4)
        by_name = dict(docs)
        assert "classes.md" in by_name
        # The table itself must be present in the context for classes.md.
        assert "Sneak Attack" in by_name["classes.md"]
        # All four files survive (one entry per file).
        assert len(docs) == 4

    def test_multiple_chunks_per_file_in_rank_order(self):
        ranked = _ranked(
            ("classes.md [Rogue Class Features]", "table", 0.9),
            ("other.md [Full Document]", "x", 0.85),
            ("classes.md [Level 1: Sneak Attack]", "sneak detail", 0.8),
            ("classes.md [Becoming a Rogue …]", "becoming text", 0.7),
        )
        docs = dict(select_ranked_chunks(ranked, top_n=5))
        # All three classes.md chunks are kept, in rank order.
        assert docs["classes.md"] == "table\n\nsneak detail\n\nbecoming text"

    def test_per_file_chunk_cap(self):
        ranked = [(f"big.md [Section {i}]", f"chunk{i}" * 10, 0.9 - i * 0.01) for i in range(8)]
        # The cap is the caller's (or RAG_MAX_CHUNKS_PER_FILE) — kb.retrievers no
        # longer carries a module constant that a caller can silently disagree
        # with (P7 §D), so the test names the budget it is checking.
        docs = dict(select_ranked_chunks(ranked, top_n=5, max_chunks_per_file=5))
        body = docs["big.md"]
        # Only the first 5 ranked chunks of the file are kept.
        assert "chunk0" in body and "chunk4" in body
        assert "chunk5" not in body

    def test_default_chunk_cap_is_the_setting_not_a_module_copy(self, monkeypatch):
        monkeypatch.setattr("config.settings.RAG_MAX_CHUNKS_PER_FILE", 4)
        ranked = [(f"big.md [Section {i}]", f"chunk{i}" * 10, 0.9 - i * 0.01) for i in range(8)]
        body = dict(select_ranked_chunks(ranked, top_n=5))["big.md"]
        assert "chunk3" in body and "chunk4" not in body

    def test_per_file_char_cap(self):
        big = "A" * 20_000
        small = "B" * 100
        ranked = _ranked(
            ("big.md [Section 1]", big, 0.9),
            ("big.md [Section 2]", big, 0.85),   # would exceed per-file cap
            ("big.md [Section 3]", small, 0.8),  # fits under the cap → kept
        )
        docs = dict(select_ranked_chunks(ranked, top_n=5))
        body = docs["big.md"]
        assert body.count("A" * 20_000) == 1
        assert "B" * 100 in body

    def test_unstructured_player_log_full_document(self):
        """Player session logs are stored as a single 'Full Document' chunk.
        Selection must not assume markdown headers or line windows."""
        log = (
            "# Session: The first session\n\n## Notes\n"
            "- (2026-08-29 15:04) We found the secret key to the dungeon. "
            "(by MeleeChan)\n- (2026-08-29 15:17) We are at a place called everdell.\n"
        )
        ranked = _ranked(
            ("2026-08-29_01_The first session.md [Full Document]", log, 0.88),
            ("spells.md [Fireball]", "### Fireball\n3rd-level evocation", 0.60),
        )
        docs = dict(select_ranked_chunks(ranked, top_n=5))
        assert "2026-08-29_01_The first session.md" in docs
        # The whole unstructured log is served verbatim.
        assert docs["2026-08-29_01_The first session.md"] == log

    def test_duplicate_names_deduplicated(self):
        ranked = _ranked(
            ("a.md [Sec]", "one", 0.9),
            ("a.md [Sec]", "one", 0.85),  # same display name twice
        )
        docs = dict(select_ranked_chunks(ranked, top_n=5))
        assert docs["a.md"] == "one"

    def test_same_basename_in_different_folders_stay_separate(self):
        ranked = _ranked(
            ("session_notes/a/notes.md [Full Document]", "alpha note", 0.9),
            ("session_notes/b/notes.md [Full Document]", "beta note", 0.8),
        )
        docs = dict(select_ranked_chunks(ranked, top_n=5))
        assert docs["session_notes/a/notes.md"] == "alpha note"
        assert docs["session_notes/b/notes.md"] == "beta note"

    def test_top_n_limits_total_files(self):
        ranked = [(f"f{i}.md [Sec]", f"content{i}", 0.9 - i * 0.01) for i in range(10)]
        docs = select_ranked_chunks(ranked, top_n=3)
        # At most top_n files; each file at most its chunk cap.
        assert len(docs) <= 3


class TestAttachFloor:
    """Per-chunk relevance gate (RAG_ATTACH_FLOOR) at attach time."""

    def test_floor_drops_weak_dense_keeps_strong(self):
        ranked = _ranked(
            ("spells.md [Fireball]", "fireball text", 0.7),   # dense 0.7 -> keep
            ("spells.md [Necklace of Fireballs]", "necklace", 0.4),  # dense 0.4 -> drop
        )
        dense_scores = {"spells.md [Fireball]": 0.7, "spells.md [Necklace of Fireballs]": 0.4}
        docs = dict(select_ranked_chunks(
            ranked, top_n=5, attach_min_score=0.5, dense_scores=dense_scores,
        ))
        assert "fireball text" in docs["spells.md"]
        assert "necklace" not in docs["spells.md"]

    def test_lexical_only_chunk_is_kept(self):
        # A chunk with no dense score (pure BM25 hit) must survive the floor.
        ranked = _ranked(
            ("equipment.md [Weapons]", "longsword +1d4", 0.3),  # not in dense_scores
        )
        docs = dict(select_ranked_chunks(
            ranked, top_n=5, attach_min_score=0.5, dense_scores={},
        ))
        assert "longsword +1d4" in docs["equipment.md"]

    def test_weak_chunk_does_not_consume_file_slot(self):
        # top_n=2: a weak file must not claim a distinct-file slot and block
        # two genuinely relevant files behind it.
        ranked = _ranked(
            ("filler.md [Intro]", "irrelevant", 0.9),   # dense 0.4 -> dropped first
            ("good1.md [A]", "alpha", 0.8),             # dense 0.7
            ("good2.md [B]", "beta", 0.7),              # dense 0.6
        )
        dense_scores = {
            "filler.md [Intro]": 0.4,
            "good1.md [A]": 0.7,
            "good2.md [B]": 0.6,
        }
        docs = dict(select_ranked_chunks(
            ranked, top_n=2, attach_min_score=0.5, dense_scores=dense_scores,
        ))
        assert "filler.md" not in docs
        assert set(docs) == {"good1.md", "good2.md"}

    def test_no_empty_entries_emitted(self):
        # Every chunk of a file is below the floor -> that file is absent, not empty.
        ranked = _ranked(
            ("weak.md [A]", "x", 0.9),
            ("weak.md [B]", "y", 0.8),
            ("strong.md [C]", "z", 0.7),
        )
        dense_scores = {"weak.md [A]": 0.2, "weak.md [B]": 0.3, "strong.md [C]": 0.8}
        docs = select_ranked_chunks(
            ranked, top_n=5, attach_min_score=0.5, dense_scores=dense_scores,
        )
        names = [n for n, _ in docs]
        assert "weak.md" not in names
        assert all(len(c) > 0 for _, c in docs)

    def test_floor_zero_is_off(self):
        ranked = _ranked(
            ("a.md [A]", "one", 0.9),
            ("a.md [B]", "two", 0.8),
        )
        dense_scores = {"a.md [A]": 0.2, "a.md [B]": 0.3}
        docs = dict(select_ranked_chunks(ranked, top_n=5, attach_min_score=0.0, dense_scores=dense_scores))
        # Floor off -> both kept despite low dense scores.
        assert docs["a.md"] == "one\n\ntwo"

    def test_floor_with_no_dense_scores_is_off(self):
        # dense_scores=None means there is nothing to gate on -> keep everything.
        ranked = _ranked(("a.md [A]", "one", 0.9))
        docs = dict(select_ranked_chunks(ranked, top_n=5, attach_min_score=0.5, dense_scores=None))
        assert docs["a.md"] == "one"


class TestRerankGateSource:
    """#43: gate the attach floor on Qwen rerank scores (gate_scores)."""

    def test_gate_scores_take_precedence_over_dense(self):
        ranked = _ranked(
            ("spells.md [Fireball]", "fireball text", 0.95),   # rerank 0.95 -> keep
            ("filler.md [Intro]", "fluff", 0.10),              # rerank 0.10 -> drop
        )
        # Deliberately INVERTED dense scores: the rerank gate must win.
        dense_scores = {"spells.md [Fireball]": 0.2, "filler.md [Intro]": 0.9}
        gate_scores = {"spells.md [Fireball]": 0.95, "filler.md [Intro]": 0.10}
        docs = dict(select_ranked_chunks(
            ranked, top_n=5, attach_min_score=0.35,
            dense_scores=dense_scores, gate_scores=gate_scores,
        ))
        assert "fireball text" in docs.get("spells.md", "")
        assert "filler.md" not in docs

    def test_gate_scores_absent_chunk_is_kept(self):
        # Lexical-only hit (no rerank score) survives the floor, as with dense.
        ranked = _ranked(("equipment.md [Weapons]", "longsword +1d4", 0.3))
        docs = dict(select_ranked_chunks(
            ranked, top_n=5, attach_min_score=0.35,
            dense_scores=None, gate_scores={},
        ))
        assert "longsword +1d4" in docs["equipment.md"]

    def test_gate_scores_none_falls_back_to_dense(self):
        ranked = _ranked(
            ("a.md [A]", "one", 0.9),   # dense 0.8 -> keep
            ("a.md [B]", "two", 0.8),   # dense 0.2 -> drop
        )
        dense_scores = {"a.md [A]": 0.8, "a.md [B]": 0.2}
        docs = dict(select_ranked_chunks(
            ranked, top_n=5, attach_min_score=0.5,
            dense_scores=dense_scores, gate_scores=None,
        ))
        assert docs["a.md"] == "one"


class TestRetrievalName:
    def test_basename_label_uses_source_path(self):
        doc = _DocEntry(
            display_name="notes.md [Full Document]",
            content="alpha",
            source_file="session_notes/a/notes.md",
        )
        assert doc.retrieval_name() == "session_notes/a/notes.md [Full Document]"

    def test_matching_source_keeps_display_name(self):
        doc = _DocEntry(
            display_name="classes.md [Rogue]",
            content="table",
            source_file="classes.md",
        )
        assert doc.retrieval_name() == "classes.md [Rogue]"


class TestNearDuplicateDedup:
    """Tier 1 item 4: sibling entries within cosine τ of an already-selected
    chunk are skipped; the representative's file entry gets a note."""

    @staticmethod
    def _vec(x, y):
        n = (x * x + y * y) ** 0.5
        return [x / n, y / n]

    def test_near_duplicate_skipped_with_note(self, monkeypatch):
        import config.settings as S
        monkeypatch.setattr(S, "RAG_DEDUP_COSINE_TAU", 0.9)
        a = self._vec(1, 0)
        ranked = _ranked(
            ("items.md [Cloak of Elvenkind]", "cloak text", 0.9),
            ("items.md [Boots of Elvenkind]", "boots text (near-identical)", 0.88),
            ("other.md [Full Document]", "unrelated", 0.5),
        )
        emb = {
            "items.md [Cloak of Elvenkind]": a,
            # cos ≈ 0.995 with the cloak — must be deduped
            "items.md [Boots of Elvenkind]": self._vec(1, 0.1),
            "other.md [Full Document]": self._vec(0, 1),
        }
        docs = dict(select_ranked_chunks(ranked, top_n=5, embeddings_by_name=emb))
        assert "boots text" not in docs["items.md"]
        assert "Near-duplicate entry omitted" in docs["items.md"]
        assert "Boots of Elvenkind" in docs["items.md"]
        assert "omitted" not in docs["other.md"]

    def test_distinct_chunks_all_kept(self, monkeypatch):
        import config.settings as S
        monkeypatch.setattr(S, "RAG_DEDUP_COSINE_TAU", 0.9)
        ranked = _ranked(
            ("a.md [X]", "x", 0.9),
            ("b.md [Y]", "y", 0.8),
        )
        emb = {"a.md [X]": self._vec(1, 0), "b.md [Y]": self._vec(0, 1)}
        docs = select_ranked_chunks(ranked, top_n=5, embeddings_by_name=emb)
        assert len(docs) == 2
        assert all("omitted" not in text for _, text in docs)

    def test_disabled_keeps_duplicates(self, monkeypatch):
        import config.settings as S
        monkeypatch.setattr(S, "RAG_DEDUP_ENABLED", False)
        a = self._vec(1, 0)
        ranked = _ranked(
            ("items.md [Cloak]", "cloak", 0.9),
            ("items.md [Boots]", "boots", 0.8),
        )
        emb = {"items.md [Cloak]": a, "items.md [Boots]": self._vec(1, 0.05)}
        docs = dict(select_ranked_chunks(ranked, top_n=5, embeddings_by_name=emb))
        assert "boots" in docs["items.md"]

    def test_chunk_without_embedding_never_deduped(self, monkeypatch):
        import config.settings as S
        monkeypatch.setattr(S, "RAG_DEDUP_COSINE_TAU", 0.9)
        a = self._vec(1, 0)
        ranked = _ranked(
            ("items.md [Cloak]", "cloak", 0.9),
            ("lexi.md [Exact Term Hit]", "same-ish text, lexical only", 0.85),
        )
        # lexi.md has NO embedding — must survive even if text is similar.
        emb = {"items.md [Cloak]": a}
        docs = dict(select_ranked_chunks(ranked, top_n=5, embeddings_by_name=emb))
        assert "same-ish text" in docs["lexi.md"]


class TestChunkerPreamble:
    def test_text_before_first_header_is_kept(self):
        intro = "INTRO UNIQUE PREAMBLE"
        body = intro + "\n" + ("x" * 9000) + "\n# Title\n\nsection body that follows\n"
        chunks = Chunker._split_by_headers(body, "doc.md", "doc.md")
        assert any(intro in c.content for c in chunks)
