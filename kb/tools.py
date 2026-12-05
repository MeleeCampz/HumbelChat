"""In-process KB tools for agent mode (#39, research doc §3.2).

Four tools over the EXISTING vector index + reranker — no new services,
no new VRAM:

  search_kb(query, scope)     → top-k hits as {file, section, snippet, score}
                                (hybrid: dense + BM25 lexical leg, RRF-merged)
  read_section(file, section) → the FULL chunk text (small-to-big); a session
                                FOLDER name also works (reads its notes.md —
                                bare names like 'notes.md' are ambiguous)
  list_sections(file | dir)   → heading-path outline (enumeration support)
  list_sessions()             → chronological campaign session roster with
                                ordinals (folders are date-named, not "session N")

Protocol (backend-agnostic — works with any OpenAI-compatible endpoint):
the model emits ONE JSON object per decision turn, either bare or inside a
```json fenced block::

    {"tool": "search_kb", "args": {"query": "plate armor AC", "scope": "rules"}}

``parse_tool_call`` validates it strictly against ``TOOL_SCHEMAS``; a parse
or validation error is returned to the model as a correction hint (one retry
allowed — see bot_core/agent_loop.py). When the model has nothing left to
look up it answers in plain text instead, which terminates the loop.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # annotation only: kb.tools reaches the index through the store, and importing the
    # class at runtime here is the edge the import-cycle guard counts (P14 §A)
    from kb.vector_db import KBVectorIndex
from dataclasses import dataclass, field, replace
from typing import Any, Callable

log = logging.getLogger(__name__)

# ── Tool schemas (validation + the prompt-facing description) ─────────────

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "search_kb": {
        "description": "Search the D&D rules + campaign knowledge base "
                       "(hybrid: semantic + exact keyword). Returns up to %d "
                       "hits with file, section path, a short snippet and a "
                       "relevance score (0..1). Use scope 'rules' for 5e "
                       "rulebook content, 'lore' for campaign/session notes, "
                       "or 'all'.",
        "args": {
            "query": ("str", True, "What to search for — write it as a "
                                   "specific English phrase (names, stats)."),
            "scope": ("str", False, "'rules' | 'lore' | 'all' (default all)"),
        },
    },
    "read_section": {
        "description": "Read the FULL text of one KB chunk (a complete "
                       "section, stat block or item entry) instead of a "
                       "snippet. Give the file from a search_kb hit and "
                       "optionally a section path fragment to disambiguate. "
                       "A bare name without extension works too — 'Player "
                       "Characters' reads that sheet's EVERY section in one "
                       "shot (use a section fragment for just some of them). "
                       "A session FOLDER name from list_sessions also works "
                       "as 'file' (reads that session's full notes).",
        "args": {
            "file": ("str", True, "File (path) from a search_kb hit, or a "
                                 "session folder name from list_sessions."),
            "section": ("str", False, "Section path fragment, e.g. 'Armor'."),
        },
    },
    "list_sections": {
        "description": "List the section outline of one KB file, or the "
                       "files + sections under a directory. Use this for "
                       "enumeration questions ('which backgrounds exist?') "
                       "before reading each entry.",
        "args": {
            "file": ("str", False, "One file to outline."),
            "dir": ("str", False, "A directory prefix to list files of."),
        },
    },
    "find_in_kb": {
        "description": "Find EVERY file/section containing an exact string "
                       "(case-insensitive) — a complete presence list, not a "
                       "relevance ranking. Use for enumeration: 'which "
                       "sessions mention X?', 'where does Y appear?' (search_kb "
                       "only returns its top-k and can silently omit matches; "
                       "this one cannot). Then read_section the hits.",
        "args": {
            "term": ("str", True, "Exact string to find, e.g. a place or "
                               "monster name."),
        },
    },
    "list_sessions": {
        "description": "List all campaign sessions in chronological order with "
                       "their ordinal number ('session 1' = oldest), date, "
                       "title and a teaser line. Session folders are DATE-named, "
                       "so for 'session N' / 'the last session' questions call "
                       "this FIRST to map the ordinal to a folder, then read the "
                       "full notes with read_section(file=\"<folder name>\").",
        "args": {},
    },
}

_SCOPE_VALUES = ("rules", "lore", "all")
_RULES_MARKER = "DnDRules"          # path segment marking rulebook content
_SNIPPET_CHARS = 300                # per-hit snippet size (§3.2)
# Hard cap on one tool result (prompt budget). PUBLIC on purpose (P7 §E):
# bot_core.agent_loop slices every tool message by this SAME number — the two
# layers used to carry 40 000 (here, whole-file reads) and a hard-coded 4000
# (there), so the tool layer built a 30 370-char answer the loop cut to 4000
# mid-sentence, and the model was never told the rest existed.
TOOL_RESULT_CAP = 4000


@dataclass(frozen=True)
class Evidence:
    """One retrieved unit, as DATA — not a formatted line to be re-parsed.

    The image rewrite used to rebuild "which files did this model actually read, and
    what did it see" by scraping the agent loop's transcript (`[tool {json}]` lines and
    `hit(s):[…]` JSON), which is how a search QUERY became "vault evidence" about a
    character (analysis §19: Boss Frey's species came out as owl, reh and tit). A tool
    knows exactly what it returned; this is that answer, in the tool's own terms.

    ``kind`` is the distinction the composer needs:
      * ``"read"`` — the file/section was OPENED; a description may paraphrase it.
      * ``"hit"``  — it came back as a search match; wording must be traceable to it.
    """
    file: str
    text: str = ""
    kind: str = "hit"          # "hit" | "read"
    section: str = ""


@dataclass
class ToolResult:
    """What one tool call returns: the text the MODEL sees, plus the evidence it carries."""
    text: str
    evidence: list[Evidence] = field(default_factory=list)
_SECTION_NOTE_RESERVE = 400         # room kept for the "not shown" note
_MIN_PARTIAL_SECTION = 400          # a section head shorter than this is not worth splitting


class ToolCallParseError(ValueError):
    """The model's turn did not contain a valid tool call."""


# ── Parsing + validation ───────────────────────────────────────────────────

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]]:
    """Extract and validate ONE tool call from a model turn.

    Returns ``(tool_name, args)``. Raises :class:`ToolCallParseError` with a
    short, model-readable reason when the turn contains no valid call — the
    agent loop feeds that back as a correction hint (single retry).
    """
    calls = parse_tool_calls(text)
    if not calls:
        raise ToolCallParseError("no valid tool call found")
    return calls[0]


def parse_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Extract and validate the tool call(s) of a model turn.

    Accepts either ONE object ``{"tool": …, "args": …}`` or an ARRAY of
    them (a batch of independent lookups — the agent loop executes a batch
    in parallel). Returns the validated ``[(name, args), …]`` list; EMPTY
    when the turn contains no JSON at all (a plain-text answer). Raises
    :class:`ToolCallParseError` with a model-readable reason as soon as a
    candidate LOOKS like a tool call (carries a 'tool' key, or is an array)
    but does not validate — unrelated JSON in prose (no 'tool' key) is
    skipped so a later real call in the same turn can still be found.
    """
    candidates: list[str] = []
    m = _FENCED_JSON_RE.search(text)
    if m:
        candidates.append(m.group(1))
    # Bare value(s): try every '{' start (objects) and '[' start (arrays).
    for i, ch in enumerate(text):
        if ch in "{[":
            candidates.append(text[i:])

    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            obj, _end = decoder.raw_decode(cand.lstrip())
        except (json.JSONDecodeError, ValueError):
            continue  # not JSON here — try the next start position
        items = obj if isinstance(obj, list) else [obj]
        # A single object WITHOUT a 'tool' key is unrelated JSON in prose —
        # skip it and try the next start position. Anything that LOOKS like
        # a tool call (has 'tool', or is an array) is validated strictly.
        if len(items) == 1 and isinstance(items[0], dict) \
                and "tool" not in items[0]:
            continue
        calls: list[tuple[str, dict[str, Any]]] = []
        for pos, it in enumerate(items):
            if not isinstance(it, dict):
                raise ToolCallParseError("JSON is not an object (or array "
                                         "of objects)")
            name = it.get("tool")
            if not isinstance(name, str) or name not in TOOL_SCHEMAS:
                known = ", ".join(TOOL_SCHEMAS)
                raise ToolCallParseError(
                    f"call {pos + 1}: unknown or missing tool {name!r} — "
                    f"expected one of: {known}")
            args_raw = it.get("args", {})
            if not isinstance(args_raw, dict):
                raise ToolCallParseError(
                    f"call {pos + 1}: 'args' must be a JSON object")
            calls.append(_validate_args(name, args_raw))
        if calls:
            return calls
    return []


def _validate_args(
    name: str, args: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Type-check *args* against the tool schema; coerce/strip strings."""
    spec = TOOL_SCHEMAS[name]["args"]
    clean: dict[str, Any] = {}
    for key, (typ, required, _desc) in spec.items():
        val = args.get(key)
        if val is None:
            if required:
                raise ToolCallParseError(f"missing required arg '{key}'")
            continue
        if typ == "str":
            if not isinstance(val, str):
                raise ToolCallParseError(f"arg '{key}' must be a string")
            val = val.strip()
            if not val:
                if required:
                    raise ToolCallParseError(f"required arg '{key}' is empty")
                continue
        clean[key] = val
    # Extra args are ignored (models love to add "notes": ...).
    return name, clean


# The closing paragraphs are the part two callers need to phrase differently.
# ASK_AI answers in prose from an attached KB context; the image rewrite answers
# with a machine-parsed block and has NO attached context. Measured 2026-11-19:
# the shared block ended with "answer in plain text (no JSON)" directly under a
# contract demanding a JSON block, and told the model not to re-verify "what is
# right there" while a roster preview sat in the prompt looking like an answer —
# both push the image rewrite to answer from memory instead of searching.
def tool_prompt_block(*, answer_instruction: str | None = None,
                      mention_attached_context: bool = True) -> str:
    """The system-prompt addendum describing the protocol + tools.

    ``answer_instruction`` replaces the closing "Answering:" paragraph (``None``
    = the chat-path default). ``mention_attached_context`` toggles the "when NOT
    to call tools" paragraph, which only makes sense for a caller that really
    does attach retrieved context.
    """
    from config.settings import RAG_AGENT_SEARCH_TOP_K

    lines = [
        "You have tools to look things up in the knowledge base. On a turn "
        "where you need more information, reply with a JSON tool call (no prose "
        "around it) — either ONE object:",
        '  {"tool": "<name>", "args": {<arguments>}}',
        "or an ARRAY of independent lookups to run in parallel (faster for "
        "enumeration — e.g. reading several sections at once):",
        '  [{"tool": "read_section", "args": {...}}, {"tool": ...}]',
        "",
    ]
    for name, schema in TOOL_SCHEMAS.items():
        args_desc = "; ".join(
            f"{k}{'*' if req else ''}: {desc}"
            for k, (_t, req, desc) in schema["args"].items()
        )
        desc = schema["description"]
        if "%d" in desc:  # only search_kb carries the top-k placeholder
            desc = schema["description"] % RAG_AGENT_SEARCH_TOP_K
        lines.append(f"- {name} — {desc}")
        lines.append(f"  args: {args_desc}   (* = required)")

    closing: list[str] = [""]
    if mention_attached_context:
        closing.append(
            "When NOT to call tools: if the knowledge-base context already "
            "attached to this conversation fully answers the question, answer "
            "directly from it — do not call tools to re-verify what is right "
            "there. Call tools only for what the attached context does not "
            "cover: other files or sections, enumeration ('which/all ...'), "
            "exact names or terms, or which session something happened in.")
    closing.append(
        "Batching: if you need several INDEPENDENT lookups (none needs another's "
        "result), put them all in ONE array so they run in parallel. Only "
        "serialize calls that depend on a previous result.")
    closing.append(answer_instruction or (
        "Answering: after at most a few tool turns, answer in plain text (no "
        "JSON) with the findings, citing file/section per key claim. If nothing "
        "you find is relevant, say plainly that it is not in the rules/campaign "
        "notes instead of guessing."))
    lines += closing
    return "\n".join(lines)


# ── Execution (in-process over the existing index) ────────────────────────

def _scope_filter(scope: str | None) -> Callable[[str], bool] | None:
    if not scope or scope == "all":
        return None
    if scope not in _SCOPE_VALUES:
        raise ToolCallParseError(
            f"scope must be one of {', '.join(_SCOPE_VALUES)} (got {scope!r})")
    if scope == "rules":
        return lambda n: _RULES_MARKER in n
    return lambda n: _RULES_MARKER not in n  # lore: campaign + session notes


async def execute_tool(name: str, args: dict[str, Any]) -> ToolResult:
    """Run a validated tool call: model-readable text (capped) + structured evidence."""
    if name == "search_kb":
        return await _tool_search_kb(args["query"], args.get("scope"))
    if name == "read_section":
        return await _tool_read_section(args["file"], args.get("section"))
    if name == "list_sections":
        return ToolResult(await _tool_list_sections(args.get("file"), args.get("dir")))
    if name == "list_sessions":
        return ToolResult(await _tool_list_sessions())
    if name == "find_in_kb":
        return ToolResult(await _tool_find_in_kb(args.get("term", "")))
    raise ToolCallParseError(f"unknown tool {name!r}")  # defensive


def _cap(text: str) -> str:
    if len(text) <= TOOL_RESULT_CAP:
        return text
    return text[:TOOL_RESULT_CAP] + "\n…[truncated]"


def _corpus_size(idx: object) -> int:
    """How many chunks an index holds — duck-typed for test doubles.

    ``KBVectorIndex.count()`` is the real answer; the fake indexes in the test
    suite (and anything else that walks in) expose ``iter_chunks()`` or a plain
    ``_docs`` list. Same duck pattern as :func:`_retrieval_chunks`.
    """
    count = getattr(idx, "count", None)
    if callable(count):
        return int(count())
    chunks = getattr(idx, "iter_chunks", None)
    if callable(chunks):
        return sum(1 for _ in chunks())
    return len(getattr(idx, "_docs", ()) or ())


async def _tool_search_kb(query: str, scope: str | None = None) -> ToolResult:
    """Dense top-k → rerank (when available) → compact hit list.

    The hits are also returned as `Evidence(kind="hit")` — each with the file and the
    snippet the model actually saw. A search QUERY is not evidence, by construction:
    only the returned rows become Evidence (analysis §19's retag bug)."""
    from config.settings import RAG_AGENT_SEARCH_TOP_K
    from kb.retrievers import _ensure_index_store
    from kb.reranker import rerank, is_available as _rerank_ok

    store = await _ensure_index_store(_kb_path())
    idx = store.get_index() if store is not None else None
    if idx is None or idx.is_empty():
        return ToolResult("The knowledge base index is unavailable right now.")

    keep = _scope_filter(scope)
    top_k = RAG_AGENT_SEARCH_TOP_K
    from config.settings import RAG_DENSE_TOP_K
    from kb.retrievers import _lexical_ranking, reciprocal_rank_fusion

    # Dense and lexical legs are independent — run them CONCURRENTLY (the
    # embedding call and the CPU BM25 pass overlap; saves one full leg of
    # latency per search). A lexical failure degrades to dense-only.
    #
    # A scope filters the CORPUS, never the head of an unscoped ranking (P7 §B).
    # Both legs are windowed (RAG_DENSE_TOP_K, max(top_k*3, 24)) and the old code
    # applied keep() AFTER that cut: with ~6k chunks, an in-scope chunk ranked
    # below both windows never reached the filter and the tool answered "No hits
    # in scope 'rules'" about content that IS indexed — the model then read the
    # file by guessing a name. Ranking every chunk costs a full sort of ~6k rows
    # (<10 ms) and a BM25 pass that already scores every chunk before truncating,
    # so the scoped shape is exact and the unscoped shape keeps its windows.
    unscoped = keep is None

    async def _dense_leg() -> list[tuple[str, str, float]]:
        from kb.retrievers import _dense_leg_state
        off, reason = _dense_leg_state()
        if off:
            # Circuit open / image window: the embed call can only fail —
            # answer from the lexical leg instead of burning a ladder.
            log.debug("search_kb dense leg skipped (%s): lexical-only", reason)
            return []
        ranked, _q_emb = await idx.query_with_embeddings(
            query,
            top_n=RAG_DENSE_TOP_K if unscoped else max(RAG_DENSE_TOP_K, _corpus_size(idx)))
        return [t for t in ranked if keep(t[0])] if keep else list(ranked)

    def _lex_leg() -> list[tuple[str, str, float]]:
        limit = max(top_k * 3, 24) if unscoped else _corpus_size(idx)
        lex = _lexical_ranking(idx, query, limit)
        return [t for t in lex if keep(t[0])] if keep else list(lex)

    dense_res, lex_res = await asyncio.gather(
        _dense_leg(),
        asyncio.to_thread(_lex_leg),
        return_exceptions=True,
    )
    ranked = (list(dense_res) if isinstance(dense_res, list) else [])
    if dense_res is not None and not isinstance(dense_res, list):
        # P7 §J: a lexical failure was logged and a dense failure was not, so the
        # one leg whose failure CHANGES the answer order was the silent one — a
        # stopped embed sidecar made search_kb answer from BM25 alone and left no
        # trace in the logs saying the dense leg was gone (the RAG path logs the
        # same failure; kb.vector_db logs the query itself, but nothing said what
        # the tool did with the failure).
        log.warning("search_kb dense leg failed (%s); lexical ranking only", dense_res)
    base_lists: list[list[tuple[str, str, float]]] = [ranked] if ranked else []
    if isinstance(lex_res, list):
        if lex_res:
            base_lists.append(lex_res)
    elif lex_res is not None:  # noqa: BLE001 — pure enhancement
        log.warning("search_kb lexical leg failed (%s); dense order only", lex_res)
    merged = (reciprocal_rank_fusion(base_lists) if len(base_lists) > 1
              else (base_lists[0] if base_lists else []))

    # Rerank the head of the list when the cross-encoder is up; on any
    # failure keep the merged order (degrades exactly like the fast path).
    from kb.reranker import reranker_circuit_open as _rerank_circuit_open
    if _rerank_ok() and not _rerank_circuit_open() and merged:
        cands = merged[: max(top_k * 3, 24)]
        try:
            scored = await rerank(query, [c for _, c, _ in cands])
            by_content = {c: s for c, s in scored}
            ranked_sorted = sorted(
                cands, key=lambda t: by_content.get(t[1], 0.0), reverse=True)
        except Exception as exc:  # noqa: BLE001 — pure enhancement
            log.warning("search_kb rerank failed (%s); dense order", exc)
            ranked_sorted = cands
    else:
        ranked_sorted = merged

    hits = []
    for name, content, _score in ranked_sorted[:top_k]:
        file_part = name.split(" [")[0] if " [" in name else name
        section = name[len(file_part):].strip(" []") if " [" in name else ""
        snippet = re.sub(r"\s+", " ", content)[:_SNIPPET_CHARS]
        hits.append({"file": file_part, "section": section, "snippet": snippet})

    if not hits:
        return ToolResult(f"No hits for {query!r}"
                          + (f" in scope '{scope}'" if scope else ""))

    # Never emit a truncated JSON array — the model must always get valid
    # JSON. If the full hit list exceeds the tool-output cap, drop hits from
    # the TAIL (least relevant) until it fits.
    def _render(hit_list: list[dict[str, Any]]) -> str:
        return f"{len(hit_list)} hit(s):\n" + json.dumps(hit_list, ensure_ascii=False)

    while hits and len(_render(hits)) > TOOL_RESULT_CAP:
        hits.pop()
    if not hits:
        return ToolResult(f"No usable hits for {query!r} — results exceeded the tool "
                          f"output limit; try a narrower query or scope.")
    evidence = [Evidence(file=h["file"], section=h["section"],
                         text=h["snippet"], kind="hit") for h in hits]
    return ToolResult(_render(hits), evidence)


def _kb_path() -> pathlib.Path:
    from config.settings import KB_PATH
    return pathlib.Path(KB_PATH)


# (P7 §E) There is no second, larger cap for whole-file reads any more: the one
# number the agent loop delivers is TOOL_RESULT_CAP.


def _stem(name: str) -> str:
    """Case/extension-insensitive file identity: 'Player Characters' ≡
    'humblewood/HumbleWood/Player Characters.md' (bare stem, no extension)."""
    s = (name or "").strip().lower()
    for ext in (".markdown", ".md"):
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def _path_stems(name: str) -> list[str]:
    """Lowercased path segments, final segment extension-stripped.

    'humblewood/HumbleWood/Characters/Player Characters.md' →
    ['humblewood', 'humblewood', 'characters', 'player characters']
    """
    segs = [s.lower() for s in (name or "").replace("\\", "/").strip("/").split("/")
            if s]
    if segs:
        segs[-1] = _stem(segs[-1])
    return segs


def _file_matches(file_part: str, file: str) -> bool:
    """Match a chunk's file part against the model's file argument.

    Names are path-shaped since R1 (review 2026-11), but the model names a
    file however the policy or a search hit presented it: a bare stem
    ('Player Characters'), a bare name with extension, a path fragment, or a
    deeper path than the index shows. Two rules, both EXACT-segment (never a
    substring): the file's LAST segment equals the argument's last segment, or
    the argument's segments line up with a trailing run of the indexed path.
    So similarly named files never cross-match — 'Player Character' ≠ 'Player
    Characters.md' — and a directory name ('Characters') never resolves to a
    file.

    Regression fixed here (found 2026-11-18 investigating group-image rewrites):
    the old fuzzy branch compared the argument stem against `_stem(file_part)`,
    which since R1 is the WHOLE PATH — so the bare stem this repo's own rewrite
    policy tells the model to use ('read the Player Characters sheet ONCE')
    never matched, and group rewrites got 'No chunk found' instead of the
    Visual Anchors they were told to copy.
    """
    f = (file or "").strip()
    if not f:
        return False
    if file_part == f or file_part.endswith(f"/{f}"):
        return True
    want, have = _path_stems(f), _path_stems(file_part)
    if not want or not have:
        return False
    # File identity is its LAST segment: either side may be shorter than the
    # other (the model may pass a deeper path than the display name shows).
    if want[-1] == have[-1]:
        return True
    if len(want) > len(have):
        return False
    off = len(have) - len(want)
    return all(have[off + k] == want[k] for k in range(len(want)))


def _near_file_names(file: str, parts: set[str], limit: int = 4) -> list[str]:
    """Indexed files the failed file argument most plausibly meant.

    Turns 'No chunk found' into something the model can ACT on. The argument
    came from the policy or an earlier hit, so naming the real paths makes the
    next call succeed instead of sending the model off to invent characters
    from truncated search snippets (observed live 2026-11-18). Substring
    scoring is deliberate: this is a suggestion list, never a matcher.
    """
    toks = [t for t in _path_stems(file) if t]
    if not toks:
        return []
    scored: list[tuple[int, int, str]] = []
    for p in parts:
        low = p.lower()
        score = sum(1 for t in toks if t in low)
        if not score:
            continue
        if _stem(pathlib.Path(low).name) in toks:
            score += 4  # the file's own name is what the argument asked for
        scored.append((-score, len(p), p))
    scored.sort()
    return [p for _, _, p in scored[:limit]]


def _single_file_on_disk(file_part: str) -> bool:
    """True when exactly ONE file with this bare name exists under the KB root.

    A full-file read is unambiguous only then: several indexed files can
    share a BARE display name (every session folder's notes.md), and their
    chunks are indistinguishable by name alone — those keep the legacy
    capped path instead of one big mixed blob.
    """
    name = pathlib.Path(file_part).name
    if not name:
        return False
    try:
        hits = [p for p in _kb_path().rglob(name) if p.is_file()]
    except OSError:
        return False
    return len(hits) == 1


def _retrieval_chunks(idx: KBVectorIndex) -> list[tuple[str, str]]:
    """(name, content) for every chunk, in the name space tools should use.

    Prefers ``iter_retrieval_chunks`` (path-shaped ``retrieval_name`` —
    what ``search_kb`` hits show the model, and the only shape a *directory*
    argument can match). Falls back to ``iter_chunks`` for duck-typed test
    indexes. R1, RAG code review 2026-11.
    """
    it = getattr(idx, "iter_retrieval_chunks", None)
    if it is not None:
        return list(it())
    return list(idx.iter_chunks())


def _dir_matches(file_part: str, dir: str, fuzzy: bool = False) -> bool:
    """Match a chunk's file part against the model's directory argument.

    Accepts a path or path fragment (``HumbleWood``, ``DnDRules/books``,
    ``HumbleWood/SessionLogs``) matched as a CONTIGUOUS run of path
    segments — so a fragment matches where it sits in the hierarchy
    ('DnDRules/books' is satisfied by 'DnDRules/books/Warlock.md' but not
    'DnDRules/equipment.md'), and the whole KB subtree under the fragment
    matches too. The strict pass compares segments case-sensitively (the
    names come straight out of search_kb output); only when strict finds
    NOTHING does list_sections retry with ``fuzzy=True``: case-insensitive
    stem comparison, so 'dnd_rules' → 'DnDRules'. A single-segment fuzzy
    match never lands on the KB root folder name — every real path sits
    under it, so it would silently mean 'the whole KB'. R1, review 2026-11.
    """
    want = [s for s in (dir or "").replace("\\", "/").strip("/").split("/") if s]
    if not want:
        return False
    segs = [s for s in file_part.replace("\\", "/").split("/")[:-1] if s]
    n, m = len(segs), len(want)
    if not fuzzy:
        for i in range(n - m + 1):
            if all(segs[i + k] == want[k] for k in range(m)):
                return True
        return False
    def norm(s: str) -> str:  # named, not a lambda: an untyped lambda is a hole in a typed module (P14 §E)
        return s.lower().replace("_", "").replace(" ", "")
    low, wlow = [norm(s) for s in segs], [norm(s) for s in want]
    if m == 1 and wlow[0] == _kb_root_name():
        return False
    for i in range(n - m + 1):
        if all(low[i + k] == wlow[k] for k in range(m)):
            return True
    return False


_ROOT_NAME: str | None = None


def _kb_root_name() -> str:
    """Name of the KB root directory (cached; prefix of every real path)."""
    global _ROOT_NAME
    if _ROOT_NAME is None:
        try:
            _ROOT_NAME = _kb_path().resolve().name.lower()
        except OSError:
            _ROOT_NAME = ""
    return _ROOT_NAME


async def _tool_read_section(file: str, section: str | None = None) -> ToolResult:
    """Full chunk text for (file[, section fragment]).

    A bare stem ('Player Characters') resolves to the whole file when its
    name is unique on disk — EVERY section of it in one shot (#42,
    2026-10-28: the old 3-chunk cap returned only the first sections of a
    multi-section sheet, so group-scene rewrites never saw all anchors).

    A whole-file read is bounded by ``TOOL_RESULT_CAP`` — the same number the
    agent loop delivers (P7 §E). Sections that fit ship whole; what does not fit
    is NAMED, not silently dropped, so the next call can ask for it.
    """
    from kb.retrievers import _ensure_index_store

    store = await _ensure_index_store(_kb_path())
    idx = store.get_index() if store is not None else None
    if idx is None or idx.is_empty():
        return ToolResult("The knowledge base index is unavailable right now.")

    matches: list[tuple[str, str]] = []
    seen_parts: set[str] = set()   # file parts seen, used by the no-match hint
    for name, content in _retrieval_chunks(idx):
        file_part = name.split(" [", 1)[0]
        seen_parts.add(file_part)
        if not _file_matches(file_part, file):
            continue
        if section:
            sec = name[len(file_part):].strip(" []") if " [" in name else ""
            if section.lower() not in sec.lower():
                continue
        matches.append((name, content))

    # Full-file read: the argument names ONE file whose bare name is unique
    # on disk → return ALL its (section-filtered) chunks in document order.
    distinct_parts = {n.split(" [")[0] if " [" in n else n
                      for n, _c in matches}
    if (matches and len(distinct_parts) == 1
            and _single_file_on_disk(next(iter(distinct_parts)))):
        text = _whole_file_read(file, matches)
        opened = matches[0][0].split(" [", 1)[0]
        return ToolResult(text, [Evidence(file=opened, text=text, kind="read")])

    # Every session folder's notes is indexed under the SAME bare name
    # ('notes.md'), so a bare-name hit set is ambiguous across sessions —
    # but a session FOLDER name is unique. If the argument names one, read
    # its notes.md straight from disk (unambiguous, complete).
    if len(matches) != 1:
        folder_text = _session_folder_text(file)
        if folder_text is not None:
            text = _cap(folder_text)
            return ToolResult(text, [Evidence(file=file, text=text, kind="read")])

    if not matches:
        # A dead end here costs the whole request. The policy names sheets by
        # their human name, so a miss is usually a naming problem, not a
        # missing file: name the closest indexed files so one retry succeeds.
        near = _near_file_names(file, seen_parts)
        hint = (" — closest indexed files; re-read with one of these EXACT "
                "names: " + ", ".join(near)) if near else ""
        return ToolResult(f"No chunk found for file={file!r}" + hint + (
            f" section~{section!r}" if section else ""))
    parts = []
    evidence: list[Evidence] = []
    for name, content in matches[:3]:
        parts.append(f"### {name}\n{content}")
        file_part = name.split(" [", 1)[0]
        evidence.append(Evidence(file=file_part,
                                 section=name[len(file_part):].strip(" []"),
                                 text=content, kind="read"))
    return ToolResult(_cap("\n\n".join(parts)), evidence)


def _section_label(name: str) -> str:
    """The section path of an index chunk name ``"<file> [<section>]"``."""
    file_part = name.split(" [", 1)[0]
    return (name[len(file_part):].strip(" []") or "Full Document")[:60]


def _whole_file_read(file: str, matches: list[tuple[str, str]]) -> str:
    """Every section of one file that fits ``TOOL_RESULT_CAP``, plus an honest note.

    P7 §E. The old path assembled up to 40 000 chars here and bot_core.agent_loop
    sliced every tool message at a hard-coded 4000: on the real party sheet the
    tool produced 30 370 chars / 12 sections, the model received 4 000 chars /
    2 sections cut mid-sentence, and the turn log recorded result_chars=30370 —
    so the log said the model had the whole sheet. Filling section-by-section
    keeps the result inside the budget that is actually delivered, and a section
    that does not fit is NAMED (with a re-read recipe) instead of vanishing.
    """
    room = TOOL_RESULT_CAP - min(_SECTION_NOTE_RESERVE,
                                max(120, TOOL_RESULT_CAP // 4))
    parts: list[str] = []
    omitted: list[str] = []
    for name, content in matches:
        block = f"### {name}\n{content}"
        if len(block) <= room:
            parts.append(block)
            room -= len(block)
            continue
        if room >= _MIN_PARTIAL_SECTION:
            # A head worth reading ships, marked as incomplete; the section is
            # still named below so the follow-up call is possible.
            parts.append(block[:room] + "\n…[section continues — the cap was reached]")
            room = 0
        omitted.append(_section_label(name))

    body = "\n\n".join(parts)
    if omitted:
        note = (
            f"\n\n…[{len(omitted)} of {len(matches)} section(s) not shown — "
            f"{file!r} exceeds the {TOOL_RESULT_CAP}-char tool-result limit. "
            f"Not shown: {', '.join(omitted[:4])}"
            + (f" (+{len(omitted) - 4} more)" if len(omitted) > 4 else "")
            + f". Ask for one: read_section(file={file!r}, section={omitted[0]!r})."
        )
        if len(body) + len(note) > TOOL_RESULT_CAP:
            # The CAP is the guarantee; the names are the bonus. Shorten the
            # note rather than overshoot the budget the loop delivers.
            note = (f"\n\n…[{len(omitted)} of {len(matches)} section(s) not shown — "
                    f"{file!r} exceeds the {TOOL_RESULT_CAP}-char limit; re-read with "
                    f"read_section(file={file!r}, section=…)")
        if len(body) + len(note) > TOOL_RESULT_CAP:
            note = note[:max(0, TOOL_RESULT_CAP - len(body))]
        body += note
    return body


def _session_folder_text(folder_name: str) -> str | None:
    """Full notes.md of a session folder, matched by exact folder name.

    Returns None when no ``SessionLogs/<folder_name>/notes.md`` exists under
    the KB root — callers fall back to chunk matching then.
    """
    target = pathlib.Path(folder_name.strip()).name.lower()
    if not target:
        return None
    root = _kb_path()
    for log_dir in root.rglob("SessionLogs"):
        if not log_dir.is_dir():
            continue
        candidate = log_dir / target
        notes = candidate / "notes.md"
        if candidate.is_dir() and notes.is_file():
            text = notes.read_text(encoding="utf-8", errors="replace")
            return f"### {target}/notes.md\n{text}"
    return None


_FIND_MAX_LOCATIONS = 40           # presence-list cap (§3.2 output budget)


async def _tool_find_in_kb(term: str) -> str:
    """Complete case-insensitive presence list for *term* across all chunks.

    Pure CPU substring scan (no embedding, no rerank — milliseconds even on
    the full 5.7k-chunk index), so it is safe to batch with other calls. A
    term can hit many chunks of one section; locations are deduped to
    file+section with a match count, capped at _FIND_MAX_LOCATIONS.
    """
    if not term:
        raise ToolCallParseError("missing required arg 'term'")
    from kb.retrievers import _ensure_index_store

    store = await _ensure_index_store(_kb_path())
    idx = store.get_index() if store is not None else None
    if idx is None or idx.is_empty():
        return "The knowledge base index is unavailable right now."
    needle = term.lower()

    def _scan() -> dict[str, int]:
        counts: dict[str, int] = {}
        # retrieval_name is path-shaped and UNIQUE per chunk — the bare
        # display_name collides across session folders (every folder has a
        # notes.md), merging distinct locations into one bogus line (R1).
        for name, content in _retrieval_chunks(idx):
            n = content.lower().count(needle)
            if n:
                counts[name] = counts.get(name, 0) + n
        return counts

    counts = await asyncio.to_thread(_scan)
    if not counts:
        return f"No chunk contains {term!r}."
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    lines = [f"{len(counts)} location(s) contain {term!r} "
             f"({sum(counts.values())} occurrence(s)):"]
    shown = 0
    for name, n in ranked:
        if shown >= _FIND_MAX_LOCATIONS:
            lines.append(f"…and {len(counts) - shown} more location(s) "
                         f"(narrow the term).")
            break
        lines.append(f"- {name}  ×{n}" if n > 1 else f"- {name}")
        shown += 1
    return _cap("\n".join(lines))


@dataclass(frozen=True)
class _SessionEntry:
    """One campaign session folder (see _session_roster_entries)."""

    ordinal: str
    date: str
    title: str
    folder: str
    path: pathlib.Path
    teaser: str


def _session_roster_entries() -> list[_SessionEntry]:
    """Chronological campaign session roster (oldest first).

    Session folders are numbered (``SESSION_02_Title`` — the date is no
    longer part of the name), so the **folder number sets the order** and the
    date comes from the file's ``- Started:`` header line when there is one.
    The ordinal is the 1-based POSITION in that order, which is what
    ``/session_file N`` matches on and what the tool contract says to the model
    ("'session 1' = oldest") — a vault with a gap still gets a dense roster, and
    every line prints the exact folder name beside the ordinal. The legacy
    date-named form (``2026-10-20_02_Title``) is still parsed so a not-yet-
    migrated vault keeps working. Shared between the ``list_sessions`` tool and
    the /session_file command — one source of truth for the ordinals.

    Until P7 §G the order was ``(date, number)``, so a folder whose notes file
    had no ``- Started:`` line got ``date=""`` and sorted BEFORE every dated
    folder: with SESSION_01 (dated) and SESSION_02 (no Started line) the model
    was told SESSION_02 was "Session 1" and /session_file 1 returned it. A
    missing header line is not evidence that a session predates the campaign,
    and a vault that stopped putting dates in folder names cannot be ordered by
    them.
    """
    root = _kb_path()
    folders: list[pathlib.Path] = []
    for log_dir in root.rglob("SessionLogs"):
        if not log_dir.is_dir():
            continue
        folders.extend(d for d in sorted(log_dir.iterdir())
                       if d.is_dir() and (d / "notes.md").is_file())

    parsed: list[tuple[tuple[int, str, str], _SessionEntry]] = []
    for d in folders:
        text = ""
        try:
            text = (d / "notes.md").read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
        # Folder names: 'SESSION_NN' or 'SESSION_NN_Title_With_Gaps' (the
        # number is everything after the prefix's underscore; underscores in
        # the title are kept), or the legacy 'YYYY-MM-DD_NN[_Title]'.
        m = re.match(r"^SESSION_(\d+)(?:[_](.*))?$", d.name)
        if m:
            index = int(m.group(1)) if m.group(1).isdigit() else 0
            title = (m.group(2) or "").strip()
            dm = re.search(r"^- Started:\s*(\d{4}-\d{2}-\d{2})", text, flags=re.MULTILINE)
            date = dm.group(1) if dm else ""
        else:
            m = re.match(r"^(\d{4}-\d{2}-\d{2})_(\d+)(?:[_](.*))?$", d.name)
            date = m.group(1) if m else ""
            title = (m.group(3) or "").strip() if m else ""
            index = int(m.group(2)) if m and m.group(2).isdigit() else 0
        # The number orders the roster; the date only breaks a tie between two
        # folders carrying the same number, and the name makes the order total
        # (a re-named or hand-made folder must not depend on rglob order).
        parsed.append(((index, date, d.name), _SessionEntry(
            ordinal="", date=date, title=title, folder=d.name, path=d,
            teaser=_first_line_teaser(text),
        )))
    parsed.sort(key=lambda pair: pair[0])
    return [
        replace(entry, ordinal=str(ordinal))
        for ordinal, (_key, entry) in enumerate(parsed, 1)
    ]


async def _tool_list_sessions() -> str:
    """Chronological campaign session roster with the vault's own ordinals.

    Hands the model both the ordinal and the exact folder name for a
    follow-up read_section (see _session_roster_entries).
    """
    entries = _session_roster_entries()
    if not entries:
        return "No session logs found under the knowledge base."

    header = f"{len(entries)} campaign session(s), oldest → newest:"
    blocks: list[str] = []
    for e in entries:
        head = f"Session {e.ordinal}"
        if e.date:
            head += f" · {e.date}"
        if e.title:
            head += f" · {e.title}"
        block = f"{head} — folder `{e.folder}`"
        if e.teaser:
            block += f"\n    {e.teaser}"
        blocks.append(block)

    tail_note = ("To read a session's full notes: "
                 'read_section(file="<folder name>").')
    body = "\n".join(blocks) + "\n\n" + tail_note
    if len(header) + 1 + len(body) <= TOOL_RESULT_CAP:
        return f"{header}\n{body}"

    # P7 §I: _cap keeps the HEAD, which for a list ordered oldest → newest drops
    # the NEWEST entries. Measured on a 40-session vault: the roster named 31 and
    # SESSION_33…40 were invisible to the model — the sessions a question about
    # the campaign is most likely to need. A capped roster keeps the TAIL and says
    # how many older ones it left out.
    omitted = 0
    while blocks:
        note = (f"…{omitted + 1} older session(s) omitted (oldest → newest)…"
                if omitted else "")
        candidate = "\n".join(x for x in (header, note, *blocks, tail_note) if x)
        if len(candidate) <= TOOL_RESULT_CAP:
            return candidate
        blocks.pop(0)
        omitted += 1
    # Even one entry plus the framing does not fit: say what is there instead of
    # sending nothing (the count above is still the true count on disk).
    return (f"{header}\n{omitted} session(s) omitted to fit the tool output "
            f"limit; the newest is in folder `{entries[-1].folder}` — "
            'read it with read_section(file="<folder name>").')


_TEASER_SKIP = re.compile(
    r"^(session:|started:|ended:|notes:|what happened:)|^\(no notes?\)$",
    re.IGNORECASE)


def _first_line_teaser(text: str, limit: int = 160) -> str:
    """First MEANINGFUL line of a session notes file (teaser for the roster).

    Takes the file text (the roster already read it for the date line).
    Skips structural lines by their ORIGINAL form — markdown headers
    ('# Session: …', '## Notes', '## Overview'), the '- Started/Ended/Notes:'
    metadata (including the pointer to the notes attachment), '(no notes)'
    placeholders and the 'What happened:' lead-in — so the teaser is actual
    content (or the overview's first bullet).
    """
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("---"):
            continue
        if stripped.startswith("#"):
            continue  # structural header, not content
        line = re.sub(r"^\s*(\*+|-+)?\s*", "", stripped).strip()
        if not line or _TEASER_SKIP.search(line):
            continue
        return re.sub(r"\s+", " ", line)[:limit]
    return "(no notes)"


async def _tool_list_sections(file: str | None = None, dir: str | None = None) -> str:
    """Heading-path outline of one file, or files+sections under a dir."""
    if not file and not dir:
        raise ToolCallParseError("give 'file' or 'dir'")

    from kb.retrievers import _ensure_index_store
    store = await _ensure_index_store(_kb_path())
    idx = store.get_index() if store is not None else None
    if idx is None or idx.is_empty():
        return "The knowledge base index is unavailable right now."

    chunks = _retrieval_chunks(idx)
    fuzzy = False
    by_file: dict[str, list[str]] = {}
    for _round in range(2):
        fuzzy = _round == 1  # retry dir matching case-insensitively only
        #                    when the strict pass found nothing
        for name, _content in chunks:
            file_part = name.split(" [")[0] if " [" in name else name
            if file and not _file_matches(file_part, file):
                continue
            if dir and not _dir_matches(file_part, dir, fuzzy=fuzzy):
                continue
            sec = name[len(file_part):].strip(" []") if " [" in name else "(full document)"
            bucket = by_file.setdefault(file_part, [])
            if sec not in bucket:
                bucket.append(sec)
        if by_file:
            break
    if not by_file:
        hint = ""
        if dir and not file:
            hint = (" — 'dir' must name a folder as search_kb paths show it "
                    "(e.g. 'DnDRules/books')")
        return f"Nothing found for {file or dir!r}{hint}"
    lines: list[str] = []
    for f, secs in sorted(by_file.items()):
        lines.append(f"{f} ({len(secs)} section(s))")
        for s in secs[:60]:
            lines.append(f"  - {s}")
        if len(secs) > 60:
            lines.append(f"  … and {len(secs) - 60} more")
    return _cap("\n".join(lines))
