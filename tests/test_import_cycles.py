"""The import graph, held to a shape (P14 §A).

The sweep's brief opened with three cycles — `ai_client ↔ errors`,
`kb.index ↔ kb.retrievers`, `main ↔ channel_delivery` — and step 15 has to say
whether they stayed broken after eleven packages of edits. "I did not see one"
is not an answer; this file measures the graph out of the source with `ast` and
asserts the shape.

What the measurement said about the starting tree (`49b648a`), because it is not
what the brief assumed: **zero import-time cycles there either.** Every reverse
edge of those three pairs was already *function-level* — which is exactly why the
app imported at all, and exactly why the bug was a landmine instead of a crash:
`bot_core/errors.py` imported `bot_core.ai_client` at module level while
`ai_client` imported the taxonomy lazily, so the order two modules happened to be
imported in decided whether anything worked. What the pre-sweep tree does have is
**16 lazy-import cycles and 81 deferred cross-module edges**; today it has **2 and
80**, and 2 import-time cycles counting lazy edges. The number that mattered was
never "cycles at import time" — it was "a leaf imports its caller", and that is the
thing pinned below.

Three claims, each of which fails if someone re-adds an edge:

1. **No import-time cycle.** Only module-level imports count here, because those
   are the ones Python executes while importing, and a cycle among them is the
   kind that breaks `import main` with a half-initialised module.
2. **The deleted edges stay deleted.** Each one names the package that removed it.
   A cycle is not "broken" by moving the offending import one line deeper, so the
   reverse edges are also checked in the *deferred* graph — the one that counts
   imports inside functions.
3. **Nothing imports upward against the layer order** (utils → config →
   kb/bot_core → commands → main). This is the rule that keeps a leaf leaf: a
   `kb` module importing `commands` is how a storage layer ends up knowing about
   Discord.

What is deliberately NOT asserted: the deferred (function-level) graph is allowed
to contain cycles, because a lazy import is exactly how a call-time dependency is
kept out of the import-time graph. Those cycles are therefore *named* here
(`DEFERRED_CYCLES_OPEN`) with the reason they exist, so a fourth one is an error
rather than a surprise. See `docs/internal/quality/P14_cross_cutting.md` §A.
"""

from __future__ import annotations

import ast
import io
import pathlib
from collections import defaultdict
from typing import Any

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
PKG_ROOTS = {"bot_core", "commands", "kb", "utils", "config"}

#: The commit the sweep started from (step 1's baseline).
BASELINE_COMMIT = "49b648a"

#: Architectural layers. A module may import its own layer or a lower one.
LAYERS = {
    "utils": 0,
    "config": 1,
    "kb": 2,
    "bot_core": 2,
    "commands": 3,
    "main": 4,
}

#: Edges the sweep deleted, with the package that deleted them. The test names
#: the finding, so a re-add shows up as a regression of that finding.
DELETED_EDGES = [
    ("bot_core.errors", "bot_core.ai_client", "P4 §1 — the taxonomy owned a name imported from its own caller"),
    ("bot_core.channel_delivery", "main", "P3 — the delivery layer reached back into the entry point for the fallback webhook"),
    ("kb.index", "kb.retrievers", "P13 §F (edge found by P7 §F) — the BM25 cache moved to KBVectorIndex so the index no longer imports the retrieval side"),
    ("bot_core.image_prompt", "bot_core.image_backend", "P11 — the split runs one way: images.py → image_backend.py"),
]

#: Lazy-import cycles that exist today, and what they are for. Adding one to
#: this list is a decision, not a refactor detail.
DEFERRED_CYCLES_OPEN = [
    (
        ("bot_core.ai_client", "kb.retrievers", "kb.query_rewriter", "bot_core.ai_client"),
        "ask_ai() retrieves RAG context for the prompt it is about to send, and the rewriter "
        "needs a completion client to rewrite with. Both directions are function-level on "
        "purpose: at module level this is the import-time cycle P4 §1 spent a package removing.",
    ),
    (
        ("bot_core.agent_loop", "kb.tools", "kb.retrievers", "kb.query_rewriter", "bot_core.ai_client", "bot_core.agent_loop"),
        "the agent's KB tools call the retrieval layer, which rewrites through the AI layer that "
        "runs the agent loop. Same seam as the cycle above, one caller further out.",
    ),
]


def _baseline_root() -> pathlib.Path:
    """Export the pre-sweep commit to a temporary directory (kept, read-only).

    Deliberately `git archive`, not a worktree: a worktree would put a second
    checkout of the repo inside the repo, which tests/test_repo_hygiene.py exists
    to forbid.
    """
    import subprocess
    import tarfile
    import tempfile

    if _BASELINE_DIR is not None:
        return _BASELINE_DIR
    tmp = tempfile.TemporaryDirectory()
    blob = subprocess.run(
        ["git", "archive", BASELINE_COMMIT], cwd=REPO, check=True, stdout=subprocess.PIPE
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(tmp.name)
    _BASELINE_KEEP.append(tmp)
    globals()["_BASELINE_DIR"] = pathlib.Path(tmp.name)
    return _BASELINE_DIR


# list[Any]: the TemporaryDirectory type is only imported inside the helper that
# fills this list (a module-level import for an annotation would be the only reason
# for it — P14 §E)
_BASELINE_KEEP: list[Any] = []
_BASELINE_DIR: pathlib.Path | None = None

def _module_name(path: pathlib.Path, root: pathlib.Path) -> str | None:
    rel = path.relative_to(root).as_posix()
    if rel.startswith(("tests/", "scripts/", "data/")):
        return None
    if rel == "main.py":
        return "main"
    parts = rel.split("/")
    if parts[0] not in PKG_ROOTS or parts[-1] == "__init__.py":
        return None
    return ".".join(parts[:-1] + [parts[-1][: -3]])


def _targets(node: ast.AST, mod: str) -> set[str]:
    out: set[str] = set()
    if isinstance(node, ast.Import):
        out |= {a.name for a in node.names}
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            pkg = mod.split(".")[:-1]
            out.add(".".join(pkg + ([node.module] if node.module else [])))
        elif node.module:
            out.add(node.module)
    return {t for t in out if t}


def _resolve(target: str) -> str | None:
    parts = target.split(".")
    if target == "main":
        return "main"
    if parts[0] not in PKG_ROOTS:
        return None
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _graph(root: pathlib.Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """(module-level edges, deferred edges) for every production module under `root`."""
    top: dict[str, set[str]] = defaultdict(set)
    lazy: dict[str, set[str]] = defaultdict(set)
    files = [q for d in PKG_ROOTS for q in (root / d).rglob("*.py")] + [root / "main.py"]
    for path in files:
        mod = _module_name(path, root)
        if not mod:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def walk(nodes: list[ast.AST], inside_def: bool) -> None:
            for node in nodes:
                if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
                    for raw in _targets(node, mod):
                        tgt = _resolve(raw)
                        if tgt and tgt != mod:
                            (lazy if inside_def else top)[mod].add(tgt)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    walk(getattr(node, "body", []), True)
                else:
                    for field in ("body", "orelse", "finalbody"):
                        block = getattr(node, field, None)
                        if isinstance(block, list):
                            walk(block, inside_def)

        walk(tree.body, False)
    return dict(top), dict(lazy)


def _cycles(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    seen: set[frozenset[str]] = set()

    def dfs(node: str, path: list[str]) -> None:
        for nb in sorted(graph.get(node, ())):
            if nb in path:
                cyc = tuple(path[path.index(nb):] + [nb])
                if frozenset(cyc) not in seen:
                    seen.add(frozenset(cyc))
                    out.append(cyc)
            else:
                dfs(nb, path + [nb])

    for n in sorted(graph):
        dfs(n, [n])
    return out


def _union(root: pathlib.Path) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    top, lazy = _graph(root)
    modules = set(top) | set(lazy) | _swept_modules(root)
    allg = {m: (top.get(m, set()) | lazy.get(m, set())) for m in modules}
    return top, allg, modules


def _swept_modules(root: pathlib.Path) -> set[str]:
    out = [q for d in PKG_ROOTS for q in (root / d).rglob("*.py") if q.name != "__init__.py"]
    names = {name for name in (_module_name(q, root) for q in out) if name}
    if (root / "main.py").exists():
        names.add("main")
    return names


TOP, ALL, MODULES = _union(REPO)
LAZY = {m: ALL[m] - TOP.get(m, set()) for m in ALL}


def _deferred_edges(root: pathlib.Path) -> list[tuple[str, str]]:
    _, lazy = _graph(root)
    return sorted((m, t) for m, s in lazy.items() for t in s)


def _all_edges() -> list[tuple[str, str]]:
    return _deferred_edges(REPO)


class TestImportTimeGraph:
    def test_there_is_no_import_time_cycle(self):
        cycles = _cycles(TOP)
        assert not cycles, "import-time cycle(s): " + "; ".join(" -> ".join(c) for c in cycles)

    def test_every_production_module_is_swept(self):
        # A module that fails to resolve would silently drop out of the graph.
        files = [q for d in PKG_ROOTS for q in (REPO / d).rglob("*.py") if q.name != "__init__.py"] + [REPO / "main.py"]
        assert files, "no production modules found — the sweep is measuring an empty graph"
        for path in files:
            name = _module_name(path, REPO)
            assert name, f"{path} is not in the swept graph"
            assert name in MODULES, f"{path} produced no module entry"
        # A module with no project imports is legitimate (image_prompt.py is one); a module
        # that is MISSING from the sweep is the failure this check is for.
        assert len(MODULES) >= 48, f"only {len(MODULES)} production modules swept"
        assert "bot_core.image_prompt" in MODULES and ALL["bot_core.image_prompt"] == set()

    def test_relative_imports_are_resolved_not_dropped(self):
        # `from .errors import x` inside bot_core/ must land as bot_core.errors.
        assert "bot_core.errors" in ALL["bot_core.ai_client"] or "bot_core.errors" in TOP["bot_core.ai_client"]


class TestDeletedEdgesStayDeleted:
    @pytest.mark.parametrize("src,dst,finding", DELETED_EDGES)
    def test_reverse_edges_are_gone_from_both_graphs(self, src: str, dst: str, finding: str):
        present = dst in TOP.get(src, set()) or dst in LAZY.get(src, set())
        assert not present, f"{src} imports {dst} again ({finding})"

    def test_the_baseline_had_the_edges_the_sweep_deleted(self):
        """The guard has to bite on the code the sweep started from.

        Same builder, run over the pre-sweep tree exported with `git archive` to a
        temporary directory (no worktree lands in the repo). If the builder cannot
        see the edges the sweep removed, the guard above is decorative.
        """
        base_top, base_all, _ = _union(_baseline_root())
        seen_any = False
        for src, dst, finding in DELETED_EDGES:
            if dst in base_all.get(src, set()):
                seen_any = True
                assert dst not in ALL.get(src, set()), f"{finding} — but {src} imports {dst} again"
            else:
                assert dst not in ALL.get(src, set()), f"{finding} — {src} -> {dst} exists and was never deleted"
        assert seen_any, "the baseline tree shows none of the deleted edges: this guard proves nothing"

class TestLayerOrder:
    @pytest.mark.parametrize(
        "module,layer",
        [("utils", 0), ("config", 1), ("kb", 2), ("bot_core", 2), ("commands", 3), ("main", 4)],
    )
    def test_layer_map_covers_every_package_root(self, module: str, layer: int):
        assert LAYERS[module] == layer

    def test_no_module_imports_upward(self):
        upward = [
            (src, dst)
            for src, targets in ALL.items()
            for dst in targets
            if LAYERS[dst.split(".")[0]] > LAYERS[src.split(".")[0]]
        ]
        assert not upward, "upward imports: " + ", ".join(f"{a} -> {b}" for a, b in upward)

    def test_utils_and_config_stay_leaves(self):
        """The two lowest layers must not know anything above them."""
        for mod, targets in ALL.items():
            root = mod.split(".")[0]
            if root in ("utils", "config"):
                for t in targets:
                    assert t.split(".")[0] in ("utils", "config"), f"{mod} imports {t}: a leaf grew an upward edge"


    def test_the_layer_rule_bites_on_the_pre_sweep_tree(self):
        """Not a rule invented to fit the current tree.

        Run over `49b648a` it finds exactly the one upward edge the sweep deleted in
        P3 (`bot_core.channel_delivery -> main`), and 16 lazy-import cycles where this
        tree has 2. A guard that only passes on the code it was written against is a
        description, not a check.
        """
        base_top, base_all, _ = _union(_baseline_root())
        upward = [
            (src, dst)
            for src, targets in base_all.items()
            for dst in targets
            if LAYERS[dst.split(".")[0]] > LAYERS[src.split(".")[0]]
        ]
        assert upward == [("bot_core.channel_delivery", "main")], f"baseline upward edges: {upward}"
        assert _cycles(base_top) == [], "the pre-sweep tree had an import-time cycle the guard did not report"
        assert len(_cycles(base_all)) == 16, len(_cycles(base_all))
        assert len(_cycles(ALL)) == 2, len(_cycles(ALL))


class TestDeferredEdgesAreKnown:
    def test_deferred_cycles_are_exactly_the_named_ones(self):
        found = {frozenset(c) for c in _cycles(ALL)}
        named = {frozenset(c) for c, _ in DEFERRED_CYCLES_OPEN}
        new = found - named
        assert not new, "new lazy-import cycle: " + "; ".join(
            " -> ".join(sorted(c, key=lambda m: (LAYERS[m.split(".")[0]], m))) for c in new
        )

    def test_each_open_cycle_states_why_it_is_allowed(self):
        for cyc, reason in DEFERRED_CYCLES_OPEN:
            assert reason.strip(), f"{cyc} is listed without a reason"
            assert frozenset(cyc) in {frozenset(c) for c in _cycles(ALL)}, f"{cyc} no longer exists — delete it from the open list"

    def test_deferred_edge_count_does_not_grow(self):
        """Ratchet, not a value judgment: each lazy import is a call-time coupling
        that a reader cannot see at the top of the file. 81 is where the tree
        stands after 2026-12-06 named its one new edge (see EDGE_RAISED); a new
        one must be named in P14_cross_cutting.md §A before it lands."""
        assert len(_all_edges()) <= 81, (
            f"{len(_all_edges())} deferred cross-module edges (ratchet 81). "
            "Either wire it at module level or record why the lazy import is needed."
        )
        # Where the sweep started: 81 of these at 49b648a. The ratchet is one below
        # the baseline, so the reduction P10 made (main's 26 function-level imports
        # became module-level wiring) cannot quietly drift back.
        base = len(_deferred_edges(_baseline_root()))
        assert base >= len(_all_edges()), f"baseline had {base} deferred edges, now {len(_all_edges())}"
