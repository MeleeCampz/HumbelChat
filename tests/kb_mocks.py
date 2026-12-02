"""Shared offline doubles for the KB packages (P12).

Before this file existed the suite carried eight copies of a fake embedding
backend — `FakeEmbedder` in five files, `_FakeEmbedder` in two, one nested in a
test class — each recording a little differently (`embedded` here, `calls` as an
int there, `calls` as a list somewhere else, `call_count`+`encoded_texts` in a
fourth). That is how a test suite drifts: the double a fix depends on is the one
in the file that was edited, and the copy in the file that was not kept the old
shape.

One double, one vocabulary:

  encodes      list[list[str]] — the batches asked for, in order
  embedded     list[str]       — every text asked for, flat
  call_count   int             — batches (= HTTP-shaped calls the real client made)
  calls        int             — alias of call_count (the name older tests used)
  batch_calls  list[tuple[int, int]] — every (done, total) the on_batch hook got

`encode` mirrors the real client's contract where the tests depend on it: the
`on_batch` progress hook (#70) is called and awaited if it returns an awaitable,
and a failing backend raises rather than returning empty vectors.

Vector shape is deterministic and content-derived by default — identical vectors
for different texts hide dedupe and similarity behaviour, so a fixed vector is a
choice you make with `vector=[…]`, not the default.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any


def text_vector(text: str, dims: int = 8) -> list[float]:
    """Deterministic vector derived from the text (no model, no network)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [round(b / 255.0, 6) for b in digest[:dims]]


class FakeEmbedder:
    """Drop-in for `kb.embedder.Embedder` — deterministic, offline, self-recording.

    Constructor keywords mirror the real one so a test can patch the class where
    the production code constructs it (`KBIndexStore` builds it with
    `model_name=`, `batch_size=`, `backend=`, `fallback_local=`).
    """

    def __init__(
        self,
        model_name: str = "fake",
        *,
        batch_size: int = 8,
        backend: str = "auto",
        fallback_local: bool = False,
        vector: Sequence[float] | None = None,
        fail: bool = False,
        error: BaseException | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.backend = backend
        self.fallback_local = fallback_local
        self.vector = list(vector) if vector is not None else None
        self.fail = fail
        self.error = error

        self.encodes: list[list[str]] = []
        self.embedded: list[str] = []
        self.call_count = 0
        self.batch_calls: list[tuple[int, int]] = []
        FakeEmbedder.instances.append(self)

    # Instances production code constructed itself (patched class), newest last.
    # ONE list on the base, looked up dynamically, so clearing FakeEmbedder.instances
    # clears the down-subclass instances too.
    instances: list["FakeEmbedder"] = []

    # Older test files counted with `.calls`; kept as an alias so the migration
    # did not have to rewrite every assertion.
    @property
    def calls(self) -> int:
        return self.call_count

    @property
    def encoded_texts(self) -> list[str]:
        return self.embedded

    def _vector(self) -> list[float]:
        return list(self.vector) if self.vector is not None else text_vector("x")

    async def encode(
        self,
        texts: Sequence[str],
        on_batch: Any = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        batch = list(texts)
        self.encodes.append(batch)
        self.embedded.extend(batch)
        self.call_count += 1

        if self.fail or self.error is not None:
            raise self.error or RuntimeError("embedding backend down (simulated)")

        if on_batch is not None:
            result = on_batch(len(batch), len(batch))
            if hasattr(result, "__await__"):
                await result
            self.batch_calls.append((len(batch), len(batch)))

        # A fixed vector when the test asked for one; otherwise content-derived so
        # two different texts do not collapse onto the same point.
        if self.vector is not None:
            return [list(self.vector) for _ in batch]
        return [text_vector(t) for t in batch]


class DownEmbedder(FakeEmbedder):
    """The backend refuses every request — the stopped-sidecar case."""

    def __init__(self, *args: Any, error: BaseException | None = None, **kwargs: Any) -> None:
        kwargs["fail"] = True
        kwargs["error"] = error
        super().__init__(*args, **kwargs)


def embedder_class(**defaults: Any) -> type[FakeEmbedder]:
    """A class that builds this configured double.

    For `patch("kb.index.Embedder", cls)` — the places the production code
    constructs the client itself, where replacing an instance is not enough.
    """

    class _Configured(FakeEmbedder):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **{**defaults, **kwargs})

    _Configured.__name__ = "ConfiguredEmbedder"
    return _Configured


def install_fake_embedder(store: Any, fake: FakeEmbedder | None = None, **kwargs: Any) -> FakeEmbedder:
    """Put the double on the store AND on every `KBVectorIndex` instance.

    `KBVectorIndex` keeps its own class-level embedder, so patching only the
    store leaves the query path calling a real backend — the leak that made one
    retrieval test spend 12 seconds in live HTTP retries (see
    docs/internal/quality/P12_tests.md §E).
    """
    from kb.vector_db import KBVectorIndex

    fake = fake or FakeEmbedder(**kwargs)
    store._embedder = fake
    KBVectorIndex._embedder = fake
    return fake
