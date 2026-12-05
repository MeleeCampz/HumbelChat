"""One progress message, edited in place, that never fails the work it reports on.

Two long-running image paths each grew their own version of this — the `/image`
command's `_progress` closure and the session batch's `_on_phase` — with the same
rules written twice: every edit is best-effort (a failed edit must never kill a
paint), a phase name maps to a sentence, and the message is retired at the end
(deleted on success, left standing with the failure text when one lands).

`ProgressReporter` is that behaviour once. It owns the message, holds no GPU or
channel state, and takes the phase→text mapping from the caller, because what a
phase MEANS is the only part the two paths really disagree about ("Painting
highlights 2/3" vs "Painting… (1024 px)").
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Coroutine
from typing import Any

log = logging.getLogger("bot.progress")

#: A phase name → the sentence to show for it ("" = say nothing).
PhaseText = Callable[[str], str]


class ProgressReporter:
    """A single chat message that reports phases and is then retired.

    ``message`` is anything with ``edit(content=…)`` and ``delete()``
    (a ``discord.Message``/``WebhookMessage``; the tests pass a fake).
    """

    def __init__(self, message: Any, *, label: str = "progress") -> None:
        self.message = message
        self.label = label
        self._retired = False

    # -- writing -----------------------------------------------------------
    async def say(self, text: str) -> None:
        """Replace the message body. Never raises."""
        if self.message is None or self._retired:
            return
        try:
            await self.message.edit(content=text)
        except Exception as exc:  # noqa: BLE001 — progress must never fail the work
            log.debug("%s: edit failed (%s)", self.label, exc)

    async def retire(self) -> None:
        """Delete the message; callers that need it as a trace skip this."""
        if self.message is None or self._retired:
            return
        self._retired = True
        try:
            await self.message.delete()
        except Exception as exc:  # noqa: BLE001
            log.debug("%s: delete failed (%s)", self.label, exc)

    # -- the phase hook the backend calls ---------------------------------
    def phase_hook(self, phase_text: PhaseText) -> Callable[[str], Coroutine[Any, Any, None] | None]:
        """An ``on_phase`` callback for :func:`bot_core.image_backend.generate_images`.

        The backend calls it synchronously and awaits whatever comes back, so this
        returns a coroutine only when there is something to say — the shape both
        the command and the session batch already relied on.
        """
        def _on_phase(name: str) -> Coroutine[Any, Any, None] | None:
            text = phase_text(name)
            if not text:
                return None
            return self.say(text)

        return _on_phase
