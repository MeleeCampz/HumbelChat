"""Test that the bot can start without errors."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def test_bot_starts_without_startup_error():
    """Verify that importing and initializing the bot does not raise on startup.

    This checks the full startup path:
      1. Characters are loaded into _CHARACTERS
      2. _CHAR_CHOICES is built from those characters
      3. The bot object is created (Bot.__init__)
      4. on_ready() runs without raising AttributeError or other exceptions
    """
    # Prevent actual network calls and real Discord API hits
    with patch("main.bot") as mock_bot_cls:
        mock_bot_instance = MagicMock()
        mock_bot_instance.user = MagicMock()
        mock_bot_instance.user.display_name = "TestBot"
        mock_bot_instance.guilds = []  # no guilds → sync globally
        mock_bot_instance.tree = MagicMock()
        mock_bot_instance.tree.copy_global_to = AsyncMock()
        mock_bot_instance.tree.sync = AsyncMock()
        mock_bot_cls.return_value = mock_bot_instance

        # We need to prevent the module-level Bot(...) call from actually
        # registering events during import, so we mock it before importing.
        with patch("discord.ext.commands.Bot", mock_bot_cls):
            # Import the main module (triggers all module-level setup)
            import main  # noqa: F401

    # The character choices the /ai command was registered with (P10 restructure:
    # they are built by commands/registration.py at registration time, not by
    # main.py). This is the shape the original bug report was about: a choice list
    # built by reading the registry through get_character_choices(), so every entry
    # has .name/.value.
    import main

    ai = next(c for c in main.bot.tree.get_commands() if c.name == "ai")
    param = next(p for p in ai.parameters if p.name == "character")
    choices = list(param.choices or [])

    assert choices, "the /ai command was registered with no character choices"
    for c in choices:
        assert hasattr(c, "name"), f"choice {c!r} missing 'name'"
        assert hasattr(c, "value"), f"choice {c!r} missing 'value'"


def test_on_ready_does_not_raise():
    """Simulate on_ready() and verify it completes without exceptions.

    This directly calls the on_ready coroutine with a mocked bot to ensure
    no AttributeError occurs when iterating over _CHAR_CHOICES (the bug we fixed).
    """
    from unittest.mock import MagicMock, AsyncMock, patch

    # Create a fully mocked bot
    mock_bot = MagicMock()
    mock_bot.user = MagicMock()
    mock_bot.user.display_name = "TestBot"
    mock_bot.user.id = 123456789
    mock_bot.guilds = []
    mock_bot.tree = MagicMock()
    mock_bot.tree.copy_global_to = AsyncMock()
    mock_bot.tree.sync = AsyncMock()

    # Mock the bot module-level reference
    with patch("main.bot", mock_bot):
        with patch("utils.kb_utils.log_top_kb_files"):
            # Import and call on_ready directly
            from main import on_ready
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(on_ready())
            except Exception as e:
                pytest.fail(f"on_ready() raised {type(e).__name__}: {e}")


@pytest.mark.asyncio
async def test_on_ready_warms_models_in_worker_thread(monkeypatch):
    """Model warmup must run off the event loop (regression: blocked /sync).

    The synchronous sentence-transformers import + bge-m3 load (~30 s) used to
    run inside ``on_ready()`` on the event-loop thread, stalling every
    interaction during startup past Discord's 3 s response window (/sync →
    404 Unknown interaction). It must now be dispatched to a worker thread.
    """
    import threading

    from main import on_ready

    mock_bot = MagicMock()
    mock_bot.user = MagicMock()
    mock_bot.user.display_name = "TestBot"
    mock_bot.user.id = 123456789
    mock_bot.guilds = []
    mock_bot.tree = MagicMock()
    mock_bot.tree.copy_global_to = AsyncMock()
    mock_bot.tree.sync = AsyncMock()

    main_thread = threading.current_thread()
    seen: dict[str, threading.Thread] = {}

    def fake_preload_embedder():
        seen["embedder"] = threading.current_thread()

    def fake_preload_reranker():
        seen["reranker"] = threading.current_thread()

    monkeypatch.setattr("kb.embedder.preload_local_embedder", fake_preload_embedder)
    monkeypatch.setattr("kb.reranker.preload_reranker", fake_preload_reranker)

    with patch("main.bot", mock_bot), patch("utils.kb_utils.log_top_kb_files"):
        await on_ready()
        for _ in range(1000):
            if "embedder" in seen and "reranker" in seen:
                break
            await asyncio.sleep(0.01)

    assert "embedder" in seen and "reranker" in seen, "warmup task never ran"
    assert seen["embedder"] is not main_thread, "embedder preload blocked the event loop"
    assert seen["reranker"] is not main_thread, "reranker preload blocked the event loop"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
