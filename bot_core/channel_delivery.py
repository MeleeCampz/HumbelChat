"""Shared channel-delivery helpers for background senders (reminders etc.).

Why this module exists: background delivery must NOT rely on the local
channel cache.  ``bot.get_channel()`` only returns channels the bot is a
member of AND that Discord included in its gateway payload — a private
channel with a View-Channel deny on @everyone is missing from the cache,
so ``get_channel`` returned ``None`` and delivery was silently skipped
while still being logged as "fired" (root cause found 2026-08-28).

:func:`send_to_channel` therefore has a REST fallback via
``bot.http.get_channel(channel_id)`` and raises on genuine failures so
callers can log loudly and keep the item in their queue.

:func:`can_post_in_channel` is an upfront permission check used by the
``/remind`` handler to refuse scheduling into a channel the bot cannot
actually write to (fail fast, at schedule time).
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Sequence
from types import ModuleType
from typing import Any, cast

import discord

from utils.response_splitter import DISCORD_MSG_LIMIT, split_long_message

log = logging.getLogger("bot.delivery")

# --------------------------------------------------------------------------
# Two policies every send in this module carries, declared at the TOP because
# they are DEFAULT ARGUMENTS: Python evaluates a default when the def runs, so a
# constant written 300 lines further down is a NameError at import — the first
# time this was written, ten test modules failed to collect for exactly that
# reason.
# --------------------------------------------------------------------------

#: Mentions Discord may expand in anything this bot sends. Until the P9 commands
#: sweep the word ``AllowedMentions`` appeared nowhere in `bot_core/`, `commands/`,
#: `utils/` or `main.py`, so Discord's own default applied: every form is
#: expandable, in every message, from every command option and every table cell.
#: A slash option typed ``<@123456789>`` was measured coming back out of
#: ``/character`` as a live ping of that user.
#: The bot-wide default on ``commands.Bot(...)`` is the other half of this policy
#: and lands with main.py (P10); this is the half the delivery layer can enforce
#: today, on the sends it owns.
DEFAULT_ALLOWED_MENTIONS = discord.AllowedMentions(
    everyone=False, roles=False, users=False, replied_user=False,
)

#: Discord's hard limit on one message body. Every other number in this repo that
#: budgets a message is derived from it (P9 §G: /ocr, /summarize and /translate
#: each carried their own "1900", session_commands carried a 1900 and a 2000,
#: perms_report a third, channel_delivery a 2000 next to utils' 2000 — five numbers
#: for one Discord rule, and a command that sizes a chunk and THEN prefixes a
#: header is the one that earns the 400).
MAX_MESSAGE_CHARS: int = DISCORD_MSG_LIMIT

#: How many messages ONE command reply may turn into. Discord documents no
#: per-reply part limit, but a 60 000-character /summarize answer was measured
#: turning into 32 follow-ups on one channel inside a few seconds, next to
#: Discord's 5-messages-per-5-seconds per-channel rate: the tail risks a 429 and
#: nobody can scroll it. Ten parts is 20 000 characters, and the cut is named in
#: the last part rather than silently dropped.
MAX_REPLY_PARTS: int = 10

#: The total text one reply may occupy across its parts.
MAX_TOTAL_REPLY_CHARS: int = MAX_REPLY_PARTS * MAX_MESSAGE_CHARS

#: How much of a failure may be said out loud — see :func:`error_phrase`.
ERROR_PHRASE_CHARS: int = 160


class ChannelNotDeliverableError(Exception):
    """The target channel exists but the bot cannot post to it (or at all)."""

    def __init__(self, channel_id: int, reason: str) -> None:
        super().__init__(f"channel {channel_id} not deliverable: {reason}")
        self.channel_id = channel_id
        self.reason = reason


#: The client recorded by the process that created it.  main.py calls
#: :func:`register_bot` the moment the bot object exists, so a background
#: sender never has to go looking for it in another module.
_registered: list[discord.Client] = []


def register_bot(bot: discord.Client) -> None:
    """Declare the live client for background delivery (called by main.py).

    Until this existed, :func:`get_bot` had to FIND the bot from the outside —
    a ``sys.modules`` hunt whose last resort was ``import main``.  That import
    was the only edge in the whole runtime that pointed from a library module
    back into the entry script (the main ↔ channel_delivery cycle), and it is
    the exact mechanism of the 2026-08-28 incident: a mid-process re-import of
    main.py re-ran its module level and handed back a fresh, never-logged-in
    duplicate instead of the live client.  Registration inverts the dependency
    (the entry module knows the library, never the other way round) and the
    hunt is now a fallback for hosts that do not register, not the design.
    """
    if not any(bot is b for b in _registered):
        _registered.append(bot)
        log.debug("register_bot: client registered for background delivery")


def clear_registered_bots() -> None:
    """Forget registered clients (test isolation only)."""
    _registered.clear()


def get_bot() -> discord.Client | None:
    """Resolve the running, logged-in bot WITHOUT any side effects.

    Resolution order (first usable hit wins):
      0. the client handed to :func:`register_bot` — the normal production path;
      1. ``sys.modules["__main__"]`` — when the app runs as a script
         (``python main.py``, the normal case) the fully-loaded entry module
         IS ``__main__``; reading its ``bot`` global never triggers an import;
      2. ``sys.modules["main"]`` — hosts that loaded ``main`` as a regular
         module (the test suite imports it via conftest).

    There is deliberately NO ``import main`` here: a library module importing
    the entry script is what produced the duplicate-bot incident above, and with
    :func:`register_bot` in place nothing needs it.  A host that registers
    nothing AND caches nothing gets ``None`` plus a loud log naming the reason.

    Usability rule: a bot is usable once it has logged in (``bot.user`` is
    set) — we deliberately do NOT gate on ``is_ready()``.  discord.py sets
    that internal flag *after* dispatching READY to user callbacks, so during
    on_ready the cache is already populated and sends succeed; gating on
    ``is_ready()`` rejected exactly those working deliveries (observed live
    2026-08-28).  By contrast ``bot.user`` IS set before on_ready dispatches,
    which is why it's the correct "real bot" signal.

    Every miss is logged so a silent ``None`` can never hide the real cause
    again — that was the 2026-08-28 "no bot object available" mystery.
    """
    import sys

    def _cached() -> Iterator[tuple[str, ModuleType]]:
        seen: set[int] = set()
        for name in ("__main__", "main"):
            mod = sys.modules.get(name)
            if mod is not None and id(mod) not in seen:
                seen.add(id(mod))
                yield name, mod

    # Pass 0: the registered client.  Same login rule as everywhere else: a
    # registered-but-not-yet-logged-in client is not a delivery target, it is
    # the startup window the __main__ pass below exists to cover.
    for bot in _registered:
        if getattr(bot, "user", None) is not None:
            return bot

    # Pass 1: a logged-in bot from any already-cached module.  Login state is
    # the "this is the real, live client" signal — a stray fresh duplicate
    # produced by a mid-process re-import has user == None and is skipped.
    for name, mod in _cached():
        cached_bot: discord.Client | None = getattr(mod, "bot", None)
        if cached_bot is not None and getattr(cached_bot, "user", None) is not None:
            return cached_bot

    # Pass 2 (startup window): nothing logged in yet.  In production the ENTRY
    # module (__main__, i.e. `python main.py`) unambiguously hosts the live bot
    # object — it was created at module level and its login is simply still in
    # flight, so trust it without requiring user.  We do NOT do this for a
    # secondary copy (sys.modules["main"]) because THAT is where a re-executed
    # duplicate would hide.
    for name, mod in _cached():
        if name == "__main__":
            main_bot: discord.Client | None = getattr(mod, "bot", None)
            if main_bot is not None:
                return main_bot
            break
        log.warning("get_bot(): '%s.bot' exists but is not logged in yet (user=None) — ignoring secondary copy",
                    name)

    # A registered-but-not-logged-in client is deliberately NOT returned: it
    # cannot send yet, and handing it over would turn a clean 'no bot' (which
    # the reminder layer treats as transient and retries in-session) into a
    # doomed REST call.  Production startup is already covered — `python main.py`
    # means the entry module IS __main__, and the pass above trusts it without
    # requiring a login.
    log.warning(
        "get_bot(): no bot found — registered=%d, cached modules=%s. "
        "Either main.py never reached register_bot(), or the process is still "
        "starting up. Delivery will fail for this event.",
        len(_registered), [name for name, _ in _cached()] or "none")
    return None


# Back-compat alias for the old private name.
_get_bot = get_bot


async def send_to_channel(
    bot: discord.Client | None,
    channel_id: int,
    content: str,
    file: discord.File | None = None,
    files: list[discord.File] | None = None,
    allowed_mentions: "discord.AllowedMentions | None" = DEFAULT_ALLOWED_MENTIONS,
) -> discord.abc.Messageable:
    """Send ``content`` to ``channel_id`` with a REST fallback.

    Resolution order:
      1. local cache — ``bot.get_channel()`` (fast path, no network);
      2. REST fetch — ``bot.http.get_channel()`` (catches channels missing
         from the gateway cache);
      3. raise :class:`ChannelNotDeliverableError` when the channel is not
         found at all or sending fails (403 Forbidden / no permissions).

    ``file`` (``/image``'s PNG, a notes dump) is passed straight to
    :meth:`discord.abc.Messageable.send`, so an attachment can travel on the
    same REST-fallback path as plain text.

    ``allowed_mentions`` defaults to :data:`DEFAULT_ALLOWED_MENTIONS` — the
    delivery layer's half of the mention policy. Pass ``None`` to let Discord
    expand mentions again (only for a send that genuinely means to ping).

    Raises on failure — callers are expected to log loudly and keep their
    item queued rather than silently dropping it.  Returns the channel
    object that was used for the send.
    """
    chan, via = await resolve_channel(bot, channel_id)
    # The kwargs are assembled rather than passed as None: discord.py's own
    # annotations say these parameters are not Optional, while its behaviour is
    # "omitted means use the client-wide default" — which is exactly what a caller
    # passing None means (see the docstring above).
    kwargs: dict[str, Any] = {}
    if file is not None:
        kwargs["file"] = file
    if allowed_mentions is not None:
        kwargs["allowed_mentions"] = allowed_mentions
    try:
        await chan.send(content, **kwargs)
    except discord.Forbidden:
        guild = getattr(chan, "guild", None)
        gname = getattr(guild, "name", "?") if guild is not None else "DM"
        cname = getattr(chan, "name", str(channel_id))
        raise ChannelNotDeliverableError(
            channel_id,
            f"bot cannot post in #{cname} (guild: {gname}) — "
            "check View Channel / Send Messages permissions and role overwrites",
        ) from None

    log.info("Delivered message to channel %s via %s", channel_id, via)
    return chan


async def resolve_channel(
    bot: discord.Client | None,
    channel_id: int,
) -> tuple[discord.abc.Messageable, str]:
    """Resolve a channel object for ``channel_id`` without sending anything.

    Same two-step resolution as :func:`send_to_channel` (local cache first,
    REST fallback second) so background senders can post MULTIPLE messages —
    or edit/delete one they sent — through a single resolved channel.  Raises
    :class:`ChannelNotDeliverableError` when the channel cannot be reached at
    all; a permission failure only surfaces when the first actual send is
    attempted (same as ``send_to_channel``).
    """
    # NOTE: Any on purpose — discord.py's declared get_channel() return union
    # and its inferred one disagree (concrete classes don't visibly subclass
    # the ABCs), so no explicit union type-checks. Every concrete channel that
    # can reach the send supports .send() at runtime.
    chan: Any = None
    if bot is not None:
        try:
            chan = bot.get_channel(channel_id)
        except Exception as e:  # pragma: no cover - defensive
            log.warning("get_channel(%s) raised %r", channel_id, e)

    via = "cache"
    if chan is None and bot is not None:
        try:
            chan = await bot.http.get_channel(channel_id)
            via = "rest"
        except discord.Forbidden:
            raise ChannelNotDeliverableError(
                channel_id,
                "bot has no access to this channel (permission denied — "
                "check the channel's @everyone / role overwrites)",
            ) from None
        except discord.NotFound:
            raise ChannelNotDeliverableError(
                channel_id,
                "channel does not exist or is outside every guild the bot is in",
            ) from None
        except Exception as e:  # rate limit, connection drop mid-reconnect, etc.
            log.warning("REST channel lookup for %s failed: %r", channel_id, e)
            raise ChannelNotDeliverableError(
                channel_id, f"channel lookup failed ({e!r})") from e

    if chan is None:
        # The send path only gets here when no usable bot OR channel exists.
        raise ChannelNotDeliverableError(
            channel_id,
            "no bot instance or channel available to deliver the message",
        )

    # A resolved object is not automatically a messageable one.  A forum or
    # media PARENT is a real guild channel that Discord gives no message
    # endpoint to — verified against installed discord.py: ForumChannel IS a
    # discord.abc.GuildChannel subclass and has no ``send`` at all, while its
    # posts (Thread) do.  /end_session records the CHANNEL id the command ran
    # in, so a session run from the forum list hands the PARENT id to every
    # background sender (session highlights, next-session reminders, saved roll
    # views).  Before this guard those calls raised a raw
    # ``AttributeError: 'ForumChannel' object has no attribute 'send'`` out of a
    # function whose documented contract is ChannelNotDeliverableError — callers
    # that catch that error (reminders._deliver_reminder, session_images) fell
    # into their generic handler and logged "ran into a problem (AttributeError)"
    # instead of the fixable answer, and /botperms reported "✅ Background
    # delivery works here" for exactly this channel.
    if not callable(getattr(chan, "send", None)):
        raise ChannelNotDeliverableError(
            channel_id,
            f"the channel resolves to a {type(chan).__name__}, which cannot hold messages "
            f"(Discord gives a forum/media parent no message endpoint — only its posts do). "
            f"Run the command inside the post, or deliver to the post's channel id.",
        )

    return cast(discord.abc.Messageable, chan), via


# ── Reply-surface budgets (P8 §K/§L/§M) ────────────────────────────────────
# Discord answers ``400 Invalid Form Body`` for an oversized embed and the
# finished answer is lost as a class — the same failure :func:`message_parts`
# exists for, on the embed side. The numbers are Discord's published caps,
# cross-checked against the installed discord.py 2.7 (``View.add_item`` raises
# at the 26th child; the embed numbers are enforced server-side only, which is
# exactly why they have to be written down somewhere a test can check).

#: Embed title.
EMBED_TITLE_CHARS = 256
#: One embed field's name.
EMBED_FIELD_NAME_CHARS = 256
#: One embed field's value.
EMBED_FIELD_VALUE_CHARS = 1024
#: Embed fields in one embed.
EMBED_MAX_FIELDS = 25
#: Title + description + every field name and value, across ALL embeds of one message.
EMBED_TOTAL_CHARS = 6000
#: A plain text message. Kept as the name older call sites use; it IS
#: :data:`MAX_MESSAGE_CHARS`, not a second measurement of the same rule.
MESSAGE_TEXT_CHARS = MAX_MESSAGE_CHARS

#: A body that has to fit ONE message with room for whatever the caller wraps around
#: it (a header line, a footer, an ellipsis). Both users of this number had their own
#: `MAX_MESSAGE_CHARS - 100` (`perms_report.MAX_REPORT_CHARS`,
#: `session_commands._VIEW_MSG_LIMIT`), which is one rule written twice.
SINGLE_MESSAGE_CHARS: int = MAX_MESSAGE_CHARS - 100
#: Buttons/selects on one message.
MAX_COMPONENTS = 25

#: ``<@``, ``<@&`` and ``<#`` — the mention forms discord.py's escaper leaves.
_BRACKETED_MENTION = re.compile(r"<([@#])")


def safe_text(text: object) -> str:
    """Stringify text this bot did **not** write, with mentions made inert.

    A slash-command option and a user-edited CSV row are both user text. Discord
    parses ``@everyone`` and ``<@id>`` inside embed titles and field values, and
    a query wrapped in an inline-code span is only safe until the query contains
    a backtick — that closes the span early and the mention after it is live.

    ``discord.utils.escape_mentions`` alone is not enough: the installed
    discord.py 2.7 rewrites ``@everyone``, ``@here``, ``@!id``, ``@&id`` and
    ``@id``, but leaves the **bracketed** forms ``<@id>``, ``<@&id>`` and
    ``<#id>`` untouched — a CSV cell containing one pings that user, role or
    channel every time the item is searched. Breaking the ``<`` from the ``@`` is
    the same trick discord.py uses (a zero-width space), applied where its
    pattern does not look.
    """
    s = discord.utils.escape_mentions(str(text))
    # "\1" is the group reference; the zero-width space is a literal character.
    return _BRACKETED_MENTION.sub("<\u200b\\1", s)


def fit_text(text: object, limit: int = MESSAGE_TEXT_CHARS) -> str:
    """Clamp a plain-message body to the length Discord accepts."""
    s = safe_text(text)
    if len(s) <= limit:
        return s
    return s[:max(0, limit - 1)] + "…"


def clamp_field(text: str, limit: int = EMBED_FIELD_VALUE_CHARS) -> str:
    """Clamp one embed field name/value, keeping the ellipsis inside the cap."""
    if len(text) <= limit:
        return text
    return text[:max(0, limit - 1)] + "…"


def clamp_with_tail(text: str, tail: str, limit: int = EMBED_FIELD_VALUE_CHARS) -> str:
    """Clamp *text* to *limit* characters INCLUDING a *tail* that must survive.

    An item field ends with its ``[Item page](url)`` link: slicing the finished
    value cuts the link off, which is the part the user clicks. So the body is
    sized from what the tail leaves.
    """
    body_limit = limit - len(tail) - (1 if tail and text else 0)
    body = clamp_field(text, max(0, body_limit))
    return "\n".join(x for x in (body, tail) if x)


def fit_fields(
    fields: "Sequence[tuple[str, str]]",
    *,
    title: str = "",
    total: int = EMBED_TOTAL_CHARS,
    max_fields: int = EMBED_MAX_FIELDS,
    footer_reserve: int = 0,
) -> tuple[list[tuple[str, str]], int]:
    """The fields one embed can actually carry, and how many had to be dropped.

    Each field is clamped to its own caps first, then whole fields are kept from
    the head until ``title + fields + footer_reserve`` fits ``total``. Dropping a
    WHOLE field (rather than slicing the last one mid-item) is what keeps an
    item list honest: a cut field would show half of one item and hide the rest.
    The caller is responsible for saying what was dropped — the count is returned
    for exactly that.
    """
    budget = total - len(title) - footer_reserve
    kept: list[tuple[str, str]] = []
    for name, value in fields:
        if len(kept) >= max_fields:
            break
        name = clamp_field(name, EMBED_FIELD_NAME_CHARS)
        value = clamp_field(value, EMBED_FIELD_VALUE_CHARS)
        cost = len(name) + len(value)
        if cost > budget:
            break
        budget -= cost
        kept.append((name, value))
    return kept, len(fields) - len(kept)


def message_parts(text: str) -> list[str]:
    """Split *text* into messages Discord will accept, one part counter each.

    A plain channel message has the same hard 2000-character ceiling as a
    follow-up, and this module is the delivery path for answers nobody typed
    into a box: a session recap, a /reindex_kb report, a permission report.
    Before this existed the surface sent the whole body and Discord answered
    ``400 Invalid Form Body`` — the finished answer was lost as a class, and the
    only thing left was the caller's own fallback (a stored recap, a log line).
    The part counter is budgeted INSIDE the limit for the same reason
    :func:`utils.response_splitter.split_long_message` counts a header: the
    2026-11-30 audit found three commands that sized a chunk and then added a
    wrapper on top of it.
    """
    if len(text) <= DISCORD_MSG_LIMIT:
        return [text]
    counter_worst = len("[999/999] ")
    parts = split_long_message(text, "", limit=DISCORD_MSG_LIMIT - counter_worst)
    total = len(parts)
    return [f"[{i}/{total}] {part}" for i, part in enumerate(parts, start=1)]


# --------------------------------------------------------------------------
# Reply surface — what a slash command answers with
#
# Every command in commands/ used to write its own reply: its own 1900, its own
# split-by-lines, its own `interaction.response.is_done()` dance, its own
# follow-up call with no mention policy and no part cap. Discord answers
# `400 Invalid Form Body` to a body over 2000 and `401 / 50027 Invalid Webhook
# Token` to a follow-up fired after the interaction's 15 minutes, and a user-typed
# `@everyone` in a slash option pings the server from inside an embed field. All
# three are properties of POSTING, so they belong here (P9 §A–§D). The constants
# they use are declared at the top of the module, where a default argument can
# see them.
# --------------------------------------------------------------------------



def error_phrase(exc: BaseException, *, own: bool = False, limit: int = ERROR_PHRASE_CHARS) -> str:
    """What *exc* may say in a message a whole channel can read.

    ``own=True`` for an exception this repo wrote the sentence of. Call it
    ``own=False`` (the default) whenever the text came from outside: the class
    name still tells the user what kind of failure happened, and the log keeps
    the rest.
    """
    name = type(exc).__name__
    if not own:
        return name
    text = str(exc).strip()
    if not text:
        return name
    first = text.splitlines()[0]
    budget = max(0, limit - len(name) - 2)
    body = safe_text(first)[:budget]
    return f"{name}: {body}"


def echo(value: object, limit: int = 180) -> str:
    """One fragment of text this bot did NOT write, ready to paste into a reply.

    Escaped AND clamped, in that order: clamping first can leave a half-typed
    ``<@12`` that the escaper no longer sees as a mention, and escaping first can
    push a legal option over the cap of the field it is being quoted into. A
    6000-character ``/kb_search`` query was measured coming back as a 6048-char
    reply that Discord itself rejected — the error message about being too long
    was too long.
    """
    return fit_text(value, limit)


def reply_parts(
    text: str,
    *,
    header: str = "",
    max_parts: int = MAX_REPLY_PARTS,
    max_chars: int = MAX_MESSAGE_CHARS,
) -> list[str]:
    """Split a reply body into messages Discord accepts, and say what was cut.

    ``header`` is repeated on EVERY part and counted INSIDE each part's budget —
    the rule the 2026-11-30 audit had to teach this repo twice, because
    ``/ocr`` and ``/image`` each sized a chunk and then prefixed a header or a
    code fence on top of it (a 1989-character chunk left as a 2007-character
    message). :func:`split_long_message` holds the header back; the ``[i/n]``
    counter is then budgeted against the same 2000.

    Beyond ``max_parts`` the parts stop, and the last one says how many and how
    many characters did not get posted.
    """
    counter_worst = len("[999/999] ")
    limit = max(counter_worst + 1, max_chars)
    # A reply that fits in ONE message keeps the shape the commands have always
    # used for it (header, blank line, body); a split reply gets the header on
    # every part, which is what split_long_message already does.
    prefix = f"{header}\n\n" if header else ""
    if len(prefix) + len(text) <= limit:
        return [prefix + text]

    bodies = split_long_message(text, header, limit=max(1, limit - counter_worst))
    parts = [f"[{i}/{len(bodies)}] {b}" for i, b in enumerate(bodies, start=1)]
    if len(parts) <= max_parts:
        return parts

    dropped = parts[max_parts:]
    omitted = sum(len(p) for p in dropped)
    note = f"\n… {len(dropped)} more part(s) ({omitted:,} characters) not posted."
    kept = parts[:max_parts]
    kept[-1] = clamp_field(kept[-1], max(0, limit - len(note) - 1)) + note
    return kept


async def reply_to_interaction(
    interaction: discord.Interaction,
    text: str,
    *,
    label: str = "",
    header: str = "",
    ephemeral: bool = False,
    max_parts: int = MAX_REPLY_PARTS,
    file: discord.File | None = None,
) -> bool:
    """Answer a slash command with *text*: escaped, split, capped, mention-safe.

    One call site replaces the per-command reply boilerplate, and it carries the
    four rules a command cannot be trusted to remember:

    * the text is escaped before it is measured (see :func:`safe_text`);
    * every part fits :data:`MESSAGE_TEXT_CHARS` **including** its ``[i/n]``;
    * no part is sent with mentions expanded (see :data:`DEFAULT_ALLOWED_MENTIONS`);
    * when the interaction window is gone — expired, or already answered — the
      remainder goes through :func:`post_outside_interaction` instead of dying as
      ``50027``.

    ``ephemeral`` only decides who can SEE the first part; a follow-up is public
    whatever the first part was, so a command that must stay private has to fit in
    one message. Returns True only when every part landed.
    """
    tag = label or "command reply"
    body = safe_text(text)
    parts = reply_parts(body, header=header, max_parts=max_parts)
    if len(parts) > 1:
        log.info("%s: %d characters -> %d part(s)", tag, len(body), len(parts))

    answered = False
    sent = 0
    for i, part in enumerate(parts, start=1):
        try:
            if i == 1 and not answered:
                if not bool(getattr(interaction.response, "is_done", lambda: True)()):
                    first: dict[str, Any] = {
                        "ephemeral": ephemeral,
                        "allowed_mentions": DEFAULT_ALLOWED_MENTIONS,
                    }
                    if file is not None:
                        first["file"] = file
                    await interaction.response.send_message(part, **first)
                    answered = True
                    sent += 1
                    continue
            rest: dict[str, Any] = {
                "ephemeral": ephemeral,
                "allowed_mentions": DEFAULT_ALLOWED_MENTIONS,
            }
            if file is not None and sent == 0:
                rest["file"] = file
            await interaction.followup.send(part, **rest)
            sent += 1
        except Exception as e:
            log.warning("%s: part %d/%d could not be sent through the interaction (%s)",
                        tag, i, len(parts), e)
            break

    if sent == len(parts):
        return True
    if sent:
        log.warning("%s: %d of %d part(s) landed; the rest go outside the interaction window "
                    "(their part counters restart)", tag, sent, len(parts))
    return await post_outside_interaction(
        interaction, "\n".join(parts[sent:]), label=tag, file=file if sent == 0 else None,
    )


async def post_outside_interaction(
    interaction: discord.Interaction,
    text: str,
    *,
    label: str = "",
    file: discord.File | None = None,
    files: list[discord.File] | None = None,
) -> bool:
    """Post *text* as an ordinary channel message — no interaction window.

    ``interaction.followup.send`` is only valid while the interaction's webhook
    token lives: 15 minutes from the INTERACTION, not from the last send
    (``discord.Interaction.expires_at`` / ``is_expired()``).  A plain channel
    message is not bound by that at all.  This is the delivery path for any
    answer produced by a long-running command — measured on the live backend
    2026-11-24 (SESSION_12): ``/end_session``'s recap took 4 m 53 s and the log
    merge another 15 m 26 s, so the follow-up fired 21 minutes after the defer
    and Discord answered ``401 Unauthorized (error code: 50027): Invalid Webhook
    Token``; the same wall ends ``/reindex_kb``'s progress message on a big KB
    and loses a finished ``/image`` PNG.

    Cache-resident channel object first (no network), then the REST delivery
    path of :func:`send_to_channel` for channels missing from the local cache.

    Text longer than one message is sent as parts (see :func:`message_parts`);
    ``file``/``files`` ride on the FIRST part, so an attachment is never
    duplicated.

    NEVER raises and returns False when nothing worked: a delivery helper that
    itself blows up is how a finished answer gets lost twice.  Callers log and
    keep their own fallback (a stored recap, a file on disk).
    """
    tag = label or "channel delivery"
    channel = getattr(interaction, "channel", None)
    channel_id = getattr(interaction, "channel_id", None)
    parts = message_parts(text)

    if len(parts) > 1:
        log.info("%s: %s chars will not fit one message — posting as %d parts",
                 tag, len(text), len(parts))

    if channel is not None:
        send = getattr(channel, "send", None)
        if callable(send):
            landed = 0
            for i, part in enumerate(parts, start=1):
                try:
                    attach = files if (files and i == 1) else (
                        [file] if (file is not None and i == 1) else None)
                    if not attach:
                        await send(part, allowed_mentions=DEFAULT_ALLOWED_MENTIONS)
                    elif len(attach) == 1:
                        await send(part, file=attach[0],
                                   allowed_mentions=DEFAULT_ALLOWED_MENTIONS)
                    else:
                        await send(part, files=attach,
                                   allowed_mentions=DEFAULT_ALLOWED_MENTIONS)
                    landed += 1
                except Exception as e:
                    log.warning("%s: channel.send failed on part %d/%d (%s) — retrying via the REST delivery path",
                                tag, i, len(parts), e)
                    break
            else:
                log.info("%s: posted outside the interaction window (channel %s, %d part(s))",
                         tag, getattr(channel, "id", channel_id), landed)
                return True
            if landed:
                # Some parts are already on screen: say so, because the REST
                # retry re-sends from part 1 and the channel will show a partial
                # duplicate rather than a clean retry.
                log.warning("%s: %d of %d part(s) already posted before the failure",
                            tag, landed, len(parts))
        elif isinstance(channel, discord.abc.GuildChannel):
            # A forum / media PARENT is a real guild channel that cannot hold
            # messages — discord.py gives ForumChannel no send(), only its
            # posts (Threads) do.  The REST path resolves the very same id to
            # the same unpostable object, so name the real problem instead of
            # letting an AttributeError read as a network fault.
            log.error("%s: channel %s is a %s, which cannot hold messages — run the command "
                      "inside the channel (or the forum post) so the answer has somewhere to land",
                      tag, channel_id, type(channel).__name__)
            return False
        # else: a bare discord.Object stub (the cache knows the id but not the
        # channel type) — the REST lookup can still resolve a real channel, so
        # fall through to it rather than giving up on a stub.

    if channel_id is None:
        log.error("%s: no channel to post to — the answer stays where its own fallback put it", tag)
        return False

    from bot_core.channel_delivery import send_to_channel  # module-local name, patchable in tests
    delivered = 0
    for i, part in enumerate(parts, start=1):
        try:
            attach = files if (files and i == 1) else (
                [file] if (file is not None and i == 1) else None)
            if not attach:
                await send_to_channel(get_bot(), int(channel_id), part)
            elif len(attach) == 1:
                await send_to_channel(get_bot(), int(channel_id), part, file=attach[0])
            else:
                await send_to_channel(get_bot(), int(channel_id), part, files=attach)
            delivered += 1
        except ChannelNotDeliverableError as e:
            log.error("%s: could not deliver part %d/%d to channel %s — %s",
                      tag, i, len(parts), channel_id, e.reason)
            break
        except Exception as e:
            log.error("%s: could not deliver part %d/%d to channel %s (%s)",
                      tag, i, len(parts), channel_id, e)
            break
    if delivered == len(parts):
        return True
    log.error("%s: %d of %d part(s) reached channel %s — the answer is partial",
              tag, delivered, len(parts), channel_id)
    return False


async def can_post_in_channel(interaction: discord.Interaction) -> bool:
    """Upfront check: can this bot see AND post in the invoking channel?

    Uses the permissions computed for the current interaction, so it is
    authoritative even for private channels that are missing from the bot's
    local cache.  Returns ``False`` (→ refuse to schedule) on any doubt.
    """
    try:
        channel = getattr(interaction, "channel", None)
        if channel is None:
            return False
        if not getattr(interaction, "guild_id", None):
            # DMs: no View-Channel concept to check; delivery-time send
            # (with its REST fallback + loud error logging) is the real check.
            return True
        me = interaction.guild.me  # type: ignore[union-attr]
        if me is None:
            return False
        perm = channel.permissions_for(me)
        return bool(perm.view_channel and perm.send_messages)
    except Exception as e:  # pragma: no cover - defensive
        log.warning("can_post_in_channel check failed: %r", e)
        return False
