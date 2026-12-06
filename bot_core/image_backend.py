"""The 4070 face of image generation — Unsloth Studio + the gpu-switch helper.

bot_core/images.py decides WHAT to paint: the request goes through the chat
model, the plan, the composer and the rewrite fallback, and comes out as a
prompt string. Everything in THIS module is what it takes to put that prompt on
the card that paints it — the Studio management API (status / load / unload),
the gpu-switch helper (rag ⇄ image on the 4070), the exclusive generation
window, the IMAGE_MODE_HOLD_S hold and its deferred restore, and the
``images.generate`` call itself.

The seam is one-directional: nothing here composes or rewrites a prompt, and
bot_core/images.py talks to the card through nothing else.

Topology (GPU split, 2026-11) — the reason this exists as its own module:
- The image backend (Studio, 4070 Ti SUPER / GPU 0) is a SEPARATE server from
  chat (Strata on the 5070 / GPU 1). Chat never evicts the image model and
  image work never evicts chat — the two cards are independent.
- The 4070 hosts ONE mode at a time: "rag" (reranker-llama + embedder-llama,
  the default steady state) or "image" (the diffusion model resident, measured
  ~12.5 GiB at Q4_K_M). The bot switches to image mode right BEFORE painting
  and back to rag afterwards (finally, even on failure) via the gpu-switch
  helper (``GPU_SWITCH_URL``; scripts/gpu_switch_helper.py + gpu_switch.sh).
- **Prompt rewriting always runs FIRST, while rag mode is live** — the rewrite
  uses the KB agent tools (incl. the reranker), so it must not run mid-switch.
- ``IMAGE_MODE_HOLD_S`` briefly keeps image mode so back-to-back generations
  skip the double switch; :data:`_gen_lock` serialises every switch/paint window.
- The 5070 (chat/Strata) is NEVER touched by any of this.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                   AsyncOpenAI)

from bot_core import image_records

from config.settings import (
    GPU_HEAL_ON_START,
    GPU_SWITCH_TIMEOUT_S,
    GPU_SWITCH_URL,
    IMAGE_DEFAULT_SIZE,
    IMAGE_GEN_TIMEOUT_S,
    IMAGE_GGUF_FILENAME,
    IMAGE_GPU_IDS,
    IMAGE_INFER_API_KEY,
    IMAGE_INFER_URL,
    IMAGE_LOAD_TIMEOUT_S,
    IMAGE_MODE_HOLD_S,
    IMAGE_MODEL,
    IMAGE_NEGATIVE_PROMPT,
)

log = logging.getLogger("bot.bot_core.image_backend")

class ImageGenError(Exception):
    """Image generation / GPU-mode orchestration failure (user-safe message)."""


def image_gen_configured() -> bool:
    return bool(IMAGE_MODEL)
# ── Studio management API base (IMAGE_INFER_URL is .../v1; mgmt endpoints
# live on the bare image-backend host) ────────────────────────────────────────────────────────────
_STUDIO_BASE = IMAGE_INFER_URL.removesuffix("/v1").removesuffix("/")
_STUDIO_HEADERS = {"Authorization": f"Bearer {IMAGE_INFER_API_KEY}"}


def _json_reply(resp: httpx.Response, what: str) -> dict[str, Any]:
    """Parse a management-API body, or say why it could not be parsed.

    A 200 whose body is not JSON is a real operational state on this host: a
    proxy in front of Studio (or a Studio container that is up but broken)
    answers a management endpoint with an HTML error page. `resp.json()` raised
    json.JSONDecodeError, which is NOT an ImageGenError, so it escaped every
    handler built to catch a backend failure: on the single-image path the
    command's `except (ImageGenError, OpenAIError, TimeoutError)` missed it and
    the user got the generic "That command failed"; on the batch path it escaped
    generate_images' per-image handler, aborted the remaining moments and lost
    every image already painted in the window.
    """
    try:
        out = resp.json()
    except ValueError as exc:
        raise ImageGenError(
            f"{what} answered HTTP {resp.status_code} with a body that is not "
            f"JSON: {resp.text[:120]!r}") from exc
    if not isinstance(out, dict):
        raise ImageGenError(f"{what} answered HTTP {resp.status_code} with a "
                            f"non-object JSON body: {str(out)[:120]}")
    return out


async def _studio(client: httpx.AsyncClient, method: str, path: str,
                  **kwargs: Any) -> dict[str, Any]:
    try:
        resp = await client.request(method, f"{_STUDIO_BASE}{path}", headers=_STUDIO_HEADERS, **kwargs)
    except (httpx.HTTPError, OSError) as e:
        # Connection-level failure (refused/timeout/reset) must surface as the
        # user-safe ImageGenError the command layer catches — not a raw httpx
        # traceback (the image backend being down is an operational state,
        # not a bug).
        raise ImageGenError(f"image backend unreachable at {_STUDIO_BASE}: {e}")
    if resp.status_code >= 400:
        raise ImageGenError(f"Studio {path} -> HTTP {resp.status_code}: {resp.text[:200]}")
    return _json_reply(resp, f"Studio {path}")


async def _image_status(client: httpx.AsyncClient) -> dict[str, Any]:
    return await _studio(client, "GET", "/api/inference/images/status")


async def studio_probe(timeout: float = 15.0) -> tuple[bool, str]:
    """Is the thing at IMAGE_INFER_URL *really Studio*, seen from THIS process?

    Two surfaces answer for Studio, and neither alone is evidence: an OpenAI-shaped
    `/models` proves *a* model server is there (a chat server, a proxy or an unrelated
    container answers the same shape), while `/api/inference/images/status` is Studio's
    own management endpoint — the one this module loads and unloads through. A check
    that trusts a 2xx on `/models` alone reported "the image backend is up" on a host
    where a SearXNG container had published port 8888 first and every image call was
    answered with an HTML 404 (2026-12-05).

    Never raises; returns ``(ok, detail)`` for a log line or a gate. The probe runs in
    the process that will paint on purpose: `host.docker.internal` is a different
    address inside a container than on the host, and the container's is the only one
    that matters.
    """
    if not IMAGE_INFER_URL:
        return False, "IMAGE_INFER_URL is unset — nothing to probe"
    base = IMAGE_INFER_URL.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            models = await client.get(f"{base}/models", headers=_STUDIO_HEADERS)
            mgmt = await client.get(f"{root}/api/inference/images/status",
                                    headers=_STUDIO_HEADERS)
    except (httpx.HTTPError, OSError) as exc:
        return False, f"{base} unreachable from this process ({type(exc).__name__}: {exc})"
    try:
        models_json = models.json()
    except ValueError:
        models_json = None
    try:
        mgmt_json = mgmt.json()
    except ValueError:
        mgmt_json = None
    looks_like_models = (models.status_code == 200 and isinstance(models_json, dict)
                         and isinstance(models_json.get("data"), list))
    looks_like_studio = (mgmt.status_code == 200 and isinstance(mgmt_json, dict)
                         and "loaded" in mgmt_json)
    if looks_like_models and looks_like_studio:
        return True, f"{base}: model list and Studio's management API both answer"
    if not looks_like_models:
        return False, (f"{base}/models -> HTTP {models.status_code} "
                       f"({models.headers.get('content-type', '?')}) — not a model list; another "
                       "service may own that host port")
    return False, (f"{base}/models answers, but Studio's management API "
                   f"(/api/inference/images/status) -> HTTP {mgmt.status_code} — not Studio, so a "
                   "load or switch would fail even though /v1 looks healthy")


async def _ensure_image_loaded() -> None:
    """Load the diffusion model on the image backend unless already resident.

    Hardened 2026-10-27 after back-to-back generation runs: Studio's diffusion
    slot bookkeeping can be mid-load when we ask (409 'A diffusion load is
    already in progress') or a
    load can STALL without ever reaching ready. Both observed live. Handling:
    409 → just poll for ready; stalled attempt → unload to clear the stuck
    state and retry once (speed is not a concern — reliability is).
    """
    last_err = ""
    for attempt in (1, 2):
        async with httpx.AsyncClient(timeout=30.0) as client:
            st = await _image_status(client)
            if st.get("loaded"):
                return
            log.info("loading image model %s (attempt %d)", IMAGE_MODEL, attempt)
            try:
                await _studio(client, "POST", "/api/inference/images/load", json={
                    "model_path": IMAGE_MODEL,
                    "model_kind": "gguf",
                    "gguf_filename": IMAGE_GGUF_FILENAME,
                    "gpu_ids": IMAGE_GPU_IDS,
                })
            except ImageGenError as e:
                # 409: a load is already in progress (slot bookkeeping) — the
                # model will become ready; just fall through to polling.
                if "HTTP 409" not in str(e):
                    raise
                log.warning("image load already in progress — polling for ready")
            deadline = time.monotonic() + IMAGE_LOAD_TIMEOUT_S
            while time.monotonic() < deadline:
                await asyncio.sleep(10)
                fresh = await _image_status(client)
                if fresh.get("loaded"):
                    log.info("image model loaded (attempt %d, resident=%s MiB)",
                             attempt, fresh.get("resident_mib"))
                    return
            last_err = f"attempt {attempt}: not ready within {IMAGE_LOAD_TIMEOUT_S:.0f}s"
            # Not ready in time — clear whatever stuck state Studio holds and retry.
            # INSIDE the `async with`, deliberately: httpx refuses every request on
            # a closed client (RuntimeError: "Cannot send a request, as the client
            # has been closed"), so issuing the unload after the block meant the
            # stuck-state clear documented above never reached Studio — it only
            # ever produced the 'stuck-state unload failed (retrying anyway)' log
            # line, and the retry re-entered the same stuck slot.
            log.warning("image load %s — unloading stuck state and retrying", last_err)
            try:
                await _studio(client, "POST", "/api/inference/images/unload")
            except Exception as ue:  # noqa: BLE001 — best-effort state clear
                log.warning("stuck-state unload failed (retrying anyway): %s", ue)
        # Only wait BETWEEN attempts. A 15 s tail after the second failure buys
        # nothing — the poll has already run twice — and every second here is a
        # second the 4070 is held out of rag mode with the reranker and embedder
        # stopped (the whole failed load runs inside _gen_lock).
        if attempt != 2:
            await asyncio.sleep(15)
    raise ImageGenError(f"image model did not load ({last_err})")
# ── GPU mode switching (rag ⇄ image on the 4070) ──────────────────────
# rag mode (default)  = reranker-llama + embedder-llama loaded on the 4070
# image mode          = the diffusion model resident on the 4070 (~12.5 GiB)
# The 5070 (chat/Strata) is NEVER touched by any of this. The helper service
# (scripts/gpu_switch_helper.py) wraps the compose stop/start + Studio
# images/load|unload calls; scripts/gpu_switch.sh is its manual CLI twin.
@dataclass
class CardWindow:
    """The 4070's window state, as ONE object instead of four module globals.

    Four bare globals (`_mode_switched_at`, `_last_bot_switch_at`,
    `_hold_started_at`, `_bot_switched`) were read and mutated from five functions,
    so "which window am I in?" could only be answered by finding every writer. The
    rules they encode are one small state machine:

      * a window BEGINS by clearing `bot_switched` (only the bot's own switch earns
        a hold);
      * painting ENDS a window (`stamp_painting_window`), which is the clock the
        ``IMAGE_MODE_HOLD_S`` defer check compares against;
      * a hold is ARMED at the end of a bot-switched window and MOVES forward when
        another window re-enters image mode during it.

    Kept in one place so a test (or a rehearsal) resets the card with `reset()`
    instead of assigning four names and hoping it found them all.
    """

    bot_switched: bool = False
    mode_switched_at: float = 0.0     # end of the last painting window (mono time)
    last_bot_switch_at: float = 0.0   # end of the last window the BOT switched
    hold_started_at: float = 0.0      # when the current deferred restore was armed

    def begin_window(self) -> None:
        """A new painting window starts: forget the previous switch."""
        self.bot_switched = False

    def mark_switch(self, mode: str) -> None:
        """The bot switched the card (only ``image`` earns a hold)."""
        if mode == "image":
            self.bot_switched = True

    def hold_active(self) -> bool:
        """Is an ``IMAGE_MODE_HOLD_S`` window open (armed and not yet expired)?"""
        return (self.hold_started_at > 0.0
                and (time.monotonic() - self.hold_started_at) < IMAGE_MODE_HOLD_S)

    def arm_hold(self) -> None:
        self.hold_started_at = max(time.monotonic(), self.mode_switched_at)

    def discharge_hold(self) -> None:
        self.hold_started_at = 0.0

    def reentered_during_hold(self) -> bool:
        return bool(self.hold_started_at) and self.mode_switched_at > self.hold_started_at

    def stamp_painting_window(self) -> None:
        """Record the end of a painting window for the ``IMAGE_MODE_HOLD_S`` check.

        Always stamp the window end (the defer check uses it to spot generations
        that painted during a hold). Separately stamp the last BOT-switched window
        — only those earn a hold at all: a window where someone else (manual
        gpu_switch.sh) had already put the card in image mode gets no hold, so the
        bot switches straight back to rag after it.
        """
        now = time.monotonic()
        self.mode_switched_at = now
        if self.bot_switched:
            self.last_bot_switch_at = now

    def reset(self) -> None:
        """Test / rehearsal seam: no window, no hold, no switch."""
        self.bot_switched = False
        self.mode_switched_at = 0.0
        self.last_bot_switch_at = 0.0
        self.hold_started_at = 0.0


#: The process's one card window. Named on purpose: the tests and the rehearsal
#: reset THIS object (`CARD.reset()`), they do not re-create the state.
CARD = CardWindow()


def _switcher_enabled() -> bool:
    return bool(GPU_SWITCH_URL)


def _hold_active() -> bool:
    """Is an IMAGE_MODE_HOLD_S window currently open (armed by a bot switch and
    not yet expired)?"""
    return CARD.hold_active()


def _stamp_painting_window() -> None:
    """Record the end of a painting window (see :meth:`CardWindow.stamp_painting_window`)."""
    CARD.stamp_painting_window()


def card_lock() -> asyncio.Lock:
    """The process-wide exclusive window on the 4070 (:data:`_gen_lock`).

    Read through a function, not the name: a caller (or a test) that rebinds
    ``_gen_lock`` must not end up holding one lock while a second caller waits
    on another. bot_core.images._LookupWindow queues on this same lock.
    """
    return _gen_lock


async def restore_rag_mode() -> None:
    """Put the card back in rag mode (the steady state) — raises ImageGenError.

    Public because bot_core.images needs it: a rewrite whose fix is reading the
    vault cannot run while the sidecars are stopped (see _LookupWindow), so it
    ends a painting window that outlived the wait.
    """
    await _switch_gpu_mode("rag")


_background_tasks: set[asyncio.Task[Any]] = set()  # strong refs — the loop only
                                              # keeps weak refs to tasks


def _spawn_restore_after_hold() -> None:
    """Fire-and-forget: switch back to rag mode once IMAGE_MODE_HOLD_S expires.

    Serialized on _gen_lock, so it can never interleave with a live painting
    window — a new generation that arrives first either wins (the hold keeps
    image mode for it) or queues behind this switch cleanly.
    """
    async def _later() -> None:
        try:
            await asyncio.sleep(IMAGE_MODE_HOLD_S)
            async with _gen_lock:
                await ensure_image_still_needed_or_restore()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — best-effort by design
            log.error("deferred rag restore failed: %s — reranker/embedder "
                      "may be down; run: scripts/gpu_switch.sh rag", e)

    task = asyncio.create_task(_later())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def heal_gpu_mode_on_start() -> None:
    """Bot-startup heal: if the switcher is configured, make sure the 4070 is
    in rag mode.

    rag mode is the bot's steady state; image mode only ever exists around a
    painting window. A crash / restart between switch and restore (or a hold
    task killed with the loop) would otherwise leave the reranker/embedder
    stopped for the whole session with no trigger to bring them back.
    Idempotent and cheap when already rag (helper no-ops). Never raises.
    """
    if not (GPU_HEAL_ON_START and _switcher_enabled()):
        return
    try:
        async with _gen_lock:  # serialize with painting windows like every
            await _switch_gpu_mode("rag")  # other mode mutation
    except Exception as e:  # noqa: BLE001 — startup must not fail on this
        log.warning("startup GPU heal failed (continuing; run "
                    "scripts/gpu_switch.sh rag if RAG stays degraded): %s", e)


async def ensure_image_still_needed_or_restore() -> None:
    """After the hold window: if another painting window already re-entered
    image mode more recently than the hold started, stay put; else restore.

    On re-defer the hold anchor MOVES to now — without that, every later
    painting window would always look "re-entered" (its stamp is newer than
    the original arm time) and the restore would defer itself forever,
    leaving image mode stuck on permanently.
    """
    if CARD.reentered_during_hold():
        log.info("image mode re-entered during the hold window — deferring "
                 "the switch-back again")
        CARD.hold_started_at = time.monotonic()
        _spawn_restore_after_hold()
        return
    CARD.discharge_hold()
    await _switch_gpu_mode("rag")


async def _helper(client: httpx.AsyncClient, method: str, path: str,
                  **kwargs: Any) -> dict[str, Any]:
    """Call the gpu-switch helper; raise ImageGenError on any HTTP failure."""
    try:
        resp = await client.request(method, f"{GPU_SWITCH_URL}{path}", **kwargs)
    except (httpx.HTTPError, OSError) as e:
        raise ImageGenError(
            f"gpu-switch helper unreachable at {GPU_SWITCH_URL}: {e} "
            "(start it with `docker compose up -d gpu-switch`, or unset "
            "GPU_SWITCH_URL for manual mode via scripts/gpu_switch.sh)")
    if resp.status_code >= 400:
        raise ImageGenError(f"gpu-switch {path} -> HTTP {resp.status_code}: "
                                 f"{resp.text[:200]}")
    return _json_reply(resp, f"gpu-switch {path}")


def _notify_retrievers_gpu_mode(mode: str) -> None:
    """Tell kb.retrievers which mode the switched RAG card is in.

    Review 2026-11 (R2b): during an image window the reranker/embedder
    sidecars are STOPPED — retrieval should skip the dense leg outright
    (lexical-only) instead of discovering that via failing ladders every
    turn. Best-effort: a notification failure never affects generation.
    """
    try:
        from kb.retrievers import set_gpu_mode
        set_gpu_mode(mode)
    except Exception as e:  # noqa: BLE001 — notification must never break the switch
        log.debug("could not notify retrievers of gpu mode %r: %s", mode, e)


async def _switch_gpu_mode(mode: str) -> None:
    """Ask the helper to put the 4070 into "image" or "rag" mode.

    Idempotent switch: the helper no-ops when already in the requested mode
    (its own state check), so a failed previous restore is healed by the
    next switch attempt. On failure into image mode: log loudly — the card
    stays in rag mode and RAG keeps working (no half-switch state).
    """
    if not _switcher_enabled():
        if mode == "image":
            raise ImageGenError(
                "GPU_SWITCH_URL not set — run scripts/gpu_switch.sh image "
                "on the host before generating images")
        return
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=GPU_SWITCH_TIMEOUT_S) as client:
        out = await _helper(client, "POST", "/mode", json={"mode": mode})
    detail = str(out.get("detail", out))
    # The helper's OWN verdict, per its documented contract
    # (scripts/gpu_switch_helper.py): a refused switch is a 200 whose detail
    # STARTS with "refused:"; a hard failure is a 500, which _helper has already
    # raised. Matching "refused" anywhere in the prose was wrong in both
    # directions: a healthy rag restore whose detail merely MENTIONED an earlier
    # refusal raised ImageGenError (so the caller believed the card was not back
    # in rag mode) and skipped the retrieval notification the restore exists to
    # make.
    if out.get("ok") is False or detail.startswith("refused:"):
        # The helper deliberately kept the card in rag mode because the image
        # backend is unreachable — do NOT proceed to paint against a card
        # that never got the diffusion slot.
        raise ImageGenError(f"gpu-switch refused the switch to {mode}: {detail[:200]}")
    CARD.mark_switch(mode)
    if "health check failed" in detail:
        # SEVERITY only, not behaviour: the card IS in rag mode, so the mode
        # claim sent to retrieval stays "rag" — but this is not the healthy
        # restore line and must not read like one. The reranker/embedder may be
        # down, and an INFO line buried among successful switches is how that
        # stays invisible for a whole session. (The helper has no structured
        # health field to read here; adding one is a gpu-switch-helper change,
        # not a bot-side one.)
        log.warning("gpu mode -> %s (%.1f s): %s — verify with: scripts/gpu_switch.sh status",
                    mode, time.monotonic() - t0, detail[:160])
    else:
        log.info("gpu mode -> %s (%.1f s): %s", mode, time.monotonic() - t0, detail[:160])
    _notify_retrievers_gpu_mode(mode)
def _image_client() -> AsyncOpenAI:
    """OpenAI client for the IMAGE backend (Studio; IMAGE_INFER_URL).

    bot_core.ai_client's singleton is private; a small dedicated client
    keeps this module independently testable.
    """
    return AsyncOpenAI(api_key=IMAGE_INFER_API_KEY,
                       base_url=IMAGE_INFER_URL, max_retries=0)
# ── Generation (the image-mode window) ─────────────────────────────────────────
_gen_lock = asyncio.Lock()  # one generation at a time (mode switches +
                          # diffusion jobs are card-global state)
async def _generate_one(client: AsyncOpenAI, prompt: str, side: int,
                        seed: int | None = None) -> bytes:
    """One ``images.generate`` call with one retry on transient 5xx.

    Observed live: Studio 'Image generation failed' (HTTP 500) mid-run,
    recovered on the next attempt. 4xx is a real config/prompt error →
    no retry.
    """
    # #66: full debug trail of exactly what goes to the backend —
    # dev.log runs at DEBUG so the complete prompt + negative prompt
    # are inspectable after the fact.
    log.debug("final image prompt (%d chars): %s", len(prompt), prompt)
    if IMAGE_NEGATIVE_PROMPT:
        log.debug("image negative prompt: %s", IMAGE_NEGATIVE_PROMPT)
    log.info("generating image (%dx%d): %s", side, side, prompt[:80])
    # Studio's own generation record for this stack (2026-12-05, read back from
    # /api/inference/images/gallery): steps 8, guidance 1.0, negative_prompt None —
    # i.e. the Turbo checkpoint samples at exactly CFG 1.0, where a negative prompt is
    # IGNORED by the model. That is why the composer is positive-only by design; the
    # env var is still forwarded for a future non-Turbo checkpoint, and `extra_body`
    # carries `seed` because this SDK version has no native kwarg for either.
    extra: dict[str, Any] = {}
    if IMAGE_NEGATIVE_PROMPT:
        extra["negative_prompt"] = IMAGE_NEGATIVE_PROMPT
    if seed is not None:
        extra["seed"] = int(seed)
    t0 = time.monotonic()
    for gen_attempt in (1, 2):
        try:
            resp = await asyncio.wait_for(
                client.images.generate(
                    model=IMAGE_MODEL,
                    prompt=prompt,
                    n=1,
                    size=f"{side}x{side}",  # SDK maps this to width/height
                    response_format="b64_json",
                    extra_body=extra or None,
                ),
                timeout=IMAGE_GEN_TIMEOUT_S,
            )
            # P14 §E: the SDK types `data` as `list[Image] | None`. A None here used
            # to be `TypeError: 'NoneType' object is not subscriptable`, which is not in
            # this function's except list — it would have escaped _generate_one as a
            # crash instead of the ImageGenError the callers catch.
            if not resp.data:
                raise ImageGenError("backend returned no image data (empty response)")
            b64 = resp.data[0].b64_json
            if not b64:
                raise ImageGenError("backend returned no image data")
            png = base64.b64decode(b64)
            log.info("image generated in %.1f s (%d bytes)",
                     time.monotonic() - t0, len(png))
            return png
        except APITimeoutError as e:
            # The SDK's own read timeout (its client timeout is the same
            # IMAGE_GEN_TIMEOUT_S, so this usually beats asyncio.wait_for).
            # Reported in this module's own error type, deliberately NOT retried:
            # a job that hung for the full timeout is not fixed by trying again
            # immediately, and a retry would double the time the 4070 is held out
            # of rag mode. It matters most for the batch, where the escape used to
            # abort every remaining moment (see generate_images).
            raise ImageGenError(
                f"image backend did not answer in time ({e.__class__.__name__})") from e
        except APIConnectionError as e:
            raise ImageGenError(
                f"image backend did not answer ({e.__class__.__name__})") from e
        except asyncio.TimeoutError as e:
            raise ImageGenError(
                f"image generation timed out after {IMAGE_GEN_TIMEOUT_S:.0f}s") from e
        except (APIStatusError, ImageGenError) as e:
            # Only a 5xx is worth a second call. Before 2026-12-05 EVERY ImageGenError was
            # treated as transient, which is the opposite of what the rest of this function
            # does with the same class: a timeout and a connection failure raise immediately
            # ("a job that hung for the full timeout is not fixed by trying again"), while a
            # 200 that arrived with an EMPTY payload was retried — the one case where the
            # backend already answered and the answer was "nothing". One rule, said once.
            if gen_attempt == 2 or not _retryable(e):
                raise
            log.warning("image generation attempt 1 failed (%s: %s) — retrying",
                       e.__class__.__name__, str(e)[:120])
            await asyncio.sleep(5.0)
            # A 500 is sometimes the backend having DROPPED the diffusion
            # model (Studio crash / manual unload) — re-ensure residency so
            # the retry does not just fail the same way. A status read is
            # cheap; a reload only happens if actually needed.
            await _reensure_before_retry()
    # P14 §E: both attempts either return or raise today, so this is unreachable —
    # but the function promises `bytes`, and a future edit that lets the loop end
    # would have handed the caller None. Said as the error type the callers catch.
    # Excluded from coverage (pyproject honours `# pragma: no cover` as of P14 §E):
    # a line no test can reach must not sit on a floor pretending to be a gap.
    raise ImageGenError("image generation produced no result")  # pragma: no cover


def _retryable(exc: BaseException) -> bool:
    """Is this failure the kind a second call can plausibly fix?

    A 5xx from the backend is (observed live: Studio's 'Image generation failed' recovered on
    the next attempt). A 4xx is a prompt/config rejection, a timeout held the card for the full
    window already, and an empty payload is the backend answering "nothing" — none of those
    are fixed by asking the same question again, and every retry keeps the 4070 out of rag
    mode for another 5 s plus a residency check.
    """
    return (isinstance(exc, APIStatusError) and exc.status_code is not None
            and exc.status_code >= 500)


async def _reensure_before_retry() -> None:
    """Best-effort re-load of the diffusion model before a retry (see
    _generate_one). Never raises — a failure here must not mask the original
    error; the rag-restore in the caller's finally still runs."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            if (await _image_status(client)).get("loaded"):
                return
        log.info("image model no longer resident before retry — reloading")
        await _ensure_image_loaded()
    except Exception as e:  # noqa: BLE001
        log.warning("re-ensure before retry failed (continuing): %s", e)
async def ensure_image_mode(on_phase: Callable[[str], Any] | None = None) -> None:
    """Put the 4070 into image mode with the diffusion model ready to paint.

    Cheap when already in image mode with the model loaded (status 200-OK:
    no switch, no load, no phase emitted — the back-to-back generation
    case). Otherwise: switch via the helper (stops reranker/embedder), then
    ensure the model is resident. Raises ImageGenError on failure — the
    card may still be mid-switch; the next generation's rag restore heals it.
    """
    need_load = True
    if _switcher_enabled():
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                helper_state = await _helper(client, "GET", "/mode")
                mode = helper_state.get("mode", "")
            except ImageGenError:
                helper_state, mode = {}, ""  # helper state unknown — ask for the switch anyway
        if helper_state.get("docker_ok") is False:
            # P13 §B6. The helper could not read its own docker.sock, so its mode
            # claim is derived from container reads that all failed and answered
            # "stopped" (scripts/gpu_switch_helper.py::state). `docker_ok` has been
            # in this payload since the 2026-11-05 incident and NOTHING in the bot
            # read it — a broken mount made the bot believe a measurement it had
            # never made. OBSERVABILITY ONLY: the flow below is deliberately
            # unchanged, because the rag restore at the end of this window is where
            # a broken mount has to fail loudly, and refusing the paint here would
            # break a manual image window that still works.
            log.warning(
                "gpu-switch reports docker_ok=false: its %r mode claim is not a measurement "
                "(check the docker.sock mount on the gpu-switch service). Continuing — but the "
                "rag restore after painting may fail.", mode)
        if mode == "image":
            # A MANUAL image window (gpu_switch.sh / helper already in image
            # mode without the bot switching it): the sidecars are down just
            # the same — retrieval must know (R2b).
            _notify_retrievers_gpu_mode("image")
            async with httpx.AsyncClient(timeout=30.0) as client:
                need_load = not (await _image_status(client)).get("loaded")
        else:
            try:
                await _switch_gpu_mode("image")
            except ImageGenError as exc:
                # The helper's refusal says WHAT ("image backend unreachable — check Studio").
                # On 2026-12-05 every image call was answered by a SearXNG container that had
                # published this host port first, and nothing said the two were related: the
                # line below asks the backend itself, from this process (the container's
                # host.docker.internal is a different address than the host's), and names the
                # answer in a sentence a user can act on.
                reachable, why = await studio_probe()
                log.error("image switch refused (%s); backend probe: %s", exc, why)
                if not reachable:
                    raise ImageGenError(f"{exc} (backend probe: {why})") from exc
                raise
    if need_load:
        await emit_phase(on_phase, "loading")
        await _ensure_image_loaded()
    else:
        log.debug("image mode already live — no switch, no load")


async def _restore_rag_after_painting() -> None:
    """Switch the 4070 back to rag mode after painting — ALWAYS attempted,
    even when painting failed, so the reranker/embedder are never left down.

    IMAGE_MODE_HOLD_S: after a generation where the BOT itself switched the
    card into image mode, the switch-back is deferred by the hold window so a
    back-to-back generation finds image mode still live (GET /mode says
    "image", model resident → no switch, no load). The window is measured
    from the END of painting. Windows where the card was ALREADY in image mode
    (manual gpu_switch.sh overlap) are not held — the bot restores rag
    immediately. Best-effort: never raises.
    """
    try:
        if IMAGE_MODE_HOLD_S > 0 and _switcher_enabled() and CARD.hold_active():
            # A hold from an earlier bot switch is still open — extend it
            # (back-to-back generations pay no switch) and let the deferred
            # restore judge whether painting re-entered image mode.
            _spawn_restore_after_hold()
            return
        if IMAGE_MODE_HOLD_S > 0 and _switcher_enabled() and CARD.bot_switched:
            CARD.arm_hold()
            log.info("image mode held %.0f s after painting "
                     "(IMAGE_MODE_HOLD_S) — deferred switch-back scheduled",
                     IMAGE_MODE_HOLD_S)
            _spawn_restore_after_hold()
            return
        await _switch_gpu_mode("rag")
    except Exception as e:  # noqa: BLE001 — best-effort by design
        log.error("switch back to rag mode FAILED: %s — reranker/embedder "
                  "may be down; run: scripts/gpu_switch.sh rag", e)


async def emit_phase(on_phase: Callable[[str], Any] | None, name: str) -> None:
    """Await an optional sync-or-async phase callback; a callback error is
    logged and NEVER fails the generation (progress must not kill work)."""
    if on_phase is None:
        return
    try:
        res = on_phase(name)
        if asyncio.iscoroutine(res):
            await res
    except Exception as exc:  # noqa: BLE001 — progress must never kill the gen
        log.debug("on_phase(%s) failed: %s", name, exc)
async def generate_image(
    prompt: str,
    size: int | None = None,
    on_phase: Callable[[str], Any] | None = None,
    record: image_records.ImageRecord | None = None,
    seed: int | None = None,
) -> bytes:
    """Generate one image and return PNG bytes.

    Holds the generation lock for the whole switch→paint→restore window.
    The CALLER must have prepared the prompt BEFORE this call (prompt
    rewriting needs rag mode live — its KB tools include the reranker).
    Chat is unaffected: it runs on a different backend/card throughout.

    ``on_phase`` (optional, #stall-visibility): awaited with ``"loading"``
    only when the mode switch / model load actually happens (a back-to-back
    generation in held image mode emits nothing until ``"painting"``). A
    callback error is logged and never fails the generation.
    """
    # The single-prompt case of generate_images, deliberately: the lock, the mode switch, the
    # restore-in-finally and the load phase existed TWICE (once here, once in the batch), and
    # the batch's per-image failure handling had to be added to the batch alone — the copy
    # is how two windows end up disagreeing about what a failed moment means. One sequence,
    # with the batch promising every prompt an entry and this function promising one PNG.
    results = await generate_images(
        [prompt], size=size,
        on_phase=None if on_phase is None else _single_phase_callback(on_phase),
        records=[record] if record is not None else None,
        seeds=[seed])
    only = results[0] if results else None
    if isinstance(only, Exception):
        raise only                       # the caller's contract: fail loudly, not with a list
    if not isinstance(only, bytes):
        raise ImageGenError("image generation produced no result")  # pragma: no cover
    return only


def _single_phase_callback(cb: Callable[[str], Any]) -> Callable[[str], Any]:
    """generate_images names its per-image phase ``painting i/n``; a single /image has always
    reported plain ``painting`` (the progress text is built from it)."""
    def _mapped(name: str) -> Any:
        return cb("painting" if name == "painting 1/1" else name)
    return _mapped


async def generate_images(
    prompts: list[str],
    size: int | None = None,
    on_phase: Callable[[str], Any] | None = None,
    records: list["image_records.ImageRecord | None"] | None = None,
    seeds: list[int | None] | None = None,
) -> list[bytes | Exception]:
    """Batch variant of :func:`generate_image` (#69): paint every prompt in
    ONE image-mode window — switch + load once, paint all while the image
    model is resident (a single failure does NOT abort the rest), switch
    back to rag mode exactly once.

    The caller must have PREPARED ALL PROMPTS before this call (moment
    selection + rewriting need rag mode live).  ``on_phase`` is awaited with
    ``"loading"`` only when an actual switch/load happens, then
    ``"painting i/n"`` per image.  Returns one entry per prompt, in order:
    PNG bytes or the exception that killed it — a :class:`ImageGenError` for
    every backend/state failure this module reports, a
    non-transient :class:`APIStatusError` for a 4xx the backend itself
    rejected. Reported per image, so ONE bad moment never aborts the rest of
    the batch and every image that did paint is still delivered.

    An EMPTY batch is a true no-op — no mode switch is paid for nothing.

    ``seeds`` (optional, one per prompt) pins the sampler. On this checkpoint
    (8 steps, CFG 1.0) the seed is the ONLY variable left inside the renderer, so a
    seeded pair of arms differs only by what the PROMPT says — which is what makes a
    prompt-shape comparison a measurement instead of a coin toss. The seed used is
    written onto each request's record (`paint.seed`).
    """
    side = size or IMAGE_DEFAULT_SIZE
    total = len(prompts)
    results: list[bytes | Exception] = []
    if not prompts:
        return results

    def _seed_for(index: int) -> int | None:
        if not seeds or index >= len(seeds):
            return None
        return seeds[index]

    def _paint_record(index: int, *, seconds: float, png: bytes | None = None,
                      error: BaseException | None = None) -> None:
        """Stage line 2 of 2 for one request: what the paint cost and produced."""
        if not records or index >= len(records):
            return
        rec = records[index]
        if rec is None:
            return
        rec.stage = "paint"
        rec.timings["paint_s"] = round(seconds, 1)
        if error is not None:
            rec.paint = {"seconds": round(seconds, 1), "error": str(error)[:300],
                         "seed": _seed_for(index)}
        else:
            rec.paint = {"seconds": round(seconds, 1), "bytes": len(png or b""),
                         "size": side, "seed": _seed_for(index)}
        image_records.write(rec)

    async with _gen_lock:
        CARD.begin_window()
        client = _image_client()
        try:
            try:
                await ensure_image_mode(on_phase)
            except ImageGenError as exc:
                # The window never opened: name it on every record instead of failing
                # silently at the call site (the batch still raises — its contract).
                for idx in range(len(prompts)):
                    _paint_record(idx, seconds=0.0, error=exc)
                raise
            for i, prompt in enumerate(prompts, 1):
                await emit_phase(on_phase, f"painting {i}/{total}")
                started = time.monotonic()
                try:
                    png = await _generate_one(client, prompt, side, _seed_for(i - 1))
                    results.append(png)
                    _paint_record(i - 1, seconds=time.monotonic() - started, png=png)
                except Exception as exc:  # noqa: BLE001 — the per-image promise
                    # below is the whole point of the batch: ONE bad moment must
                    # not abort the rest. A narrower catch made it a promise about
                    # some failures: an APIConnectionError (Studio down /
                    # connection reset) or a timeout escaped here, out of
                    # generate_images, and the images already painted in this
                    # window were never delivered either — delivery happens after
                    # the batch returns. CancelledError is a BaseException and
                    # still propagates: a cancelled /ai stop stays a stop.
                    log.error("batch image %d/%d failed: %s", i, total, exc, exc_info=True)
                    results.append(exc)
                    _paint_record(i - 1, seconds=time.monotonic() - started, error=exc)
            _stamp_painting_window()
        finally:
            await _restore_rag_after_painting()
    # A painted invention is written down ONCE, here, where a paint actually succeeded: the
    # note is indexed so the next rewrite's search finds it and the same NPC is painted the
    # same way twice (`bot_core/npc_notes.py`). Per record, not per batch: a frame of a split
    # cast carries the figures it painted.
    for rec in {id(r): r for r in (records or []) if r is not None}.values():
        try:
            from bot_core import npc_notes

            await npc_notes.persist_and_index(rec)
        except Exception as exc:  # noqa: BLE001 — never costs the image
            log.warning("improvised NPC note: %s", exc)
    return results
