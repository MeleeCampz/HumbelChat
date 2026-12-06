"""What the bot SENDS: the one place painted bytes become webp.

`#88 — convert images to webp internally with high quality`. Studio hands back a PNG (2.5–3.6 MB
for a 1024²/1280² render) and two delivery sites used to disagree about what to do with it: session
moments archived webp with a hardcoded `quality=92`, while `/image` posted the PNG itself.

Measured on real renders (`data/image_probes/2026-12-06_webp/MEASURE.md`):

| setting | 1024² | % of PNG | PSNR | time |
|---|---|---|---|---|
| q92 | 0.33 MB | 11.0% | 37.6 dB | 0.30 s |
| **q95** | **0.40 MB** | **13.7%** | **38.3 dB** | **0.25 s** |
| q100 | 0.53 MB | 18.1% | 38.8 dB | 0.27 s |
| lossless | 1.43 MB | 48.5% | exact | 0.56 s |

`method=6` costs 2.3–3.0 s to save ~0.01 MB, so it is not used. The 2x crops in that folder are
what the choice rests on: fur, a face and a near-black background are indistinguishable at q95.

Two rules, both load-bearing:

* **Conversion is a nicety, never a failure.** `None` means "send the PNG" — Pillow missing, junk
  bytes, an image webp cannot hold. The caller logs one line and the user still gets their picture.
* **One encoder.** Both delivery sites call this; nothing else in the tree may name a quality.
"""
from __future__ import annotations

import io
import logging

from config import settings

log = logging.getLogger(__name__)

#: Returned format for a converted image, and the filename suffix that goes with it.
WEBP_EXT = "webp"


def enabled() -> bool:
    """`IMAGE_WEBP_QUALITY=0` turns conversion off and everything ships as painted."""
    return settings.IMAGE_WEBP_QUALITY > 0


def to_webp(data: bytes, quality: int | None = None) -> bytes | None:
    """Image bytes -> webp bytes, or `None` when the caller should keep what it has.

    The quality comes from `IMAGE_WEBP_QUALITY` (default 95, measured) unless a caller passes
    one; a quality of 0 disables conversion.
    """
    q = settings.IMAGE_WEBP_QUALITY if quality is None else quality
    if not q or not data:
        return None
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001 — Pillow is an optimisation, not a dependency of painting
        log.debug("Pillow unavailable — shipping the PNG as painted")
        return None
    try:
        img = Image.open(io.BytesIO(data))
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=int(q))
        return buf.getvalue()
    except Exception as exc:  # noqa: BLE001 — conversion must never cost the image
        # One line, not a traceback: junk bytes are an expected outcome (a Studio hiccup, a
        # test fixture), and today's rule is that the PNG goes out instead.
        log.warning("webp conversion failed (%s) — shipping the image as painted", exc)
        return None


def attachment(data: bytes, stem: str) -> tuple[bytes, str]:
    """`(bytes, filename)` for one delivered image: webp when it converts, else as painted."""
    converted = to_webp(data)
    if converted is None:
        return data, f"{stem}.png"
    return converted, f"{stem}.{WEBP_EXT}"
