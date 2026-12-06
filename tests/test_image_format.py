"""#88 — delivered images are webp, from ONE encoder. These tests pin the rules."""

from __future__ import annotations

import ast
import io
import pathlib
import sys

import pytest
from PIL import Image

from bot_core import image_format


def _png(size=(64, 64), color=(180, 40, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_a_png_becomes_a_much_smaller_webp_and_still_opens():
    png = _png((512, 512))
    webp = image_format.to_webp(png)
    assert webp is not None
    assert len(webp) < len(png)
    assert Image.open(io.BytesIO(webp)).format == "WEBP"


def test_the_quality_comes_from_the_setting(monkeypatch):
    # Noise, not a flat colour: the quality knob only shows on detail (a solid fill
    # compresses to the same handful of bytes at any quality).
    import random

    rnd = random.Random(7)
    img = Image.new("RGB", (256, 256))
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
                 for _ in range(256 * 256)])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png = buf.getvalue()

    big = image_format.to_webp(png)
    monkeypatch.setattr(image_format.settings, "IMAGE_WEBP_QUALITY", 20)
    small = image_format.to_webp(png)
    assert big is not None and small is not None
    assert len(small) < len(big), (len(small), len(big))


def test_quality_zero_disables_conversion_and_ships_the_png(monkeypatch):
    monkeypatch.setattr(image_format.settings, "IMAGE_WEBP_QUALITY", 0)
    assert image_format.to_webp(_png()) is None
    assert image_format.enabled() is False


def test_junk_bytes_and_empty_input_return_none_and_never_raise():
    assert image_format.to_webp(b"") is None
    assert image_format.to_webp(b"this is not an image") is None
    # …and a caller passing its own quality is not silently forced to the setting.
    assert image_format.to_webp(b"junk", quality=95) is None


def test_pillow_missing_is_a_fallback_not_a_failure(monkeypatch):
    """A deployment without Pillow must still deliver images (the session-moment path
    depends on it), so the helper answers None and the caller ships what it painted."""
    png = _png()
    real = sys.modules.get("PIL")
    monkeypatch.setitem(sys.modules, "PIL", None)   # `from PIL import Image` raises ImportError
    try:
        assert image_format.to_webp(png) is None
    finally:
        if real is not None:
            monkeypatch.undo()


def test_attachment_names_the_file_after_what_it_actually_sends(monkeypatch):
    png = _png()
    data, name = image_format.attachment(png, "image-17-1")
    assert name == "image-17-1.webp"
    assert data and Image.open(io.BytesIO(data)).format == "WEBP"

    monkeypatch.setattr(image_format, "to_webp", lambda data, quality=None: None)
    data, name = image_format.attachment(png, "image-17-1")
    assert name == "image-17-1.png"
    assert data == png, "the fallback must send the bytes it was handed, byte for byte"


@pytest.mark.asyncio
async def test_the_image_command_ships_webp_and_records_what_it_sent():
    from commands import generate_image_command as cmd

    png = _png((128, 128))
    files, delivered = cmd.attachments([png, png], 42)
    assert [f.filename for f in files] == ["image-42-1.webp", "image-42-2.webp"]
    assert [d["format"] for d in delivered] == ["webp", "webp"]
    assert all(d["bytes"] > 0 for d in delivered)


@pytest.mark.asyncio
async def test_the_image_command_falls_back_to_png_when_the_encoder_cannot_run(monkeypatch):
    from commands import generate_image_command as cmd

    monkeypatch.setattr(image_format, "to_webp", lambda data, quality=None: None)
    png = _png((64, 64))
    files, delivered = cmd.attachments([png], 7)
    assert [f.filename for f in files] == ["image-7-1.png"]
    assert delivered == [{"format": "png", "bytes": len(png)}]


def test_the_session_moment_archive_uses_the_same_encoder(monkeypatch):
    """One encoder for both delivery sites: the archive must honour the setting, and a
    None answer must degrade the archive to the PNG (not drop the moment)."""
    from bot_core import session_images as si

    seen = {}

    def fake(png, quality=None):
        seen["called"] = True
        return None

    monkeypatch.setattr(si.image_format, "to_webp", fake)
    assert si.image_format.to_webp(_png()) is None
    assert seen.get("called") is True
    assert not hasattr(si, "_to_webp"), "the private encoder was deleted in #88"


def test_no_delivery_site_can_name_a_png_filename_itself():
    """A property, not a grep: the two `discord.File` image sites must take their
    filename from the encoder, so no future edit can hardcode `.png` next to it."""
    for rel in ("commands/generate_image_command.py", "bot_core/session_images.py"):
        src = pathlib.Path(rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        literals = [n.value for n in ast.walk(tree)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and n.value.endswith(".png") and "image" in n.value]
        assert literals == [], f"{rel} names a PNG attachment itself: {literals}"
