"""PNG of a frame: same pixels as the per-pixel formula, memory a few bytes per pixel, and a
bounded pool in the hub (N3).

Oracle: the colour formula of the agent channel applied to every pixel in float64 (written out
here, as 0.5.0 computed it), and the PNG decoded with zlib. On 0.5.0 the largest frame allowed
(2^24 values) peaked at about 570 MiB in ``frame_png``; the bound here is 128 MiB."""
import base64
import re
import struct
import tracemalloc
import zlib

import numpy as np
import pytest

pytest.importorskip("tornado")
from conatus.studio import agentapi  # noqa: E402
from conatus.studio.agentapi import MAX_PNG_PIXELS, frame_png  # noqa: E402


def _frame(q: np.ndarray, lo: float, hi: float, scale: str | None = None) -> dict:
    fr = dict(kind="frame3d" if q.ndim == 3 else "frame", encoding="uint8-minmax-base64",
              shape=list(q.shape), min=lo, max=hi, data=base64.b64encode(q.tobytes()).decode())
    if scale:
        fr["scale"] = scale
    return fr


def _decode(png: bytes) -> np.ndarray:
    """RGB array of an 8-bit RGB PNG with filter 0 on every row (what frame_png writes)."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w, h = 8, b"", None, None
    while pos < len(png):
        n = struct.unpack(">I", png[pos:pos + 4])[0]
        tag, body = png[pos + 4:pos + 8], png[pos + 8:pos + 8 + n]
        assert zlib.crc32(tag + body) == struct.unpack(">I", png[pos + 8 + n:pos + 12 + n])[0]
        if tag == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + 3 * w)
    assert not raw[:, 0].any()
    return raw[:, 1:].reshape(h, w, 3)


def _reference(fr: dict, k: int) -> np.ndarray:
    """The formula pixel by pixel in float64 (0.5.0), then the brand table, then the upscaling."""
    q = np.frombuffer(base64.b64decode(fr["data"]), np.uint8).reshape(fr["shape"])
    if q.ndim == 3:
        q = q[:, q.shape[1] // 2, :]
    lo, hi, sc = float(fr["min"]), float(fr["max"]), fr.get("scale") or "smoke"
    v = lo + (hi - lo) * q.astype(float) / 255.0
    if sc == "signed":
        a = max(abs(lo), abs(hi)) or 1.0
        p = 0.5 + 0.5 * v / a
    else:
        p = (v - lo) / ((hi - lo) or 1.0)
    img = agentapi._lut(sc)[np.clip(np.round(p * 255), 0, 255).astype(np.uint8).T[::-1]]
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)


@pytest.mark.parametrize("shape,lo,hi,scale,k", [
    ((37, 23), -2.5, 7.0, "signed", 7),
    ((37, 23), 3.0, 3.0, None, 7),          # constant frame: hi == lo
    ((300, 260), 0.0, 1.0, "dye", 1),
    ((19, 5, 11), -1.0, 0.25, "signed", 14),
    ((64, 64), 1e-12, 2e-12, "smoke", 4),
])
def test_png_pixels_equal_the_per_pixel_formula(shape, lo, hi, scale, k):
    q = np.random.default_rng(7).integers(0, 256, size=shape, dtype=np.uint8)
    fr = _frame(q, lo, hi, scale)
    got = _decode(frame_png(fr))
    assert np.array_equal(got, _reference(fr, k))


def test_the_largest_frame_draws_in_a_few_bytes_per_pixel():
    n = 4096
    assert n * n == MAX_PNG_PIXELS
    q = (np.arange(n * n, dtype=np.uint32) % 251).astype(np.uint8).reshape(n, n)
    fr = _frame(q, -1.0, 1.0, "signed")
    del q
    tracemalloc.start()
    try:
        png = frame_png(fr)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 128 << 20, f"frame_png peaked at {peak / 2**20:.0f} MiB"
    assert _decode(png).shape == (n, n, 3)


def test_the_hub_draws_pngs_on_its_own_bounded_pool():
    from conatus.studio import hub
    assert hub.PNG_EXECUTOR._max_workers == hub.PNG_WORKERS <= 2
    src = open(hub.__file__).read()
    assert re.search(r"run_in_executor\(\s*PNG_EXECUTOR,\s*agentapi\.frame_png", src)
    assert not re.search(r"run_in_executor\(\s*None,\s*agentapi\.frame_png", src)
