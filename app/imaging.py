"""Image geometry and strict validation for the grayscale inspection service.

Only 8-bit single-channel PNGs of an exact, configured size are accepted.
Decoding is done with Pillow, then the pixel buffer is re-validated through
NumPy so a malformed upload cannot smuggle odd shapes into the model.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImageRejected(ValueError):
    """Raised when the uploaded bytes are not an acceptable grayscale image."""


def load_grayscale_png(payload: bytes, expected_height: int, expected_width: int) -> np.ndarray:
    if not payload:
        raise ImageRejected("empty body")
    if len(payload) < 8 or not payload.startswith(PNG_SIGNATURE):
        raise ImageRejected("not a PNG file")

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
    except Exception as exc:  # Pillow raises a variety of errors
        raise ImageRejected(f"corrupt PNG: {exc}") from exc

    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "PNG":
                raise ImageRejected(f"unsupported format {image.format!r}")
            if image.mode != "L":
                raise ImageRejected(
                    f"expected 8-bit grayscale (mode 'L'), got mode {image.mode!r}"
                )
            # Check dimensions *before* decoding pixels, so an oversized or
            # decompression-bomb PNG is rejected without being expanded.
            width, height = image.size
            if (height, width) != (expected_height, expected_width):
                raise ImageRejected(
                    f"expected a {expected_width}x{expected_height} image, "
                    f"got {width}x{height}"
                )
            image.load()
            raw = image.tobytes()
    except ImageRejected:
        raise
    except Exception as exc:
        raise ImageRejected(f"could not decode PNG: {exc}") from exc

    pixels = np.frombuffer(raw, dtype=np.uint8)
    if pixels.size != expected_height * expected_width:
        raise ImageRejected("decoded buffer has an unexpected length")
    return pixels.reshape(expected_height, expected_width).copy()
