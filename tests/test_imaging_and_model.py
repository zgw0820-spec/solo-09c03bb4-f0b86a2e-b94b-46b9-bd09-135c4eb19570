import io

import numpy as np
import pytest
from PIL import Image

from app.imaging import ImageRejected, load_grayscale_png
from app import model


def png_bytes(pixels: np.ndarray, mode: str = "L") -> bytes:
    image = Image.fromarray(pixels, mode=mode)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def sample(size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(size, size), dtype=np.uint8)


def test_accepts_exact_gray_png():
    pixels = sample()
    loaded = load_grayscale_png(png_bytes(pixels), 32, 32)
    assert loaded.shape == (32, 32)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, pixels)


def test_rejects_wrong_size():
    with pytest.raises(ImageRejected, match="expected a 32x32"):
        load_grayscale_png(png_bytes(sample(31)), 32, 32)


def test_rejects_rgb():
    rgb = np.dstack([sample(), sample(), sample()])
    with pytest.raises(ImageRejected, match="grayscale"):
        load_grayscale_png(png_bytes(rgb, mode="RGB"), 32, 32)


def test_rejects_non_png_and_garbage():
    with pytest.raises(ImageRejected):
        load_grayscale_png(b"not a png", 32, 32)
    with pytest.raises(ImageRejected):
        load_grayscale_png(b"", 32, 32)
    with pytest.raises(ImageRejected):
        load_grayscale_png(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20, 32, 32)


def test_model_is_deterministic_and_marks_defects():
    flat = np.full((32, 32), 120, dtype=np.uint8)
    mask, stats = model.infer(flat)
    assert mask.shape == (32, 32)
    assert mask.dtype == np.uint8
    assert stats["defect_pixels"] == 0

    holed = flat.copy()
    holed[10:13, 10:13] = 250
    mask2, stats2 = model.infer(holed)
    assert stats2["defect_pixels"] > 0
    assert set(np.unique(mask2)) <= {0, 255}
    mask3, _ = model.infer(holed)
    assert np.array_equal(mask2, mask3)


def test_model_rejects_bad_dtype():
    with pytest.raises(ValueError):
        model.infer(np.zeros((4, 4), dtype=np.float32))
