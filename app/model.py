"""Deterministic fixed-weight defect model.

The weights are a fixed 3x3 difference stencil plus a threshold.  Nothing is
trained or persisted; identical pixels always yield identical masks.
"""

from __future__ import annotations

import numpy as np

# Fixed weights: high-pass response (centre minus the 8 neighbours).
KERNEL = np.array(
    [
        [-1, -1, -1],
        [-1, 8, -1],
        [-1, -1, -1],
    ],
    dtype=np.int32,
)

# A pixel is defective when its response exceeds mean + THRESHOLD_SIGMAS * std.
THRESHOLD_SIGMAS = 2.0
# Absolute floor so flat images do not light up from quantization noise.
MIN_ABSOLUTE_RESPONSE = 24.0


def _convolve3x3(pixels: np.ndarray) -> np.ndarray:
    """3x3 correlation with replicated edges, vectorised with NumPy slicing.

    Replicating the border (rather than zero-padding) keeps a flat field at a
    response of exactly zero, so uniform images never produce phantom defects.
    """
    padded = np.pad(pixels, 1, mode="edge")
    height, width = pixels.shape
    out = np.zeros((height, width), dtype=np.int32)
    for dy in range(3):
        for dx in range(3):
            weight = int(KERNEL[dy, dx])
            if weight == 0:
                continue
            out += weight * padded[dy : dy + height, dx : dx + width].astype(np.int32)
    return out


def infer(pixels: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return (mask, stats).  mask is uint8 with 0 = clean, 255 = defective."""
    if pixels.dtype != np.uint8 or pixels.ndim != 2:
        raise ValueError("model expects a 2-D uint8 array")

    response = _convolve3x3(pixels)
    response_f = response.astype(np.float64)
    mean = float(response_f.mean())
    std = float(response_f.std())
    threshold = mean + THRESHOLD_SIGMAS * std
    if threshold < MIN_ABSOLUTE_RESPONSE:
        threshold = MIN_ABSOLUTE_RESPONSE

    mask = (response_f > threshold).astype(np.uint8) * 255
    stats = {
        "threshold": round(threshold, 3),
        "mask_mean_response": round(mean, 3),
        "mask_std_response": round(std, 3),
        "defect_pixels": int(np.count_nonzero(mask)),
        "defect_ratio": round(float(np.count_nonzero(mask)) / mask.size, 6),
    }
    return mask, stats
