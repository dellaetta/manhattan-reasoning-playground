"""OpenCV Sobel edge detection: the reference the FPGA result will be checked against.

Follows the same rules the hardware will (see CLAUDE.md, "Sobel rules"):
  - 3x3 kernels  Gx = [-1 0 1; -2 0 2; -1 0 1],  Gy = [-1 -2 -1; 0 0 0; 1 2 1]
  - magnitude    min(|Gx| + |Gy|, 255)   (no square root)
  - border       the outer 1-pixel ring of the output is 0

The input image is never modified; a new array is returned.
"""

import cv2
import numpy as np


def sobel_reference(gray: np.ndarray) -> np.ndarray:
    """Grayscale uint8 image -> uint8 edge image of the same size."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"expected 2-D uint8 grayscale, got {gray.shape} {gray.dtype}")

    # CV_16S keeps the sign and the full range (+-1020); uint8 output would
    # silently clip negative gradients to 0.
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)

    mag = np.abs(gx.astype(np.int32)) + np.abs(gy.astype(np.int32))
    edges = np.clip(mag, 0, 255).astype(np.uint8)

    # OpenCV pads the border by reflection; the hardware skips the border,
    # so zero it to match.
    edges[0, :] = 0
    edges[-1, :] = 0
    edges[:, 0] = 0
    edges[:, -1] = 0
    return edges
