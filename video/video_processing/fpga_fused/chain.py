"""The BGR -> gray -> Sobel chain on the CPU, the two ways the CPU backends do it.

Used by cpu_chain.py (timed) and run_fused.py (reference for checking the
FPGA, not timed). The steps are the same as the existing scripts:

    numpy_chain:  video_processing/numpy/gray.py, then numpy/sobel.py
    opencv_chain: video_processing/opencv/gray.py, then opencv/sobel.py

fpga_fused uses NumPy's integer gray formula, so it must equal numpy_chain
bit for bit. OpenCV's gray rounds a little differently (off by 1 on ~0.01%
of pixels), and Sobel spreads those to a few neighbours, so opencv_chain
differs slightly; that's expected, not an FPGA error.
"""

from __future__ import annotations

import cv2
import numpy as np

# NumPy gray: (1868 B + 9617 G + 4899 R + 8192) >> 14, as numpy/gray.py.
W_B, W_G, W_R, ROUND, SHIFT = 1868, 9617, 4899, 8192, 14
BORDER = cv2.BORDER_REFLECT_101


def numpy_gray(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.uint32)
    y = f[..., 0] * W_B + f[..., 1] * W_G + f[..., 2] * W_R + ROUND
    return (y >> SHIFT).astype(np.uint8)


def numpy_sobel(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, 1, mode="reflect").astype(np.int16)   # = BORDER_REFLECT_101
    top, mid, bot = p[:-2], p[1:-1], p[2:]
    gx = (top[:, 2:] + 2 * mid[:, 2:] + bot[:, 2:]) - (top[:, :-2] + 2 * mid[:, :-2] + bot[:, :-2])
    gy = (bot[:, :-2] + 2 * bot[:, 1:-1] + bot[:, 2:]) - (top[:, :-2] + 2 * top[:, 1:-1] + top[:, 2:])
    return np.minimum(np.abs(gx) + np.abs(gy), 255).astype(np.uint8)


def numpy_chain(frame: np.ndarray) -> np.ndarray:
    return numpy_sobel(numpy_gray(frame))


def opencv_chain(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3, borderType=BORDER)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3, borderType=BORDER)
    return cv2.add(cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy))


CHAINS = {"opencv": opencv_chain, "numpy": numpy_chain}
