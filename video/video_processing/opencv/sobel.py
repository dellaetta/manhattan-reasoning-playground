"""Round 2, OpenCV: grayscale -> Sobel edges (|Gx| + |Gy|, 3x3), with timing.

Input is the grayscale output of gray.py (``results/gray/bird_<WxH>.npy``),
so run gray.py first. Using a fixed, saved gray video as input means Sobel is
timed on its own, and the NumPy and FPGA versions can be fed the exact same
gray frames (the input's SHA-256 is recorded to check that).

Per frame:

    gx  = Sobel x-derivative, 3x3, int16      [-1 0 1; -2 0 2; -1 0 1]
    gy  = Sobel y-derivative, 3x3, int16      (the transpose)
    out = min(|gx| + |gy|, 255)               uint8

(computed as ``cv2.add(convertScaleAbs(gx), convertScaleAbs(gy))``; the
saturating add gives exactly min(|gx| + |gy|, 255)). Edge pixels use
OpenCV's default border, BORDER_REFLECT_101; other backends will likely
handle the 1-pixel border differently, so comparisons should skip it.

Writes to ``video_processing/opencv/results/sobel/``:

    bird_160x120.npy          shape (frames, 120, 160), uint8
    bird_160x120.png          the middle frame
    bird_160x120_timing.json
    ...
    summary.csv

Each full run first clears results/sobel/, so only the latest run is there.
With --sizes, only those sizes are replaced and the others are kept.

Usage (from the ``video/`` folder, with the venv active):

    python video_processing/opencv/gray.py      # first, if not done yet
    python video_processing/opencv/sobel.py
    python video_processing/opencv/sobel.py --sizes 160x120 --repeats 20 --threads 1
"""

from __future__ import annotations

import cv2
import numpy as np

import bench_common

BORDER = cv2.BORDER_REFLECT_101


def sobel(gray: np.ndarray) -> np.ndarray:
    """The operation being benchmarked: min(|Gx| + |Gy|, 255), 3x3."""
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3, borderType=BORDER)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3, borderType=BORDER)
    return cv2.add(cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy))


if __name__ == "__main__":
    bench_common.main(
        op=sobel,
        op_name="sobel",
        title="OpenCV gray -> Sobel |Gx|+|Gy|",
        input_dir=bench_common.op_dir("gray"),
        input_suffix="",
        input_ndim=3,
        input_hint="run video_processing/opencv/gray.py first",
        op_details={
            "formula": "min(|Gx| + |Gy|, 255), 3x3 Sobel kernels",
            "calls": "cv2.Sobel(CV_16S, dx/dy, ksize=3) x2, cv2.convertScaleAbs x2, cv2.add",
            "border": "BORDER_REFLECT_101 (OpenCV default); skip the 1-pixel border when comparing",
        },
        script_doc=__doc__,
    )
