"""Round 2, NumPy: grayscale -> Sobel edges (|Gx| + |Gy|, 3x3), with timing.

Pure, vectorized NumPy (array slicing, no per-pixel Python loops), written
to give exactly what OpenCV's sobel.py gives, border included:

    pad   the frame by 1 pixel, mirrored without repeating the edge pixel
          (np.pad mode="reflect" = OpenCV's default BORDER_REFLECT_101)
    gx  = [-1 0 1; -2 0 2; -1 0 1] applied to each 3x3 neighbourhood   (int16)
    gy  = [-1 -2 -1; 0 0 0; 1 2 1]                                       (int16)
    out = min(|gx| + |gy|, 255)                                          (uint8)

Input: by default, **OpenCV's** gray frames
(``video_processing/opencv/results/gray/``), the exact input OpenCV's Sobel
used, so the two Sobel results can be compared bit for bit. NumPy's own gray
differs from OpenCV's by 1 level on ~0.01% of pixels, which would show up as
Sobel differences that have nothing to do with Sobel. ``--input numpy``
uses ``numpy/results/gray/`` instead (run numpy/gray.py first).

Writes to ``video_processing/numpy/results/sobel/`` (cleared on a full run):

    bird_160x120.npy          shape (frames, 120, 160), uint8
    bird_160x120.png          the middle frame
    bird_160x120_timing.json  timings, comparison with OpenCV, machine info
    ...
    summary.csv

Usage (from the ``video/`` folder, with the venv active):

    python video_processing/numpy/sobel.py
    python video_processing/numpy/sobel.py --input numpy
    python video_processing/numpy/sobel.py --sizes 160x120 --repeats 20
"""

from __future__ import annotations

import numpy as np

import bench_common


def sobel(gray: np.ndarray) -> np.ndarray:
    """The operation being benchmarked: gray (H, W) uint8 -> edges (H, W) uint8."""
    # int16 holds every intermediate: |gx| and |gy| are at most 4 * 255 = 1020.
    p = np.pad(gray, 1, mode="reflect").astype(np.int16)
    top, mid, bot = p[:-2], p[1:-1], p[2:]                # rows y-1, y, y+1
    # Column sums weighted 1-2-1 down the left and right neighbours -> gx;
    # row sums weighted 1-2-1 across the top and bottom neighbours -> gy.
    gx = (top[:, 2:] + 2 * mid[:, 2:] + bot[:, 2:]) - (top[:, :-2] + 2 * mid[:, :-2] + bot[:, :-2])
    gy = (bot[:, :-2] + 2 * bot[:, 1:-1] + bot[:, 2:]) - (top[:, :-2] + 2 * top[:, 1:-1] + top[:, 2:])
    return np.minimum(np.abs(gx) + np.abs(gy), 255).astype(np.uint8)


if __name__ == "__main__":
    bench_common.main(
        op=sobel,
        op_name="sobel",
        title="NumPy gray -> Sobel |Gx|+|Gy|",
        input_dir={
            "opencv": bench_common.OPENCV_RESULTS / "gray",
            "numpy": bench_common.op_dir("gray"),
        },
        input_ndim=3,
        input_hint="run the matching gray.py first (opencv/gray.py, or numpy/gray.py for --input numpy)",
        op_details={
            "formula": "min(|Gx| + |Gy|, 255), 3x3 Sobel kernels, int16 intermediates",
            "border": "np.pad mode='reflect' (= OpenCV BORDER_REFLECT_101), so borders should match too",
            "vectorized": "whole frame per call, array slicing",
        },
        script_doc=__doc__,
        skip_border=0,  # same border rule as OpenCV, so compare every pixel
    )
