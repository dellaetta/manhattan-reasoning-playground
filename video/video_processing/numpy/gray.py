"""Round 1, NumPy: BGR -> grayscale on the prepared frames, with timing.

Pure NumPy, whole-frame (vectorized) integer math, the same fixed-point
formula OpenCV uses for 8-bit images, so the result should match OpenCV
bit for bit (the script checks this against OpenCV's results):

    gray = (1868 B + 9617 G + 4899 R + 8192) >> 14

The weights are 0.114, 0.587 and 0.299 scaled by 2^14 = 16384 (they add up
to exactly 16384), and + 8192 rounds to the nearest integer. Integer-only
math like this is also what an FPGA would do.

Reads the prepared frames from ``video_prep/frames/`` (read-only, never
changed) and writes to ``video_processing/numpy/results/gray/``:

    bird_160x120.npy          shape (frames, 120, 160), uint8
    bird_160x120.png          the middle frame, to check by eye
    bird_160x120_timing.json  timings, comparison with OpenCV, machine info
    ...
    summary.csv               one row per size

Each full run first clears results/gray/, so only the latest run is there.
With --sizes, only those sizes are replaced. Timing covers ``to_gray`` only
(1 warm-up pass, then --repeats timed passes, medians). Shared code:
bench_common.py.

Usage (from the ``video/`` folder, with the venv active):

    python video_processing/numpy/gray.py
    python video_processing/numpy/gray.py --sizes 160x120 --repeats 20
"""

from __future__ import annotations

import numpy as np

import bench_common

# 0.114, 0.587, 0.299 in 2^14 fixed point (OpenCV's values for 8-bit images).
W_B, W_G, W_R = 1868, 9617, 4899
SHIFT = 14
ROUND = 1 << (SHIFT - 1)


def to_gray(frame: np.ndarray) -> np.ndarray:
    """The operation being benchmarked: one BGR frame (H, W, 3) -> gray (H, W)."""
    f = frame.astype(np.uint32)      # room for the products (max 255 * 16384 + 8192)
    y = f[..., 0] * W_B + f[..., 1] * W_G + f[..., 2] * W_R + ROUND
    return (y >> SHIFT).astype(np.uint8)


if __name__ == "__main__":
    bench_common.main(
        op=to_gray,
        op_name="gray",
        title="NumPy BGR -> gray (fixed point, OpenCV weights)",
        input_dir=bench_common.FRAMES,
        input_ndim=4,
        input_hint="run video_prep/prep_video.py first",
        op_details={
            "formula": "(1868 B + 9617 G + 4899 R + 8192) >> 14",
            "weights": "0.114 B + 0.587 G + 0.299 R in 2^14 fixed point",
            "vectorized": "whole frame per call, uint32 intermediates",
        },
        script_doc=__doc__,
    )
