"""Round 1, OpenCV: BGR -> grayscale on the prepared frames, with timing.

Reads the prepared frames from ``video_prep/frames/`` (read-only, never
changed) and writes everything to ``video_processing/opencv/results/gray/``:

    bird_160x120.npy          shape (frames, 120, 160), uint8
    bird_160x120.png          the middle frame, to check by eye
    bird_160x120_timing.json  per-frame and whole-video timings + machine info
    ...
    summary.csv               one row per size, for comparing backends later

Each full run first clears results/gray/, so only the latest run is there.
With --sizes, only those sizes are replaced and the others are kept.

Timing covers ``cv2.cvtColor`` only: frames are loaded into memory first, so
disk reads are not timed. One warm-up pass, then ``--repeats`` timed passes
over the whole video; the median is reported. Shared code: bench_common.py.

Usage (from the ``video/`` folder, with the venv active):

    python video_processing/opencv/gray.py                       # every prepared size
    python video_processing/opencv/gray.py --sizes 160x120       # just one
    python video_processing/opencv/gray.py --repeats 20 --threads 1
"""

from __future__ import annotations

import cv2
import numpy as np

import bench_common


def to_gray(frame: np.ndarray) -> np.ndarray:
    """The operation being benchmarked. OpenCV weights: 0.299 R + 0.587 G + 0.114 B."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


if __name__ == "__main__":
    bench_common.main(
        op=to_gray,
        op_name="gray",
        title="OpenCV BGR -> gray",
        input_dir=bench_common.FRAMES,
        input_suffix="",
        input_ndim=4,
        input_hint="run video_prep/prep_video.py first",
        op_details={"call": "cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)",
                    "weights": "0.299 R + 0.587 G + 0.114 B (OpenCV fixed point)"},
        script_doc=__doc__,
    )
