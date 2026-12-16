"""Time the whole BGR -> gray -> Sobel chain on the CPU (OpenCV and NumPy).

The fair CPU counterpart of fpga_fused: the same task (BGR frame in, Sobel
frame out), timed over both steps in one go, per frame, the way OpenCV and
NumPy are normally used (two calls, one after the other; see chain.py).

Timing as in the other backends: 1 untimed warm-up pass over the clip, then
``--repeats`` timed passes; per-frame median reported; every pass must give
identical output. Only the chain itself is inside the timer.

Writes to ``video_processing/fpga_fused/results/cpu/`` (cleared first):

    opencv_160x120.npy, numpy_160x120.npy   Sobel frames, (frames, 120, 160) uint8
    cpu_chain_160x120_timing.json           timings, machine info, comparisons
    summary.csv                             one row per backend

Usage (from video_processing/, with the venv active):

    python fpga_fused/cpu_chain.py
    python fpga_fused/cpu_chain.py --threads 1      # OpenCV on one thread
    python fpga_fused/cpu_chain.py --repeats 20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain  # noqa: E402

SIZE = "160x120"
RESULTS = HERE / "results" / "cpu"


def _find_video_dir() -> Path:
    for parent in HERE.parents:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in any parent folder of this script")


VIDEO_DIR = _find_video_dir()
FRAMES_FILE = VIDEO_DIR / "video_prep" / "frames" / f"bird_{SIZE}.npy"


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(VIDEO_DIR))
    except ValueError:
        return str(p)


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def run_once(op, frames):
    outs, times = [], []
    for f in frames:
        t0 = time.perf_counter_ns()
        out = op(f)
        times.append(time.perf_counter_ns() - t0)
        outs.append(out)
    return np.stack(outs), times


def benchmark(name: str, op, frames: np.ndarray, repeats: int):
    result, _ = run_once(op, frames)               # warm-up, untimed
    per_frame = []
    for _ in range(repeats):
        again, times = run_once(op, frames)
        per_frame.extend(times)
        if not np.array_equal(again, result):
            sys.exit(f"error: {name} gave different results on different passes")
    med = statistics.median(per_frame) / 1e6
    return result, {
        "per_frame_median_ms": med,
        "per_frame_min_ms": min(per_frame) / 1e6,
        "whole_video_ms": med * len(frames),
        "fps": 1e3 / med,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Time BGR -> gray -> Sobel on the CPU.")
    ap.add_argument("--repeats", type=int, default=10, help="timed passes (default 10)")
    ap.add_argument("--threads", type=int, default=None, help="OpenCV threads (default: OpenCV's choice)")
    args = ap.parse_args()
    if args.threads is not None:
        cv2.setNumThreads(args.threads)

    if not FRAMES_FILE.is_file():
        sys.exit(f"error: {rel(FRAMES_FILE)} not found; run video_prep/prep_video.py first")
    frames = np.array(np.load(FRAMES_FILE, mmap_mode="r"))
    threads = {"opencv": cv2.getNumThreads(), "numpy": 1}
    print(f"BGR -> gray -> Sobel on the CPU, {SIZE}, {len(frames)} frames, "
          f"{args.repeats} timed passes | OpenCV {cv2.__version__}, {threads['opencv']} threads")

    RESULTS.mkdir(parents=True, exist_ok=True)
    for p in list(RESULTS.glob("*.npy")) + list(RESULTS.glob("*.json")) + list(RESULTS.glob("summary.csv")):
        p.unlink()

    outs, timing = {}, {}
    for name, op in chain.CHAINS.items():
        outs[name], timing[name] = benchmark(name, op, frames, args.repeats)
        np.save(RESULTS / f"{name}_{SIZE}.npy", outs[name])
        t = timing[name]
        print(f"  {name:<7} {t['per_frame_median_ms'] * 1000:8.2f} µs per frame "
              f"(whole video {t['whole_video_ms']:.2f} ms)")

    diff = np.abs(outs["opencv"].astype(np.int16) - outs["numpy"].astype(np.int16))
    differing = int(np.count_nonzero(diff))
    cmp = {"identical": differing == 0, "max_abs_diff": int(diff.max()),
           "pixels_differing": differing, "percent_differing": 100.0 * differing / diff.size,
           "why": "OpenCV's gray rounds differently on ~0.01% of pixels; Sobel spreads it"}
    print(f"  OpenCV vs NumPy chain: max diff {cmp['max_abs_diff']}, {differing} pixels "
          f"({cmp['percent_differing']:.3f}%) differ (expected: gray rounding)")

    record = {
        "operation": "BGR -> gray -> Sobel (two calls, as normally used)",
        "input": {"file": rel(FRAMES_FILE), "sha256": sha256(frames), "shape": list(frames.shape)},
        "outputs": {n: {"file": rel(RESULTS / f"{n}_{SIZE}.npy"), "sha256": sha256(o)} for n, o in outs.items()},
        "timing": timing, "threads": threads, "repeats": args.repeats,
        "opencv_vs_numpy": cmp,
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version(), "numpy": np.__version__,
                    "opencv": cv2.__version__},
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (RESULTS / f"cpu_chain_{SIZE}_timing.json").write_text(json.dumps(record, indent=2) + "\n")
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend", "size", "frames", "repeats", "threads", "per_frame_median_ms",
                    "per_frame_min_ms", "whole_video_ms", "fps", "output_sha256"])
        for n in outs:
            t = timing[n]
            w.writerow([n, SIZE, len(frames), args.repeats, threads[n], f"{t['per_frame_median_ms']:.6f}",
                        f"{t['per_frame_min_ms']:.6f}", f"{t['whole_video_ms']:.6f}", f"{t['fps']:.1f}",
                        sha256(outs[n])])
    print(f"results in {rel(RESULTS)}")


if __name__ == "__main__":
    main()
