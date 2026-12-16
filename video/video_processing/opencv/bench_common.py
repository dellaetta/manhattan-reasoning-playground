"""Shared plumbing for the OpenCV benchmark scripts (gray.py, sobel.py).

Finding the project folders, timing an operation frame by frame, and saving
results the same way for every operation, so all timings are comparable.
Not meant to be run directly.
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
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np


def _find_video_dir() -> Path:
    """The project folder: the nearest parent that holds video_prep/frames."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in any parent folder of this script")


VIDEO_DIR = _find_video_dir()
FRAMES = VIDEO_DIR / "video_prep" / "frames"         # prepared BGR input (read-only)
RESULTS = Path(__file__).resolve().parent / "results"


def op_dir(op_name: str) -> Path:
    """Each operation's results live in their own folder: results/<op_name>/."""
    return RESULTS / op_name


def _clear(folder: Path) -> None:
    """Delete a previous run's files (only the kinds this script writes)."""
    for pattern in ("*.npy", "*.png", "*_timing.json", "summary.csv"):
        for p in folder.glob(pattern):
            p.unlink()

Op = Callable[[np.ndarray], np.ndarray]


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(VIDEO_DIR))
    except ValueError:
        return str(path)


def find_inputs(folder: Path, name: str, suffix: str, sizes: list[str] | None,
                hint: str) -> list[tuple[str, Path]]:
    """Input files named ``{name}_{WxH}{suffix}.npy`` in folder -> [(size, path)]."""
    found = {}
    for p in sorted(folder.glob(f"{name}_*x*{suffix}.npy")):
        size = p.stem[len(name) + 1 : len(p.stem) - len(suffix)]
        if "_" not in size:
            found[size] = p
    if sizes:
        missing = [s for s in sizes if s not in found]
        if missing:
            sys.exit(f"error: no input for {', '.join(missing)} in {rel(folder)} "
                     f"(have: {', '.join(found) or 'none'}); {hint}")
        found = {s: found[s] for s in sizes}
    if not found:
        sys.exit(f"error: no {name}_*{suffix}.npy in {rel(folder)}; {hint}")
    return list(found.items())


def _run_once(op: Op, frames: np.ndarray) -> tuple[np.ndarray, list[int]]:
    outs, times = [], []
    for frame in frames:
        t0 = time.perf_counter_ns()
        out = op(frame)
        t1 = time.perf_counter_ns()
        outs.append(out)
        times.append(t1 - t0)
    return np.stack(outs), times


def benchmark(op: Op, frames: np.ndarray, repeats: int) -> tuple[np.ndarray, dict]:
    """1 untimed warm-up pass, then ``repeats`` timed passes; medians reported.

    Only ``op`` itself is inside the timer. Every pass must give identical output.
    """
    result, _ = _run_once(op, frames)
    totals, per_frame = [], []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        again, times = _run_once(op, frames)
        totals.append(time.perf_counter_ns() - t0)
        per_frame.extend(times)
        if not np.array_equal(again, result):
            sys.exit("error: OpenCV gave different results on different passes")
    ms = lambda ns: ns / 1e6  # noqa: E731
    n = len(frames)
    op_total_med = statistics.median(per_frame) * n
    return result, {
        "frames": n,
        "repeats": repeats,
        "per_frame_ms": {
            "median": ms(statistics.median(per_frame)),
            "mean": ms(statistics.fmean(per_frame)),
            "min": ms(min(per_frame)),
            "max": ms(max(per_frame)),
        },
        # Wall time for a whole pass (includes the Python loop and collecting outputs).
        "whole_video_ms": {"median": ms(statistics.median(totals)),
                           "min": ms(min(totals)), "max": ms(max(totals))},
        "fps_median": n / (op_total_med / 1e9),
    }


def machine_info() -> dict:
    return {
        "opencv_version": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "numpy_version": np.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "system": f"{platform.system()} {platform.release()}",
    }


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _update_summary(path: Path, new_rows: list[dict]) -> None:
    """Merge rows into the CSV by size, so running one size keeps the others."""
    rows = {}
    if path.is_file():
        with path.open(newline="") as f:
            rows = {r["size"]: r for r in csv.DictReader(f)}
    for r in new_rows:
        rows[r["size"]] = r
    def key(size):
        w, h = size.split("x")
        return int(w) * int(h)
    ordered = [rows[s] for s in sorted(rows, key=key)]
    fields = list(new_rows[0])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)


def main(*, op: Op, op_name: str, title: str, input_dir: Path, input_suffix: str,
         input_ndim: int, input_hint: str, op_details: dict, script_doc: str) -> None:
    """Command line + the whole run for one operation."""
    ap = argparse.ArgumentParser(description=title,
                                 epilog=script_doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="bird", help="prepared video name (default bird)")
    ap.add_argument("--sizes", nargs="+", help="sizes to run, e.g. 160x120 320x240 (default: all available)")
    ap.add_argument("--repeats", type=int, default=10, help="timed passes over the video (default 10)")
    ap.add_argument("--threads", type=int, default=None,
                    help="OpenCV thread count (default: OpenCV's choice; 1 = single-threaded)")
    args = ap.parse_args()
    if args.repeats < 1:
        sys.exit("error: --repeats must be at least 1")
    if args.threads is not None:
        cv2.setNumThreads(args.threads)

    # Find the inputs before touching any old results, so a failed start
    # (e.g. sobel.py before gray.py) leaves the last good run in place.
    inputs = find_inputs(input_dir, args.name, input_suffix, args.sizes, input_hint)
    out_dir = op_dir(op_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sizes:
        print(f"replacing {', '.join(args.sizes)} in {rel(out_dir)} (other sizes kept)")
    else:
        _clear(out_dir)  # a full run starts from an empty folder: nothing stale left
        print(f"cleared {rel(out_dir)} for a fresh run")
    info = machine_info()
    print(f"{title}\nOpenCV {info['opencv_version']}, {info['opencv_threads']} threads, "
          f"{info['machine']} {info['system']}")

    rows = []
    for size, path in inputs:
        # Load fully into memory (a copy): timing never includes disk reads,
        # and the input file is never touched.
        frames = np.array(np.load(path, mmap_mode="r"))
        ok = frames.dtype == np.uint8 and frames.ndim == input_ndim and (
            input_ndim != 4 or frames.shape[-1] == 3)
        if not ok:
            sys.exit(f"error: {path.name} has shape {frames.shape} {frames.dtype}, "
                     f"expected {input_ndim}-D uint8")
        n = len(frames)

        out, stats = benchmark(op, frames, args.repeats)

        base = out_dir / f"{args.name}_{size}"
        np.save(base.with_suffix(".npy"), out)
        cv2.imwrite(str(base.with_suffix(".png")), out[n // 2])
        record = {
            "backend": "opencv",
            "operation": op_name,
            "details": op_details,
            "input": {"file": rel(path), "sha256": sha256(frames), "shape": list(frames.shape)},
            "output": {"file": rel(base.with_suffix(".npy")), "sha256": sha256(out),
                       "shape": list(out.shape)},
            "timing": stats,
            "machine": info,
            "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        Path(f"{base}_timing.json").write_text(json.dumps(record, indent=2) + "\n")

        pf = stats["per_frame_ms"]
        print(f"{size}: {n} frames x {args.repeats} repeats | per frame median "
              f"{pf['median']:.4f} ms (min {pf['min']:.4f}, max {pf['max']:.4f}) | "
              f"whole video {stats['whole_video_ms']['median']:.2f} ms | "
              f"{stats['fps_median']:.0f} fps")
        rows.append({
            "backend": "opencv", "operation": op_name, "size": size,
            "frames": n, "repeats": args.repeats,
            "per_frame_median_ms": f"{pf['median']:.6f}",
            "per_frame_min_ms": f"{pf['min']:.6f}",
            "whole_video_median_ms": f"{stats['whole_video_ms']['median']:.6f}",
            "fps_median": f"{stats['fps_median']:.1f}",
            "threads": info["opencv_threads"],
            "input_sha256": record["input"]["sha256"],
            "output_sha256": record["output"]["sha256"],
        })

    _update_summary(out_dir / "summary.csv", rows)
    print(f"results in {rel(out_dir)}")
