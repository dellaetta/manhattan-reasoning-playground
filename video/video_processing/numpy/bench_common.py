"""Shared plumbing for the NumPy benchmark scripts (gray.py, and later sobel.py).

Same structure and timing method as ``video_processing/opencv/bench_common.py``,
so NumPy and OpenCV timings are directly comparable. Additions here:
results are checked against the OpenCV results for the same operation, when
those exist.

The timed operations are pure NumPy. OpenCV (cv2) is only used outside the
timer, to save the sample PNGs.

Not meant to be run directly. Note: never add a file or folder named
``numpy`` inside this folder; it would hide the real NumPy package.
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


HERE = Path(__file__).resolve().parent
VIDEO_DIR = _find_video_dir()
FRAMES = VIDEO_DIR / "video_prep" / "frames"            # prepared BGR input (read-only)
RESULTS = HERE / "results"
OPENCV_RESULTS = HERE.parent / "opencv" / "results"     # for the correctness comparison

BACKEND = "numpy"
Op = Callable[[np.ndarray], np.ndarray]


def op_dir(op_name: str) -> Path:
    """Each operation's results live in their own folder: results/<op_name>/."""
    return RESULTS / op_name


def _clear(folder: Path) -> None:
    """Delete a previous run's files (only the kinds this script writes)."""
    for pattern in ("*.npy", "*.png", "*_timing.json", "summary.csv"):
        for p in folder.glob(pattern):
            p.unlink()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(VIDEO_DIR))
    except ValueError:
        return str(path)


def find_inputs(folder: Path, name: str, sizes: list[str] | None,
                hint: str) -> list[tuple[str, Path]]:
    """Input files named ``{name}_{WxH}.npy`` in folder -> [(size, path)]."""
    found = {}
    for p in sorted(folder.glob(f"{name}_*x*.npy")):
        size = p.stem[len(name) + 1 :]
        if "_" not in size:
            found[size] = p
    if sizes:
        missing = [s for s in sizes if s not in found]
        if missing:
            sys.exit(f"error: no input for {', '.join(missing)} in {rel(folder)} "
                     f"(have: {', '.join(found) or 'none'}); {hint}")
        found = {s: found[s] for s in sizes}
    if not found:
        sys.exit(f"error: no {name}_*.npy in {rel(folder)}; {hint}")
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
            sys.exit("error: NumPy gave different results on different passes")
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


def compare(ours: np.ndarray, ref_path: Path, skip_border: int) -> dict | None:
    """Compare our output with another backend's; None if that result doesn't exist."""
    if not ref_path.is_file():
        return None
    ref = np.load(ref_path, mmap_mode="r")
    if ref.shape != ours.shape:
        return {"reference": rel(ref_path), "error": f"shape {ref.shape} != {ours.shape}"}
    a, b = ours, ref
    if skip_border:
        k = skip_border
        a, b = a[:, k:-k, k:-k], b[:, k:-k, k:-k]
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    differing = int(np.count_nonzero(diff))
    return {
        "reference": rel(ref_path),
        "skipped_border_px": skip_border,
        "identical": differing == 0,
        "max_abs_diff": int(diff.max()),
        "pixels_differing": differing,
        "percent_differing": 100.0 * differing / diff.size,
    }


def machine_info() -> dict:
    return {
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
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(new_rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)


def main(*, op: Op, op_name: str, title: str, input_dir: Path | dict[str, Path], input_ndim: int,
         input_hint: str, op_details: dict, script_doc: str, skip_border: int = 0) -> None:
    """Command line + the whole run for one operation.

    ``input_dir`` may be a dict {choice: folder}; then ``--input`` picks one
    (default: the first).
    """
    ap = argparse.ArgumentParser(description=title, epilog=script_doc,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    if isinstance(input_dir, dict):
        choices = list(input_dir)
        ap.add_argument("--input", choices=choices, default=choices[0],
                        help=f"where the input frames come from (default {choices[0]})")
    ap.add_argument("--name", default="bird", help="prepared video name (default bird)")
    ap.add_argument("--sizes", nargs="+", help="sizes to run, e.g. 160x120 320x240 (default: all available)")
    ap.add_argument("--repeats", type=int, default=10, help="timed passes over the video (default 10)")
    args = ap.parse_args()
    if args.repeats < 1:
        sys.exit("error: --repeats must be at least 1")
    if isinstance(input_dir, dict):
        op_details = {**op_details, "input_from": args.input}
        input_dir = input_dir[args.input]

    # Find the inputs before touching any old results, so a failed start
    # leaves the last good run in place.
    inputs = find_inputs(input_dir, args.name, args.sizes, input_hint)
    out_dir = op_dir(op_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sizes:
        print(f"replacing {', '.join(args.sizes)} in {rel(out_dir)} (other sizes kept)")
    else:
        _clear(out_dir)  # a full run starts from an empty folder: nothing stale left
        print(f"cleared {rel(out_dir)} for a fresh run")
    info = machine_info()
    print(f"{title}\nNumPy {info['numpy_version']}, {info['machine']} {info['system']}")
    print(f"input: {rel(input_dir)}")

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
        cv2.imwrite(str(base.with_suffix(".png")), out[n // 2])   # not timed
        vs_opencv = compare(out, OPENCV_RESULTS / op_name / f"{args.name}_{size}.npy", skip_border)
        record = {
            "backend": BACKEND,
            "operation": op_name,
            "details": op_details,
            "input": {"file": rel(path), "sha256": sha256(frames), "shape": list(frames.shape)},
            "output": {"file": rel(base.with_suffix(".npy")), "sha256": sha256(out),
                       "shape": list(out.shape)},
            "vs_opencv": vs_opencv,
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
        if vs_opencv is None:
            print(f"  vs OpenCV: no OpenCV {op_name} result for {size} to compare with")
        elif "error" in vs_opencv:
            print(f"  vs OpenCV: can't compare: {vs_opencv['error']}")
        elif vs_opencv["identical"]:
            print("  vs OpenCV: identical (bit for bit)")
        else:
            print(f"  vs OpenCV: max diff {vs_opencv['max_abs_diff']}, "
                  f"{vs_opencv['pixels_differing']} pixels differ "
                  f"({vs_opencv['percent_differing']:.3f}%)")
        ok_cmp = vs_opencv and "error" not in vs_opencv
        rows.append({
            "backend": BACKEND, "operation": op_name, "size": size,
            "frames": n, "repeats": args.repeats,
            "per_frame_median_ms": f"{pf['median']:.6f}",
            "per_frame_min_ms": f"{pf['min']:.6f}",
            "whole_video_median_ms": f"{stats['whole_video_ms']['median']:.6f}",
            "fps_median": f"{stats['fps_median']:.1f}",
            "threads": 1,
            "vs_opencv_max_diff": vs_opencv["max_abs_diff"] if ok_cmp else "",
            "vs_opencv_pct_differing": f"{vs_opencv['percent_differing']:.4f}" if ok_cmp else "",
            "input_sha256": record["input"]["sha256"],
            "output_sha256": record["output"]["sha256"],
        })

    _update_summary(out_dir / "summary.csv", rows)
    print(f"results in {rel(out_dir)}")
