"""See the NumPy results: timing next to OpenCV's, and the video in a grid.

    top row:     original      | NumPy gray               | NumPy Sobel
    bottom row:  (empty)       | gray diff vs OpenCV x64  | Sobel diff vs OpenCV x64

The difference panels are amplified (each level of difference x64), so any
mismatch shows up clearly; all black means NumPy and OpenCV agree exactly.
Panels whose results don't exist yet are left out (the bottom row too, if no
OpenCV results exist).

Only reads ``video_processing/numpy/results/``,
``video_processing/opencv/results/`` and ``video_prep/frames/``; changes
none of them (``--mp4`` adds a file under
``video_processing/numpy/results/previews/``).

Usage (from the ``video/`` folder, with the venv active):

    python video_processing/numpy/view_results.py                 # tables + play 320x240
    python video_processing/numpy/view_results.py --size 160x120
    python video_processing/numpy/view_results.py --stats         # tables only
    python video_processing/numpy/view_results.py --mp4           # save the video instead of playing

In the window: Space pauses, Left/Right (or , and .) step a frame while
paused, q or Esc quits.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import cv2
import numpy as np

from bench_common import FRAMES, OPENCV_RESULTS, RESULTS, op_dir, rel

OPS = [("gray", "BGR -> gray"), ("sobel", "gray -> Sobel |Gx|+|Gy|")]
DIFF_GAIN = 64


def _read_summary(path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open() as f:
        return {r["size"]: r for r in csv.DictReader(f)}


def _input_from(op: str, name: str, size: str) -> str:
    """Which gray frames a NumPy run used ('opencv' / 'numpy'), from its timing JSON."""
    path = op_dir(op) / f"{name}_{size}_timing.json"
    try:
        return json.loads(path.read_text())["details"].get("input_from", "")
    except (OSError, KeyError, ValueError):
        return ""


def print_stats(name: str) -> None:
    printed = False
    for op, title in OPS:
        mine = _read_summary(op_dir(op) / "summary.csv")
        if not mine:
            continue
        theirs = _read_summary(OPENCV_RESULTS / op / "summary.csv")
        print(f"\nNumPy {title}  ({rel(op_dir(op) / 'summary.csv')})")
        print(f"  {'size':>9}  {'NumPy / frame':>14}  {'OpenCV / frame':>15}  {'NumPy is':>13}  "
              f"{'NumPy fps':>10}  vs OpenCV output")
        for size, r in mine.items():
            np_ms = float(r["per_frame_median_ms"])
            cv = theirs.get(size)
            cv_txt, ratio_txt = "-", "-"
            if cv:
                cv_ms = float(cv["per_frame_median_ms"])
                cv_txt = f"{cv_ms:.4f} ms"
                ratio_txt = f"{np_ms / cv_ms:.1f}x slower" if np_ms >= cv_ms else f"{cv_ms / np_ms:.1f}x faster"
            if r.get("vs_opencv_max_diff", "") == "":
                match = "not compared"
            elif r["vs_opencv_max_diff"] == "0":
                match = "identical"
            else:
                match = f"max diff {r['vs_opencv_max_diff']}, {float(r['vs_opencv_pct_differing']):.3f}% differ"
            src = _input_from(op, name, size)
            if src:
                match += f"  (input: {src} gray)"
            print(f"  {size:>9}  {np_ms:>11.4f} ms  {cv_txt:>15}  {ratio_txt:>13}  "
                  f"{float(r['fps_median']):>10.0f}  {match}")
        printed = True
    if not printed:
        sys.exit("error: no results yet; run video_processing/numpy/gray.py (and sobel.py) first")
    print()


def load_grid(name: str, size: str):
    """Rows of panels; each panel is (label, frames) or None for an empty tile."""
    src_path = FRAMES / f"{name}_{size}.npy"
    if not src_path.is_file():
        sys.exit(f"error: {rel(src_path)} not found")
    src = np.load(src_path, mmap_mode="r")
    top, bottom = [("original", src)], [None]
    for op, _ in OPS:
        path = op_dir(op) / f"{name}_{size}.npy"
        if not path.is_file():
            print(f"note: no NumPy {op} result for {size} yet ({rel(path)}), leaving it out")
            continue
        mine = np.load(path, mmap_mode="r")
        if mine.shape != src.shape[:3]:
            sys.exit(f"error: {rel(path)} has shape {mine.shape}, expected {src.shape[:3]}")
        top.append((f"numpy {op}", mine))
        ref_path = OPENCV_RESULTS / op / f"{name}_{size}.npy"
        diff_panel = None
        if ref_path.is_file():
            ref = np.load(ref_path, mmap_mode="r")
            if ref.shape == mine.shape:
                diff = np.abs(mine.astype(np.int16) - ref.astype(np.int16)) * DIFF_GAIN
                diff_panel = (f"{op} diff vs opencv x{DIFF_GAIN}",
                              np.clip(diff, 0, 255).astype(np.uint8))
        else:
            print(f"note: no OpenCV {op} result for {size}, so no {op} difference panel")
        bottom.append(diff_panel)
    if len(top) == 1:
        have = sorted({p.stem.split("_")[1] for op, _ in OPS for p in op_dir(op).glob(f"{name}_*x*.npy")})
        sys.exit(f"error: no results for {size} (sizes with results: {', '.join(have) or 'none'})")
    rows = [top] if all(p is None for p in bottom) else [top, bottom]
    fps = 30.0
    meta = FRAMES / f"{name}_meta.json"
    if meta.is_file():
        fps = float(json.loads(meta.read_text())["source"].get("fps") or 30.0)
    return rows, len(src), src.shape[1:3], fps


def _tile(panel, i: int, scale: int, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw[0] * scale, hw[1] * scale
    if panel is None:
        return np.zeros((h, w, 3), dtype=np.uint8)
    label, frames = panel
    # Always copy: the frames are read-only views of the .npy files, and
    # labels are drawn onto the image below.
    img = np.array(frames[i], copy=True)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if scale > 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for color, thick in (((0, 0, 0), 3), ((0, 255, 255), 1)):
        cv2.putText(img, label, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color, thick, cv2.LINE_AA)
    return img


def compose(rows, i: int, scale: int, hw: tuple[int, int]) -> np.ndarray:
    """One output frame: the panels in a grid, scaled, labelled, 4 px white gaps."""
    gap = 4
    lines = []
    for row in rows:
        tiles = [_tile(p, i, scale, hw) for p in row]
        h = tiles[0].shape[0]
        line = []
        for t in tiles:
            line += [t, np.full((h, gap, 3), 255, dtype=np.uint8)]
        lines.append(np.hstack(line[:-1]))
    width = max(line.shape[1] for line in lines)
    out = []
    for line in lines:
        if line.shape[1] < width:   # shorter row: pad on the right
            line = np.hstack([line, np.zeros((line.shape[0], width - line.shape[1], 3), np.uint8)])
        out += [line, np.full((gap, width, 3), 255, dtype=np.uint8)]
    return np.vstack(out[:-1])


def play(rows, n: int, hw, fps: float, scale: int, title: str) -> None:
    delay = max(1, int(1000 / fps))
    paused, i = False, 0
    print(f"playing {title}: Space pause, Left/Right step, q/Esc quit")
    while True:
        img = compose(rows, i, scale, hw)
        cv2.putText(img, f"{i + 1}/{n}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(title, img)
        key = cv2.waitKeyEx(0 if paused else delay)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif paused and key in (ord("."), 63235, 65363, 2555904):    # Right arrow (mac/linux/win)
            i = (i + 1) % n
        elif paused and key in (ord(","), 63234, 65361, 2424832):    # Left arrow
            i = (i - 1) % n
        if not paused:
            i = (i + 1) % n
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def write_mp4(rows, n: int, hw, fps: float, scale: int, out) -> None:
    first = compose(rows, 0, scale, hw)
    h, w = first.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if writer.isOpened():
            break
        writer.release()
    else:
        sys.exit("error: this OpenCV build can't write .mp4 files; play it instead")
    for i in range(n):
        writer.write(compose(rows, i, scale, hw))
    writer.release()
    print(f"wrote {rel(out)} ({w}x{h}, codec {codec})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Show NumPy results next to OpenCV's.")
    ap.add_argument("--name", default="bird")
    ap.add_argument("--size", default="320x240", help="which size to show (default 320x240)")
    ap.add_argument("--stats", action="store_true", help="only print the timing tables")
    ap.add_argument("--mp4", action="store_true", help="save the grid as an .mp4 instead of playing")
    ap.add_argument("--scale", type=int, default=None,
                    help="integer upscale per panel for viewing (default: auto, ~320 px wide panels)")
    args = ap.parse_args()

    print_stats(args.name)
    if args.stats:
        return
    rows, n, hw, fps = load_grid(args.name, args.size)
    scale = args.scale or max(1, 320 // hw[1])
    labels = " | ".join(p[0] for p in rows[0])
    if args.mp4:
        write_mp4(rows, n, hw, fps, scale, RESULTS / "previews" / f"{args.name}_{args.size}_numpy.mp4")
    else:
        play(rows, n, hw, fps, scale, f"{args.name} {args.size}: {labels}")


if __name__ == "__main__":
    main()
