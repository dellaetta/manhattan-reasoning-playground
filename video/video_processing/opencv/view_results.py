"""See the OpenCV results: timing tables, and original | gray | Sobel side by side.

Only reads ``video_processing/opencv/results/`` and ``video_prep/frames/``;
changes neither (``--mp4`` adds a file under
``video_processing/opencv/results/previews/``). Panels whose results don't
exist yet (e.g. Sobel before sobel.py has run) are left out.

Usage (from the ``video/`` folder, with the venv active):

    python video_processing/opencv/view_results.py                 # tables + play 320x240
    python video_processing/opencv/view_results.py --size 160x120
    python video_processing/opencv/view_results.py --stats         # tables only
    python video_processing/opencv/view_results.py --mp4           # save the video instead of playing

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

from bench_common import FRAMES, RESULTS, op_dir, rel

OPS = [("gray", "OpenCV BGR -> gray"), ("sobel", "OpenCV gray -> Sobel |Gx|+|Gy|")]


def print_stats() -> None:
    printed = False
    for op, title in OPS:
        summary = op_dir(op) / "summary.csv"
        if not summary.is_file():
            continue
        with summary.open() as f:
            rows = list(csv.DictReader(f))
        print(f"\n{title}  ({rel(summary)})")
        print(f"  {'size':>9}  {'frames':>6}  {'per frame (median)':>18}  {'whole video':>12}  {'fps':>8}  threads")
        for r in rows:
            print(f"  {r['size']:>9}  {r['frames']:>6}  {float(r['per_frame_median_ms']):>15.4f} ms  "
                  f"{float(r['whole_video_median_ms']):>9.2f} ms  {float(r['fps_median']):>8.0f}  {r['threads']:>7}")
        printed = True
    if not printed:
        sys.exit("error: no results yet; run video_processing/opencv/gray.py (and sobel.py) first")
    print()


def load_panels(name: str, size: str) -> tuple[list[tuple[str, np.ndarray]], float]:
    src_path = FRAMES / f"{name}_{size}.npy"
    if not src_path.is_file():
        sys.exit(f"error: {rel(src_path)} not found")
    panels = [("original", np.load(src_path, mmap_mode="r"))]
    for op, _ in OPS:
        path = op_dir(op) / f"{name}_{size}.npy"
        if path.is_file():
            frames = np.load(path, mmap_mode="r")
            if frames.shape != panels[0][1].shape[:3]:
                sys.exit(f"error: {rel(path)} has shape {frames.shape}, "
                         f"expected {panels[0][1].shape[:3]}")
            panels.append((op, frames))
        else:
            print(f"note: no {op} result for {size} yet ({rel(path)}), leaving it out")
    if len(panels) == 1:
        have = sorted({p.stem.split("_")[1] for op, _ in OPS for p in op_dir(op).glob(f"{name}_*x*.npy")})
        sys.exit(f"error: no results for {size} (sizes with results: {', '.join(have) or 'none'})")
    fps = 30.0
    meta = FRAMES / f"{name}_meta.json"
    if meta.is_file():
        fps = float(json.loads(meta.read_text())["source"].get("fps") or 30.0)
    return panels, fps


def compose(panels, i: int, scale: int) -> np.ndarray:
    """One output frame: the panels side by side, scaled, labelled."""
    tiles = []
    for label, frames in panels:
        # Always copy: the frames are read-only views of the .npy files, and
        # labels are drawn onto the image below.
        img = np.array(frames[i], copy=True)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if scale > 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, label, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
        tiles.append(np.full((img.shape[0], 4, 3), 255, dtype=np.uint8))
    return np.hstack(tiles[:-1])


def play(panels, fps: float, scale: int, title: str) -> None:
    delay = max(1, int(1000 / fps))
    paused, i, n = False, 0, len(panels[0][1])
    print(f"playing {title}: Space pause, Left/Right step, q/Esc quit")
    while True:
        img = compose(panels, i, scale)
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


def write_mp4(panels, fps: float, scale: int, out) -> None:
    first = compose(panels, 0, scale)
    h, w = first.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if writer.isOpened():
            break
        writer.release()
    else:
        sys.exit("error: this OpenCV build can't write .mp4 files; play it instead")
    for i in range(len(panels[0][1])):
        writer.write(compose(panels, i, scale))
    writer.release()
    print(f"wrote {rel(out)} ({w}x{h}, codec {codec})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Show OpenCV gray and Sobel results.")
    ap.add_argument("--name", default="bird")
    ap.add_argument("--size", default="320x240", help="which size to show (default 320x240)")
    ap.add_argument("--stats", action="store_true", help="only print the timing tables")
    ap.add_argument("--mp4", action="store_true", help="save the side-by-side as an .mp4 instead of playing")
    ap.add_argument("--scale", type=int, default=None,
                    help="integer upscale per panel for viewing (default: auto, ~320-480 px wide)")
    args = ap.parse_args()

    print_stats()
    if args.stats:
        return
    panels, fps = load_panels(args.name, args.size)
    width = panels[0][1].shape[2]
    scale = args.scale or max(1, 480 // width)
    labels = " | ".join(label for label, _ in panels)
    if args.mp4:
        stem = "_".join(label for label, _ in panels)
        write_mp4(panels, fps, scale, RESULTS / "previews" / f"{args.name}_{args.size}_{stem}.mp4")
    else:
        play(panels, fps, scale, f"{args.name} {args.size}: {labels}")


if __name__ == "__main__":
    main()
