"""See the FPGA results: timing next to NumPy and OpenCV, and the video.

Timing tables (gray and Sobel): FPGA time per frame (and where it goes:
upload, compute, download, control) next to NumPy's and OpenCV's per-frame
times, plus whether the FPGA output matches.

Player, 160x120 frames shown 2x, a 3 x 3 grid:

    original              | FPGA gray             | FPGA sobel
    (empty)               | gray diff vs NumPy    | sobel diff vs NumPy
    (empty)               | gray diff vs OpenCV   | sobel diff vs OpenCV

Difference panels are amplified (each level x64): all black means a perfect
match. Expected: everything black except a few faint specks in "gray diff
vs OpenCV" (OpenCV rounds gray slightly differently). Panels without a
result are drawn dark with a note. If the gray and Sobel runs used different
numbers of frames (FPGA_MAX_FRAMES), the player shows the shorter one.

Only reads results and video_prep/; changes nothing (``--mp4`` adds a file
under video_processing/fpga/results/previews/).

Usage (from the video/ or video_processing/ folder, with the venv active):

    python video_processing/fpga/view_results.py
    python video_processing/fpga/view_results.py --stats      # tables only
    python video_processing/fpga/view_results.py --mp4        # save instead of playing

In the window: Space pauses, Left/Right (or , and .) step a frame while
paused, q or Esc quits.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = "160x120"
W, H = 160, 120
DIFF_GAIN = 64
OPS = {"gray": "Grayscale", "sobel": "Sobel |Gx|+|Gy|"}
RUN_CMD = {"gray": "mrg run fpga/gray/run_gray.py --cloud",
           "sobel": "mrg run fpga/sobel/run_sobel.py --cloud"}


def _find_video_dir() -> Path:
    for parent in HERE.parents:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in any parent folder of this script")


VIDEO_DIR = _find_video_dir()
FRAMES = VIDEO_DIR / "video_prep" / "frames"
RESULTS = HERE / "results"
OTHERS = {"numpy": VIDEO_DIR / "video_processing" / "numpy" / "results",
          "opencv": VIDEO_DIR / "video_processing" / "opencv" / "results"}


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(VIDEO_DIR))
    except ValueError:
        return str(p)


def _row(path: Path, size: str) -> dict | None:
    if not path.is_file():
        return None
    with path.open() as f:
        return next((r for r in csv.DictReader(f) if r["size"] == size), None)


# ── tables ────────────────────────────────────────────────────────────────────


def print_op_stats(op: str) -> bool:
    fpga = _row(RESULTS / op / "summary.csv", SIZE)
    if fpga is None:
        print(f"\n{OPS[op]}: no FPGA results yet (from video_processing/: {RUN_CMD[op]})")
        return False
    total = float(fpga["per_frame_median_ms"])
    print(f"\n{OPS[op]}, {SIZE}, median per frame ({fpga['frames']} frames on the FPGA)")
    print(f"  {'backend':<8} {'per frame':>13}  {'vs FPGA total':>14}")
    print(f"  {'fpga':<8} {total:>10.3f} ms  {'':>14}")
    for name, folder in OTHERS.items():
        r = _row(folder / op / "summary.csv", SIZE)
        if r is None:
            print(f"  {name:<8} {'-':>13}  (no results)")
            continue
        ms = float(r["per_frame_median_ms"])
        print(f"  {name:<8} {ms:>10.4f} ms  {total / ms:>10.0f}x faster than the FPGA")

    compute = float(fpga["compute_median_ms"])
    print("\n  where the FPGA's time goes (median per frame):")
    parts = [("upload", "upload_median_ms"), ("compute (on chip)", "compute_median_ms"),
             ("download", "download_median_ms"), ("control", "control_median_ms")]
    for label, key in parts:
        ms = float(fpga[key])
        print(f"    {label:<18} {ms:>10.3f} ms  {100 * ms / total:5.1f}%")
    for name, folder in OTHERS.items():
        r = _row(folder / op / "summary.csv", SIZE)
        if r is not None:
            ms = float(r["per_frame_median_ms"])
            who = (f"{name} is {compute / ms:.1f}x faster" if ms < compute
                   else f"the FPGA is {ms / compute:.1f}x faster")
            print(f"  on-chip compute alone vs {name:<6}: {who}")

    timing = RESULTS / op / f"bird_{SIZE}_timing.json"
    if timing.is_file():
        rec = json.loads(timing.read_text())
        for name in ("numpy", "opencv"):
            c = rec.get(f"vs_{name}")
            if not c:
                txt = "not compared (no result)"
            elif "error" in c:
                txt = f"can't compare: {c['error']}"
            elif c["identical"]:
                txt = "identical (bit for bit)"
            else:
                txt = (f"max diff {c['max_abs_diff']}, {c['pixels_differing']} pixels "
                       f"({c['percent_differing']:.3f}%)")
            print(f"  output vs {name:<6}: {txt}")
        b = rec.get("board", {})
        print(f"  board: clock {b.get('clock_hz_used', 0) / 1e6:.1f} MHz, firmware "
              f"v{b.get('firmware_protocol')}, link {b.get('link_mbps')} Mbit/s, "
              f"upload {b.get('upload_method')}")
    return True


def print_stats() -> bool:
    found = [print_op_stats(op) for op in OPS]
    print()
    return any(found)


# ── player ────────────────────────────────────────────────────────────────────


def _load(path: Path):
    return np.load(path, mmap_mode="r") if path.is_file() else None


def _diff(a, b, n: int):
    if a is None or b is None:
        return None
    d = np.abs(np.asarray(a[:n], np.int16) - np.asarray(b[:n], np.int16)) * DIFF_GAIN
    return np.clip(d, 0, 255).astype(np.uint8)


def load_grid():
    """Rows of (label, frames or None); None draws an empty labelled tile."""
    src = np.load(FRAMES / f"bird_{SIZE}.npy", mmap_mode="r")
    fpga = {op: _load(RESULTS / op / f"bird_{SIZE}.npy") for op in OPS}
    if all(v is None for v in fpga.values()):
        sys.exit("error: no FPGA results to show yet")
    n = min(len(v) for v in fpga.values() if v is not None)

    grid = [[("original", src[:n]),
             ("fpga gray" if fpga["gray"] is not None else "fpga gray: no result", fpga["gray"]),
             ("fpga sobel" if fpga["sobel"] is not None else "fpga sobel: no result", fpga["sobel"])]]
    for name, folder in OTHERS.items():
        row = [("", None)]
        for op in OPS:
            ref = _load(folder / op / f"bird_{SIZE}.npy")
            d = _diff(fpga[op], ref, n)
            label = (f"{op} diff vs {name} x{DIFF_GAIN}" if d is not None
                     else f"{op} vs {name}: n/a")
            row.append((label, d))
        grid.append(row)

    fps = 30.0
    meta = FRAMES / "bird_meta.json"
    if meta.is_file():
        fps = float(json.loads(meta.read_text())["source"].get("fps") or 30.0)
    return grid, n, fps


def _tile(label: str, frames, i: int, scale: int) -> np.ndarray:
    if frames is None:
        img = np.full((H, W, 3), 32, dtype=np.uint8)
    else:
        img = np.array(frames[i], copy=True)     # copy: drawn on below; sources are read-only
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if scale > 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if label:
        for color, thick in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(img, label, (5, img.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        color, thick, cv2.LINE_AA)
    return img


def compose(grid, i: int, scale: int) -> np.ndarray:
    rows = []
    for row in grid:
        tiles = []
        for label, frames in row:
            img = _tile(label, frames, i, scale)
            tiles += [img, np.full((img.shape[0], 4, 3), 255, dtype=np.uint8)]
        rows.append(np.hstack(tiles[:-1]))
    out = []
    for r in rows:
        out += [r, np.full((4, r.shape[1], 3), 255, dtype=np.uint8)]
    return np.vstack(out[:-1])


def play(grid, n: int, fps: float, scale: int) -> None:
    title = "FPGA results: gray | sobel, diffs vs NumPy and OpenCV"
    delay = max(1, int(1000 / fps))
    paused, i = False, 0
    print(f"playing ({n} frames): Space pause, Left/Right step, q/Esc quit")
    while True:
        img = compose(grid, i, scale)
        cv2.putText(img, f"{i + 1}/{n}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(title, img)
        key = cv2.waitKeyEx(0 if paused else delay)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif paused and key in (ord("."), 63235, 65363, 2555904):    # Right arrow
            i = (i + 1) % n
        elif paused and key in (ord(","), 63234, 65361, 2424832):    # Left arrow
            i = (i - 1) % n
        if not paused:
            i = (i + 1) % n
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def write_mp4(grid, n: int, fps: float, scale: int) -> None:
    out = RESULTS / "previews" / f"bird_{SIZE}_fpga_gray_sobel.mp4"
    h, w = compose(grid, 0, scale).shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if writer.isOpened():
            break
        writer.release()
    else:
        sys.exit("error: this OpenCV build can't write .mp4 files; play it instead")
    for i in range(n):
        writer.write(compose(grid, i, scale))
    writer.release()
    print(f"wrote {rel(out)} ({w}x{h}, codec {codec})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Show the FPGA gray and Sobel results.")
    ap.add_argument("--stats", action="store_true", help="only print the timing tables")
    ap.add_argument("--mp4", action="store_true", help="save the video instead of playing it")
    ap.add_argument("--scale", type=int, default=2, help="upscale per panel (default 2)")
    args = ap.parse_args()

    if not print_stats():
        sys.exit("error: no FPGA results yet")
    if args.stats:
        return
    grid, n, fps = load_grid()
    if args.mp4:
        write_mp4(grid, n, fps, args.scale)
    else:
        play(grid, n, fps, args.scale)


if __name__ == "__main__":
    main()
