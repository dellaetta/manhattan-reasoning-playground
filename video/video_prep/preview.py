"""Watch prepared frames (.npy) as video: play them in a window, or save an .mp4.

For viewing only. The benchmark always uses the .npy files; an .mp4 is
re-compressed and not bit-exact. This script only reads the .npy files.

Usage (from the ``video/`` folder, with the venv active):

    python video_prep/preview.py --play                  # play 320x240 in a window (q / Esc to quit)
    python video_prep/preview.py --size 160x120 --play
    python video_prep/preview.py                         # write video_prep/previews/bird_320x240.mp4
    python video_prep/preview.py --all                   # write an .mp4 for every prepared size

Small frames are scaled up for viewing (``--scale``, default: up to ~640 px
wide) with nearest-neighbour, so pixels stay sharp and nothing is smoothed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "frames"
PREVIEWS = HERE / "previews"


def fps_from_meta(name: str) -> float:
    meta = FRAMES / f"{name}_meta.json"
    try:
        return float(json.loads(meta.read_text())["source"]["fps"]) or 30.0
    except (OSError, KeyError, ValueError):
        return 30.0


def load(path: Path) -> np.ndarray:
    frames = np.load(path, mmap_mode="r")
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        sys.exit(f"error: {path.name} is not (frames, H, W, 3) uint8")
    return frames


def upscale(frame: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return np.ascontiguousarray(frame)
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def auto_scale(width: int) -> int:
    return max(1, 640 // width)


def play(frames: np.ndarray, fps: float, scale: int, title: str) -> None:
    delay = max(1, int(1000 / fps))
    print(f"playing {title} at {fps:.1f} fps, x{scale} (q or Esc to quit, Space to pause)")
    paused = False
    i = 0
    while True:
        cv2.imshow(title, upscale(frames[i], scale))
        key = cv2.waitKey(0 if paused else delay) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if not paused:
            i = (i + 1) % len(frames)  # loop
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def write_mp4(frames: np.ndarray, fps: float, scale: int, out: Path) -> None:
    h, w = frames.shape[1] * scale, frames.shape[2] * scale
    out.parent.mkdir(parents=True, exist_ok=True)
    # H.264 plays everywhere; fall back to MPEG-4 Part 2 if this OpenCV build can't write it.
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if writer.isOpened():
            break
        writer.release()
    else:
        sys.exit("error: this OpenCV build can't write .mp4 files; use --play instead")
    for frame in frames:
        writer.write(upscale(frame, scale))
    writer.release()
    print(f"wrote {out}  ({w}x{h}, {len(frames)} frames, {fps:.1f} fps, codec {codec})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Play or save prepared .npy frames as video.")
    ap.add_argument("--name", default="bird", help="video name prefix (default bird)")
    ap.add_argument("--size", default="320x240", help="which prepared size, WxH (default 320x240)")
    ap.add_argument("--all", action="store_true", help="write an .mp4 for every prepared size")
    ap.add_argument("--play", action="store_true", help="play in a window instead of writing an .mp4")
    ap.add_argument("--scale", type=int, default=None, help="integer upscale factor for viewing (default: auto)")
    args = ap.parse_args()

    if args.all:
        paths = sorted(FRAMES.glob(f"{args.name}_*x*.npy"))
        if not paths:
            sys.exit(f"error: no {args.name}_*.npy in {FRAMES}; run prep_video.py first")
    else:
        paths = [FRAMES / f"{args.name}_{args.size}.npy"]
        if not paths[0].is_file():
            have = ", ".join(p.stem.split("_")[-1] for p in sorted(FRAMES.glob(f"{args.name}_*x*.npy")))
            sys.exit(f"error: {paths[0].name} not found (prepared sizes: {have or 'none'})")

    fps = fps_from_meta(args.name)
    for path in paths:
        frames = load(path)
        scale = args.scale or auto_scale(frames.shape[2])
        if args.play:
            play(frames, fps, scale, path.stem)
        else:
            write_mp4(frames, fps, scale, PREVIEWS / f"{path.stem}.mp4")


if __name__ == "__main__":
    main()
