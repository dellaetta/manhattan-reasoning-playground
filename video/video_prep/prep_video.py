"""Prepare benchmark input frames from a source video.

Decodes the video once, center-crops every frame to 4:3, resizes it to fixed
sizes, and saves each size as a raw uint8 BGR array (``.npy``) that every
backend (OpenCV, NumPy, FPGA) loads, so they all get byte-identical input and
video decoding is never part of the timed work.

The source video is only ever opened for reading. Its SHA-256 is checked
before and after, and the script fails if it changed.

Usage (from the ``video/`` folder, with the venv active):

    pip install opencv-python numpy
    python video_prep/prep_video.py
    python video_prep/prep_video.py --sizes 160x120 320x240 --max-frames 30

Output, in ``video_prep/frames/`` by default:

    bird_160x120.npy     shape (frames, 120, 160, 3), uint8, BGR
    bird_160x120.png     a sample frame (the middle one) to check by eye
    ...
    bird_meta.json       source info, crop box, sizes, frame count, hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_VIDEO = HERE / "videos" / "bird.mov"
DEFAULT_OUT = HERE / "frames"

# 160x120 and 320x240 fit the FPGA framebuffer (max 320x240). 576x432 is the
# full-resolution 4:3 crop (no resizing), for CPU-only comparisons. Nothing
# larger: the source is 576 wide, so bigger sizes would be upscaled and invent
# detail.
DEFAULT_SIZES = ["160x120", "320x240", "576x432"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must look like 320x240, got {text!r}")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"size must be positive, got {text!r}")
    if w % 4:
        raise argparse.ArgumentTypeError(
            f"width must be a multiple of 4 (the FPGA packs 4 pixels per word), got {w}"
        )
    return w, h


def crop_box_4_3(width: int, height: int) -> tuple[int, int, int, int]:
    """Largest centered 4:3 box inside width x height: (x, y, w, h)."""
    if width * 3 >= height * 4:  # too wide: trim the sides
        h = height
        w = (height * 4 // 3) // 4 * 4
    else:  # too tall: trim top and bottom
        w = width // 4 * 4
        h = w * 3 // 4
    return (width - w) // 2, (height - h) // 2, w, h


def decode(video: Path, max_frames: int | None) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"error: OpenCV could not open {video} (is this OpenCV build missing HEVC support?)")
    # Apply the phone's rotation flag so frames come out upright.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        sys.exit(f"error: no frames decoded from {video}")
    shapes = {f.shape for f in frames}
    if len(shapes) != 1:
        sys.exit(f"error: frames have different shapes: {sorted(shapes)}")
    return frames, fps


def main() -> None:
    ap = argparse.ArgumentParser(description="Decode, crop and resize a video into .npy frames.")
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help=f"source video (default {DEFAULT_VIDEO.relative_to(HERE.parent)})")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output folder (default {DEFAULT_OUT.relative_to(HERE.parent)})")
    ap.add_argument("--sizes", type=parse_size, nargs="+", default=[parse_size(s) for s in DEFAULT_SIZES],
                    help="output sizes as WxH (default: %s)" % " ".join(DEFAULT_SIZES))
    ap.add_argument("--max-frames", type=int, default=None, help="only use the first N frames")
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.is_file():
        sys.exit(f"error: {video} not found")
    out = args.out.resolve()
    if out == video.parent:
        sys.exit("error: --out must not be the folder holding the source video")
    out.mkdir(parents=True, exist_ok=True)
    name = video.stem

    hash_before = sha256(video)
    frames, fps = decode(video, args.max_frames)
    src_h, src_w = frames[0].shape[:2]
    cx, cy, cw, ch = crop_box_4_3(src_w, src_h)
    print(f"source : {video.name}  {src_w}x{src_h}  {len(frames)} frames  {fps:.2f} fps")
    print(f"crop   : {cw}x{ch} at x={cx}, y={cy} (centered 4:3)")

    cropped = [f[cy : cy + ch, cx : cx + cw] for f in frames]
    outputs = {}
    for w, h in args.sizes:
        if w > cw or h > ch:
            print(f"skip   : {w}x{h} is larger than the {cw}x{ch} crop (would upscale)")
            continue
        if w * 3 != h * 4:
            print(f"note   : {w}x{h} is not 4:3, frames will be stretched")
        if (w, h) == (cw, ch):
            stack = np.stack(cropped)
        else:
            stack = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in cropped])
        stack = np.ascontiguousarray(stack, dtype=np.uint8)

        base = out / f"{name}_{w}x{h}"
        np.save(base.with_suffix(".npy"), stack)
        cv2.imwrite(str(base.with_suffix(".png")), stack[len(stack) // 2])
        outputs[f"{w}x{h}"] = {
            "file": base.with_suffix(".npy").name,
            "shape": list(stack.shape),
            "bytes_per_frame": int(stack[0].nbytes),
            "sha256": hashlib.sha256(stack.tobytes()).hexdigest(),
        }
        print(f"wrote  : {base.name}.npy  {stack.shape}  ({stack[0].nbytes / 1024:.1f} KB per frame)")

    hash_after = sha256(video)
    if hash_after != hash_before:
        sys.exit(f"error: the source video changed while running ({video})")

    meta = {
        "source": {
            "file": video.name,
            "sha256": hash_before,
            "width": src_w,
            "height": src_h,
            "fps": fps,
            "frames_used": len(frames),
        },
        "crop": {"x": cx, "y": cy, "width": cw, "height": ch},
        "resize": "cv2.INTER_AREA",
        "layout": "uint8 BGR, shape (frames, height, width, 3)",
        "opencv_version": cv2.__version__,
        "outputs": outputs,
    }
    meta_path = out / f"{name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote  : {meta_path.name}")
    print(f"source untouched (sha256 {hash_before[:12]}...)")
    print(f"check the sample PNGs in {out} for orientation and cropping")


if __name__ == "__main__":
    main()
