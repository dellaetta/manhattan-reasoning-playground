"""Round 1, FPGA: BGR -> grayscale of the 160x120 clip on the cloud board.

Builds design.v (fpga_gray) in the cloud, programs a board, sends every
frame of ``video_prep/frames/bird_160x120.npy`` through it, and saves the
results in the same layout as the OpenCV and NumPy versions:

    video_processing/fpga/results/gray/
        bird_160x120.npy          gray frames from the FPGA, (frames, 120, 160) uint8
        bird_160x120.png          the middle frame
        bird_160x120_timing.json  per-frame breakdown, comparisons, board info
        summary.csv               one row (same columns as numpy's, plus the breakdown)

The folder is cleared at the start of each run. video_prep/ is only read.

Per frame (all timed separately):
    control   reset pointers, check the upload arrived, start, poll DONE,
              read the cycle count (small round trips)
    upload    14,400 words of packed BGR, fixed-address writes to IN_PORT
    compute   CYCLES from the board / clock: the chip's own time, no network
    download  4,800 words of packed gray, one read_fifo of OUT_PORT
    total     wall time for the whole frame

Correctness: the FPGA output must equal NumPy's gray (same integer formula)
bit for bit; it is also compared with OpenCV's (expected to differ by at
most 1 on a few pixels, like NumPy's).

Run from the video/ folder, with the venv active:

    mrg run video_processing/fpga/gray/run_gray.py --cloud

Options, as environment variables (mrg run doesn't pass script arguments):

    FPGA_MAX_FRAMES=3   only the first 3 frames (a quick first run; default: all 65)
    FPGA_PIPELINE=4     upload with 4 bursts in flight, using the SDK's private
                        transport (default 0: the public app.write, one burst
                        at a time). Falls back to the public way if it fails.

e.g.  FPGA_MAX_FRAMES=3 mrg run video_processing/fpga/gray/run_gray.py --cloud

The board is released at the end (``with app:``), also if something fails.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import manhattan_reasoning_gym as mrg

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "design.v"
TOP = "fpga_gray"

WIDTH, HEIGHT = 160, 120
SIZE = f"{WIDTH}x{HEIGHT}"
PIXELS = WIDTH * HEIGHT
IN_WORDS = PIXELS * 3 // 4       # 14,400
OUT_WORDS = PIXELS // 4          #  4,800
ID_VALUE = 0x47525930            # "GRY0"
DEFAULT_CLOCK_HZ = 50e6
POLL_TIMEOUT_S = 30.0


def _find_video_dir() -> Path:
    """The project folder: the nearest parent that holds video_prep/frames."""
    for parent in HERE.parents:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in any parent folder of this script")


VIDEO_DIR = _find_video_dir()
FRAMES_FILE = VIDEO_DIR / "video_prep" / "frames" / f"bird_{SIZE}.npy"
RESULTS = HERE.parent / "results" / "gray"
NUMPY_REF = VIDEO_DIR / "video_processing" / "numpy" / "results" / "gray" / f"bird_{SIZE}.npy"
OPENCV_REF = VIDEO_DIR / "video_processing" / "opencv" / "results" / "gray" / f"bird_{SIZE}.npy"


class Regs(mrg.cloud.RegisterMap):
    ID = 0x00
    CTRL = 0x04
    STATUS = 0x08
    IN_PORT = 0x0C
    OUT_PORT = 0x10
    IN_COUNT = 0x14
    OUT_COUNT = 0x18
    CYCLES = 0x1C
    GEOMETRY = 0x20
    PIXELS = 0x24


CTRL_START = 1
CTRL_RESET = 2
STATUS_DONE = 1
STATUS_BUSY = 2

app = mrg.cloud.App(TOP, design=str(DESIGN), registers=Regs)


# ── packing (must match design.v) ─────────────────────────────────────────────


def pack_frame(frame: np.ndarray) -> list[int]:
    """(120, 160, 3) uint8 BGR -> 14,400 words: the frame's bytes, 4 per word, little-endian."""
    flat = np.ascontiguousarray(frame, dtype=np.uint8).reshape(-1)
    return np.frombuffer(flat.tobytes(), dtype="<u4").astype(np.int64).tolist()


def unpack_gray(words: list[int]) -> np.ndarray:
    """4,800 words -> (120, 160) uint8: 4 gray pixels per word, little-endian."""
    arr = np.asarray(words, dtype=np.uint64).astype("<u4")
    return np.frombuffer(arr.tobytes(), dtype=np.uint8).reshape(HEIGHT, WIDTH).copy()


# ── one frame through the board ───────────────────────────────────────────────


def _write_pipelined(a, addr: int, words: list[int], depth: int) -> None:
    """Fixed-address write with ``depth`` bursts in flight (private SDK API)."""
    from manhattan_reasoning_gym import _transport, _wire

    conn = a._open_connection()
    if not isinstance(conn, _transport.WebSocketTransport):
        raise RuntimeError("pipelining needs the WebSocket transport")
    payloads = [
        _wire.WishboneRequest(op=_wire.WishboneOp.WRITE, address=chunk_addr,
                              data=chunk, fixed_address=True).to_bytes()
        for chunk_addr, chunk in _transport.write_chunks(addr, words, True)
    ]
    for raw in conn.transact_many(payloads, depth=depth):
        if not _wire.WishboneResponse.from_bytes(raw).ok:
            raise RuntimeError("a pipelined write burst failed")


class Uploader:
    def __init__(self, depth: int):
        self.depth = depth

    def __call__(self, a, words: list[int]) -> None:
        if self.depth > 0:
            try:
                _write_pipelined(a, Regs.IN_PORT, words, self.depth)
                return
            except Exception as exc:  # noqa: BLE001 - fall back and say so
                print(f"pipelined upload failed ({exc!r}); using app.write from now on")
                self.depth = 0
                a.write(Regs.CTRL, CTRL_RESET)  # the partial upload is discarded
        a.write(Regs.IN_PORT, words, fixed_address=True)


def run_frame(a, frame: np.ndarray, upload: Uploader, clock_hz: float) -> tuple[np.ndarray, dict]:
    words = pack_frame(frame)
    t_start = time.perf_counter()
    control = 0.0

    t = time.perf_counter()
    a.write(Regs.CTRL, CTRL_RESET)
    control += time.perf_counter() - t

    t = time.perf_counter()
    upload(a, words)
    upload_s = time.perf_counter() - t

    t = time.perf_counter()
    got = a.read(Regs.IN_COUNT)
    if got != IN_WORDS:
        raise RuntimeError(f"upload incomplete: board has {got} of {IN_WORDS} words")
    a.write(Regs.CTRL, CTRL_START)
    polls = 0
    while True:
        polls += 1
        status = a.read(Regs.STATUS)
        if status & STATUS_DONE:
            break
        if time.perf_counter() - t > POLL_TIMEOUT_S:
            raise RuntimeError(f"no DONE after {POLL_TIMEOUT_S:.0f} s (STATUS={status:#x})")
    cycles = a.read(Regs.CYCLES)
    control += time.perf_counter() - t

    t = time.perf_counter()
    out_words = a.read_fifo(Regs.OUT_PORT, OUT_WORDS)
    download_s = time.perf_counter() - t

    total_s = time.perf_counter() - t_start
    gray = unpack_gray(out_words)
    return gray, {
        "total_ms": total_s * 1e3,
        "upload_ms": upload_s * 1e3,
        "download_ms": download_s * 1e3,
        "control_ms": control * 1e3,
        "compute_ms": cycles / clock_hz * 1e3,
        "cycles": cycles,
        "status_polls": polls,
    }


# ── results ───────────────────────────────────────────────────────────────────


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(VIDEO_DIR))
    except ValueError:
        return str(p)


def compare(ours: np.ndarray, ref_path: Path) -> dict | None:
    if not ref_path.is_file():
        return None
    ref = np.load(ref_path, mmap_mode="r")[: len(ours)]
    if ref.shape != ours.shape:
        return {"reference": rel(ref_path), "error": f"shape {ref.shape} != {ours.shape}"}
    diff = np.abs(ours.astype(np.int16) - ref.astype(np.int16))
    differing = int(np.count_nonzero(diff))
    return {"reference": rel(ref_path), "identical": differing == 0,
            "max_abs_diff": int(diff.max()), "pixels_differing": differing,
            "percent_differing": 100.0 * differing / diff.size}


def describe(name: str, cmp: dict | None) -> str:
    if cmp is None:
        return f"vs {name}: no {name} result to compare with"
    if "error" in cmp:
        return f"vs {name}: can't compare: {cmp['error']}"
    if cmp["identical"]:
        return f"vs {name}: identical (bit for bit)"
    return (f"vs {name}: max diff {cmp['max_abs_diff']}, {cmp['pixels_differing']} pixels "
            f"differ ({cmp['percent_differing']:.3f}%)")


def _clear(folder: Path) -> None:
    for pattern in ("*.npy", "*.png", "*_timing.json", "summary.csv"):
        for p in folder.glob(pattern):
            p.unlink()


def save(gray: np.ndarray, frames_in: np.ndarray, per_frame: list[dict], info: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    n = len(gray)
    base = RESULTS / f"bird_{SIZE}"
    np.save(base.with_suffix(".npy"), gray)
    cv2.imwrite(str(base.with_suffix(".png")), gray[n // 2])

    keys = ["total_ms", "upload_ms", "compute_ms", "download_ms", "control_ms"]
    med = {k: statistics.median(f[k] for f in per_frame) for k in keys}
    vs_numpy = compare(gray, NUMPY_REF)
    vs_opencv = compare(gray, OPENCV_REF)
    record = {
        "backend": "fpga",
        "operation": "gray",
        "details": {
            "formula": "(1868 B + 9617 G + 4899 R + 8192) >> 14 (same as numpy/gray.py)",
            "design": rel(DESIGN), "top": TOP,
            "packing": "in: frame bytes 4 per word (4 px per 3 words); out: 4 gray px per word",
            "upload": info["upload_method"],
        },
        "input": {"file": rel(FRAMES_FILE), "sha256": sha256(frames_in), "shape": list(frames_in.shape)},
        "output": {"file": rel(base.with_suffix(".npy")), "sha256": sha256(gray), "shape": list(gray.shape)},
        "vs_numpy": vs_numpy,
        "vs_opencv": vs_opencv,
        "timing": {"frames": n, "median_ms": med, "per_frame": per_frame,
                   "fps_median_total": 1e3 / med["total_ms"]},
        "board": info,
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    Path(f"{base}_timing.json").write_text(json.dumps(record, indent=2) + "\n")

    ok = lambda c: c is not None and "error" not in c  # noqa: E731
    row = {
        # Same leading columns as numpy/opencv summary.csv, so tables line up.
        "backend": "fpga", "operation": "gray", "size": SIZE,
        "frames": n, "repeats": 1,
        "per_frame_median_ms": f"{med['total_ms']:.6f}",
        "per_frame_min_ms": f"{min(f['total_ms'] for f in per_frame):.6f}",
        "whole_video_median_ms": f"{sum(f['total_ms'] for f in per_frame):.6f}",
        "fps_median": f"{1e3 / med['total_ms']:.3f}",
        "threads": 1,
        "vs_opencv_max_diff": vs_opencv["max_abs_diff"] if ok(vs_opencv) else "",
        "vs_opencv_pct_differing": f"{vs_opencv['percent_differing']:.4f}" if ok(vs_opencv) else "",
        "input_sha256": record["input"]["sha256"],
        "output_sha256": record["output"]["sha256"],
        # FPGA-only breakdown (medians per frame).
        "upload_median_ms": f"{med['upload_ms']:.3f}",
        "compute_median_ms": f"{med['compute_ms']:.6f}",
        "download_median_ms": f"{med['download_ms']:.3f}",
        "control_median_ms": f"{med['control_ms']:.3f}",
        "vs_numpy_identical": (vs_numpy["identical"] if ok(vs_numpy) else ""),
    }
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    print(f"\n{n} frames | median per frame: total {med['total_ms']:.1f} ms = "
          f"upload {med['upload_ms']:.1f} + compute {med['compute_ms']:.3f} + "
          f"download {med['download_ms']:.1f} + control {med['control_ms']:.1f} ms")
    print(describe("NumPy", vs_numpy))
    print(describe("OpenCV", vs_opencv))
    print(f"results in {rel(RESULTS)}")


# ── the run ───────────────────────────────────────────────────────────────────


def benchmark(a, label: str) -> None:
    max_frames = int(os.environ.get("FPGA_MAX_FRAMES", "0") or 0)
    depth = int(os.environ.get("FPGA_PIPELINE", "0") or 0)

    if not FRAMES_FILE.is_file():
        sys.exit(f"error: {rel(FRAMES_FILE)} not found; run video_prep/prep_video.py first")
    frames = np.array(np.load(FRAMES_FILE, mmap_mode="r"))
    if frames.shape[1:] != (HEIGHT, WIDTH, 3) or frames.dtype != np.uint8:
        sys.exit(f"error: {rel(FRAMES_FILE)} has shape {frames.shape}, expected (n, {HEIGHT}, {WIDTH}, 3)")
    if max_frames > 0:
        frames = frames[:max_frames]

    # Is this our design, at this size?
    ident = a.read(Regs.ID)
    if ident != ID_VALUE:
        sys.exit(f"error: ID reads {ident:#010x}, expected {ID_VALUE:#010x}: not the fpga_gray design")
    geometry = a.read(Regs.GEOMETRY)
    if geometry != (WIDTH << 16 | HEIGHT):
        sys.exit(f"error: design is {geometry >> 16}x{geometry & 0xFFFF}, expected {SIZE}")

    clock_hz = a.design_clock_hz or DEFAULT_CLOCK_HZ
    fw = a.firmware_info()
    info = {
        "target": label,
        "design_clock_hz": a.design_clock_hz,
        "clock_hz_used": clock_hz,
        "firmware_protocol": fw.version,
        "read_fifo": fw.read_fifo,
        "link_mbps": fw.link_mbps,
        "upload_method": f"pipelined depth {depth} (private API)" if depth > 0 else "app.write fixed_address",
        "host": f"{platform.system()} {platform.machine()}",
        "sdk_version": getattr(mrg, "__version__", "unknown"),
    }
    print(f"{label}: fpga_gray {SIZE} | clock {clock_hz / 1e6:.1f} MHz"
          f"{'' if a.design_clock_hz else ' (assumed)'} | firmware v{fw.version} | "
          f"read_fifo {fw.read_fifo} | link {fw.link_mbps} Mbit/s | {len(frames)} frames | "
          f"upload: {info['upload_method']}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    _clear(RESULTS)

    upload = Uploader(depth)
    outs, per_frame = [], []
    for i, frame in enumerate(frames):
        gray, timing = run_frame(a, frame, upload, clock_hz)
        outs.append(gray)
        per_frame.append(timing)
        print(f"  frame {i + 1:>2}/{len(frames)}: total {timing['total_ms']:8.1f} ms "
              f"(upload {timing['upload_ms']:7.1f}, compute {timing['compute_ms']:.3f}, "
              f"download {timing['download_ms']:6.1f}, control {timing['control_ms']:6.1f})")
    info["upload_method"] = (f"pipelined depth {upload.depth} (private API)"
                             if upload.depth > 0 else "app.write fixed_address")
    save(np.stack(outs), frames, per_frame, info)


@app.local_entrypoint()
def main() -> None:
    """`mrg run video_processing/fpga/gray/run_gray.py --cloud`"""
    with app:  # releases the board when done, also on errors
        benchmark(app, "board")


if __name__ == "__main__":
    sys.exit("run it on the board with:\n"
             "  mrg run video_processing/fpga/gray/run_gray.py --cloud\n"
             "(add FPGA_MAX_FRAMES=3 in front for a quick first run)")
