"""Fused FPGA run: BGR -> gray -> Sobel in one pass on the board, 160x120 clip.

Builds design.v (fpga_fused) in the cloud, programs a board, sends every
BGR frame of ``video_prep/frames/bird_160x120.npy`` through it and gets the
Sobel frames back. The gray image never leaves the chip.

Saves to ``video_processing/fpga_fused/results/fpga/`` (cleared first):

    bird_160x120.npy          Sobel frames from the FPGA, (frames, 120, 160) uint8
    bird_160x120.png          the middle frame
    bird_160x120_timing.json  per-frame breakdown, comparisons, retries, board info
    summary.csv               one row (same columns as fpga/results/*/summary.csv)

Per frame (timed separately): upload (14,400 words of BGR), compute (CYCLES
from the board / clock), download (4,800 words), control (reset, checks,
start, polling), total.

Correctness (computed here with chain.py, not timed):
    vs the NumPy chain (numpy gray -> numpy Sobel):  must be identical
    vs the OpenCV chain (cvtColor -> cv2.Sobel):     small differences expected
                                                     (OpenCV's gray rounding)

Robustness: if a board call fails during a frame (like the one-off "write
... failed" seen before), the frame is redone from the start, up to 3 tries;
retries are counted in the JSON. If a frame still fails, the frames finished
so far are saved and compared before the error is shown.

Run from the video_processing/ folder, with the venv active:

    FPGA_MAX_FRAMES=3 mrg run fpga_fused/run_fused.py --cloud     # quick first run
    mrg run fpga_fused/run_fused.py --cloud                       # all 65 frames

Options, as environment variables:
    FPGA_MAX_FRAMES=N   only the first N frames
    FPGA_PIPELINE=N     upload with N bursts in flight (private SDK API; falls
                        back to app.write if it fails)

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
sys.path.insert(0, str(HERE))
import chain  # noqa: E402

DESIGN = HERE / "design.v"
TOP = "fpga_fused"

WIDTH, HEIGHT = 160, 120
SIZE = f"{WIDTH}x{HEIGHT}"
PIXELS = WIDTH * HEIGHT
IN_WORDS = PIXELS * 3 // 4       # 14,400
OUT_WORDS = PIXELS // 4          #  4,800
ID_VALUE = 0x46555330            # "FUS0"
DEFAULT_CLOCK_HZ = 50e6
POLL_TIMEOUT_S = 30.0
TRIES = 3


def _find_video_dir() -> Path:
    for parent in HERE.parents:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in any parent folder of this script")


VIDEO_DIR = _find_video_dir()
FRAMES_FILE = VIDEO_DIR / "video_prep" / "frames" / f"bird_{SIZE}.npy"
RESULTS = HERE / "results" / "fpga"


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

app = mrg.cloud.App(TOP, design=str(DESIGN), registers=Regs)


# ── packing (same as fpga_gray in, fpga_sobel out) ────────────────────────────


def pack_bgr(frame: np.ndarray) -> list[int]:
    """(120, 160, 3) uint8 BGR -> 14,400 words: the frame's bytes, 4 per word, little-endian."""
    flat = np.ascontiguousarray(frame, dtype=np.uint8).reshape(-1)
    return np.frombuffer(flat.tobytes(), dtype="<u4").astype(np.int64).tolist()


def unpack_frame(words: list[int]) -> np.ndarray:
    """4,800 words -> (120, 160) uint8, 4 pixels per word, little-endian."""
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

    @property
    def method(self) -> str:
        return f"pipelined depth {self.depth} (private API)" if self.depth > 0 else "app.write fixed_address"


def run_frame(a, words: list[int], upload: Uploader, clock_hz: float) -> tuple[np.ndarray, dict]:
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
    return unpack_frame(out_words), {
        "total_ms": total_s * 1e3,
        "upload_ms": upload_s * 1e3,
        "download_ms": download_s * 1e3,
        "control_ms": control * 1e3,
        "compute_ms": cycles / clock_hz * 1e3,
        "cycles": cycles,
        "status_polls": polls,
    }


def run_frame_with_retries(a, frame, upload, clock_hz, index: int) -> tuple[np.ndarray, dict]:
    words = pack_bgr(frame)
    for attempt in range(1, TRIES + 1):
        try:
            out, timing = run_frame(a, words, upload, clock_hz)
            timing["tries"] = attempt
            return out, timing
        except Exception as exc:  # noqa: BLE001 - board/link errors: redo the frame
            if attempt == TRIES:
                raise
            print(f"  frame {index}: try {attempt} failed ({exc}); redoing the frame")
            time.sleep(0.5 * attempt)
    raise AssertionError("unreachable")


# ── results ───────────────────────────────────────────────────────────────────


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(VIDEO_DIR))
    except ValueError:
        return str(p)


def compare(ours: np.ndarray, ref: np.ndarray, name: str) -> dict:
    diff = np.abs(ours.astype(np.int16) - ref.astype(np.int16))
    differing = int(np.count_nonzero(diff))
    out = {"reference": name, "identical": differing == 0, "max_abs_diff": int(diff.max()),
           "pixels_differing": differing, "percent_differing": 100.0 * differing / diff.size}
    if differing:
        border = np.ones(diff.shape[1:], bool)
        border[1:-1, 1:-1] = False
        out["pixels_differing_on_border"] = int(np.count_nonzero(diff[:, border]))
        f, y, x = np.argwhere(diff)[0]
        out["first_difference"] = {"frame": int(f), "y": int(y), "x": int(x),
                                   "ours": int(ours[f, y, x]), "ref": int(ref[f, y, x])}
    return out


def describe(name: str, c: dict) -> str:
    if c["identical"]:
        return f"vs {name}: identical (bit for bit)"
    first = c["first_difference"]
    return (f"vs {name}: max diff {c['max_abs_diff']}, {c['pixels_differing']} pixels differ "
            f"({c['percent_differing']:.3f}%, {c['pixels_differing_on_border']} on the border); "
            f"first at frame {first['frame']} y={first['y']} x={first['x']}: "
            f"{first['ours']} vs {first['ref']}")


def save(edges: np.ndarray, frames_in: np.ndarray, per_frame: list[dict], info: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    n = len(edges)
    base = RESULTS / f"bird_{SIZE}"
    np.save(base.with_suffix(".npy"), edges)
    cv2.imwrite(str(base.with_suffix(".png")), edges[n // 2])

    keys = ["total_ms", "upload_ms", "compute_ms", "download_ms", "control_ms"]
    med = {k: statistics.median(f[k] for f in per_frame) for k in keys}
    ref_numpy = np.stack([chain.numpy_chain(f) for f in frames_in[:n]])
    ref_opencv = np.stack([chain.opencv_chain(f) for f in frames_in[:n]])
    vs_numpy = compare(edges, ref_numpy, "numpy chain (numpy gray -> numpy sobel)")
    vs_opencv = compare(edges, ref_opencv, "opencv chain (cvtColor -> cv2.Sobel)")
    retries = sum(f["tries"] - 1 for f in per_frame)
    record = {
        "backend": "fpga_fused",
        "operation": "bgr -> gray -> sobel",
        "details": {
            "gray": "(1868 B + 9617 G + 4899 R + 8192) >> 14 (same as numpy/gray.py)",
            "sobel": "min(|Gx| + |Gy|, 255), 3x3, BORDER_REFLECT_101 (same as numpy/sobel.py)",
            "design": rel(DESIGN), "top": TOP, "pixels_per_clock": 16,
            "packing": "in: BGR bytes 4 per word (4 px per 3 words); out: 4 px per word",
            "upload": info["upload_method"],
        },
        "input": {"file": rel(FRAMES_FILE), "sha256": sha256(frames_in[:n]), "shape": list(frames_in[:n].shape)},
        "output": {"file": rel(base.with_suffix(".npy")), "sha256": sha256(edges), "shape": list(edges.shape)},
        "vs_numpy_chain": vs_numpy,
        "vs_opencv_chain": vs_opencv,
        "retries": retries,
        "complete": info.get("complete", True),
        "timing": {"frames": n, "median_ms": med, "per_frame": per_frame,
                   "fps_median_total": 1e3 / med["total_ms"]},
        "board": info,
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    Path(f"{base}_timing.json").write_text(json.dumps(record, indent=2) + "\n")

    row = {
        "backend": "fpga_fused", "operation": "bgr_to_sobel", "size": SIZE,
        "frames": n, "repeats": 1,
        "per_frame_median_ms": f"{med['total_ms']:.6f}",
        "per_frame_min_ms": f"{min(f['total_ms'] for f in per_frame):.6f}",
        "whole_video_median_ms": f"{sum(f['total_ms'] for f in per_frame):.6f}",
        "fps_median": f"{1e3 / med['total_ms']:.3f}",
        "threads": 1,
        "vs_opencv_max_diff": vs_opencv["max_abs_diff"],
        "vs_opencv_pct_differing": f"{vs_opencv['percent_differing']:.4f}",
        "input_sha256": record["input"]["sha256"],
        "output_sha256": record["output"]["sha256"],
        "upload_median_ms": f"{med['upload_ms']:.3f}",
        "compute_median_ms": f"{med['compute_ms']:.6f}",
        "download_median_ms": f"{med['download_ms']:.3f}",
        "control_median_ms": f"{med['control_ms']:.3f}",
        "vs_numpy_identical": vs_numpy["identical"],
        "retries": retries,
    }
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    print(f"\n{n} frames | median per frame: total {med['total_ms']:.1f} ms = "
          f"upload {med['upload_ms']:.1f} + compute {med['compute_ms']:.4f} + "
          f"download {med['download_ms']:.1f} + control {med['control_ms']:.1f} ms"
          f"{f' | {retries} retries' if retries else ''}")
    print(describe("NumPy chain", vs_numpy))
    print(describe("OpenCV chain", vs_opencv) + ("" if vs_opencv["identical"] else
          "  (expected: OpenCV's gray rounds differently)"))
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

    ident = a.read(Regs.ID)
    if ident != ID_VALUE:
        sys.exit(f"error: ID reads {ident:#010x}, expected {ID_VALUE:#010x}: not the fpga_fused design")
    geometry = a.read(Regs.GEOMETRY)
    if geometry != (WIDTH << 16 | HEIGHT):
        sys.exit(f"error: design is {geometry >> 16}x{geometry & 0xFFFF}, expected {SIZE}")

    clock_hz = a.design_clock_hz or DEFAULT_CLOCK_HZ
    fw = a.firmware_info()
    upload = Uploader(depth)
    info = {
        "target": label,
        "design_clock_hz": a.design_clock_hz,
        "clock_hz_used": clock_hz,
        "firmware_protocol": fw.version,
        "read_fifo": fw.read_fifo,
        "link_mbps": fw.link_mbps,
        "upload_method": upload.method,
        "host": f"{platform.system()} {platform.machine()}",
        "sdk_version": getattr(mrg, "__version__", "unknown"),
    }
    print(f"{label}: fpga_fused {SIZE}, 16 px/clock | clock {clock_hz / 1e6:.1f} MHz"
          f"{'' if a.design_clock_hz else ' (assumed)'} | firmware v{fw.version} | "
          f"link {fw.link_mbps} Mbit/s | {len(frames)} frames | upload: {upload.method}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.npy", "*.png", "*_timing.json", "summary.csv"):
        for p in RESULTS.glob(pattern):
            p.unlink()

    outs, per_frame = [], []
    try:
        for i, frame in enumerate(frames):
            edges, timing = run_frame_with_retries(a, frame, upload, clock_hz, i + 1)
            outs.append(edges)
            per_frame.append(timing)
            tries = f"  [needed {timing['tries']} tries]" if timing["tries"] > 1 else ""
            print(f"  frame {i + 1:>2}/{len(frames)}: total {timing['total_ms']:8.1f} ms "
                  f"(upload {timing['upload_ms']:7.1f}, compute {timing['compute_ms']:.4f}, "
                  f"download {timing['download_ms']:6.1f}, control {timing['control_ms']:6.1f}){tries}")
    except Exception:
        if outs:
            print(f"\nstopped after {len(outs)} frames; saving those first")
            info["upload_method"] = upload.method
            info["complete"] = False
            save(np.stack(outs), frames, per_frame, info)
        raise
    info["upload_method"] = upload.method
    save(np.stack(outs), frames, per_frame, info)


@app.local_entrypoint()
def main() -> None:
    """`mrg run fpga_fused/run_fused.py --cloud` (from video_processing/)"""
    with app:  # releases the board when done, also on errors
        benchmark(app, "board")


if __name__ == "__main__":
    sys.exit("run it on the board with (from video_processing/):\n"
             "  FPGA_MAX_FRAMES=3 mrg run fpga_fused/run_fused.py --cloud")
