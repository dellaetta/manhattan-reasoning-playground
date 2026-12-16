"""Compare every result: OpenCV, NumPy, FPGA unfused, FPGA fused (and OpenCV re-runs).

Reads saved results only (runs nothing on the board, re-times nothing):

    video_results/snapshots/unfused_2026-12-15/{opencv,numpy,fpga}/{gray,sobel}/
        the frozen original unfused round (OpenCV with 8 threads)
    video_processing/opencv/results/{gray,sobel}/
        the latest OpenCV run, shown as its own row ONLY if its thread count
        differs from the snapshot's (e.g. a single-threaded rerun)
    video_processing/fpga_fused/results/fpga/
        the fused FPGA run (BGR -> gray -> Sobel in one pass)
    video_processing/fpga_fused/results/cpu/          (optional)
        cpu_chain.py: OpenCV and NumPy timed over the whole chain in one go

Without the snapshot it falls back to video_processing/*/results/.

Prints:
    1. time per frame for each step (gray, Sobel), per source
    2. the whole task, BGR -> Sobel: every source, compute and end to end,
       plus what fusing gained on the FPGA
    3. where the FPGA's time goes (unfused gray, unfused Sobel, fused)
    4. correctness, computed from the saved frames
    5. whether the sources got the same input

Writes (overwritten each run) to ``video_results/results/``:
    comparison_<WxH>.csv, report_<WxH>.md, timing_chart_<WxH>.png,
    bird_<WxH>_comparison.mp4 (only with --mp4)

Then plays the videos, one row per source:

    OpenCV         | original | gray                  | sobel
    NumPy          | original | gray                  | sobel
    FPGA unfused   | original | gray                  | sobel
    FPGA fused     | original | (gray stays on chip)  | sobel

d switches the gray and Sobel panels to their difference from OpenCV (x64,
black = identical). OpenCV re-runs aren't shown in the player: thread count
changes the timing, not the pixels (checked in the correctness table).

Usage (from the video/ folder, with the venv active):

    python video_results/compare.py              # tables, files, then the player
    python video_results/compare.py --stats      # tables and files only
    python video_results/compare.py --mp4        # also save the grid as an .mp4

In the window: Space pauses, Left/Right (or , and .) step while paused,
d toggles differences, q or Esc quits.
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
OUT = HERE / "results"
SIZE = "160x120"
OPS = ["gray", "sobel"]
OP_NAMES = {"gray": "BGR -> gray", "sobel": "gray -> Sobel"}
DIFF_GAIN = 64


def _find_video_dir() -> Path:
    for parent in [HERE, *HERE.parents]:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in this folder or any parent")


VIDEO_DIR = _find_video_dir()
FRAMES = VIDEO_DIR / "video_prep" / "frames"
PROC = VIDEO_DIR / "video_processing"
SNAPSHOT = HERE / "snapshots" / "unfused_2026-12-15"
FUSED = PROC / "fpga_fused" / "results"


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(VIDEO_DIR))
    except ValueError:
        return str(p)


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "-"
    if ms < 0.1:
        return f"{ms * 1000:.1f} µs"
    if ms < 10:
        return f"{ms:.3f} ms"
    if ms < 10_000:
        return f"{ms:,.0f} ms"
    return f"{ms / 1000:,.1f} s"


def fmt_vs(ms: float | None, ref: float | None) -> str:
    if ms is None or not ref:
        return "-"
    r = ms / ref
    if abs(r - 1) < 0.005:
        return "1x"
    if r > 1:
        return f"{r:,.0f}x slower" if r >= 10 else f"{r:.2f}x slower"
    return f"{1 / r:.2f}x faster"


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def size_row(path: Path) -> dict | None:
    return next((r for r in read_rows(path) if r.get("size") == SIZE), None)


def num(row: dict | None, key: str) -> float | None:
    return float(row[key]) if row and row.get(key) not in (None, "") else None


# ── sources ───────────────────────────────────────────────────────────────────


class Source:
    """One set of gray + Sobel results (a folder per op)."""

    def __init__(self, key: str, name: str, root: Path, backend: str):
        self.key, self.name, self.root, self.backend = key, name, root, backend
        self.rows = {op: size_row(root / op / "summary.csv") for op in OPS}

    def ok(self) -> bool:
        return any(self.rows.values())

    def frames(self, op: str):
        p = self.root / op / f"bird_{SIZE}.npy"
        return np.load(p, mmap_mode="r") if p.is_file() else None

    def threads(self) -> str:
        return next((r["threads"] for r in self.rows.values() if r and r.get("threads")), "")

    def per_frame(self, op: str) -> float | None:
        return num(self.rows[op], "per_frame_median_ms")


def make_sources() -> tuple[list[Source], list[str]]:
    notes = []
    snap = SNAPSHOT.is_dir()
    root = (lambda b: SNAPSHOT / b) if snap else (lambda b: PROC / b / "results")
    notes.append(f"Unfused results from {rel(SNAPSHOT) if snap else 'video_processing/*/results (no snapshot found)'}.")

    ocv = Source("opencv", "OpenCV", root("opencv"), "opencv")
    t = ocv.threads()
    if t:
        ocv.name = f"OpenCV ({t} threads)" if t != "1" else "OpenCV (1 thread)"
    sources = [ocv]

    if snap:  # a later OpenCV run with a different thread count gets its own row
        live = Source("opencv_live", "OpenCV", PROC / "opencv" / "results", "opencv")
        lt = live.threads()
        if live.ok() and lt and lt != t:
            live.name = f"OpenCV ({lt} thread{'' if lt == '1' else 's'})"
            sources.append(live)
        elif live.ok():
            notes.append(f"The latest OpenCV run (video_processing/opencv/results) also used {lt} threads, "
                         "so it has no row of its own. On this Mac, OpenCV uses Apple's GCD for threads, "
                         "which ignores --threads 1: use --threads 0 for single-threaded.")

    sources.append(Source("numpy", "NumPy", root("numpy"), "numpy"))
    sources.append(Source("fpga", "FPGA unfused", root("fpga"), "fpga"))
    return [s for s in sources if s.ok()], notes


def fused_data() -> dict | None:
    row = size_row(FUSED / "fpga" / "summary.csv")
    if row is None:
        return None
    p = FUSED / "fpga" / f"bird_{SIZE}.npy"
    rec_p = FUSED / "fpga" / f"bird_{SIZE}_timing.json"
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    return {"row": row, "frames": np.load(p, mmap_mode="r") if p.is_file() else None, "record": rec}


def chain_timings() -> dict:
    return {r["backend"]: r for r in read_rows(FUSED / "cpu" / "summary.csv")}


# ── NumPy chain (the reference the fused FPGA must match) ─────────────────────


def numpy_chain(frame: np.ndarray) -> np.ndarray:
    """Same as video_processing/fpga_fused/chain.py: NumPy gray, then NumPy Sobel."""
    f = frame.astype(np.uint32)
    g = ((f[..., 0] * 1868 + f[..., 1] * 9617 + f[..., 2] * 4899 + 8192) >> 14).astype(np.uint8)
    p = np.pad(g, 1, mode="reflect").astype(np.int16)
    top, mid, bot = p[:-2], p[1:-1], p[2:]
    gx = (top[:, 2:] + 2 * mid[:, 2:] + bot[:, 2:]) - (top[:, :-2] + 2 * mid[:, :-2] + bot[:, :-2])
    gy = (bot[:, :-2] + 2 * bot[:, 1:-1] + bot[:, 2:]) - (top[:, :-2] + 2 * top[:, 1:-1] + top[:, 2:])
    return np.minimum(np.abs(gx) + np.abs(gy), 255).astype(np.uint8)


def compare_pair(a, b) -> dict:
    n = min(len(a), len(b))
    diff = np.abs(np.asarray(a[:n], np.int16) - np.asarray(b[:n], np.int16))
    k = int(np.count_nonzero(diff))
    return {"frames": n, "identical": k == 0, "max_diff": int(diff.max()),
            "pixels": k, "percent": 100.0 * k / diff.size}


def verdict(c: dict) -> str:
    if c["identical"]:
        return "identical (bit for bit)"
    return f"max diff {c['max_diff']}, {c['pixels']:,} px ({c['percent']:.3f}%)"


# ── tables ────────────────────────────────────────────────────────────────────


def build(sources: list[Source], fused: dict | None, chains: dict, src_frames):
    tables, csv_rows = [], []
    ref_src = sources[0] if sources and sources[0].backend == "opencv" else None
    fpga = next((s for s in sources if s.key == "fpga"), None)

    # 1. each step
    rows = []
    for op in OPS:
        ref = ref_src.per_frame(op) if ref_src else None
        for s in sources:
            r = s.rows[op]
            if r is None:
                continue
            ms = s.per_frame(op)
            label = s.name + (" (end to end)" if s.backend == "fpga" else "")
            rows.append([OP_NAMES[op], label, fmt_ms(ms), fmt_ms(num(r, "whole_video_median_ms")), fmt_vs(ms, ref)])
            csv_rows.append({"task": op, "source": s.name, "kind": "end to end" if s.backend == "fpga" else "compute",
                             "per_frame_ms": ms, "threads": r.get("threads", "")})
            if s.backend == "fpga":
                c = num(r, "compute_median_ms")
                rows.append([OP_NAMES[op], s.name + " (compute on chip)", fmt_ms(c),
                             fmt_ms(c * int(r["frames"]) if c else None), fmt_vs(c, ref)])
                csv_rows.append({"task": op, "source": s.name, "kind": "compute", "per_frame_ms": c, "threads": ""})
    ref_name = ref_src.name if ref_src else "OpenCV"
    tables.append((f"Each step, {SIZE}, median per frame", ["step", "source", "per frame", "whole video (65)",
                                                            f"vs {ref_name}"], rows))

    # 2. whole task
    def both(s: Source, key: str) -> float | None:
        a, b = num(s.rows["gray"], key), num(s.rows["sobel"], key)
        return a + b if a is not None and b is not None else None

    ref = both(ref_src, "per_frame_median_ms") if ref_src else None
    rows = []
    for s in sources:
        if s.backend == "fpga":
            continue
        ms = both(s, "per_frame_median_ms")
        rows.append([s.name, "gray + Sobel, timed separately", fmt_ms(ms), fmt_vs(ms, ref)])
        csv_rows.append({"task": "bgr_to_sobel", "source": s.name, "kind": "compute (sum of steps)",
                         "per_frame_ms": ms, "threads": s.threads()})
    for b, label in (("opencv", "OpenCV"), ("numpy", "NumPy")):
        r = chains.get(b)
        if r:
            ms = num(r, "per_frame_median_ms")
            name = f"{label} chain ({r['threads']} thread{'' if r['threads'] == '1' else 's'})" if b == "opencv" else f"{label} chain"
            rows.append([name, "both steps, one timer (cpu_chain.py)", fmt_ms(ms), fmt_vs(ms, ref)])
            csv_rows.append({"task": "bgr_to_sobel", "source": name, "kind": "compute (one timer)",
                             "per_frame_ms": ms, "threads": r["threads"]})
    un_c = both(fpga, "compute_median_ms") if fpga else None
    un_t = both(fpga, "per_frame_median_ms") if fpga else None
    fu_c = num(fused["row"], "compute_median_ms") if fused else None
    fu_t = num(fused["row"], "per_frame_median_ms") if fused else None
    if fpga:
        rows.append(["FPGA unfused", "compute on chip, 2 designs", fmt_ms(un_c), fmt_vs(un_c, ref)])
    if fused:
        rows.append(["FPGA fused", "compute on chip, 1 pipeline", fmt_ms(fu_c), fmt_vs(fu_c, ref)])
    if fpga:
        rows.append(["FPGA unfused", "end to end (network included)", fmt_ms(un_t), fmt_vs(un_t, ref)])
    if fused:
        rows.append(["FPGA fused", "end to end (network included)", fmt_ms(fu_t), fmt_vs(fu_t, ref)])
    for name, kind, ms in (("FPGA unfused", "compute", un_c), ("FPGA fused", "compute", fu_c),
                           ("FPGA unfused", "end to end", un_t), ("FPGA fused", "end to end", fu_t)):
        if ms is not None:
            csv_rows.append({"task": "bgr_to_sobel", "source": name, "kind": kind, "per_frame_ms": ms, "threads": ""})
    tables.append((f"Whole task, BGR -> Sobel, {SIZE}, median per frame",
                   ["source", "how", "per frame", f"vs {ref_name}"], rows))

    if un_c and fu_c:
        rows = [["compute on chip", fmt_ms(un_c), fmt_ms(fu_c), f"{un_c / fu_c:.1f}x faster"],
                ["end to end", fmt_ms(un_t), fmt_ms(fu_t), f"{un_t / fu_t:.2f}x faster"]]
        tables.append(("What fusing gained on the FPGA", ["", "unfused", "fused", "fused is"], rows))

    # 3. FPGA breakdown
    rows = []
    parts = (("upload", "upload_median_ms"), ("compute", "compute_median_ms"),
             ("download", "download_median_ms"), ("control", "control_median_ms"),
             ("total", "per_frame_median_ms"))
    cols = []
    if fpga:
        cols += [("unfused gray", fpga.rows["gray"]), ("unfused Sobel", fpga.rows["sobel"])]
    if fused:
        cols.append(("fused", fused["row"]))
    if cols:
        for label, key in parts:
            rows.append([label] + [fmt_ms(num(r, key)) for _, r in cols])
        tables.append(("Where the FPGA's time goes, median per frame", ["part"] + [c for c, _ in cols], rows))

    # 4. correctness
    rows = []
    frames = {s.key: {op: s.frames(op) for op in OPS} for s in sources}
    ocv = frames.get("opencv", {})
    for op in OPS:
        for s in sources:
            if s.key == "opencv" or frames[s.key][op] is None or ocv.get(op) is None:
                continue
            rows.append([OP_NAMES[op], f"{s.name} vs {ref_name}", verdict(compare_pair(frames[s.key][op], ocv[op]))])
        if fpga and frames["fpga"][op] is not None and frames.get("numpy", {}).get(op) is not None:
            note = " (Sobel input: OpenCV gray for both)" if op == "sobel" else ""
            rows.append([OP_NAMES[op], "FPGA unfused vs NumPy" + note,
                         verdict(compare_pair(frames["fpga"][op], frames["numpy"][op]))])
    if fused and fused["frames"] is not None:
        fz = fused["frames"]
        ref_chain = np.stack([numpy_chain(np.asarray(f)) for f in src_frames[: len(fz)]])
        rows.append(["BGR -> Sobel", "FPGA fused vs NumPy chain (NumPy gray -> NumPy Sobel)",
                     verdict(compare_pair(fz, ref_chain))])
        if ocv.get("sobel") is not None:
            rows.append(["BGR -> Sobel", f"FPGA fused vs {ref_name} chain (expected: gray rounding)",
                         verdict(compare_pair(fz, ocv["sobel"]))])
    tables.append(("Correctness (every pixel of every frame, border included)", ["task", "pair", "result"], rows))

    # 5. same input
    rows = []
    for op in OPS:
        hashes = {s.name: s.rows[op].get("input_sha256", "") for s in sources if s.rows[op]}
        hashes = {k: v for k, v in hashes.items() if v}
        if hashes:
            same = len(set(hashes.values())) == 1
            rows.append([OP_NAMES[op], ", ".join(hashes), "yes" if same else "NO"])
    if fused:
        h = fused["row"].get("input_sha256", "")
        g = [s.rows["gray"].get("input_sha256") for s in sources if s.rows["gray"]]
        rows.append(["BGR -> Sobel", "FPGA fused vs the gray step's input", "yes" if h and h in g else "NO"])
    if rows:
        tables.append(("Same input?", ["task", "sources", "same input"], rows))
    return tables, csv_rows, frames


def print_table(title, header, rows) -> None:
    if not rows:
        return
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    print(f"\n{title}")
    print("  " + "  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))


def markdown(tables, notes) -> str:
    out = ["# OpenCV vs NumPy vs FPGA (unfused and fused)", ""]
    for title, header, rows in tables:
        if not rows:
            continue
        out += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        out.append("")
    out += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(out)


# ── chart (drawn with OpenCV) ─────────────────────────────────────────────────


def draw_chart(csv_rows: list[dict], path: Path) -> None:
    bars = [(r["source"] + ("" if r["kind"].startswith("compute") and "FPGA" not in r["source"]
                            else f" ({r['kind'].split(' (')[0]})"), r["per_frame_ms"])
            for r in csv_rows if r["task"] == "bgr_to_sobel" and r["per_frame_ms"]]
    if not bars:
        return
    lo = 10 ** np.floor(np.log10(min(b[1] for b in bars)))
    hi = 10 ** np.ceil(np.log10(max(b[1] for b in bars)))
    W, left, right, top, bh, gap = 1100, 330, 110, 60, 24, 8
    H = top + len(bars) * (bh + gap) + 50
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def x_of(ms):
        return int(left + (np.log10(ms) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)) * (W - left - right))

    cv2.putText(img, f"BGR -> Sobel, time per frame, {SIZE} (median, log scale)", (20, 32), font, 0.65,
                (0, 0, 0), 2, cv2.LINE_AA)
    bottom = H - 35
    e = lo
    while e <= hi * 1.001:
        x = x_of(e)
        cv2.line(img, (x, top - 8), (x, bottom), (220, 220, 220), 1)
        cv2.putText(img, fmt_ms(e), (x - 22, bottom + 18), font, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        e *= 10
    y = top
    for label, ms in bars:
        color = ((50, 50, 200) if "end to end" in label else (60, 150, 230)) if "FPGA" in label else \
                (60, 160, 60) if "OpenCV" in label else (200, 130, 40)
        cv2.putText(img, label, (15, y + 17), font, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
        x1 = max(x_of(ms), left + 2)
        cv2.rectangle(img, (left, y), (x1, y + bh), color, -1)
        cv2.putText(img, fmt_ms(ms), (x1 + 6, y + 17), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        y += bh + gap
    cv2.imwrite(str(path), img)


def write_csv(csv_rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "source", "kind", "per_frame_ms", "threads"])
        w.writeheader()
        for r in csv_rows:
            w.writerow({**r, "per_frame_ms": "" if r["per_frame_ms"] is None else f"{r['per_frame_ms']:.6f}"})


# ── player ────────────────────────────────────────────────────────────────────


def _tile(img, label: str, sub: str, scale: int, shape) -> np.ndarray:
    img = np.full(shape, 32, np.uint8) if img is None else np.array(img, copy=True)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if scale > 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for text, y in ((label, img.shape[0] - 8), (sub, 16)):
        if text:
            for color, thick in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                cv2.putText(img, text, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, thick, cv2.LINE_AA)
    return img


def player_rows(sources, frames, fused):
    """(name, {op: (frames, time label)}) per row; OpenCV re-runs left out."""
    rows = []
    for s in sources:
        if s.key == "opencv_live":
            continue
        cells = {}
        for op in OPS:
            ms = num(s.rows[op], "compute_median_ms") if s.backend == "fpga" else s.per_frame(op)
            cells[op] = (frames[s.key][op], f"{fmt_ms(ms)}/frame" + (" on chip" if s.backend == "fpga" else ""))
        rows.append((s.name, cells))
    if fused and fused["frames"] is not None:
        rows.append(("FPGA fused", {"gray": (None, "gray stays on chip"),
                                    "sobel": (fused["frames"],
                                              f"{fmt_ms(num(fused['row'], 'compute_median_ms'))}/frame on chip, "
                                              "gray+Sobel")}))
    return rows


def compose(src, rows, ref, i, scale, diffs) -> np.ndarray:
    shape = src.shape[1:]
    out = []
    for name, cells in rows:
        tiles = [_tile(src[i], f"{name}: original", "", scale, shape)]
        for op in OPS:
            f, sub = cells[op]
            if f is None:
                tiles.append(_tile(None, f"{name} {op}", sub, scale, shape[:2]))
                continue
            img, label = f[i], f"{name} {op}"
            if diffs and not name.startswith("OpenCV") and ref.get(op) is not None:
                d = np.abs(np.asarray(img, np.int16) - np.asarray(ref[op][i], np.int16)) * DIFF_GAIN
                img, label = np.clip(d, 0, 255).astype(np.uint8), f"{name} {op} - OpenCV, x{DIFF_GAIN}"
            tiles.append(_tile(img, label, sub, scale, shape))
        row = []
        for t in tiles:
            row += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
        out += [np.hstack(row[:-1])]
    grid = []
    for r in out:
        grid += [r, np.full((4, r.shape[1], 3), 255, np.uint8)]
    img = np.vstack(grid[:-1])
    n = len(next(c[op][0] for _, c in rows for op in OPS if c[op][0] is not None))
    cv2.putText(img, f"{i + 1}/{n}" + ("   [differences]" if diffs else ""), (img.shape[1] - 230, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def frame_count(rows) -> int:
    return min(len(c[op][0]) for _, c in rows for op in OPS if c[op][0] is not None)


def video_fps() -> float:
    meta = FRAMES / "bird_meta.json"
    if meta.is_file():
        return float(json.loads(meta.read_text())["source"].get("fps") or 30.0)
    return 30.0


def play(src, rows, ref, scale) -> None:
    n = frame_count(rows)
    title = "OpenCV vs NumPy vs FPGA unfused vs FPGA fused"
    delay = max(1, int(1000 / video_fps()))
    paused, diffs, i = False, False, 0
    print(f"playing ({n} frames): Space pause, Left/Right step, d differences, q/Esc quit")
    while True:
        cv2.imshow(title, compose(src, rows, ref, i, scale, diffs))
        key = cv2.waitKeyEx(0 if paused else delay)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            diffs = not diffs
        elif paused and key in (ord("."), 63235, 65363, 2555904):
            i = (i + 1) % n
        elif paused and key in (ord(","), 63234, 65361, 2424832):
            i = (i - 1) % n
        if not paused:
            i = (i + 1) % n
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def write_mp4(src, rows, ref, scale) -> None:
    n = frame_count(rows)
    out = OUT / f"bird_{SIZE}_comparison.mp4"
    h, w = compose(src, rows, ref, 0, scale, False).shape[:2]
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), video_fps(), (w, h))
        if writer.isOpened():
            break
        writer.release()
    else:
        print("note: this OpenCV build can't write .mp4 files; skipped")
        return
    for i in range(n):
        writer.write(compose(src, rows, ref, i, scale, False))
    writer.release()
    print(f"wrote {rel(out)} ({w}x{h}, codec {codec})")


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare OpenCV, NumPy, FPGA unfused and FPGA fused.")
    ap.add_argument("--stats", action="store_true", help="tables and files only, no player")
    ap.add_argument("--mp4", action="store_true", help="also save the grid as an .mp4")
    ap.add_argument("--scale", type=int, default=2, help="upscale per panel (default 2)")
    args = ap.parse_args()

    sources, notes = make_sources()
    if not sources:
        sys.exit("error: no results found")
    fused = fused_data()
    chains = chain_timings()
    src = np.load(FRAMES / f"bird_{SIZE}.npy", mmap_mode="r")
    tables, csv_rows, frames = build(sources, fused, chains, src)
    for t in tables:
        print_table(*t)

    if fused is None:
        notes.append("No fused FPGA results yet (video_processing/fpga_fused/results/fpga/).")
    else:
        rec = fused["record"]
        notes.append(f"Fused run: {fused['row']['frames']} frames, {rec.get('retries', 0)} retries, "
                     f"run at {rec.get('run_at', '?')}.")
    if not chains:
        notes.append("No cpu_chain.py timings (optional): python video_processing/fpga_fused/cpu_chain.py.")
    notes.append("CPU: medians of repeated passes over the clip in memory. FPGA compute: the board's cycle "
                 "counter (no network). FPGA end to end: one pass, network included.")
    notes.append("Fused: gray and Sobel run at the same time in one pipeline on the FPGA; OpenCV and NumPy "
                 "run them one after another, as normally used. Unfused FPGA = gray design + Sobel design.")
    notes.append("The fused FPGA uses NumPy's gray, so it matches the NumPy chain exactly; OpenCV's gray "
                 "rounds differently on ~0.01% of pixels and Sobel spreads that to a few neighbours.")
    print()
    for n in notes:
        print(f"note: {n}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"csv": OUT / f"comparison_{SIZE}.csv", "md": OUT / f"report_{SIZE}.md",
             "png": OUT / f"timing_chart_{SIZE}.png"}
    write_csv(csv_rows, files["csv"])
    files["md"].write_text(markdown(tables, notes))
    draw_chart(csv_rows, files["png"])
    print(f"\nwrote {', '.join(rel(p) for p in files.values() if p.is_file())}")

    if args.stats and not args.mp4:
        return
    rows = player_rows(sources, frames, fused)
    ref = frames.get("opencv", {})
    if args.mp4:
        write_mp4(src, rows, ref, args.scale)
    if not args.stats:
        play(src, rows, ref, args.scale)


if __name__ == "__main__":
    main()
